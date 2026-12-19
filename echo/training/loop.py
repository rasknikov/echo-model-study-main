import torch
import time
from echo.data.batch import get_batch
from echo.utils.memory import MemoryTracker
from echo.utils.metrics import project_phases
from echo.training.losses import estimate_loss
from echo.training.checkpoint import save_checkpoint
from echo.utils.logging import log_row
import torch.nn.functional as F
import math
import os


def train_model(model, optimizer, scheduler, train_data, val_data, args, device):
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_val = float("inf")

    bad_count = 0
    start_time = time.perf_counter()
    peak_mem = 0.0
    mem_tracker = None

    if device != "cuda":
        mem_tracker = MemoryTracker()
        mem_tracker.start()

    log_path = os.path.join(args.save_dir, "echo_v2_log.csv")
    ckpt_path = os.path.join(args.save_dir, "echo_v2_best.pt")

    for it in range(args.max_iters):
        xb, yb = get_batch(train_data, args.block_size, args.batch_size, device)
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))

        optimizer.zero_grad(set_to_none=True)
        loss.backward()

        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)

        optimizer.step()

        project_phases(model)

        if it % args.eval_interval == 0 or it == args.max_iters - 1:
            train_loss = estimate_loss(model, train_data, args.block_size, args.batch_size, device, args.eval_iters)
            val_loss = estimate_loss(model, val_data, args.block_size, args.batch_size, device, args.eval_iters)
            ppl = math.exp(min(20, val_loss))
            lr = optimizer.param_groups[0]["lr"]
            elapsed = time.perf_counter() - start_time

            print(f"[ECHO V2] iter {it:4d} | train {train_loss:.4f} | val {val_loss:.4f} | ppl {ppl:.2f} | lr {lr:.2e}")

            log_row(log_path, [it, train_loss, val_loss, ppl, lr, elapsed])

            scheduler.step(val_loss)

            if mem_tracker is not None:
                mem_tracker.sample()

                peak_mem = max(peak_mem, mem_tracker.peak_mb)

            if val_loss + args.min_delta < best_val:
                best_val = val_loss
                bad_count = 0
                save_checkpoint(ckpt_path, model, optimizer, it, val_loss)

            else:
                bad_count += 1
                if bad_count >= args.early_stop_patience:
                    print(f"[ECHO V2] early stop at iter {it}")

                    break

    if device == "cuda":
        peak_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)

    else:
        if mem_tracker is not None:
            mem_tracker.sample()
            peak_mem = max(peak_mem, mem_tracker.peak_mb)
            mem_tracker.finish()

    return best_val, peak_mem