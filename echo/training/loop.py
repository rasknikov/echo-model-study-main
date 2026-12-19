import torch
import time
from echo.data.batch import get_batch
from echo.utils.memory import MemoryTracker
from echo.utils.metrics import project_phases
from echo.training.losses import estimate_loss
from echo.training.checkpoint import save_checkpoint
from echo.utils.logging import log_row
from echo.utils.niah_eval import evaluate_in_context_niah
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

    version = getattr(args, "model_version", "v2")
    model_tag = f"ECHO {version.upper()}"
    niah_eval = bool(getattr(args, "niah_eval", False))
    niah_seq_len = int(getattr(args, "niah_seq_len", 256))
    niah_batches = int(getattr(args, "niah_batches", 16))

    log_path = os.path.join(args.save_dir, f"echo_{version}_log.csv")
    ckpt_path = os.path.join(args.save_dir, f"echo_{version}_best.pt")
    log_header = ["iter", "train_loss", "val_loss", "ppl", "lr", "elapsed_s"]
    if niah_eval:
        log_header = log_header + ["niah_acc", "niah_loss"]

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

            row = [it, train_loss, val_loss, ppl, lr, elapsed]
            niah_msg = ""
            if niah_eval:
                niah = evaluate_in_context_niah(
                    model,
                    val_data,
                    seq_len=niah_seq_len,
                    batch_size=niah_batches,
                    device=device,
                )
                row.extend([niah["acc"], niah["loss"]])
                niah_msg = f" | niah_acc {niah['acc']:5.1f}% | niah_loss {niah['loss']:.4f}"

            print(
                f"[{model_tag}] iter {it:4d} | train {train_loss:.4f} | val {val_loss:.4f}"
                f" | ppl {ppl:.2f} | lr {lr:.2e}{niah_msg}"
            )

            log_row(log_path, row, header=log_header)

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
                    print(f"[{model_tag}] early stop at iter {it}")

                    break

    if device == "cuda":
        peak_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)

    else:
        if mem_tracker is not None:
            mem_tracker.sample()
            peak_mem = max(peak_mem, mem_tracker.peak_mb)
            mem_tracker.finish()

    return best_val, peak_mem