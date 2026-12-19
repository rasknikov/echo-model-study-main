import argparse
import csv
import math
import os
import platform
import time
import tracemalloc
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------
# Data
# ------------------------------

def get_shakespeare_data(path, download=True):
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(path)
        print("Downloading Tiny Shakespeare...")
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def build_vocab(text):
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos


def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)


def estimate_loss(model, data, block_size, batch_size, device, eval_iters):
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(eval_iters):
            xb, yb = get_batch(data, block_size, batch_size, device)
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


# ------------------------------
# Echo v2 (MFRA)
# ------------------------------

class MultiFreqResonantAttention(nn.Module):
    def __init__(self, dim, num_heads=4, gamma_min=0.5, gamma_max=0.99, gamma_list=None):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        if gamma_list is None:
            if num_heads == 4:
                gammas = [0.5, 0.8, 0.95, 0.99]
            else:
                gammas = torch.linspace(gamma_min, gamma_max, steps=num_heads).tolist()
        else:
            if len(gamma_list) != num_heads:
                raise ValueError("gamma_list length must match num_heads")
            gammas = gamma_list

        for g in gammas:
            if not (0.0 < g < 1.0):
                raise ValueError("all gammas must be in (0, 1)")

        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.proj_A = nn.Linear(dim, dim)
        self.proj_Theta = nn.Linear(dim, dim)
        self.proj_Phi = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)

        gammas_t = torch.tensor(gammas, dtype=torch.float32).view(1, num_heads, 1)
        self.register_buffer("gammas", gammas_t)

    def forward(self, x):
        B, T, D = x.shape

        A = F.softplus(self.proj_A(x))
        Theta = self.proj_Theta(x)
        Phi = self.proj_Phi(x)

        A = A.view(B, T, self.num_heads, self.head_dim)
        Theta = Theta.view(B, T, self.num_heads, self.head_dim)
        Phi = Phi.view(B, T, self.num_heads, self.head_dim)

        complex_keys = torch.polar(A, Theta)

        # Stable causal EMA scan
        psi = torch.zeros_like(complex_keys[:, 0])
        psi_list = []
        for t in range(T):
            psi = self.gammas * psi + complex_keys[:, t]
            psi_list.append(psi)
        psi_causal = torch.stack(psi_list, dim=1)

        complex_queries = torch.polar(torch.ones_like(A), -Phi)
        out = (complex_queries * psi_causal).real
        out = out.reshape(B, T, D)
        return self.out_proj(out)


class EchoBlock(nn.Module):
    def __init__(self, dim, num_heads, gamma_min=0.5, gamma_max=0.99, gamma_list=None):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.attn = MultiFreqResonantAttention(
            dim,
            num_heads=num_heads,
            gamma_min=gamma_min,
            gamma_max=gamma_max,
            gamma_list=gamma_list,
        )
        self.ln2 = nn.LayerNorm(dim)
        self.ffwd = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Linear(4 * dim, dim),
        )

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ffwd(self.ln2(x))
        return x


class EchoV2LLM(nn.Module):
    def __init__(self, vocab_size, dim=128, depth=4, num_heads=4, gamma_min=0.5, gamma_max=0.99, gamma_list=None):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.Sequential(
            *[
                EchoBlock(
                    dim,
                    num_heads,
                    gamma_min=gamma_min,
                    gamma_max=gamma_max,
                    gamma_list=gamma_list,
                )
                for _ in range(depth)
            ]
        )
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size)

    def forward(self, idx):
        x = self.token_emb(idx)
        x = self.blocks(x)
        x = self.ln_f(x)
        return self.lm_head(x)


# ------------------------------
# Utils
# ------------------------------

class MemoryTracker:
    def __init__(self):
        self.peak_mb = 0.0
        self.mode = None
        self._psutil = None
        self._resource = None

        try:
            import psutil # type: ignore

            self._psutil = psutil
            self.mode = "psutil"
        except Exception:
            try:
                import resource

                self._resource = resource
                self.mode = "resource"
            except Exception:
                self.mode = "tracemalloc"

    def start(self):
        if self.mode == "tracemalloc" and not tracemalloc.is_tracing():
            tracemalloc.start()

    def sample(self):
        rss_mb = None
        if self.mode == "psutil":
            try:
                process = self._psutil.Process(os.getpid())
                rss_mb = process.memory_info().rss / (1024 * 1024)
            except Exception:
                rss_mb = None
        elif self.mode == "resource":
            try:
                usage = self._resource.getrusage(self._resource.RUSAGE_SELF)
                rss = usage.ru_maxrss
                if platform.system() == "Darwin":
                    rss_mb = rss / (1024 * 1024)
                else:
                    rss_mb = rss / 1024
            except Exception:
                rss_mb = None
        else:
            current, peak = tracemalloc.get_traced_memory()
            rss_mb = peak / (1024 * 1024)

        if rss_mb is not None:
            self.peak_mb = max(self.peak_mb, rss_mb)

    def finish(self):
        if self.mode == "tracemalloc" and tracemalloc.is_tracing():
            tracemalloc.stop()


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def project_phases(model):
    for module in model.modules():
        if hasattr(module, "proj_Theta") and hasattr(module, "proj_Phi"):
            for layer in [module.proj_Theta, module.proj_Phi]:
                with torch.no_grad():
                    layer.weight.data = (layer.weight.data + math.pi) % (2 * math.pi) - math.pi
                    if layer.bias is not None:
                        layer.bias.data = (layer.bias.data + math.pi) % (2 * math.pi) - math.pi


def tokens_per_second(model, device, block_size, gen_tokens=256):
    model.eval()
    idx = torch.zeros((1, 1), dtype=torch.long, device=device)
    if device == "cuda":
        torch.cuda.synchronize()
    start = time.perf_counter()
    with torch.no_grad():
        for _ in range(gen_tokens):
            idx_cond = idx[:, -block_size:]
            logits = model(idx_cond)
            last_logits = logits[:, -1, :]
            next_idx = torch.argmax(last_logits, dim=-1, keepdim=True)
            idx = torch.cat([idx, next_idx], dim=1)
    if device == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return gen_tokens / elapsed


def log_row(path, row):
    exists = os.path.exists(path)
    with open(path, "a", newline="") as f:
        writer = csv.writer(f)
        if not exists:
            writer.writerow(["iter", "train_loss", "val_loss", "ppl", "lr", "elapsed_s"])
        writer.writerow(row)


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

            print(f"[ECHO v2] iter {it:4d} | train {train_loss:.4f} | val {val_loss:.4f} | ppl {ppl:.2f} | lr {lr:.2e}")
            log_row(log_path, [it, train_loss, val_loss, ppl, lr, elapsed])

            scheduler.step(val_loss)

            if mem_tracker is not None:
                mem_tracker.sample()
                peak_mem = max(peak_mem, mem_tracker.peak_mb)

            if val_loss + args.min_delta < best_val:
                best_val = val_loss
                bad_count = 0
                torch.save({
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "iter": it,
                    "val_loss": val_loss,
                }, ckpt_path)
            else:
                bad_count += 1
                if bad_count >= args.early_stop_patience:
                    print(f"[ECHO v2] early stop at iter {it}")
                    break

    if device == "cuda":
        peak_mem = torch.cuda.max_memory_allocated() / (1024 * 1024)
    else:
        if mem_tracker is not None:
            mem_tracker.sample()
            peak_mem = max(peak_mem, mem_tracker.peak_mb)
            mem_tracker.finish()
    return best_val, peak_mem


def find_d_model(target_params, builder, heads, depth, vocab_size, min_d=32, max_d=512, tol=0.02):
    best = None
    for d in range(min_d, max_d + 1, heads):
        model = builder(vocab_size, d, depth, heads)
        p = count_params(model)
        diff = abs(p - target_params) / target_params
        if best is None or diff < best[0]:
            best = (diff, d, p)
        if diff <= tol:
            return d, p
    return best[1], best[2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-path", type=str, default="input.txt")
    parser.add_argument("--no-download", action="store_true")
    parser.add_argument("--save-dir", type=str, default="")

    parser.add_argument("--target-params", type=int, default=1500000)
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--gamma-min", type=float, default=0.5)
    parser.add_argument("--gamma-max", type=float, default=0.99)
    parser.add_argument("--gamma-list", type=str, default="")

    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--block-size", type=int, default=128)
    parser.add_argument("--max-iters", type=int, default=2000)
    parser.add_argument("--eval-interval", type=int, default=250)
    parser.add_argument("--eval-iters", type=int, default=5)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--early-stop-patience", type=int, default=4)
    parser.add_argument("--min-delta", type=float, default=1e-4)

    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--gen-tokens", type=int, default=256)
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[warn] ignoring unknown args: {unknown}")

    if not args.save_dir:
        if os.path.isdir("/content/drive/MyDrive"):
            args.save_dir = "/content/drive/MyDrive/echo_v2_final"
        else:
            args.save_dir = "checkpoints"

    os.makedirs(args.save_dir, exist_ok=True)
    torch.manual_seed(args.seed)

    text = get_shakespeare_data(args.data_path, download=not args.no_download)
    stoi, itos = build_vocab(text)
    vocab_size = len(stoi)

    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n = int(0.9 * len(data))
    train_data, val_data = data[:n], data[n:]

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"

    gamma_list = None
    if args.gamma_list:
        gamma_list = [float(x.strip()) for x in args.gamma_list.split(",") if x.strip()]

    echo_builder = lambda vocab, d, depth, heads: EchoV2LLM(
        vocab, dim=d, depth=depth, num_heads=heads, gamma_min=args.gamma_min, gamma_max=args.gamma_max, gamma_list=gamma_list
    )

    echo_d, echo_p = find_d_model(args.target_params, echo_builder, args.heads, args.depth, vocab_size)
    echo = echo_builder(vocab_size, echo_d, args.depth, args.heads).to(device)

    print("=== PARAM MATCH ===")
    print(f"target={args.target_params} params")
    print(f"ECHO v2 d_model={echo_d} params={echo_p}")

    echo_opt = torch.optim.AdamW(echo.parameters(), lr=args.lr)
    echo_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(echo_opt, factor=0.5, patience=2)

    print("\n=== TRAIN ECHO v2 ===")
    echo_val, echo_peak = train_model(echo, echo_opt, echo_sched, train_data, val_data, args, device)

    echo_tps = tokens_per_second(echo, device, args.block_size, args.gen_tokens)

    print("\n=== SUMMARY ===")
    if device == "cuda":
        print("PeakMem(MB) = VRAM max allocated during training")
    else:
        print("PeakMem(MB) = RSS (CPU) sampled during training")
    print("Model | Params | PPL | PeakMem(MB) | Tokens/s")
    print("----- | ------ | --- | ----------- | --------")
    print("ECHOv2 | {:7d} | {:5.2f} | {:11.2f} | {:8.2f}".format(echo_p, math.exp(min(20, echo_val)), echo_peak, echo_tps))


if __name__ == "__main__":
    main()
