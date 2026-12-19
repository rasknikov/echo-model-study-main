"""
Echo v3 vs. Transformer Baseline — Treino & Benchmark em GPU (Google Colab T4)
==============================================================================
Compara EchoV3LLM (Holographic Gated Delta, Chunkwise WY, O(n)) contra
TransformerBaselineLM (O(n^2)) com contagem de parametros pareada em:

  - Dataset: TinyStories (HuggingFace + tiktoken GPT-2 BPE) ou Shakespeare (smoke)
  - Metricas: Val Loss, Perplexidade, NIAH in-context periodico, VRAM de pico,
              Tokens/s de treino e geracao autoregressiva streaming O(1).

Uso no Colab T4:
  python scripts/train_colab_t4_tinystories.py --save-dir /content/drive/MyDrive/echo_v3_t4

Uso para smoke test local em CPU:
  python scripts/train_colab_t4_tinystories.py --dataset shakespeare --smoke
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from echo.model.echo_v3 import EchoV3LLM
from echo.model.sizing import find_d_model
from echo.utils.metrics import count_params
from echo.utils.niah_eval import evaluate_in_context_niah
from transformer_baseline.model.modern_transformer import ModernTransformerLM
from transformer_baseline.model.transformer_lm import TransformerBaselineLM


def prepare_tinystories(cache_dir: str, max_train_tokens: int, max_val_tokens: int):
    """Downloads & caches tokenized TinyStories (GPT-2 BPE, uint16 memmap)."""
    os.makedirs(cache_dir, exist_ok=True)
    train_bin = os.path.join(cache_dir, f"tinystories_train_{max_train_tokens}.bin")
    val_bin = os.path.join(cache_dir, f"tinystories_val_{max_val_tokens}.bin")

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    if not (os.path.isfile(train_bin) and os.path.isfile(val_bin)):
        from datasets import load_dataset
        print("Baixando e tokenizando TinyStories (roneneldan/TinyStories)...", flush=True)
        ds = load_dataset("roneneldan/TinyStories")

        for split, out_path, limit in [
            ("train", train_bin, max_train_tokens),
            ("validation", val_bin, max_val_tokens),
        ]:
            buf = []
            total = 0
            t0 = time.time()
            for row in ds[split]:
                toks = enc.encode_ordinary(row["text"])
                toks.append(eot)
                buf.extend(toks)
                total += len(toks)
                if total >= limit:
                    break
            arr = np.array(buf[:limit], dtype=np.uint16)
            arr.tofile(out_path)
            print(f"  [{split}] {len(arr):,} tokens salvos em {out_path} ({time.time()-t0:.1f}s)", flush=True)

    train_data = np.memmap(train_bin, dtype=np.uint16, mode="r")
    val_data = np.memmap(val_bin, dtype=np.uint16, mode="r")
    return train_data, val_data, enc.n_vocab, enc


def prepare_shakespeare(data_path: str):
    """Fallback local char-level dataset for quick CPU smoke tests."""
    with open(data_path, "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    arr = np.array([stoi[c] for c in text], dtype=np.uint16)
    n = int(0.9 * len(arr))

    class CharEnc:
        def encode_ordinary(self, s: str):
            return [stoi.get(c, 0) for c in s]
        def decode(self, ids):
            return "".join(itos.get(int(i), "") for i in ids)

    return arr[:n], arr[n:], len(chars), CharEnc()


def get_batch_memmap(data: np.ndarray, block_size: int, batch_size: int, device: str):
    ix = torch.randint(0, len(data) - block_size - 1, (batch_size,))
    x = torch.stack([torch.from_numpy(data[i : i + block_size].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1 : i + 1 + block_size].astype(np.int64)) for i in ix])
    return x.to(device, non_blocking=True), y.to(device, non_blocking=True)


def get_lr(step: int, max_steps: int, base_lr: float, min_lr: float, warmup_steps: int) -> float:
    if step < warmup_steps:
        return base_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (base_lr - min_lr) * (1.0 + math.cos(math.pi * min(1.0, progress)))


def build_transformer_tied(vocab_size: int, dim: int, depth: int, num_heads: int, block_size: int):
    m = TransformerBaselineLM(
        vocab_size=vocab_size,
        dim=dim,
        depth=depth,
        num_heads=num_heads,
        block_size=block_size,
    )
    m.lm_head = nn.Linear(dim, vocab_size, bias=False)
    nn.init.normal_(m.token_emb.weight, mean=0.0, std=0.02)
    nn.init.normal_(m.pos_emb.weight, mean=0.0, std=0.02)
    m.lm_head.weight = m.token_emb.weight
    return m


@torch.no_grad()
def estimate_loss_memmap(model, data, block_size, batch_size, eval_iters, device, use_amp):
    model.eval()
    losses = []
    for _ in range(eval_iters):
        xb, yb = get_batch_memmap(data, block_size, batch_size, device)
        with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
        losses.append(float(loss.item()))
    model.train()
    return sum(losses) / len(losses)


@torch.no_grad()
def generate_text(model, enc, prompt: str, max_new_tokens: int, device: str, is_echo_v3: bool, block_size: int):
    model.eval()
    ids = enc.encode_ordinary(prompt)
    if not ids:
        ids = [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    if is_echo_v3:
        logits, states = model(idx, return_states=True)
        tok = logits[:, -1:, :].argmax(dim=-1)
        out_ids = list(ids) + [int(tok.item())]
        for _ in range(max_new_tokens - 1):
            logits, states = model(tok, states=states, return_states=True)
            tok = logits[:, -1:, :].argmax(dim=-1)
            out_ids.append(int(tok.item()))
    else:
        out_ids = list(ids)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits = model(idx_cond)
            tok = logits[:, -1:, :].argmax(dim=-1)
            idx = torch.cat([idx, tok], dim=1)
            out_ids.append(int(tok.item()))

    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return enc.decode(out_ids), max_new_tokens / max(dt, 1e-6)


def train_one_model(name, model, train_data, val_data, args, device, save_dir):
    use_amp = (device == "cuda") and (not args.no_amp)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    raw_model = model
    if getattr(args, "compile", False) and device == "cuda":
        torch._dynamo.reset()
        model = torch.compile(model, dynamic=False)

    opt = torch.optim.AdamW(
        raw_model.parameters(),
        lr=args.lr,
        betas=(0.9, 0.95),
        weight_decay=args.weight_decay,
    )
    warmup_steps = max(1, int(0.05 * args.max_steps))
    min_lr = args.lr * 0.1

    val_tensor_niah = torch.from_numpy(
        np.array(val_data[: min(len(val_data), 200_000)], dtype=np.int64)
    )

    csv_path = os.path.join(save_dir, f"{name}_log.csv")
    ckpt_path = os.path.join(save_dir, f"{name}_best.pt")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            ["step", "tokens_seen", "train_loss", "val_loss", "ppl", "niah_acc", "niah_loss", "vram_mb", "tok_s", "elapsed_s"]
        )

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best_val = float("inf")
    t_start = time.perf_counter()
    tokens_per_step = args.batch_size * args.grad_accum * args.block_size
    model.train()

    for step in range(args.max_steps):
        lr = get_lr(step, args.max_steps, args.lr, min_lr, warmup_steps)
        for pg in opt.param_groups:
            pg["lr"] = lr

        t_step = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        for _ in range(args.grad_accum):
            xb, yb = get_batch_memmap(train_data, args.block_size, args.batch_size, device)
            with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
                logits = model(xb)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1)) / args.grad_accum
            scaler.scale(loss).backward()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw_model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        if device == "cuda":
            torch.cuda.synchronize()
        step_tps = tokens_per_step / max(time.perf_counter() - t_step, 1e-6)

        if step % args.eval_interval == 0 or step == args.max_steps - 1:
            tr_loss = estimate_loss_memmap(
                model, train_data, args.block_size, args.batch_size, args.eval_iters, device, use_amp
            )
            va_loss = estimate_loss_memmap(
                model, val_data, args.block_size, args.batch_size, args.eval_iters, device, use_amp
            )
            ppl = math.exp(min(20.0, va_loss))
            niah = evaluate_in_context_niah(
                model,
                val_tensor_niah,
                seq_len=args.block_size,
                batch_size=min(16, args.batch_size),
                device=device,
            )
            vram_mb = (
                torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
            )
            elapsed = time.perf_counter() - t_start
            tokens_seen = (step + 1) * tokens_per_step

            print(
                f"[{name:<11}] step {step:4d}/{args.max_steps} | tok={tokens_seen/1e6:5.1f}M | "
                f"tr={tr_loss:.3f} val={va_loss:.3f} ppl={ppl:6.2f} | "
                f"niah={niah['acc']:5.1f}% | vram={vram_mb:6.0f}MB | {step_tps:7.0f} tok/s",
                flush=True,
            )

            with open(csv_path, "a", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(
                    [step, tokens_seen, tr_loss, va_loss, ppl, niah["acc"], niah["loss"], vram_mb, step_tps, elapsed]
                )

            if va_loss < best_val:
                best_val = va_loss
                torch.save({"model": raw_model.state_dict(), "step": step, "val_loss": va_loss}, ckpt_path)

    peak_vram = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
    return {"best_val": best_val, "ppl": math.exp(min(20.0, best_val)), "peak_vram_mb": peak_vram, "csv": csv_path}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=str, default="tinystories", choices=["tinystories", "shakespeare"])
    p.add_argument("--cache-dir", type=str, default="data_cache")
    p.add_argument("--save-dir", type=str, default="checkpoints/colab_t4")
    p.add_argument("--max-train-tokens", type=int, default=50_000_000)
    p.add_argument("--max-val-tokens", type=int, default=2_000_000)

    # T4 Sweet Spot: dim=384, depth=6, heads=6 (head_dim=64), permanent_heads=1, chunk_size=64
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--permanent-heads", type=int, default=1)
    p.add_argument("--chunk-size", type=int, default=64)

    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--eval-interval", type=int, default=200)
    p.add_argument("--eval-iters", type=int, default=10)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--compile", action="store_true", help="Enable torch.compile (Triton/Inductor) on CUDA")
    p.add_argument(
        "--only",
        type=str,
        default="both",
        choices=["both", "echo_v3", "echo_v3_plus", "transformer", "modern_transformer"],
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true", help="Fast local CPU sanity check")
    args = p.parse_args()

    if args.smoke:
        args.dim = 64
        args.depth = 2
        args.heads = 4
        args.chunk_size = 16
        args.block_size = 64
        args.batch_size = 4
        args.grad_accum = 1
        args.max_steps = 6
        args.eval_interval = 3
        args.eval_iters = 2

    os.makedirs(args.save_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    print(f"=== ECHO v3 vs TRANSFORMER (device={device}) ===", flush=True)

    if args.dataset == "tinystories":
        train_data, val_data, vocab_size, enc = prepare_tinystories(
            args.cache_dir, args.max_train_tokens, args.max_val_tokens
        )
    else:
        train_data, val_data, vocab_size, enc = prepare_shakespeare(
            os.path.join(REPO_ROOT, "input.txt")
        )

    # 1. Build Echo v3
    echo_v3 = EchoV3LLM(
        vocab_size=vocab_size,
        dim=args.dim,
        depth=args.depth,
        num_heads=args.heads,
        permanent_heads=args.permanent_heads,
        chunk_size=args.chunk_size,
        tie_weights=True,
    ).to(device)
    echo_params = count_params(echo_v3)

    # 2. Build Param-Matched Transformer Baseline
    tf_builder = lambda v, d, depth, h: build_transformer_tied(v, d, depth, h, args.block_size)
    min_d = max(args.heads, ((max(32, args.dim - 64)) // args.heads) * args.heads)
    max_d = args.dim + 128
    tf_dim, tf_params = find_d_model(
        echo_params, tf_builder, args.heads, args.depth, vocab_size, min_d=min_d, max_d=max_d
    )
    tf_model = tf_builder(vocab_size, tf_dim, args.depth, args.heads).to(device)

    print(
        f"Param Match | Echo v3: dim={args.dim} ({echo_params:,} params) | "
        f"Transformer: dim={tf_dim} ({tf_params:,} params)",
        flush=True,
    )

    res_echo = None
    if args.only in ("both", "echo_v3"):
        print("\n--- Treinando Echo v3 ---")
        res_echo = train_one_model("echo_v3", echo_v3, train_data, val_data, args, device, args.save_dir)

    res_echo_plus = None
    echo_plus = None
    echo_plus_params = 0
    if args.only == "echo_v3_plus":
        echo_plus = EchoV3LLM(
            vocab_size=vocab_size,
            dim=args.dim,
            depth=args.depth,
            num_heads=args.heads,
            permanent_heads=args.permanent_heads,
            chunk_size=args.chunk_size,
            tie_weights=True,
            modern_ffn=True,
        ).to(device)
        echo_plus_params = count_params(echo_plus)
        print(
            f"Echo v3+ (RMSNorm+SwiGLU): dim={args.dim} ({echo_plus_params:,} params)",
            flush=True,
        )
        print("\n--- Treinando Echo v3+ (Holographic Delta + RMSNorm + SwiGLU) ---")
        res_echo_plus = train_one_model("echo_v3_plus", echo_plus, train_data, val_data, args, device, args.save_dir)

    res_tf = None
    if args.only in ("both", "transformer"):
        print("\n--- Treinando Transformer Baseline ---")
        res_tf = train_one_model("transformer", tf_model, train_data, val_data, args, device, args.save_dir)

    res_modern = None
    modern_model = None
    modern_params = 0
    if args.only == "modern_transformer":
        # Match dim divisible by 2 * heads (so head_dim is even for RoPE)
        step_d = 2 * args.heads
        modern_builder = lambda v, d, depth, h: ModernTransformerLM(v, dim=d, depth=depth, num_heads=h, tie_weights=True)
        min_dm = max(step_d, ((max(32, args.dim - 64)) // step_d) * step_d)
        best_m = None
        for d_cand in range(min_dm, args.dim + 129, step_d):
            cand = modern_builder(vocab_size, d_cand, args.depth, args.heads)
            cp = count_params(cand)
            diff = abs(cp - echo_params) / echo_params
            if best_m is None or diff < best_m[0]:
                best_m = (diff, d_cand, cp)
        modern_dim, modern_params = best_m[1], best_m[2]
        modern_model = modern_builder(vocab_size, modern_dim, args.depth, args.heads).to(device)
        print(
            f"Param Match | Echo v3: dim={args.dim} ({echo_params:,} params) | "
            f"Modern Transformer (RoPE+SDPA): dim={modern_dim} ({modern_params:,} params)",
            flush=True,
        )
        print("\n--- Treinando Modern Transformer (RoPE + SDPA + RMSNorm + SwiGLU) ---")
        res_modern = train_one_model("modern_transformer", modern_model, train_data, val_data, args, device, args.save_dir)

    prompt = "Once upon a time, a little girl named Lily " if args.dataset == "tinystories" else "ROMEO:\n"
    gen_len = 64 if args.smoke else 256

    print("\n=== RESUMO FINAL ===")
    if res_echo is not None:
        txt_echo, tps_echo = generate_text(echo_v3, enc, prompt, gen_len, device, is_echo_v3=True, block_size=args.block_size)
        print(f"Echo v3            | Params={echo_params:>10,} | Best Val={res_echo['best_val']:.3f} | PPL={res_echo['ppl']:6.2f} | PeakVRAM={res_echo['peak_vram_mb']:6.0f}MB | Gen={tps_echo:6.1f} tok/s")
        print(f"\n[Amostra Echo v3]\n{txt_echo[:400]}")
    if res_echo_plus is not None and echo_plus is not None:
        txt_ep, tps_ep = generate_text(echo_plus, enc, prompt, gen_len, device, is_echo_v3=True, block_size=args.block_size)
        print(f"Echo v3+ (SwiGLU)  | Params={echo_plus_params:>10,} | Best Val={res_echo_plus['best_val']:.3f} | PPL={res_echo_plus['ppl']:6.2f} | PeakVRAM={res_echo_plus['peak_vram_mb']:6.0f}MB | Gen={tps_ep:6.1f} tok/s")
        print(f"\n[Amostra Echo v3+]\n{txt_ep[:400]}")
    if res_tf is not None:
        txt_tf, tps_tf = generate_text(tf_model, enc, prompt, gen_len, device, is_echo_v3=False, block_size=args.block_size)
        print(f"Transformer        | Params={tf_params:>10,} | Best Val={res_tf['best_val']:.3f} | PPL={res_tf['ppl']:6.2f} | PeakVRAM={res_tf['peak_vram_mb']:6.0f}MB | Gen={tps_tf:6.1f} tok/s")
        print(f"\n[Amostra Transformer]\n{txt_tf[:400]}")
    if res_modern is not None and modern_model is not None:
        txt_m, tps_m = generate_text(modern_model, enc, prompt, gen_len, device, is_echo_v3=False, block_size=args.block_size)
        print(f"Modern Transformer | Params={modern_params:>10,} | Best Val={res_modern['best_val']:.3f} | PPL={res_modern['ppl']:6.2f} | PeakVRAM={res_modern['peak_vram_mb']:6.0f}MB | Gen={tps_m:6.1f} tok/s")
        print(f"\n[Amostra Modern Transformer]\n{txt_m[:400]}")


if __name__ == "__main__":
    main()
