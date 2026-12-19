"""
Teste #1 — Avaliacao completa dos checkpoints ja treinados na T4:
  1. Geracao de historias lado a lado (Echo v3 vs Transformer)
  2. Velocidade de geracao autoregressiva em GPU (Streaming O(1) vs Janela Causal)
  3. Extrapolacao zero-shot de comprimento em texto real (T = 512, 1024, 2048, 4096)

Uso no Colab T4:
  PYTHONPATH=. python -u scripts/eval_colab_t4_checkpoints.py --save-dir "/content/drive/MyDrive/echo_v3_t4_run"
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from echo.model.echo_v3 import EchoV3LLM
from echo.model.sizing import find_d_model
from echo.utils.metrics import count_params
from scripts.train_colab_t4_tinystories import (
    build_transformer_tied,
    prepare_shakespeare,
    prepare_tinystories,
)


@torch.no_grad()
def sample_generate(
    model,
    enc,
    prompt: str,
    max_new_tokens: int,
    device: str,
    is_echo_v3: bool,
    block_size: int,
    temperature: float = 0.8,
    top_k: int = 40,
):
    model.eval()
    ids = enc.encode_ordinary(prompt) or [0]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    def pick_next(logits_1d: torch.Tensor) -> torch.Tensor:
        if temperature <= 0:
            return logits_1d.argmax(dim=-1, keepdim=True)
        scaled = logits_1d / temperature
        if top_k > 0:
            v, _ = torch.topk(scaled, min(top_k, scaled.size(-1)))
            scaled = scaled.masked_fill(scaled < v[..., -1:], float("-inf"))
        probs = F.softmax(scaled, dim=-1)
        return torch.multinomial(probs, num_samples=1)

    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    if is_echo_v3:
        logits, states = model(idx, return_states=True)
        tok = pick_next(logits[:, -1, :])
        out_ids = list(ids) + [int(tok.item())]
        for _ in range(max_new_tokens - 1):
            logits, states = model(tok, states=states, return_states=True)
            tok = pick_next(logits[:, -1, :])
            out_ids.append(int(tok.item()))
    else:
        out_ids = list(ids)
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -block_size:]
            logits = model(idx_cond)
            tok = pick_next(logits[:, -1, :])
            idx = torch.cat([idx, tok], dim=1)
            out_ids.append(int(tok.item()))

    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return enc.decode(out_ids), max_new_tokens / max(dt, 1e-6), dt


@torch.no_grad()
def eval_ppl_at_length(model, val_data: np.ndarray, seq_len: int, n_batches: int, device: str, use_amp: bool):
    model.eval()
    losses = []
    torch.manual_seed(123)
    for _ in range(n_batches):
        ix = torch.randint(0, len(val_data) - seq_len - 1, (2,))
        x = torch.stack([torch.from_numpy(val_data[i : i + seq_len].astype(np.int64)) for i in ix]).to(device)
        y = torch.stack([torch.from_numpy(val_data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in ix]).to(device)
        with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(float(loss.item()))
    avg_loss = sum(losses) / len(losses)
    return avg_loss, math.exp(min(20.0, avg_loss))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", type=str, required=True)
    p.add_argument("--dataset", type=str, default="tinystories", choices=["tinystories", "shakespeare"])
    p.add_argument("--cache-dir", type=str, default="data_cache")
    p.add_argument("--max-train-tokens", type=int, default=50_000_000)
    p.add_argument("--max-val-tokens", type=int, default=2_000_000)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--permanent-heads", type=int, default=1)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--block-size", type=int, default=512)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    if args.dataset == "tinystories":
        _, val_data, vocab_size, enc = prepare_tinystories(
            args.cache_dir, args.max_train_tokens, args.max_val_tokens
        )
    else:
        _, val_data, vocab_size, enc = prepare_shakespeare(os.path.join(REPO_ROOT, "input.txt"))

    # Rebuild exact param-matched architectures & load checkpoints
    echo = EchoV3LLM(
        vocab_size=vocab_size,
        dim=args.dim,
        depth=args.depth,
        num_heads=args.heads,
        permanent_heads=args.permanent_heads,
        chunk_size=args.chunk_size,
        tie_weights=True,
    ).to(device)
    echo_params = count_params(echo)

    tf_builder = lambda v, d, depth, h: build_transformer_tied(v, d, depth, h, args.block_size)
    min_d = max(args.heads, ((max(32, args.dim - 64)) // args.heads) * args.heads)
    tf_dim, tf_params = find_d_model(echo_params, tf_builder, args.heads, args.depth, vocab_size, min_d=min_d, max_d=args.dim + 128)
    tf = tf_builder(vocab_size, tf_dim, args.depth, args.heads).to(device)

    echo_ckpt = os.path.join(args.save_dir, "echo_v3_best.pt")
    tf_ckpt = os.path.join(args.save_dir, "transformer_best.pt")
    echo.load_state_dict(torch.load(echo_ckpt, map_location=device, weights_only=True)["model"])
    tf.load_state_dict(torch.load(tf_ckpt, map_location=device, weights_only=True)["model"])
    print(f"Checkpoints carregados com sucesso em {device}!", flush=True)
    print(f"  Echo v3:     dim={args.dim} ({echo_params:,} params)", flush=True)
    print(f"  Transformer: dim={tf_dim} ({tf_params:,} params)\n", flush=True)

    # 1. Side-by-side story generation
    print("=== 1. GERACAO DE HISTORIAS LADO A LADO (temperature=0.8, top_k=40) ===", flush=True)
    prompts = [
        "Once upon a time, a little girl named Lily ",
        "One sunny morning, Tom found a shiny red key in the garden. ",
    ]
    for pr in prompts:
        torch.manual_seed(42)
        txt_e, tps_e, _ = sample_generate(echo, enc, pr, 180, device, True, args.block_size)
        torch.manual_seed(42)
        txt_t, tps_t, _ = sample_generate(tf, enc, pr, 180, device, False, args.block_size)
        print(f"\n>>> PROMPT: {pr!r}", flush=True)
        print(f"--- [Echo v3 | {tps_e:.1f} tok/s] ---\n{txt_e}\n", flush=True)
        print(f"--- [Transformer | {tps_t:.1f} tok/s] ---\n{txt_t}\n", flush=True)

    # 2. GPU Streaming Generation Benchmark
    print("=== 2. BENCHMARK DE GERACAO AUTOREGRESSIVA EM GPU (Echo v3 Streaming O(1) vs Transformer) ===", flush=True)
    print("Tokens | Echo v3 Streaming (tok/s) | Transformer (tok/s) | Speedup", flush=True)
    for gen_len in (256, 512, 1024, 2048):
        _, tps_e, dt_e = sample_generate(echo, enc, "Once upon a time, ", gen_len, device, True, args.block_size, temperature=0.0)
        _, tps_t, dt_t = sample_generate(tf, enc, "Once upon a time, ", gen_len, device, False, args.block_size, temperature=0.0)
        print(
            f"  {gen_len:>4d} | {tps_e:8.1f} tok/s ({dt_e:5.2f}s) | {tps_t:7.1f} tok/s ({dt_t:5.2f}s) | {tps_e/tps_t:5.2f}x",
            flush=True,
        )

    # 3. Zero-Shot Length Extrapolation on Real TinyStories Validation Text
    print("\n=== 3. EXTRAPOLACAO ZERO-SHOT EM TEXTO REAL (treinado em T=512) ===", flush=True)
    print("Contexto T | Echo v3 Val Loss (PPL) | Transformer Val Loss (PPL)", flush=True)
    for T_ev in (512, 1024, 2048, 4096):
        vl_e, ppl_e = eval_ppl_at_length(echo, val_data, T_ev, n_batches=8, device=device, use_amp=use_amp)
        if T_ev <= args.block_size:
            vl_t, ppl_t = eval_ppl_at_length(tf, val_data, T_ev, n_batches=8, device=device, use_amp=use_amp)
            tf_str = f"{vl_t:.3f} (PPL {ppl_t:5.2f})"
        else:
            tf_str = "N/A (excede block_size=512)"
        print(f"  T = {T_ev:<4d} | {vl_e:.3f} (PPL {ppl_e:5.2f})      | {tf_str}", flush=True)


if __name__ == "__main__":
    main()
