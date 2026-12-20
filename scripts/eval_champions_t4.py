"""
Teste Final — Duelo dos Campeoes ja treinados na T4:
  Echo v3+ (Holographic Delta + RMSNorm + SwiGLU, PPL 6.91)
    vs.
  Modern Transformer (RoPE + FlashAttention/SDPA + RMSNorm + SwiGLU, PPL 7.14)

Avalia:
  1. Extrapolacao zero-shot em texto real (T = 512, 1024, 2048, 4096) — 1x ate 8x!
  2. Geracao de historias lado a lado (temperature=0.8, top_k=40)
  3. Pico de VRAM na inferencia em T = 512..4096

Uso no Colab T4:
  PYTHONPATH=. python -u scripts/eval_champions_t4.py --save-dir "/content/drive/MyDrive/echo_v3_t4_run"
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
from echo.utils.metrics import count_params
from scripts.eval_colab_t4_checkpoints import sample_generate
from scripts.train_colab_t4_tinystories import prepare_tinystories
from transformer_baseline.model.modern_transformer import ModernTransformerLM


@torch.no_grad()
def eval_ppl_and_vram(model, val_data: np.ndarray, seq_len: int, n_batches: int, device: str, use_amp: bool):
    model.eval()
    losses = []
    if device == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    torch.manual_seed(123)
    t0 = time.perf_counter()
    for _ in range(n_batches):
        ix = torch.randint(0, len(val_data) - seq_len - 1, (2,))
        x = torch.stack([torch.from_numpy(val_data[i : i + seq_len].astype(np.int64)) for i in ix]).to(device)
        y = torch.stack([torch.from_numpy(val_data[i + 1 : i + 1 + seq_len].astype(np.int64)) for i in ix]).to(device)
        with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            logits = model(x)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        losses.append(float(loss.item()))
    if device == "cuda":
        torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    vram_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0
    avg_loss = sum(losses) / len(losses)
    return avg_loss, math.exp(min(20.0, avg_loss)), vram_mb, dt


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--save-dir", type=str, required=True)
    p.add_argument("--cache-dir", type=str, default="data_cache")
    p.add_argument("--max-train-tokens", type=int, default=50_000_000)
    p.add_argument("--max-val-tokens", type=int, default=2_000_000)
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--modern-dim", type=int, default=396)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--permanent-heads", type=int, default=1)
    p.add_argument("--chunk-size", type=int, default=64)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_amp = device == "cuda"

    _, val_data, vocab_size, enc = prepare_tinystories(
        args.cache_dir, args.max_train_tokens, args.max_val_tokens
    )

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

    modern_tf = ModernTransformerLM(
        vocab_size=vocab_size,
        dim=args.modern_dim,
        depth=args.depth,
        num_heads=args.heads,
        tie_weights=True,
    ).to(device)

    ep_ckpt = os.path.join(args.save_dir, "echo_v3_plus_best.pt")
    mt_ckpt = os.path.join(args.save_dir, "modern_transformer_best.pt")
    echo_plus.load_state_dict(torch.load(ep_ckpt, map_location=device, weights_only=True)["model"])
    modern_tf.load_state_dict(torch.load(mt_ckpt, map_location=device, weights_only=True)["model"])

    print(f"=== DUELO FINAL DOS CAMPEOES ({device}) ===", flush=True)
    print(f"  Echo v3+ (RMSNorm+SwiGLU):       dim={args.dim} ({count_params(echo_plus):,} params)", flush=True)
    print(f"  Modern Transformer (RoPE+SDPA):  dim={args.modern_dim} ({count_params(modern_tf):,} params)\n", flush=True)

    # 1. Zero-Shot Extrapolation T=512 -> 4096 (BOTH models!)
    print("=== 1. EXTRAPOLACAO ZERO-SHOT EM TEXTO REAL (treinados em T=512) ===", flush=True)
    print("Contexto | Echo v3+ Val (PPL) [VRAM]        | Modern TF RoPE Val (PPL) [VRAM]", flush=True)
    print("-------- | -------------------------------- | --------------------------------", flush=True)
    for T_ev in (512, 1024, 2048, 4096):
        vl_e, ppl_e, vr_e, _ = eval_ppl_and_vram(echo_plus, val_data, T_ev, n_batches=8, device=device, use_amp=use_amp)
        vl_m, ppl_m, vr_m, _ = eval_ppl_and_vram(modern_tf, val_data, T_ev, n_batches=8, device=device, use_amp=use_amp)
        print(
            f"T={T_ev:<5d}  | {vl_e:5.3f} (PPL {ppl_e:7.2f}) [{vr_e:6.0f}MB] | "
            f"{vl_m:5.3f} (PPL {ppl_m:7.2f}) [{vr_m:6.0f}MB]",
            flush=True,
        )

    # 2. Side-by-side story generation
    print("\n=== 2. HISTORIAS GERADAS LADO A LADO (temperature=0.8, top_k=40) ===", flush=True)
    prompts = [
        "Once upon a time, a little girl named Lily ",
        "One sunny morning, Tom found a shiny red key in the garden. ",
    ]
    for pr in prompts:
        torch.manual_seed(42)
        txt_e, tps_e, _ = sample_generate(echo_plus, enc, pr, 180, device, True, 4096)
        torch.manual_seed(42)
        txt_m, tps_m, _ = sample_generate(modern_tf, enc, pr, 180, device, False, 512)
        print(f"\n>>> PROMPT: {pr!r}", flush=True)
        print(f"--- [Echo v3+ | {tps_e:.1f} tok/s] ---\n{txt_e}\n", flush=True)
        print(f"--- [Modern Transformer RoPE | {tps_m:.1f} tok/s] ---\n{txt_m}\n", flush=True)


if __name__ == "__main__":
    main()
