"""
Echo v4 vs. Modern Transformer (RoPE + FlashAttention/SDPA + RMSNorm + SwiGLU)
==============================================================================
Script dedicado do Echo v4 para Google Colab T4 (16 GB VRAM):
  - Treino param-matched em TinyStories (32.8M tokens, T=512, fp16 AMP)
  - Extrapolacao zero-shot automatica em T = 512, 1024, 2048, 4096 ao final
  - Stress benchmark de VRAM e velocidade em T = 4096, 8192, 16384
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from echo.model.attention_v4 import EchoV4Attention
from echo.model.echo_v4 import EchoV4Block, EchoV4LLM
from echo.utils.metrics import count_params
from scripts.eval_champions_t4 import eval_ppl_and_vram
from scripts.train_colab_t4_tinystories import (
    generate_text,
    prepare_shakespeare,
    prepare_tinystories,
    train_one_model,
)
from transformer_baseline.model.modern_transformer import (
    ModernCausalSelfAttention,
    ModernTransformerBlock,
    ModernTransformerLM,
)


class _Stack(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def run_stress_v4(args, device):
    print(f"\n=== STRESS BENCHMARK ECHO v4 vs MODERN TRANSFORMER ({device}, amp={args.amp}) ===", flush=True)
    print("Variant | Context | Params | Time(s) | PeakMem(MB) | Tokens/s", flush=True)
    print("------- | ------- | ------ | ------- | ----------- | --------", flush=True)
    contexts = [int(c.strip()) for c in args.stress_contexts.split(",") if c.strip()]
    amp_enabled = bool(args.amp and device == "cuda")

    for T in contexts:
        variants = [
            ("echo_v4_attention", lambda: EchoV4Attention(args.dim, args.heads, args.kv_heads, args.permanent_heads, args.conv_kernel, args.chunk_size, args.window_chunks)),
            ("modern_tf_attention", lambda: ModernCausalSelfAttention(args.dim, args.heads)),
            ("echo_v4_block", lambda: _Stack([EchoV4Block(args.dim, args.heads, args.kv_heads, args.permanent_heads, args.conv_kernel, args.chunk_size, args.window_chunks) for _ in range(args.depth)])),
            ("modern_tf_block", lambda: _Stack([ModernTransformerBlock(args.dim, args.heads) for _ in range(args.depth)])),
        ]
        for vname, builder in variants:
            m = builder().to(device).train()
            p = count_params(m)
            for _ in range(2):
                x = torch.randn(args.stress_batch, T, args.dim, device=device)
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=amp_enabled):
                    loss = m(x).float().sum()
                loss.backward()
                if device == "cuda":
                    torch.cuda.synchronize()

            times, mems = [], []
            for _ in range(5):
                x = torch.randn(args.stress_batch, T, args.dim, device=device)
                m.zero_grad(set_to_none=True)
                if device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=amp_enabled):
                    loss = m(x).float().sum()
                loss.backward()
                if device == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
                mems.append(torch.cuda.max_memory_allocated() / (1024 ** 2) if device == "cuda" else 0.0)

            med_t = sorted(times)[len(times) // 2]
            tps = (args.stress_batch * T) / med_t
            print(f"{vname:<20} | {T:7d} | {p:8d} | {med_t:7.4f} | {max(mems):11.1f} | {tps:8.1f}", flush=True)
            del m
            if device == "cuda":
                torch.cuda.empty_cache()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", type=str, default="train", choices=["train", "stress", "all"])
    p.add_argument("--dataset", type=str, default="tinystories", choices=["tinystories", "shakespeare"])
    p.add_argument("--cache-dir", type=str, default="data_cache")
    p.add_argument("--save-dir", type=str, default="checkpoints/echo_v4")
    p.add_argument("--max-train-tokens", type=int, default=50_000_000)
    p.add_argument("--max-val-tokens", type=int, default=2_000_000)

    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=3)
    p.add_argument("--permanent-heads", type=int, default=1)
    p.add_argument("--conv-kernel", type=int, default=4)
    p.add_argument("--chunk-size", type=int, default=64)
    p.add_argument("--window-chunks", type=int, default=8)
    p.add_argument("--hybrid-attn-every", type=int, default=0)

    p.add_argument("--block-size", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--eval-interval", type=int, default=200)
    p.add_argument("--eval-iters", type=int, default=10)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--amp", action="store_true", default=True)
    p.add_argument("--compile", action="store_true")
    p.add_argument("--stress-contexts", type=str, default="4096,8192,16384")
    p.add_argument("--stress-batch", type=int, default=1)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    if args.smoke:
        args.dim = 64
        args.depth = 2
        args.heads = 4
        args.kv_heads = 2
        args.chunk_size = 16
        args.window_chunks = 2
        args.block_size = 64
        args.batch_size = 4
        args.grad_accum = 1
        args.max_steps = 6
        args.eval_interval = 3
        args.eval_iters = 2
        args.stress_contexts = "64"

    os.makedirs(args.save_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)

    if args.mode in ("stress", "all"):
        run_stress_v4(args, device)

    if args.mode in ("train", "all"):
        if args.dataset == "tinystories":
            train_data, val_data, vocab_size, enc = prepare_tinystories(
                args.cache_dir, args.max_train_tokens, args.max_val_tokens
            )
        else:
            train_data, val_data, vocab_size, enc = prepare_shakespeare(
                os.path.join(REPO_ROOT, "input.txt")
            )

        tag = f"echo_v4_h{args.hybrid_attn_every}" if args.hybrid_attn_every > 0 else "echo_v4"
        model = EchoV4LLM(
            vocab_size=vocab_size,
            dim=args.dim,
            depth=args.depth,
            num_heads=args.heads,
            num_kv_heads=args.kv_heads,
            permanent_heads=args.permanent_heads,
            conv_kernel=args.conv_kernel,
            chunk_size=args.chunk_size,
            window_chunks=args.window_chunks,
            tie_weights=True,
            hybrid_attn_every=args.hybrid_attn_every,
        ).to(device)
        n_params = count_params(model)
        print(f"\n=== TREINANDO {tag.upper()} | dim={args.dim} ({n_params:,} params) ===", flush=True)

        res = train_one_model(tag, model, train_data, val_data, args, device, args.save_dir)
        print(
            f"\n=== RESUMO {tag.upper()} ===\n"
            f"Params={n_params:,} | Best Val={res['best_val']:.3f} | PPL={res['ppl']:.2f} | PeakVRAM={res['peak_vram_mb']:.0f}MB",
            flush=True,
        )

        # Extrapolation check T=512..4096 (skip in smoke)
        if not args.smoke:
            print(f"\n=== EXTRAPOLACAO ZERO-SHOT ({tag.upper()}, treinado em T={args.block_size}) ===", flush=True)
            for T_ev in (512, 1024, 2048, 4096):
                vl, ppl, vram, _ = eval_ppl_and_vram(model, val_data, T_ev, n_batches=8, device=device, use_amp=(device == "cuda"))
                print(f"  T={T_ev:<5d} | Val={vl:.3f} (PPL {ppl:5.2f}) | VRAM={vram:6.0f}MB", flush=True)

        prompt = "Once upon a time, a little girl named Lily " if args.dataset == "tinystories" else "ROMEO:\n"
        txt, tps = generate_text(model, enc, prompt, 64 if args.smoke else 200, device, is_echo_v3=(args.hybrid_attn_every == 0), block_size=args.block_size)
        print(f"\n[Amostra {tag} | {tps:.1f} tok/s]\n{txt[:400]}", flush=True)


if __name__ == "__main__":
    main()
