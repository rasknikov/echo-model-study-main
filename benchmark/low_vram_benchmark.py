"""
Echo Low-VRAM Benchmark Suite (Isolado — Documentação em benchmark/ECHO_LOW_VRAM_BENCHMARK.md)
==============================================================================================
Mede 3 cenários reais de economia extrema de memória em hardware limitado:

  1. Bloco Completo (6 camadas, T = 4096, 8192, 16384):
     Echo Low-VRAM (Windowed Attention + Chunked FFN) vs. Modern Transformer (FlashAttn/SDPA)
  2. Modelo Completo 31.3M params + Vocab 50K (T = 2048, 4096, 8192):
     Echo Low-VRAM + Chunked Cross-Entropy vs. Modern Transformer (Standard CE)
  3. Inferência Long-Context Multi-Usuário (B = 8, T = 4K..32K):
     Echo State O(1) vs. Modern Transformer KV-Cache (VRAM real alocada na GPU)
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from echo.model.echo_v4 import EchoV4Block, EchoV4LLM
from echo.utils.low_vram import chunked_cross_entropy, chunked_ffn_forward
from echo.utils.metrics import count_params
from transformer_baseline.model.modern_transformer import (
    ModernTransformerBlock,
    ModernTransformerLM,
)


class LowVRAMEchoBlock(EchoV4Block):
    def __init__(self, *args, ffn_chunk_tokens: int = 1024, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.ffn_chunk_tokens = ffn_chunk_tokens

    def forward(self, x: torch.Tensor, state=None, return_state: bool = False):
        if return_state:
            h, new_state = self.attn(self.ln1(x), state=state, return_state=True)
            x = x + h
            x = x + chunked_ffn_forward(self.ffn, self.ln2, x, self.ffn_chunk_tokens)
            return x, new_state
        x = x + self.attn(self.ln1(x))
        x = x + chunked_ffn_forward(self.ffn, self.ln2, x, self.ffn_chunk_tokens)
        return x


class LowVRAMEchoLM(EchoV4LLM):
    def __init__(self, *args, ffn_chunk_tokens: int = 1024, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.blocks = nn.ModuleList(
            [
                LowVRAMEchoBlock(
                    dim=kwargs.get("dim", 384),
                    num_heads=kwargs.get("num_heads", 6),
                    num_kv_heads=kwargs.get("num_kv_heads", 3),
                    permanent_heads=kwargs.get("permanent_heads", 1),
                    conv_kernel=kwargs.get("conv_kernel", 4),
                    chunk_size=kwargs.get("chunk_size", 64),
                    window_chunks=kwargs.get("window_chunks", 8),
                    ffn_chunk_tokens=ffn_chunk_tokens,
                )
                for _ in range(kwargs.get("depth", 6))
            ]
        )

    def forward_loss(self, idx: torch.Tensor, targets: torch.Tensor, ce_chunk_tokens: int = 512) -> torch.Tensor:
        x = self.token_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return chunked_cross_entropy(x, self.lm_head, targets, chunk_tokens=ce_chunk_tokens)


class _Stack(nn.Module):
    def __init__(self, layers):
        super().__init__()
        self.layers = nn.ModuleList(layers)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x


def verify_exact_equivalence():
    torch.manual_seed(0)
    B, T, D, V = 2, 128, 32, 100
    h1 = torch.randn(B, T, D, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    y = torch.randint(0, V, (B, T))
    head1 = nn.Linear(D, V, bias=False)
    head2 = nn.Linear(D, V, bias=False)
    head2.load_state_dict(head1.state_dict())

    loss_ref = F.cross_entropy(head1(h1).view(-1, V), y.view(-1))
    loss_chk = chunked_cross_entropy(h2, head2, y, chunk_tokens=32)
    loss_ref.backward()
    loss_chk.backward()

    assert torch.allclose(loss_ref, loss_chk, atol=1e-5)
    assert torch.allclose(h1.grad, h2.grad, atol=1e-5)
    assert torch.allclose(head1.weight.grad, head2.weight.grad, atol=1e-5)
    print("PASS: chunked_cross_entropy exact equivalence (loss + grads < 1e-5)!", flush=True)


def bench_1_blocks(device: str, contexts: list[int], dim: int, depth: int, heads: int, kv_heads: int):
    print(f"\n=== BENCH 1: BLOCO COMPLETO ({depth} camadas, dim={dim}, B=1, fp16 AMP) ===", flush=True)
    print("Variant | Context | Params | Time(s) | PeakMem(MB) | Tokens/s", flush=True)
    print("------- | ------- | ------ | ------- | ----------- | --------", flush=True)
    amp = device == "cuda"

    for T in contexts:
        variants = [
            ("echo_low_vram_block", lambda: _Stack([LowVRAMEchoBlock(dim, heads, kv_heads, 1, 4, 64, 8, ffn_chunk_tokens=1024) for _ in range(depth)])),
            ("modern_tf_block", lambda: _Stack([ModernTransformerBlock(dim, heads) for _ in range(depth)])),
        ]
        for name, builder in variants:
            m = builder().to(device).train()
            p = count_params(m)
            for _ in range(2):
                x = torch.randn(1, T, dim, device=device)
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                    m(x).float().sum().backward()
                if amp:
                    torch.cuda.synchronize()
            times, mems = [], []
            for _ in range(3):
                x = torch.randn(1, T, dim, device=device)
                m.zero_grad(set_to_none=True)
                if amp:
                    torch.cuda.reset_peak_memory_stats()
                    torch.cuda.synchronize()
                t0 = time.perf_counter()
                with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                    m(x).float().sum().backward()
                if amp:
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t0)
                mems.append(torch.cuda.max_memory_allocated() / (1024 ** 2) if amp else 0.0)
            med = sorted(times)[len(times) // 2]
            print(f"{name:<20} | {T:7d} | {p:8d} | {med:7.4f} | {max(mems):11.1f} | {T/med:8.1f}", flush=True)
            del m
            if amp:
                torch.cuda.empty_cache()


def bench_2_full_lm_50k(device: str, contexts: list[int], dim: int, depth: int, heads: int, kv_heads: int):
    print(f"\n=== BENCH 2: MODELO COMPLETO + VOCAB 50.257 (B=1, fp16 AMP, fwd+bwd) ===", flush=True)
    print("Model | Context | Params | Time(s) | PeakMem(MB) | Status", flush=True)
    print("----- | ------- | ------ | ------- | ----------- | ------", flush=True)
    amp = device == "cuda"
    V = 50257

    for T in contexts:
        for name in ("echo_low_vram_lm", "modern_tf_lm"):
            m = None
            try:
                if name == "echo_low_vram_lm":
                    m = LowVRAMEchoLM(
                        vocab_size=V, dim=dim, depth=depth, num_heads=heads,
                        num_kv_heads=kv_heads, permanent_heads=1, conv_kernel=4,
                        chunk_size=64, window_chunks=8, tie_weights=True, ffn_chunk_tokens=1024,
                    ).to(device).train()
                else:
                    m = ModernTransformerLM(
                        vocab_size=V, dim=dim, depth=depth, num_heads=heads, tie_weights=True
                    ).to(device).train()
                p = count_params(m)
                x = torch.randint(0, V, (1, T), device=device)
                y = torch.randint(0, V, (1, T), device=device)
                # warmup
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                    loss = m.forward_loss(x, y, ce_chunk_tokens=512) if name == "echo_low_vram_lm" else F.cross_entropy(m(x).view(-1, V), y.view(-1))
                loss.backward()
                if amp:
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                t0 = time.perf_counter()
                m.zero_grad(set_to_none=True)
                with torch.amp.autocast(device_type=device, dtype=torch.float16, enabled=amp):
                    loss = m.forward_loss(x, y, ce_chunk_tokens=512) if name == "echo_low_vram_lm" else F.cross_entropy(m(x).view(-1, V), y.view(-1))
                loss.backward()
                if amp:
                    torch.cuda.synchronize()
                dt = time.perf_counter() - t0
                mem = torch.cuda.max_memory_allocated() / (1024 ** 2) if amp else 0.0
                print(f"{name:<18} | {T:7d} | {p:8d} | {dt:7.4f} | {mem:11.1f} | OK", flush=True)
            except RuntimeError as exc:
                print(f"{name:<18} | {T:7d} |      n/a |     nan |         nan | OOM: {str(exc).splitlines()[0][:40]}", flush=True)
            del m
            if amp:
                torch.cuda.empty_cache()


def bench_3_inference_kv_cache(device: str, dim: int, depth: int, heads: int, batch_size: int = 8):
    print(f"\n=== BENCH 3: INFERENCIA MULTI-USUARIO (B={batch_size}, {depth} camadas, fp16) — ESTADO O(1) vs KV-CACHE ===", flush=True)
    print("Contexto T | Echo State O(1) (MB) | Modern TF KV-Cache (MB) | Economia Echo", flush=True)
    print("---------- | -------------------- | ----------------------- | -------------", flush=True)
    head_dim = dim // heads
    for T in (4096, 8192, 16384, 32768):
        # Allocate real fp16 tensors on device to measure exact footprint
        echo_states = [
            (
                torch.zeros((batch_size, heads, head_dim, head_dim), device=device, dtype=torch.float16),
                torch.zeros((batch_size, heads, head_dim, head_dim), device=device, dtype=torch.float16),
                torch.zeros((batch_size, dim, 3), device=device, dtype=torch.float16),
            )
            for _ in range(depth)
        ]
        echo_mb = sum(t.numel() * t.element_size() for st in echo_states for t in st) / (1024 ** 2)
        del echo_states

        kv_cache = [
            (
                torch.zeros((batch_size, heads, T, head_dim), device=device, dtype=torch.float16),
                torch.zeros((batch_size, heads, T, head_dim), device=device, dtype=torch.float16),
            )
            for _ in range(depth)
        ]
        kv_mb = sum(t.numel() * t.element_size() for kv in kv_cache for t in kv) / (1024 ** 2)
        del kv_cache
        if device == "cuda":
            torch.cuda.empty_cache()

        print(f"T = {T:<6d} | {echo_mb:17.2f} MB | {kv_mb:20.2f} MB | {kv_mb / echo_mb:7.1f}x menor!", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dim", type=int, default=384)
    p.add_argument("--depth", type=int, default=6)
    p.add_argument("--heads", type=int, default=6)
    p.add_argument("--kv-heads", type=int, default=3)
    p.add_argument("--smoke", action="store_true")
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    verify_exact_equivalence()

    if args.smoke:
        bench_1_blocks(device, [64], dim=32, depth=2, heads=4, kv_heads=2)
        bench_3_inference_kv_cache(device, dim=384, depth=6, heads=6, batch_size=8)
        return

    bench_1_blocks(device, [4096, 8192, 16384], args.dim, args.depth, args.heads, args.kv_heads)
    bench_2_full_lm_50k(device, [2048, 4096, 8192], args.dim, args.depth, args.heads, args.kv_heads)
    bench_3_inference_kv_cache(device, args.dim, args.depth, args.heads, batch_size=8)


if __name__ == "__main__":
    main()
