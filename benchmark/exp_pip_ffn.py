"""
Experimento Controlado & Rápido: PIP-FFN (100% Echo Ondulatório) vs. SwiGLU vs. GELU
=====================================================================================
Compara 5 variantes de FFN dentro do mesmo backbone EchoV3HolographicDeltaAttention
(mesma semente, mesmos batches, contagem de parâmetros pareada):

  1. GELU (clássico, 2 lineares)
  2. SwiGLU (campeão atual, 3 lineares)
  3. PIP-Energy (log1p(|Psi|^2) - tau)
  4. PIP-Modulus (silu(|Psi| - tau))
  5. PIP-PhasePure (pesos puramente de fase theta: cos(theta), sin(theta))

Avalia:
  - Teste 1: Linguagem Natural Real (input.txt / Shakespeare, 250 passos) -> Val Loss & PPL
  - Teste 2: NIAH Zero-Shot (T=64 -> T=512 -> T=2048) -> Acurácia de memória longa
"""

from __future__ import annotations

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

from echo.model.attention_v3 import EchoV3HolographicDeltaAttention
from echo.model.echo_v3 import EchoRMSNorm, EchoSwiGLU
from echo.model.pip_ffn import PIPFFN
from echo.utils.metrics import count_params


class FlexibleEchoBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, permanent_heads: int, ffn_type: str) -> None:
        super().__init__()
        self.ln1 = EchoRMSNorm(dim)
        self.attn = EchoV3HolographicDeltaAttention(
            dim=dim, num_heads=num_heads, permanent_heads=permanent_heads, chunk_size=32
        )
        self.ln2 = EchoRMSNorm(dim)
        if ffn_type == "gelu":
            self.ffn = nn.Sequential(
                nn.Linear(dim, 4 * dim, bias=False),
                nn.GELU(),
                nn.Linear(4 * dim, dim, bias=False),
            )
        elif ffn_type == "swiglu":
            self.ffn = EchoSwiGLU(dim)
        else:
            self.ffn = PIPFFN(dim, variant=ffn_type)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.ffn(self.ln2(x))
        return x


class FlexibleEchoLM(nn.Module):
    def __init__(self, vocab_size: int, dim: int, depth: int, num_heads: int, permanent_heads: int, ffn_type: str) -> None:
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(
            [FlexibleEchoBlock(dim, num_heads, permanent_heads, ffn_type) for _ in range(depth)]
        )
        self.ln_f = EchoRMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)
        nn.init.normal_(self.token_emb.weight, mean=0.0, std=0.02)
        self.lm_head.weight = self.token_emb.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.token_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        return self.lm_head(self.ln_f(x))


def run_shakespeare_ablation():
    print("=== TESTE 1: LINGUAGEM NATURAL (input.txt, 250 passos, T=64) ===", flush=True)
    with open(os.path.join(REPO_ROOT, "input.txt"), "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    vsize = len(chars)
    stoi = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n_tr = int(0.9 * len(data))
    tr_data, val_data = data[:n_tr], data[n_tr:]

    def get_batch(src, bs=32, T=64):
        ix = torch.randint(len(src) - T - 1, (bs,))
        return torch.stack([src[i : i + T] for i in ix]), torch.stack([src[i + 1 : i + T + 1] for i in ix])

    variants = [
        ("GELU (Classico)", "gelu"),
        ("SwiGLU (Campeao v3+)", "swiglu"),
        ("PIP-Energy (log1p|Psi|^2)", "pip_energy"),
        ("PIP-Modulus (silu|Psi|)", "pip_modulus"),
        ("PIP-PhasePure (theta only)", "pip_phase"),
    ]

    for label, ffn_type in variants:
        torch.manual_seed(42)
        m = FlexibleEchoLM(vocab_size=vsize, dim=64, depth=2, num_heads=4, permanent_heads=1, ffn_type=ffn_type)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
        n_p = count_params(m)
        t0 = time.time()
        for _ in range(250):
            xb, yb = get_batch(tr_data, bs=32, T=64)
            loss = F.cross_entropy(m(xb).view(-1, vsize), yb.view(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        dt = time.time() - t0
        m.eval()
        with torch.no_grad():
            torch.manual_seed(123)
            vl = sum(
                float(F.cross_entropy(m(xv).view(-1, vsize), yv.view(-1)).item())
                for xv, yv in (get_batch(val_data, bs=32, T=64) for _ in range(20))
            ) / 20.0
            ppl = math.exp(vl)
        print(
            f"  {label:<27} | Params={n_p:>7,d} | Tempo={dt:5.1f}s | Val Loss={vl:.3f} | PPL={ppl:5.2f}",
            flush=True,
        )


def gen_niah(batch_size, seq_len, n_needles=4, first_quarter_only=False):
    x = torch.randint(0, 32, (batch_size, seq_len))
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    q_zone = n_needles * 2
    hay_end = max(n_needles * 4, seq_len // 4) if first_quarter_only else (seq_len - q_zone - 2)
    for b in range(batch_size):
        keys = torch.randperm(32)[:n_needles] + 32
        vals = torch.randperm(32)[:n_needles] + 64
        slots = torch.randperm(hay_end // 2)[:n_needles] * 2
        for i in range(n_needles):
            p = int(slots[i].item())
            x[b, p] = keys[i]
            x[b, p + 1] = vals[i]
        order = torch.randperm(n_needles)
        q_pos = seq_len - q_zone
        for j in range(n_needles):
            idx = int(order[j].item())
            x[b, q_pos + 2 * j] = 96
            x[b, q_pos + 2 * j + 1] = keys[idx]
            y[b, q_pos + 2 * j + 1] = vals[idx]
    return x, y


def run_niah_ablation():
    print("\n=== TESTE 2: NIAH ZERO-SHOT (T=64 -> T=512 -> T=2048, 250 passos) ===", flush=True)
    variants = [
        ("SwiGLU (Campeao v3+)", "swiglu"),
        ("PIP-Modulus (silu|Psi|)", "pip_modulus"),
        ("PIP-Energy (log1p|Psi|^2)", "pip_energy"),
        ("PIP-PhasePure (theta only)", "pip_phase"),
    ]
    for label, ffn_type in variants:
        torch.manual_seed(42)
        m = FlexibleEchoLM(vocab_size=97, dim=64, depth=2, num_heads=4, permanent_heads=1, ffn_type=ffn_type)
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
        t0 = time.time()
        for _ in range(250):
            xn, yn = gen_niah(32, seq_len=64, n_needles=4)
            loss = F.cross_entropy(m(xn).view(-1, 97), yn.view(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        dt = time.time() - t0
        m.eval()
        accs = {}
        with torch.no_grad():
            for T_ev, ns in [(64, 48), (512, 32), (2048, 16)]:
                torch.manual_seed(123)
                xn, yn = gen_niah(ns, seq_len=T_ev, n_needles=4, first_quarter_only=True)
                mask = yn != -100
                accs[T_ev] = float((m(xn).argmax(-1)[mask] == yn[mask]).float().mean().item()) * 100.0
        print(
            f"  {label:<27} | Tempo={dt:5.1f}s | T64={accs[64]:5.1f}% | T512={accs[512]:5.1f}% | T2048={accs[2048]:5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    run_shakespeare_ablation()
    run_niah_ablation()
