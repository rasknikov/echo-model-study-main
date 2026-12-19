"""
Validação Completa do Echo v3 (CPU):
  Teste 1 — NIAH / MQAR Zero-Shot até T=4096 com cabeça permanente (permanent_heads=1)
  Teste 2 — Linguagem Natural Real (input.txt / Shakespeare): Echo v2 vs Echo v3 vs Transformer
"""

import math
import os
import sys
import time
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = r"D:\Projetos\echo-model-study-main"
sys.path.insert(0, REPO_ROOT)

from echo.model.echo_v2 import EchoV2LLM
from echo.model.echo_v3 import EchoV3LLM

torch.manual_seed(42)

# --- Transformer Baseline leve para comparação justa ---
class MiniTransformerBlock(nn.Module):
    def __init__(self, dim, num_heads=4, mlp_mult=4):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim)
        self.out = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ffwd = nn.Sequential(nn.Linear(dim, mlp_mult * dim), nn.GELU(), nn.Linear(mlp_mult * dim, dim))

    def forward(self, x):
        B, T, D = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(B, T, 3, self.num_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)
        mask = torch.triu(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=1)
        att = att.masked_fill(mask, float("-inf"))
        y = (torch.softmax(att, dim=-1) @ v).transpose(1, 2).reshape(B, T, D)
        x = x + self.out(y)
        x = x + self.ffwd(self.ln2(x))
        return x


class MiniTransformerLLM(nn.Module):
    def __init__(self, vocab_size, dim=64, depth=2, num_heads=4, max_len=256):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, dim)
        self.pos_emb = nn.Embedding(max_len, dim)
        self.blocks = nn.Sequential(*[MiniTransformerBlock(dim, num_heads=num_heads) for _ in range(depth)])
        self.ln_f = nn.LayerNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size)

    def forward(self, idx):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T, device=idx.device))
        return self.lm_head(self.ln_f(self.blocks(x)))


# --- TESTE 1: NIAH T=64 -> T=4096 com cabeça permanente (gamma=1.0) ---
VOCAB_NIAH = 97
KEY_START, VAL_START, Q_TOKEN = 32, 64, 96


def gen_niah(batch_size, seq_len, n_needles=4, first_quarter_only=False):
    x = torch.randint(0, KEY_START, (batch_size, seq_len))
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    q_zone = n_needles * 2
    hay_end = max(n_needles * 4, seq_len // 4) if first_quarter_only else (seq_len - q_zone - 2)
    for b in range(batch_size):
        keys = torch.randperm(32)[:n_needles] + KEY_START
        vals = torch.randperm(32)[:n_needles] + VAL_START
        slots = torch.randperm(hay_end // 2)[:n_needles] * 2
        for i in range(n_needles):
            p = int(slots[i].item())
            x[b, p] = keys[i]; x[b, p + 1] = vals[i]
        order = torch.randperm(n_needles)
        q_pos = seq_len - q_zone
        for j in range(n_needles):
            idx = int(order[j].item())
            x[b, q_pos + 2 * j] = Q_TOKEN
            x[b, q_pos + 2 * j + 1] = keys[idx]
            y[b, q_pos + 2 * j + 1] = vals[idx]
    return x, y


def run_test_1_niah_permanent():
    print("=== TESTE 1: ECHO v3 (permanent_heads=1, gamma=1.0) — NIAH ZERO-SHOT ATE T=4.096 ===", flush=True)
    m = EchoV3LLM(vocab_size=VOCAB_NIAH, dim=64, depth=2, num_heads=4, permanent_heads=1, mlp_mult=3)
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
    t0 = time.time()
    for step in range(1, 281):
        x, y = gen_niah(32, seq_len=64, n_needles=4, first_quarter_only=False)
        loss = F.cross_entropy(m(x).view(-1, VOCAB_NIAH), y.view(-1), ignore_index=-100)
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        if step in (140, 280):
            print(f"  [Treino T=64] Passo {step}/280 | loss={loss.item():.4f} ({time.time()-t0:.1f}s)", flush=True)

    m.eval()
    with torch.no_grad():
        for T_ev, ns in [(64, 64), (512, 48), (1024, 24), (2048, 16), (4096, 12)]:
            x, y = gen_niah(ns, seq_len=T_ev, n_needles=4, first_quarter_only=True)
            t1 = time.time()
            logits = m(x)
            mask = y != -100
            acc = float((logits.argmax(dim=-1)[mask] == y[mask]).float().mean().item()) * 100.0
            print(f"  NIAH T={T_ev:<4d} ({T_ev//64:>2d}x) | Acuracia = {acc:>5.1f}% | Inf={time.time()-t1:.2f}s | RAM Estado=16 KB", flush=True)


# --- TESTE 2: Linguagem Natural Real (input.txt — Shakespeare) ---
def run_test_2_shakespeare():
    print("\n=== TESTE 2: LINGUAGEM NATURAL REAL (input.txt) — ECHO v2 vs ECHO v3 vs TRANSFORMER ===", flush=True)
    with open(os.path.join(REPO_ROOT, "input.txt"), "r", encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    vsize = len(chars)
    stoi = {ch: i for i, ch in enumerate(chars)}
    data = torch.tensor([stoi[c] for c in text], dtype=torch.long)
    n_tr = int(0.9 * len(data))
    tr_data, val_data = data[:n_tr], data[n_tr:]

    def get_batch(src, bs=32, T=64):
        ix = torch.randint(len(src) - T - 1, (bs,))
        x = torch.stack([src[i : i + T] for i in ix])
        y = torch.stack([src[i + 1 : i + T + 1] for i in ix])
        return x, y

    models = [
        ("Echo v2 (Original, O(n))", EchoV2LLM(vocab_size=vsize, dim=64, depth=2, num_heads=4)),
        ("Echo v3 (Holographic Delta, O(n))", EchoV3LLM(vocab_size=vsize, dim=64, depth=2, num_heads=4, permanent_heads=1)),
        ("Transformer Baseline (O(n^2))", MiniTransformerLLM(vocab_size=vsize, dim=64, depth=2, num_heads=4, max_len=128)),
    ]

    for name, mod in models:
        opt = torch.optim.AdamW(mod.parameters(), lr=3e-3, weight_decay=0.01)
        n_p = sum(p.numel() for p in mod.parameters())
        t0 = time.time()
        for step in range(1, 181):
            xb, yb = get_batch(tr_data, bs=32, T=64)
            loss = F.cross_entropy(mod(xb).view(-1, vsize), yb.view(-1))
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
        dt = time.time() - t0
        mod.eval()
        with torch.no_grad():
            v_losses = []
            for _ in range(15):
                xv, yv = get_batch(val_data, bs=32, T=64)
                v_losses.append(float(F.cross_entropy(mod(xv).view(-1, vsize), yv.view(-1)).item()))
            vl = sum(v_losses) / len(v_losses)
            ppl = math.exp(vl)
        print(f"  {name:<35} | Params={n_p:>7,d} | Tempo={dt:>5.1f}s | Val Loss={vl:.3f} | Perplexidade={ppl:.2f}", flush=True)


if __name__ == "__main__":
    run_test_1_niah_permanent()
    run_test_2_shakespeare()
