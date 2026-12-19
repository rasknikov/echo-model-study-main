"""
Echo v3 — Bateria de Diagnósticos Pré-Treino (CPU)
===================================================
Executa 4 testes diagnósticos antes do treino em larga escala (GPU/Colab):

  1A. Capacidade / Saturação do Estado S_t (4 a 32 agulhas simultâneas)
  1B. Sobrescrita Dinâmica / Overwrite (Key -> Val_old -> Val_new): Echo v3 vs Echo v2
  2.  Geração Autoregressiva Streaming O(1) vs Transformer (equivalência + tokens/s)
  3.  Estabilidade Numérica em Contexto Extremo (T = 1024 até T = 16384)
  4.  Ablação de permanent_heads (0 vs 1 vs 2) em Shakespeare (input.txt) + NIAH até T=4096
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from echo.model.echo_v2 import EchoV2LLM
from echo.model.echo_v3 import EchoV3LLM
from transformer_baseline.model.transformer_lm import TransformerBaselineLM

VOCAB_SYNTH = 97
KEY_START, VAL_START, Q_TOKEN = 32, 64, 96


def gen_mqar(batch_size: int, seq_len: int, n_needles: int, first_quarter_only: bool = False):
    x = torch.randint(0, KEY_START, (batch_size, seq_len))
    y = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    q_zone = n_needles * 2
    hay_end = max(n_needles * 2 + 2, seq_len // 4) if first_quarter_only else (seq_len - q_zone - 2)
    max_slots = hay_end // 2
    assert n_needles <= max_slots, f"n_needles={n_needles} > max_slots={max_slots}"
    for b in range(batch_size):
        keys = torch.randperm(32)[:n_needles] + KEY_START
        vals = torch.randperm(32)[:n_needles] + VAL_START
        slots = torch.randperm(max_slots)[:n_needles] * 2
        for i in range(n_needles):
            p = int(slots[i].item())
            x[b, p] = keys[i]
            x[b, p + 1] = vals[i]
        order = torch.randperm(n_needles)
        q_pos = seq_len - q_zone
        for j in range(n_needles):
            idx = int(order[j].item())
            x[b, q_pos + 2 * j] = Q_TOKEN
            x[b, q_pos + 2 * j + 1] = keys[idx]
            y[b, q_pos + 2 * j + 1] = vals[idx]
    return x, y


def gen_overwrite(batch_size: int, seq_len: int = 128, n_needles: int = 4):
    """
    Planta (Key -> Val_old) no primeiro terço e sobrescreve com (Key -> Val_new)
    no segundo terço. Retorna (x, y_new, y_old) para medir acurácia e 'ghost rate'.
    """
    x = torch.randint(0, KEY_START, (batch_size, seq_len))
    y_new = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    y_old = torch.full((batch_size, seq_len), -100, dtype=torch.long)
    q_zone = n_needles * 2
    third = (seq_len - q_zone - 4) // 2

    for b in range(batch_size):
        keys = torch.randperm(32)[:n_needles] + KEY_START
        vals_old = torch.randperm(32)[:n_needles] + VAL_START
        # Garante Val_new != Val_old para cada chave
        vals_new = ((vals_old - VAL_START + torch.randint(1, 32, (n_needles,))) % 32) + VAL_START

        slots1 = torch.randperm(third // 2)[:n_needles] * 2
        slots2 = (third // 2) * 2 + torch.randperm(third // 2)[:n_needles] * 2
        for i in range(n_needles):
            p1, p2 = int(slots1[i].item()), int(slots2[i].item())
            x[b, p1] = keys[i]
            x[b, p1 + 1] = vals_old[i]
            x[b, p2] = keys[i]
            x[b, p2 + 1] = vals_new[i]

        order = torch.randperm(n_needles)
        q_pos = seq_len - q_zone
        for j in range(n_needles):
            idx = int(order[j].item())
            x[b, q_pos + 2 * j] = Q_TOKEN
            x[b, q_pos + 2 * j + 1] = keys[idx]
            y_new[b, q_pos + 2 * j + 1] = vals_new[idx]
            y_old[b, q_pos + 2 * j + 1] = vals_old[idx]
    return x, y_new, y_old


def run_test_1a_capacity(models: str = "both"):
    print("\n=== TESTE 1A: CAPACIDADE / SATURACAO (4 a 32 AGULHAS) ===", flush=True)
    candidates = []
    if models in ("echo", "both"):
        candidates.append((
            "Echo v3 (Holographic Delta)",
            lambda: EchoV3LLM(vocab_size=VOCAB_SYNTH, dim=64, depth=2, num_heads=4, permanent_heads=1, mlp_mult=3),
        ))
    if models in ("transformer", "both"):
        candidates.append((
            "Transformer Baseline (O(n^2))",
            lambda: TransformerBaselineLM(vocab_size=VOCAB_SYNTH, dim=64, depth=2, num_heads=4, block_size=256),
        ))

    for name, builder in candidates:
        torch.manual_seed(42)
        m = builder()
        opt = torch.optim.AdamW(m.parameters(), lr=3e-3, weight_decay=0.01)
        t0 = time.time()
        for step in range(1, 301):
            n_tr = [4, 8, 12, 16][step % 4]
            x, y = gen_mqar(32, seq_len=128, n_needles=n_tr)
            loss = F.cross_entropy(m(x).view(-1, VOCAB_SYNTH), y.view(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        print(f"  [{name}] Treino (300 passos, 4..16 agulhas, T=128) em {time.time()-t0:.1f}s | loss={loss.item():.4f}", flush=True)

        m.eval()
        with torch.no_grad():
            for n_ev in (4, 8, 12, 16, 24, 32):
                x, y = gen_mqar(48, seq_len=256, n_needles=n_ev)
                logits = m(x)
                mask = y != -100
                acc = float((logits.argmax(dim=-1)[mask] == y[mask]).float().mean().item()) * 100.0
                print(f"    [{name}] Agulhas={n_ev:>2d} (T=256) | Acuracia = {acc:5.1f}%", flush=True)


def run_test_1b_overwrite(models: str = "both"):
    print("\n=== TESTE 1B: SOBRESCRITA DINAMICA / OVERWRITE ===", flush=True)
    candidates = []
    if models in ("echo", "both"):
        candidates.extend([
            ("Echo v3 (Holographic Delta)", EchoV3LLM(vocab_size=VOCAB_SYNTH, dim=64, depth=2, num_heads=4, permanent_heads=1, mlp_mult=3)),
            ("Echo v2 (Original)", EchoV2LLM(vocab_size=VOCAB_SYNTH, dim=64, depth=2, num_heads=4)),
        ])
    if models in ("transformer", "both"):
        candidates.append((
            "Transformer Baseline (O(n^2))",
            TransformerBaselineLM(vocab_size=VOCAB_SYNTH, dim=64, depth=2, num_heads=4, block_size=128),
        ))

    for name, mod in candidates:
        torch.manual_seed(42)
        opt = torch.optim.AdamW(mod.parameters(), lr=3e-3, weight_decay=0.01)
        t0 = time.time()
        for step in range(1, 261):
            x, y_new, _ = gen_overwrite(32, seq_len=128, n_needles=4)
            loss = F.cross_entropy(mod(x).view(-1, VOCAB_SYNTH), y_new.view(-1), ignore_index=-100)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mod.parameters(), 1.0)
            opt.step()
        dt = time.time() - t0
        mod.eval()
        with torch.no_grad():
            x, y_new, y_old = gen_overwrite(64, seq_len=128, n_needles=4)
            preds = mod(x).argmax(dim=-1)
            mask = y_new != -100
            acc_new = float((preds[mask] == y_new[mask]).float().mean().item()) * 100.0
            ghost_old = float((preds[mask] == y_old[mask]).float().mean().item()) * 100.0
        print(
            f"  {name:<30} | Tempo={dt:5.1f}s | Novo(Val2)={acc_new:5.1f}% | Fantasma(Val1)={ghost_old:5.1f}%",
            flush=True,
        )


def run_test_2_streaming():
    print("\n=== TESTE 2: GERACAO AUTOREGRESSIVA STREAMING O(1) vs TRANSFORMER ===", flush=True)
    torch.manual_seed(42)
    vocab, dim, depth, heads = 65, 64, 2, 4
    echo = EchoV3LLM(vocab_size=vocab, dim=dim, depth=depth, num_heads=heads, permanent_heads=1).eval()

    # 2A: Exact equivalence check
    prompt = torch.randint(0, vocab, (1, 64))
    with torch.no_grad():
        logits_full = echo(prompt)
        l_pre, states = echo(prompt[:, :32], return_states=True)
        outs = [l_pre]
        for t in range(32, 64):
            lt, states = echo(prompt[:, t : t + 1], states=states, return_states=True)
            outs.append(lt)
        logits_stream = torch.cat(outs, dim=1)
        max_diff = float((logits_full - logits_stream).abs().max().item())
        exact_tok = float((logits_full.argmax(-1) == logits_stream.argmax(-1)).float().mean().item()) * 100.0
    print(f"  [2A Equivalencia] max_diff={max_diff:.2e} | Tokens identicos={exact_tok:.1f}%", flush=True)

    # 2B: Autoregressive generation speed (128, 256, 512, 1024 tokens)
    print("  [2B Velocidade] Tokens | Echo v3 Streaming (O(1)) | Transformer (Re-encode) | Speedup", flush=True)
    for gen_len in (128, 256, 512, 1024):
        tf = TransformerBaselineLM(
            vocab_size=vocab, dim=dim, depth=depth, num_heads=heads, block_size=gen_len + 1
        ).eval()

        # Echo v3 streaming O(1)
        with torch.no_grad():
            tok = torch.zeros((1, 1), dtype=torch.long)
            states = None
            t0 = time.perf_counter()
            for _ in range(gen_len):
                logits, states = echo(tok, states=states, return_states=True)
                tok = logits[:, -1:, :].argmax(dim=-1)
            dt_echo = time.perf_counter() - t0
            tps_echo = gen_len / dt_echo

            # Transformer baseline (causal full-window)
            idx = torch.zeros((1, 1), dtype=torch.long)
            t0 = time.perf_counter()
            for _ in range(gen_len):
                logits = tf(idx)
                nxt = logits[:, -1:, :].argmax(dim=-1)
                idx = torch.cat([idx, nxt], dim=1)
            dt_tf = time.perf_counter() - t0
            tps_tf = gen_len / dt_tf

        print(
            f"    {gen_len:>4d} tokens | {tps_echo:7.1f} tok/s ({dt_echo:5.2f}s) | "
            f"{tps_tf:7.1f} tok/s ({dt_tf:5.2f}s) | {tps_echo / tps_tf:5.2f}x",
            flush=True,
        )


def run_test_3_stability(models: str = "both"):
    print("\n=== TESTE 3: ESTABILIDADE NUMERICA EM CONTEXTO EXTREMO (T=1024..16384) ===", flush=True)
    if models in ("echo", "both"):
        torch.manual_seed(42)
        m = EchoV3LLM(vocab_size=65, dim=64, depth=2, num_heads=4, permanent_heads=1)
        for T_len in (1024, 4096, 8192, 16384):
            x = torch.randint(0, 65, (1, T_len))
            t0 = time.perf_counter()
            if T_len <= 8192:
                m.train()
                m.zero_grad(set_to_none=True)
                logits, states = m(x, return_states=True)
                loss = F.cross_entropy(logits[:, :-1].reshape(-1, 65), x[:, 1:].reshape(-1))
                loss.backward()
                grad_norm = math.sqrt(
                    sum(float(p.grad.norm().item()) ** 2 for p in m.parameters() if p.grad is not None)
                )
                finite_grad = all(torch.isfinite(p.grad).all().item() for p in m.parameters() if p.grad is not None)
                mode = "fwd+bwd"
            else:
                m.eval()
                with torch.no_grad():
                    logits, states = m(x, return_states=True)
                grad_norm = float("nan")
                finite_grad = True
                mode = "fwd    "
            dt = time.perf_counter() - t0

            s_re, s_im, _ = states[-1]
            norm_perm = float(torch.sqrt(s_re[:, 0].pow(2).sum() + s_im[:, 0].pow(2).sum()).item())
            norm_decay = float(torch.sqrt(s_re[:, 1:].pow(2).sum() + s_im[:, 1:].pow(2).sum()).item()) / math.sqrt(3)
            ok = bool(torch.isfinite(logits).all().item() and finite_grad)
            g_str = f"{grad_norm:6.2f}" if not math.isnan(grad_norm) else "   n/a"
            print(
                f"  [Echo v3]     T={T_len:>5d} ({mode}) | OK={str(ok):<5} | Tempo={dt:5.2f}s | "
                f"||S_perm||={norm_perm:5.2f} | ||S_decay||={norm_decay:5.2f} | ||grad||={g_str}",
                flush=True,
            )

    if models in ("transformer", "both"):
        for T_len in (1024, 4096, 8192):
            torch.manual_seed(42)
            tf = TransformerBaselineLM(vocab_size=65, dim=64, depth=2, num_heads=4, block_size=T_len)
            x = torch.randint(0, 65, (1, T_len))
            t0 = time.perf_counter()
            try:
                if T_len <= 4096:
                    tf.train()
                    tf.zero_grad(set_to_none=True)
                    logits = tf(x)
                    loss = F.cross_entropy(logits[:, :-1].reshape(-1, 65), x[:, 1:].reshape(-1))
                    loss.backward()
                    grad_norm = math.sqrt(
                        sum(float(p.grad.norm().item()) ** 2 for p in tf.parameters() if p.grad is not None)
                    )
                    finite_grad = all(torch.isfinite(p.grad).all().item() for p in tf.parameters() if p.grad is not None)
                    mode = "fwd+bwd"
                else:
                    tf.eval()
                    with torch.no_grad():
                        logits = tf(x)
                    grad_norm = float("nan")
                    finite_grad = True
                    mode = "fwd    "
                dt = time.perf_counter() - t0
                ok = bool(torch.isfinite(logits).all().item() and finite_grad)
                g_str = f"{grad_norm:6.2f}" if not math.isnan(grad_norm) else "   n/a"
                attn_mb = (4 * T_len * T_len * 4) / (1024 ** 2)
                print(
                    f"  [Transformer] T={T_len:>5d} ({mode}) | OK={str(ok):<5} | Tempo={dt:5.2f}s | "
                    f"RAM_attn~={attn_mb:6.0f} MB | ||grad||={g_str}",
                    flush=True,
                )
            except RuntimeError as exc:
                print(f"  [Transformer] T={T_len:>5d} | OOM/Error: {str(exc).splitlines()[0]}", flush=True)
            del tf


def run_test_4_ablation_perm_heads(models: str = "both"):
    print("\n=== TESTE 4: ABLACAO permanent_heads (0 vs 1 vs 2) vs TRANSFORMER — SHAKESPEARE + NIAH ===", flush=True)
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
        return torch.stack([src[i : i + T] for i in ix]), torch.stack([src[i + 1 : i + T + 1] for i in ix])

    configs = []
    if models in ("echo", "both"):
        for ph in (0, 1, 2):
            configs.append((
                f"Echo v3 (perm={ph})",
                lambda ph=ph: EchoV3LLM(vocab_size=vsize, dim=64, depth=2, num_heads=4, permanent_heads=ph),
                lambda ph=ph: EchoV3LLM(vocab_size=VOCAB_SYNTH, dim=64, depth=2, num_heads=4, permanent_heads=ph, mlp_mult=3),
            ))
    if models in ("transformer", "both"):
        configs.append((
            "Transformer (O(n^2))",
            lambda: TransformerBaselineLM(vocab_size=vsize, dim=64, depth=2, num_heads=4, block_size=64),
            lambda: TransformerBaselineLM(vocab_size=VOCAB_SYNTH, dim=64, depth=2, num_heads=4, block_size=4096),
        ))

    for label, lm_builder, niah_builder in configs:
        # 4A: Shakespeare PPL
        torch.manual_seed(42)
        m_lm = lm_builder()
        opt = torch.optim.AdamW(m_lm.parameters(), lr=3e-3, weight_decay=0.01)
        for _ in range(180):
            xb, yb = get_batch(tr_data, bs=32, T=64)
            loss = F.cross_entropy(m_lm(xb).view(-1, vsize), yb.view(-1))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(m_lm.parameters(), 1.0)
            opt.step()
        m_lm.eval()
        with torch.no_grad():
            vl = sum(
                float(F.cross_entropy(m_lm(xv).view(-1, vsize), yv.view(-1)).item())
                for xv, yv in (get_batch(val_data, bs=32, T=64) for _ in range(15))
            ) / 15.0
            ppl = math.exp(vl)

        # 4B: NIAH T=64 -> T=4096
        torch.manual_seed(42)
        m_n = niah_builder()
        opt_n = torch.optim.AdamW(m_n.parameters(), lr=3e-3, weight_decay=0.01)
        for _ in range(280):
            xn, yn = gen_mqar(32, seq_len=64, n_needles=4)
            loss_n = F.cross_entropy(m_n(xn).view(-1, VOCAB_SYNTH), yn.view(-1), ignore_index=-100)
            opt_n.zero_grad()
            loss_n.backward()
            torch.nn.utils.clip_grad_norm_(m_n.parameters(), 1.0)
            opt_n.step()
        m_n.eval()
        accs = {}
        with torch.no_grad():
            for T_ev, ns in [(64, 48), (512, 32), (1024, 24), (2048, 16), (4096, 4 if "Transformer" in label else 12)]:
                xn, yn = gen_mqar(ns, seq_len=T_ev, n_needles=4, first_quarter_only=True)
                mask = yn != -100
                accs[T_ev] = float((m_n(xn).argmax(-1)[mask] == yn[mask]).float().mean().item()) * 100.0

        print(
            f"  {label:<20} | Shakespeare Val={vl:.3f} (PPL={ppl:5.2f}) | "
            f"NIAH T64={accs[64]:5.1f}% T512={accs[512]:5.1f}% T1024={accs[1024]:5.1f}% "
            f"T2048={accs[2048]:5.1f}% T4096={accs[4096]:5.1f}%",
            flush=True,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=str, default="both", choices=["echo", "transformer", "both"])
    cli_args = parser.parse_args()

    t_all = time.time()
    run_test_1a_capacity(cli_args.models)
    run_test_1b_overwrite(cli_args.models)
    if cli_args.models in ("echo", "both"):
        run_test_2_streaming()
    run_test_3_stability(cli_args.models)
    run_test_4_ablation_perm_heads(cli_args.models)
    print(f"\nBateria ({cli_args.models}) finalizada em {time.time() - t_all:.1f}s.", flush=True)
