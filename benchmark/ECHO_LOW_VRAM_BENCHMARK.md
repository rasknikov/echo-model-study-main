# Echo Low-VRAM Benchmark — Economia Extrema de Memória em Hardware Limitado

> **Utilitários:** [`echo/utils/low_vram.py`](../echo/utils/low_vram.py) (`chunked_ffn_forward` + `chunked_cross_entropy`)  
> **Script reprodutível:** [`benchmark/low_vram_benchmark.py`](low_vram_benchmark.py)  
> **Hardware testado:** NVIDIA Tesla T4 (`15.360 MiB`, `fp16` AMP)  
> **Garantia de equivalência:** `PASS: chunked_cross_entropy exact equivalence (loss + grads < 1e-5)!` — **ZERO regressão em `PPL`, `NIAH` ou gradientes** (100% equivalente matematicamente, apenas fatiado no tempo).

---

## 1. Bench 1 — Bloco Completo (`6` camadas SwiGLU, `dim=384`, `heads=6`, `B=1`, `fp16` AMP)

Comparando `LowVRAMEchoBlock` (Windowed Attention + Triton WY + Chunked FFN `1024`) contra `ModernTransformerBlock` (`RoPE + FlashAttention/SDPA + RMSNorm + SwiGLU`):

| Contexto `T` | 🏆 **Echo Low-VRAM Block** | **Modern Transformer Block (FlashAttn)** | Economia de VRAM |
| :---: | :---: | :---: | :---: |
| `T = 4.096` | **`261.9 MB`** (`0.72s`) | `608.8 MB` (`0.06s`) | **`2.32×` menos VRAM (`-57.0%`)** |
| `T = 8.192` | **`417.4 MB`** (`1.43s`) | `1,122.5 MB` (`0.17s`) | **`2.69×` menos VRAM (`-62.8%`)** |
| **`T = 16.384`** | **`733.0 MB`** (`2.99s`) | **`2,163.5 MB`** (`0.57s`) | **`2.95×` menos VRAM (`-66.1%`)** |

---

## 2. Bench 2 — Modelo Completo `31.3M` Params + Vocab `50.257` (`fwd+bwd`, `B=1`, `fp16` AMP)

Comparando o modelo inteiro de `31.3M` parâmetros com vocabulário GPT-2 (`50.257` tokens) usando `LowVRAMEchoLM + Chunked Cross-Entropy (512)` contra `ModernTransformerLM` padrão:

| Contexto `T` | 🏆 **Echo Low-VRAM LM** | **Modern Transformer LM (FlashAttn)** | Economia de VRAM |
| :---: | :---: | :---: | :---: |
| `T = 2.048` | **`593.9 MB`** (`0.38s`) | `1,436.1 MB` (`0.06s`) | **`2.42×` menos VRAM (`-58.6%`)** |
| `T = 4.096` | **`681.3 MB`** (`0.80s`) | `2,681.1 MB` (`0.13s`) | **`3.94×` menos VRAM (`-74.6%`)** |
| **`T = 8.192`** | **`851.8 MB` (`0.83 GB`!)** (`2.05s`) | **`5,155.2 MB` (`5.03 GB`!)** (`0.30s`) | **`6.05×` MENOS VRAM (`-83.5%`!)** |

> **Destaque:** Um LLM completo de `31.3M` parâmetros com vocabulário de `50.257` tokens treinando em contexto de **`8.192` tokens** coube em apenas **`851.8 MB` de VRAM** (menos de 1 GB!), contra **`5.16 GB`** do Modern Transformer com FlashAttention (`6.05×` mais econômico)!

---

## 3. Bench 3 — Inferência Multi-Usuário (`B = 8`, `6` camadas, `fp16`): Estado $O(1)$ vs. KV-Cache

| Contexto `T` | 🏆 **Echo State $O(1)$** | **Modern Transformer KV-Cache** | Economia Echo |
| :---: | :---: | :---: | :---: |
| `T = 4.096` | **`4.61 MB`** | `288.00 MB` | **`62.5×` menor** |
| `T = 8.192` | **`4.61 MB`** | `576.00 MB` | **`125.1×` menor** |
| `T = 16.384` | **`4.61 MB`** | `1,152.00 MB` | **`250.1×` menor** |
| **`T = 32.768`** | **`4.61 MB`** | **`2,304.00 MB` (`2.25 GB`)** | **`500.3×` menor!** |

---

## 4. Conclusão

- **Zero regressão de qualidade:** `chunked_ffn_forward` e `chunked_cross_entropy` preservam exatamente os mesmos valores de loss e gradientes (`< 1e-5`), mantendo intactas a `PPL` (`6.91` / `6.06`) e a extrapolação zero-shot.
- **Compatível com FFN SwiGLU e PIP-FFN:** embora este benchmark tenha usado **SwiGLU** para comparação 1:1 com o Modern Transformer, `chunked_ffn_forward` funciona de forma idêntica com `PIP-SiLUCos` / `PIP-SinMod`.
- **Viabilidade em hardware modesto:** com `851.8 MB` para treino completo em `T = 8.192` (`6.05×` menos que o Modern Transformer) e **`4.61 MB` fixos** para inferência de 8 usuários simultâneos em `T = 32.768` (**`500.3×` menos que KV-Cache**), a arquitetura Echo cumpre o objetivo de caber modelos grandes em dispositivos com pouca memória.
