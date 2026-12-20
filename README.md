# Echo Model Study — From Echo v2 to Echo v3 (Holographic Gated Delta Attention)

Estudo experimental e implementação em PyTorch de uma arquitetura de modelo de linguagem de complexidade **$O(n)$ em tempo** e **$O(1)$ em memória na inferência** (**Echo v3**), comparada de forma controlada (*param-matched*) contra o **Echo v2**, um **Transformer Clássico** e um **Modern Transformer estilo Llama (RoPE + FlashAttention/SDPA + RMSNorm + SwiGLU)**.

---

## 1. Resumo dos Resultados (Destaques)

### Treino Param-Matched 4-Way em GPU T4 (`TinyStories`, GPT-2 BPE 50K, `32.8M` tokens, ~`31.5M` params)

| Modelo | Arquitetura | Parâmetros | Best Val Loss | Melhor PPL | Throughput (`T=512`) | Peak VRAM (`T=512`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 🏆 **Echo v3+ ($O(n)$)** | **Holographic Delta + RMSNorm + SwiGLU (`--compile`)** | `31.74M` | **`1.933`** | **`6.91`** | **`25,311 tok/s`** | **`5,991 MB`** |
| **Modern Transformer ($O(n^2)$)** | **RoPE + FlashAttention/SDPA + RMSNorm + SwiGLU** | `31.20M` | `1.965` | `7.14` | `23,557 tok/s` | `7,189 MB` |
| **Echo v3 ($O(n)$)** | Holographic Delta, LayerNorm + GELU (sem compile) | `31.75M` | `1.966` | `7.14` | `16,447 tok/s` | `9,008 MB` |
| **Transformer Clássico ($O(n^2)$)** | Learned Pos + Atenção Manual + LayerNorm + GELU | `31.43M` | `2.110` | `8.25` | `29,088 tok/s` | `7,022 MB` |

![Echo v3+ vs Echo v3 vs Classic vs Modern Transformer T4 4-Way](benchmark/colab_t4_4way.png)

### Extrapolação Zero-Shot em Texto Real (`TinyStories`, treinados apenas em `T = 512`)

| Contexto (`T`) | Extrapolação | 🏆 **Echo v3+ (`RMSNorm+SwiGLU`)** | **Modern Transformer (`RoPE+SDPA`)** | Razão de PPL |
| :---: | :---: | :---: | :---: | :---: |
| `T = 512` | `1×` | **`1.968` (`PPL 7.15`)** | `2.043` (`PPL 7.71`) | `1.08×` melhor |
| `T = 1.024` | `2×` | **`1.949` (`PPL 7.02`)** | `2.319` (`PPL 10.17`) | `1.45×` melhor |
| `T = 2.048` | `4×` | **`1.908` (`PPL 6.74`)** | `2.883` (`PPL 17.86`) | `2.65×` melhor |
| **`T = 4.096`** | **`8×`** | **`1.802` (`PPL 6.06`)** | `3.396` (`PPL 29.85`) | **`4.93×` melhor!** |

### VRAM em Contexto Longo na GPU T4 (`Windowed Chunk Streaming`, `fp16` AMP, `B=1`, PyTorch puro)

| Contexto (`T`) | `echo_v3_attention` | `modern_tf_attention` (FlashAttn) | `echo_v3_block` (6 camadas) | `modern_tf_block` (6 camadas) | Economia Echo v3 |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `T = 4.096` | **`68.6 MB`** | `68.8 MB` | **`396.1 MB`** | `614.0 MB` | **-35.5% bloco** |
| `T = 8.192` | **`81.4 MB`** | `117.5 MB` | **`697.3 MB`** | `1,131.7 MB` | **-30.7% atenção · -38.4% bloco** |
| **`T = 16.384`** | **`106.9 MB`** | `215.8 MB` | **`1,286.0 MB`** | `2,185.2 MB` | **`-50.5%` atenção · `-41.1%` bloco!** |

### Evolução de Velocidade & VRAM em GPU T4 (`T = 4.096`, `6` camadas, `dim=384`, `heads=6`, `B=2`)

| Versão (`T = 4.096`, 6 camadas) | Tempo (`fwd+bwd`) | Throughput | Peak VRAM |
| :--- | :---: | :---: | :---: |
| `echo_block` v2 (Original) | `12.221s` | `670 tok/s` | `1,645 MB` |
| `echo_v3_block` (WY `fp32` inicial) | `1.102s` | `7,432 tok/s` | `4,122 MB` |
| `echo_v3_block` (Nível 1: Mem-Efficient `fp32`) | `1.270s` | `6,452 tok/s` | `1,479 MB` *(vence FlashAttn `1,781 MB` em `fp32`)* |
| **`echo_v3_block` (Nível 2: `fp16` AMP + `torch.compile`)** | **`0.241s`** | **`33,990 tok/s`** | **`913.3 MB`** *(**`50.7×`** mais rápido que v2, **`4.5×`** menos VRAM que v3 inicial)* |
| `modern_tf_block` (`fp16` AMP + `torch.compile` + FlashAttn) | `0.105s` | `78,292 tok/s` | `834.8 MB` |

### Needle in a Haystack (NIAH) Zero-Shot até `64×` (`T = 64 → T = 4.096`)

| Contexto (`T`) | Extrapolação | Echo v3 (`perm=1`) | Transformer Baseline | RAM Estado (Echo v3) | RAM Atenção (Transformer) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `T = 64` | `1×` | **`99.5%`** | `23.4%` | `16 KB` | `128 KB` |
| `T = 512` | `8×` | **`98.4%`** | `20.3%` | `16 KB` | `8 MB` |
| `T = 1.024` | `16×` | **`96.9%`** | `20.8%` | `16 KB` | `32 MB` |
| `T = 2.048` | `32×` | **`95.3%`** | `18.8%` | `16 KB` | `128 MB` |
| `T = 4.096` | `64×` | **`77.1%`** | `18.8%` | **`16 KB`** | **`512 MB`** (`32.000×`) |

---

## 2. Arquitetura do Echo v3 (`EchoV3HolographicDeltaAttention`)

O Echo v3 resolve os gargalos estruturais do Echo v2 preservando $O(n)$ em tempo e $O(1)$ em RAM na inferência:

1. **Convolução Causal Local (`k=2`, depthwise) com `conv_state`:** acopla pares adjacentes `(Chave, Valor)` com equivalência numérica bit-exata entre `forward` completo e streaming token-a-token (`max_diff = 7.15e-07`).
2. **Estado Matricial Holográfico Complexo $S_t \in \mathbb{C}^{H \times d \times d}$ com Regra Delta Gated:**
   $$v_{\text{old}} = \operatorname{Re}(k_t^H S_{t-1}), \qquad S_t = \gamma_t S_{t-1} + \beta_t \, k_t \otimes (v_t - v_{\text{old}}), \qquad y_t = \operatorname{Re}(q_t^H S_t)$$
   Chaves e consultas unitárias ($\|k_t\|_2 = \|q_t\|_2 = 1$) garantem estabilidade numérica sem explosão mesmo até `T = 16.384`.
3. **Cabeça Permanente (`permanent_heads = 1`, ~15–25% das cabeças):** trava $\gamma_t \equiv 1.0$ na primeira cabeça (memória sem decaimento exponencial), enquanto as demais cabeças mantêm $\gamma_t$ seletivo para contexto local/médio.
4. **Chunkwise Parallel Forward (Representação WY):** substitui o loop token-a-token por blocos paralelos de tamanho `C = 32` ou `64` via `torch.linalg.solve_triangular` (AMP-safe em `fp32`), gerando **~5× speedup em CPU** e **10.6× speedup vs. Echo v2 em GPU T4**.

---

## 3. Estrutura do Repositório

- `echo/model/attention_v3.py` — `EchoV3HolographicDeltaAttention` (Chunkwise WY + Streaming $O(1)$ com `conv_state` + AMP-safe).
- `echo/model/echo_v3.py` — `EchoV3Block` e `EchoV3LLM` (drop-in replacement com `tie_weights`).
- `echo/model/attention.py`, `echo/model/echo_v2.py` — Base original do **Echo v2** preservada intacta.
- `transformer_baseline/model/transformer_lm.py` — Transformer Clássico baseline.
- `transformer_baseline/model/modern_transformer.py` — Modern Transformer baseline (RoPE + FlashAttention/SDPA + RMSNorm + SwiGLU).
- `scripts/train_colab_t4_tinystories.py` — Treino param-matched em TinyStories (GPU T4, `fp16` AMP, Cosine LR, NIAH periódico).
- `scripts/eval_colab_t4_checkpoints.py` — Avaliação de checkpoints (histórias lado a lado, streaming GPU e extrapolação `T=512..4096`).
- `notebooks/echo_v3_colab_t4.ipynb` — Notebook completo pronto para Google Colab T4.
- `benchmark/ECHO_V3_DIAGNOSTICS.md` — Bateria de diagnósticos pré-treino (Capacidade, Overwrite, Streaming, Estabilidade `T=16K` e Ablação `permanent_heads`).
- `benchmark/ECHO_V3_GPU_T4_RESULTS.md` — Relatório completo dos resultados em GPU T4 (3-way + Stress GPU).
- `tests/test_echo_v3_chunkwise.py`, `tests/test_echo_v3_integration.py` — Testes unitários de equivalência numérica, gradientes, streaming e AMP.

---

## 4. Comandos Rápidos

```bash
# Testes de equivalência WY, gradientes, streaming e AMP
python -u tests/test_echo_v3_chunkwise.py
python -u tests/test_echo_v3_integration.py

# Validação CPU (NIAH até T=4096 + Shakespeare)
python -u benchmark/validate_echo_v3.py

# Diagnósticos pré-treino (Echo v3 vs Transformer)
python -u benchmark/pretrain_diagnostics_v3.py --models both

# Stress Benchmark (Echo v2 vs Echo v3 vs Transformer / Modern SDPA)
python -u benchmark/echo_vs_transformer_stress.py --mode all_v3 --contexts 512,1024,2048,4096
python -u benchmark/echo_vs_transformer_stress.py --mode modern --contexts 512,1024,2048,4096

# Treino no pipeline principal com monitoramento periódico de NIAH
python -u scripts/train_echo.py --model-version v3 --permanent-heads 1 --chunk-size 32 --niah-eval
```
