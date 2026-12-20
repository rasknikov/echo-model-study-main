# Echo v3 vs. Transformer Clássico vs. Modern Transformer (RoPE + SDPA) — Resultados em GPU (Colab T4)

> **Hardware:** NVIDIA Tesla T4 (`15.360 MiB` VRAM, CUDA 13.0)  
> **Scripts / Notebook:** [`scripts/train_colab_t4_tinystories.py`](../scripts/train_colab_t4_tinystories.py) | [`scripts/eval_colab_t4_checkpoints.py`](../scripts/eval_colab_t4_checkpoints.py) | [`notebooks/echo_v3_colab_t4.ipynb`](../notebooks/echo_v3_colab_t4.ipynb)  
> **Dataset:** `roneneldan/TinyStories` (GPT-2 BPE, `vocab_size = 50.257`, weight tying com `std = 0.02`)  
> **Treino:** `depth = 6`, `num_heads = 6` (`head_dim = 64`), `block_size = 512`, `batch_size = 16 × grad_accum 2` (`16.384` tok/passo), `2.000` passos (`32.8M` tokens), `fp16` AMP (WY em `fp32`), AdamW (`lr = 6e-4`, `wd = 0.1`, Cosine + 5% warmup).

---

## 1. Treino Param-Matched 4-Way no TinyStories (`32.8M` tokens, `T=512`)

| Modelo | Arquitetura | Parâmetros | Best Val Loss | Melhor PPL | Final Val (`PPL`) | Throughput (`T=512`) | Peak VRAM (`T=512`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 🏆 **Echo v3+ ($O(n)$)** | **Holographic Delta (`perm=1`) + RMSNorm + SwiGLU (`--compile`)** | `31,738,440` (`d=384`) | **`1.933`** | **`6.91`** | **`1.933` (`6.91`)** | **`25,311 tok/s`** | **`5,991 MB`** |
| **Modern Transformer ($O(n^2)$)** | **RoPE + FlashAttention/SDPA + RMSNorm + SwiGLU** | `31,197,672` (`d=396`) | `1.965` | `7.14` | `2.026` (`7.58`) | `23,557 tok/s` | `7,189 MB` |
| **Echo v3 ($O(n)$)** | Holographic Delta (`perm=1`), LayerNorm + GELU (sem compile) | `31,754,952` (`d=384`) | `1.966` | `7.14` | `1.966` (`7.14`) | `16,447 tok/s` | `9,008 MB` |
| **Transformer Clássico ($O(n^2)$)** | Learned Pos + Atenção Manual + LayerNorm + GELU | `31,426,956` (`d=396`) | `2.110` | `8.25` | `2.153` (`8.61`) | `29,088 tok/s` | `7,022 MB` |

### Curvas Comparativas 4-Way (`Val Loss` e `NIAH In-Context`)

![Echo v3+ vs Echo v3 vs Classic vs Modern Transformer T4 4-Way](colab_t4_4way.png)

**Principais achados do treino 4-way:**
- **Echo v3+ (`RMSNorm + SwiGLU` + `memory_efficient` + `torch.compile`) venceu o Modern Transformer estilo Llama em TODAS as 3 frentes simultaneamente no próprio `T=512`:**
  1. **Qualidade:** **`PPL = 6.91`** (`Val 1.933`) vs. `PPL = 7.14` (`Val 1.965`, final `2.026`/`7.58`) — único modelo a quebrar a barreira de **`PPL < 7.0`**!
  2. **VRAM de treino:** **`5,991 MB`** vs. `7,189 MB` (**`-1.2 GB` / `-16.7%` menos VRAM** que o FlashAttention/SDPA!).
  3. **Velocidade de treino:** **`25,311 tok/s`** vs. `23,557 tok/s` (**`+7.4%` mais rápido**!).

---

## 2. Duelo Final: Extrapolação Zero-Shot em Texto Real (`T = 512 → T = 4.096`, `8×` o contexto de treino!)

Avaliado no conjunto de validação real do TinyStories usando os dois campeões **treinados exclusivamente em `T = 512`** (`echo_v3_plus_best.pt` vs. `modern_transformer_best.pt`):

| Contexto (`T`) | Extrapolação | 🏆 **Echo v3+ (`RMSNorm+SwiGLU`)** | **Modern Transformer (`RoPE+SDPA`)** | Vantagem Echo v3+ |
| :---: | :---: | :---: | :---: | :---: |
| `T = 512` | `1×` | **`1.968` (`PPL 7.15`)** | `2.043` (`PPL 7.71`) | `1.08×` menor PPL |
| `T = 1.024` | `2×` | **`1.949` (`PPL 7.02`)** | `2.319` (`PPL 10.17`) | `1.45×` menor PPL |
| `T = 2.048` | `4×` | **`1.908` (`PPL 6.74`)** | `2.883` (`PPL 17.86`) | `2.65×` menor PPL |
| **`T = 4.096`** | **`8×`** | **`1.802` (`PPL 6.06`)** | `3.396` (`PPL 29.85`) | **`4.93×` menor PPL!** |

> **Destaque científico:** Comportamento clássico de livro-texto! O **RoPE padrão** (sem YaRN/NTK) degrada severamente ao extrapolar `4×–8×` porque encontra ângulos de rotação fora da distribuição de treino (`PPL 7.71 → 29.85`). Já o **Echo v3+** (sem embedding posicional, com estado holográfico Delta + cabeça permanente $\gamma \equiv 1.0$) é **invariante a comprimento** e **melhorou continuamente a perplexidade (`7.15 → 7.02 → 6.74 → 6.06`)** até `8×` o contexto de treino!

---

## 3. Geração Autoregressiva Streaming em GPU T4 (`Echo v3 O(1)` vs. `Transformer Clássico`)

| Tokens Gerados | Echo v3 Streaming ($O(1)$) | Transformer Clássico | Speedup Echo v3 |
| :---: | :---: | :---: | :---: |
| `256` | `75.8 tok/s` (`3.38s`) | `139.9 tok/s` (`1.83s`) | `0.54×` |
| `512` | `99.9 tok/s` (`5.12s`) | `126.7 tok/s` (`4.04s`) | `0.79×` |
| `1024` | `91.4 tok/s` (`11.21s`) | `98.0 tok/s` (`10.45s`) | `0.93×` |
| **`2048`** | **`92.3 tok/s`** (`22.20s`) | `85.1 tok/s` (`24.06s`) | **`1.08×`** (cruzou!) |

---

## 4. Evolução de Performance & VRAM em GPU T4 (`T = 4.096`, 6 camadas, `dim=384`, `heads=6`, `B=2`)

| Versão / Otimização (`T = 4.096`, 6 camadas) | Tempo (`fwd+bwd`) | Throughput | Peak VRAM | Ganho Acumulado |
| :--- | :---: | :---: | :---: | :--- |
| `echo_block` v2 (Original) | `12.221s` | `670 tok/s` | `1,645 MB` | Baseline |
| `echo_v3_block` (WY `fp32` inicial) | `1.102s` | `7,432 tok/s` | `4,122 MB` | `11.1×` mais rápido |
| `echo_v3_block` (Nível 1: Mem-Efficient `fp32`) | `1.270s` | `6,452 tok/s` | `1,479 MB` | `-64%` VRAM (vence FlashAttn em `fp32`: `1,781 MB`) |
| **`echo_v3_block` (Nível 2: `fp16` AMP + `torch.compile` Triton)** | **`0.241s`** | **`33,990 tok/s`** | **`913.3 MB`** | **`50.7×` mais rápido que v2 · `4.5×` menos VRAM que v3 inicial!** |
| `modern_tf_block` (`fp16` AMP + `torch.compile` + FlashAttn CUDA) | `0.105s` | `78,292 tok/s` | `834.8 MB` | Referência SOTA (CUDA fundido) |

### Detalhamento Nível 2 (`fp16` AMP + `torch.compile` Triton/Inductor na T4)

| Contexto `T` | `echo_v3_attention` | `modern_tf_attention` (FlashAttn) | `echo_v3_block` (6 camadas) | `modern_tf_block` (6 camadas) |
| :---: | :---: | :---: | :---: | :---: |
| `1024` | `0.0098s` (`208.9k tok/s` · `107.6 MB`) | `0.0029s` (`711.9k tok/s` · `44.1 MB`) | `0.0778s` (`26.3k tok/s` · `298.8 MB`) | `0.0196s` (`104.3k tok/s` · `273.2 MB`) |
| `2048` | `0.0208s` (`196.8k tok/s` · `196.0 MB`) | `0.0076s` (`539.1k tok/s` · `69.7 MB`) | `0.1101s` (`37.2k tok/s` · `507.0 MB`) | `0.0395s` (`103.6k tok/s` · `462.1 MB`) |
| **`4096`** | **`0.0354s` (`231.6k tok/s` · `376.7 MB`)** | `0.0160s` (`510.6k tok/s` · `120.9 MB`) | **`0.2410s` (`34.0k tok/s` · `913.3 MB`)** | `0.1046s` (`78.3k tok/s` · `834.8 MB`) |

### Detalhamento Windowed Chunk Streaming (`window_chunks=8`, `fp16` AMP, `B=1`, PyTorch puro — sem Triton, sem GQA)

| Contexto `T` | `echo_v3_attention` | `modern_tf_attention` (FlashAttn) | `echo_v3_block` (6 camadas) | `modern_tf_block` (6 camadas) | Economia VRAM (v3 vs. FlashAttn) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `4.096` | **`68.6 MB`** | `68.8 MB` | **`396.1 MB`** | `614.0 MB` | **-35.5% bloco** |
| `8.192` | **`81.4 MB`** *(era `376 MB`)* | `117.5 MB` | **`697.3 MB`** | `1,131.7 MB` | **-30.7% atenção · -38.4% bloco** |
| **`16.384`** | **`106.9 MB`** *(era `732 MB` — **-85.4%**!)* | `215.8 MB` | **`1,286.0 MB`** | `2,185.2 MB` | **`-50.5%` atenção (metade!) · `-41.1%` bloco!** |

**Leitura de engenharia:**
- Com **Windowed Chunk Streaming** (100% PyTorch puro, sem Triton e sem GQA), a atenção do Echo v3 caiu de **`731.8 MB` → `106.9 MB`** em `T=16.384` (**`6.8×` menos VRAM**), usando **metade da VRAM do FlashAttention CUDA** (`106.9 MB` vs `215.8 MB`) e cortando **41% da VRAM do bloco completo de 6 camadas** (`1.26 GB` vs `2.13 GB`), preservando `PPL = 6.91 / 6.06` intactas!
- Com **Tensor Cores `fp16` + `torch.compile` (Triton/Inductor)**, o `echo_v3_block` em `T=4096` saltou de `6.6k tok/s` para **`34.0k tok/s` (`5.1×` speedup)** e caiu para **`913 MB` de VRAM** (`B=2`).
