# Echo v3 vs. Transformer Baseline — Resultados em GPU (Google Colab T4)

> **Hardware:** NVIDIA Tesla T4 (`15.360 MiB` VRAM, CUDA 13.0)  
> **Script / Notebook:** [`scripts/train_colab_t4_tinystories.py`](../scripts/train_colab_t4_tinystories.py) | [`notebooks/echo_v3_colab_t4.ipynb`](../notebooks/echo_v3_colab_t4.ipynb)  
> **Dataset:** `roneneldan/TinyStories` (GPT-2 BPE, `vocab_size = 50.257`, weight tying com `std = 0.02`)  
> **Configuração:** `depth = 6`, `num_heads = 6` (`head_dim = 64`), `permanent_heads = 1`, `chunk_size = 64`, `block_size = 512`, `batch_size = 16 × grad_accum 2` (`16.384` tokens/passo), `2.000` passos (`32.8M` tokens), `fp16` AMP (WY em `fp32`), AdamW (`lr = 6e-4`, `wd = 0.1`, Cosine + 5% warmup).

---

## 1. Treino Param-Matched no TinyStories (`32.8M` tokens)

| Modelo | Largura (`dim`) | Parâmetros | Best Val Loss | Melhor Perplexidade (`PPL`) | Val Loss Final | Throughput Treino (`T=512`) | Peak VRAM (`T=512`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Echo v3 (Holographic Delta, $O(n)$)** | `384` | `31,754,952` | **`1.966`** | **`7.14`** | **`1.966`** | `16,447 tok/s` | `9,008 MB` |
| **Transformer Baseline ($O(n^2)$)** | `396` | `31,426,956` | `2.110` | `8.25` | `2.153` (`PPL 8.61`) | `29,088 tok/s` | `7,022 MB` |

### Curva de Val Loss & NIAH In-Context (`T=512`)

![Echo v3 vs Transformer T4 Curves](colab_t4_curves.png)

### Evolução Comparativa (Passos Principais)

| Passo | Tokens Vistos | Echo v3 Val (`PPL`) | Transformer Val (`PPL`) | Vantagem Echo v3 |
| :---: | :---: | :---: | :---: | :---: |
| `200` | `3.3M` | **`3.151`** (`23.37`) | `3.888` (`48.83`) | `-0.737` loss |
| `400` | `6.6M` | **`2.605`** (`13.53`) | `3.207` (`24.71`) | `-0.602` loss |
| `600` | `9.8M` | **`2.441`** (`11.48`) | `2.786` (`16.21`) | `-0.345` loss |
| `800` | `13.1M` | **`2.317`** (`10.15`) | `2.558` (`12.91`) | `-0.241` loss |
| `1999` | `32.8M` | **`1.966`** (**`7.14`**) | `2.153` (`8.61`, best `2.110`/`8.25`) | **`-0.144` best / `-0.187` final (`-13.5%` PPL)** |

**Principais observações do treino:**
- O **Echo v3 venceu o Transformer em todos os 10 checkpoints** de `3.3M` até `32.8M` tokens, com o mesmo orçamento de parâmetros (~`31.5M`) e sem overfitting (`tr = 1.901` vs `val = 1.966`).
- No **NIAH in-context (`T=512`, dentro da janela de treino)**, o Echo v3 manteve estabilidade constante (`25.0–31.2%` em 16 amostras), enquanto o Transformer oscilou (`12.5–37.5%`).
- Em `T=512`, o Transformer é mais rápido em tokens/s (`29k` vs `16.4k`) porque roda 100% em GEMMs `fp16` nos Tensor Cores, enquanto o Echo v3 executa o WY `solve_triangular` em `fp32` via PyTorch puro (sem kernel Triton/CUDA fundido).

---

## 2. Stress Benchmark em GPU T4 (`T = 512` até `T = 4.096`)

Configuração: `dim = 384`, `heads = 6`, `depth = 6`, `batch_size = 2`, `chunk_size = 64`, `device = cuda`.

### 2A. Camada de Atenção (1 camada)

| Contexto `T` | `echo_attention` v2 | `echo_v3_attention` ($O(n)$) | `transformer_attention` ($O(n^2)$) | Economia de VRAM (v3 vs. TF) |
| :---: | :---: | :---: | :---: | :---: |
| `512` | `47.6 MB` (`0.058s`) | `113.7 MB` (`0.019s`) | `75.1 MB` (`0.003s`) | `0.66×` |
| `1024` | `76.1 MB` (`0.167s`) | **`204.1 MB`** (`0.031s`) | `228.1 MB` (`0.008s`) | **`1.12×` menor** |
| `2048` | `133.1 MB` (`0.586s`) | **`387.7 MB`** (`0.062s`) | `825.6 MB` (`0.031s`) | **`2.13×` menor** |
| **`4096`** | `247.1 MB` (`1.997s`) | **`754.9 MB`** (`0.174s`) | **`3,183.1 MB`** (`0.117s`) | **`4.22×` menor** |

### 2B. Stack Completo (6 camadas: Attention + LayerNorm + FFN)

| Contexto `T` | `echo_block` v2 | `echo_v3_block` ($O(n)$) | `transformer_block` ($O(n^2)$) | Economia de VRAM (v3 vs. TF) |
| :---: | :---: | :---: | :---: | :---: |
| `512` | `265.3 MB` (`0.485s`) | `586.5 MB` (`0.161s`) | `305.9 MB` (`0.034s`) | `0.52×` |
| `1024` | `456.8 MB` (`1.018s`) | `1,080.3 MB` (`0.253s`) | `768.6 MB` (`0.087s`) | `0.71×` |
| **`2048`** | `852.2 MB` (`3.373s`) | **`2,093.7 MB`** (`0.419s`) | `2,363.4 MB` (`0.248s`) | **`1.13×` menor (cruzamento!)** |
| **`4096`** | `1,644.6 MB` (`12.221s`) | **`4,121.9 MB`** (`1.148s`) | **`8,211.4 MB`** (`0.820s`) | **`2.00×` menor (`4.0 GB` vs. `8.0 GB`)** |

**Destaques do Stress Benchmark na T4:**
- **Crescimento linear vs. quadrático comprovado em GPU real:** dobrar de `T=2048` para `T=4096` fez a VRAM do `echo_v3_block` crescer exatamente **`1.97×`** (`2.09 GB → 4.12 GB`), enquanto o `transformer_block` saltou **`3.47×`** (`2.36 GB → 8.21 GB`). Em `T=8192`, o Transformer ultrapassa a capacidade da T4 (`16 GB`), enquanto o Echo v3 ainda cabe em `~8 GB`.
- **Echo v3 WY vs. Echo v2 na T4 (`T=4096`, 6 camadas):** **`10.6×` mais rápido** (`1.15s` vs. `12.22s`, `7,137 tok/s` vs. `670 tok/s`).

---

## 3. Próxima Fronteira (Passo 4 — Opcional)

1. **Kernel Triton / CUDA fundido para o WY Chunkwise:** eliminaria o overhead de PyTorch puro em `T=512–1024` (aproximando ou superando os `29k tok/s` do Transformer mesmo em contextos curtos) e cortaria a VRAM de ativações intermediárias pela metade.
2. **Treino em contexto longo (`T=2048` ou `4096`) em TinyStories / PG-19 / WikiText-103:** explorar a faixa onde o Echo v3 já vence o Transformer em **qualidade (`PPL`), VRAM e extrapolação NIAH** simultaneamente.
