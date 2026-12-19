# Echo v3 vs. Transformer Clássico vs. Modern Transformer (RoPE + SDPA) — Resultados em GPU (Colab T4)

> **Hardware:** NVIDIA Tesla T4 (`15.360 MiB` VRAM, CUDA 13.0)  
> **Scripts / Notebook:** [`scripts/train_colab_t4_tinystories.py`](../scripts/train_colab_t4_tinystories.py) | [`scripts/eval_colab_t4_checkpoints.py`](../scripts/eval_colab_t4_checkpoints.py) | [`notebooks/echo_v3_colab_t4.ipynb`](../notebooks/echo_v3_colab_t4.ipynb)  
> **Dataset:** `roneneldan/TinyStories` (GPT-2 BPE, `vocab_size = 50.257`, weight tying com `std = 0.02`)  
> **Treino:** `depth = 6`, `num_heads = 6` (`head_dim = 64`), `block_size = 512`, `batch_size = 16 × grad_accum 2` (`16.384` tok/passo), `2.000` passos (`32.8M` tokens), `fp16` AMP (WY em `fp32`), AdamW (`lr = 6e-4`, `wd = 0.1`, Cosine + 5% warmup).

---

## 1. Treino Param-Matched 3-Way no TinyStories (`32.8M` tokens, `T=512`)

| Modelo | Arquitetura | Parâmetros | Best Val Loss | Melhor PPL | Final Val (`PPL`) | Throughput (`T=512`) | Peak VRAM (`T=512`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Echo v3 ($O(n)$)** | Holographic Delta (`perm=1`), LayerNorm + GELU (PyTorch puro) | `31,754,952` (`d=384`) | **`1.966`** | **`7.14`** | **`1.966` (`7.14`)** | `16,447 tok/s` | `9,008 MB` |
| **Modern Transformer ($O(n^2)$)** | **RoPE + FlashAttention/SDPA + RMSNorm + SwiGLU** | `31,197,672` (`d=396`) | **`1.965`** | **`7.14`** | `2.026` (`7.58`) | `23,557 tok/s` | `7,189 MB` |
| **Transformer Clássico ($O(n^2)$)** | Learned Pos + Atenção Manual + LayerNorm + GELU | `31,426,956` (`d=396`) | `2.110` | `8.25` | `2.153` (`8.61`) | `29,088 tok/s` | `7,022 MB` |

### Curvas Comparativas 3-Way (`Val Loss` e `NIAH In-Context`)

![Echo v3 vs Classic vs Modern Transformer T4 3-Way](colab_t4_3way.png)

**Principais achados do treino 3-way:**
- **Empate técnico em melhor PPL (`7.14` vs `7.14`) contra um Transformer moderno estilo Llama (RoPE + FlashAttention + RMSNorm + SwiGLU)** — e o Echo v3 ainda convergiu mais rápido em toda a primeira metade do treino (`step 200: 3.151 vs 3.516`; `step 400: 2.605 vs 2.848`), terminou melhor no passo final (`1.966` vs `2.026`) e **nem usou `RMSNorm + SwiGLU`**.
- **Superou com folga o Transformer Clássico** (`PPL 7.14` vs `8.25`, `-13.5%` PPL).

---

## 2. Extrapolação Zero-Shot em Texto Real (`T = 512 → T = 4.096`, `8×` o contexto de treino!)

Avaliado no conjunto de validação real do TinyStories usando o checkpoint `echo_v3_best.pt` **treinado exclusivamente em `T = 512`**:

| Contexto de Avaliação (`T`) | Extrapolação | Echo v3 Val Loss (`PPL`) | Transformer Clássico |
| :---: | :---: | :---: | :---: |
| `T = 512` | `1×` | `1.991` (`PPL 7.32`) | `2.182` (`PPL 8.87`) |
| `T = 1.024` | `2×` | **`1.980`** (`PPL 7.24`) | *N/A (excede `block_size=512`)* |
| `T = 2.048` | `4×` | **`1.946`** (`PPL 7.00`) | *N/A (excede `block_size=512`)* |
| **`T = 4.096`** | **`8×`** | **`1.850` (`PPL 6.36`)** | *N/A (excede `block_size=512`)* |

> **Destaque científico:** Em vez de degradar ao extrapolar `8×` além do tamanho de treino, o **Echo v3 continuou melhorando a perplexidade monotonicamente (`7.32 → 7.24 → 7.00 → 6.36`)**, aproveitando o contexto longo real com estado de tamanho fixo!

---

## 3. Geração Autoregressiva Streaming em GPU T4 (`Echo v3 O(1)` vs. `Transformer Clássico`)

| Tokens Gerados | Echo v3 Streaming ($O(1)$) | Transformer Clássico | Speedup Echo v3 |
| :---: | :---: | :---: | :---: |
| `256` | `75.8 tok/s` (`3.38s`) | `139.9 tok/s` (`1.83s`) | `0.54×` |
| `512` | `99.9 tok/s` (`5.12s`) | `126.7 tok/s` (`4.04s`) | `0.79×` |
| `1024` | `91.4 tok/s` (`11.21s`) | `98.0 tok/s` (`10.45s`) | `0.93×` |
| **`2048`** | **`92.3 tok/s`** (`22.20s`) | `85.1 tok/s` (`24.06s`) | **`1.08×`** (cruzou!) |

---

## 4. Stress Benchmark em GPU T4 (`T = 512` até `T = 4.096`, `dim=384`, `depth=6`, `heads=6`, `B=2`)

| Contexto `T` | `echo_v3_block` (Antes) | **`echo_v3_block` (Nível 1: Mem-Efficient)** | `transformer_block` (Manual) | `modern_tf_block` (FlashAttn/SDPA CUDA) | VRAM (Echo v3 vs. FlashAttn) |
| :---: | :---: | :---: | :---: | :---: | :---: |
| `512` | `587 MB` (`0.109s`) | **`252.5 MB`** (`0.175s`) | `306 MB` (`0.034s`) | `281.1 MB` (`0.029s`) | **-10.2% VRAM** ✅ |
| `1024` | `1,081 MB` (`0.184s`) | **`424.4 MB`** (`0.281s`) | `769 MB` (`0.087s`) | `500.8 MB` (`0.066s`) | **-15.3% VRAM** ✅ |
| `2048` | `2,094 MB` (`0.443s`) | **`775.8 MB`** (`0.634s`) | `2,363 MB` (`0.248s`) | `921.2 MB` (`0.151s`) | **-15.8% VRAM** ✅ |
| **`4096`** | `4,122 MB` (`1.102s`) | **`1,478.6 MB`** (`1.270s`) | `8,211 MB` (`0.820s`) | `1,780.7 MB` (`0.415s`) | **-17.0% VRAM (-64% vs antes!)** ✅ |

**Leitura honesta de engenharia:**
- Com o **Nível 1 (recomputação seletiva no WY)**, o `echo_v3_block` cortou **64% da VRAM** em `T=4096` (`4.12 GB → 1.48 GB`, sem alterar 1 dígito da `PPL 7.14`) e passou a **vencer o Modern Transformer com FlashAttention/SDPA em VRAM em TODOS os contextos (`512`, `1024`, `2048` e `4096`)**!
- O foco do **Nível 2** passa a ser puramente **velocidade** (`1.27s` vs `0.42s` em `T=4096`): mover os grandes `matmul` do WY para Tensor Cores `fp16` + fusão via `torch.compile` / Triton.
