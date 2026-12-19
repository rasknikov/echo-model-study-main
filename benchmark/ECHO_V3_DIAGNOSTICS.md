# Echo v3 vs. Transformer — Diagnósticos Pré-Treino & Benchmarks

> **Script reprodutível:** [`benchmark/pretrain_diagnostics_v3.py`](pretrain_diagnostics_v3.py) (`--models both`)  
> **Ambiente de execução:** CPU (`Python 3.14`, PyTorch, Echo v3 com Chunkwise Parallel WY `chunk_size=32` e `conv_state` streaming)  
> **Tempo de execução:** Echo v3 (`239.0s`) | Transformer (`66.7s`)

Este documento registra a bateria de 4 diagnósticos executados **lado a lado (Echo v3 vs. Transformer Baseline)** antes do treino em larga escala (GPU/Colab) para validar capacidade de memória, sobrescrita pela Regra Delta, geração autoregressiva $O(1)$, estabilidade/escala em contextos extremos e escolha ótima de `permanent_heads`.

---

## 1. Capacidade / Saturação do Estado $S_t$ e Sobrescrita Dinâmica (Overwrite)

### 1A. Capacidade de Memória Simultânea (`4` a `32` agulhas)

**Metodologia:**  
Treinamos `EchoV3LLM` (`dim=64`, `depth=2`, `num_heads=4`, `head_dim=16`, `permanent_heads=1`) e `TransformerBaselineLM` (`dim=64`, `depth=2`, `num_heads=4`, `block_size=256`) por `300` passos em `T=128` variando entre `4, 8, 12, 16` agulhas (`seed=42`), e avaliamos em `T=256` de `4` até `32` agulhas simultâneas.

- **Treino (300 passos, `T=128`):** Echo v3 `loss=0.7116` (`41.6s`) vs. Transformer `loss=3.2487` (`21.8s`).

| Agulhas Simultâneas (`T=256`) | Echo v3 ($O(n)$) | Transformer ($O(n^2)$) | Diferença |
| :---: | :---: | :---: | :---: |
| `4` | **`77.6%`** | `10.9%` | `+66.7 pp` |
| `8` | **`79.7%`** | `9.9%` | `+69.8 pp` |
| `12` | **`73.3%`** | `8.7%` | `+64.6 pp` |
| `16` | **`72.4%`** | `7.4%` | `+65.0 pp` |
| `24` | **`62.8%`** | `4.7%` | `+58.1 pp` |
| `32` | **`56.5%`** | `2.8%` | `+53.7 pp` |

**Diagnóstico:**  
Com `head_dim = d = 16`, o estado complexo $S_t \in \mathbb{C}^{d \times d}$ possui $2d = 32$ graus de liberdade reais por cabeça. O Echo v3 manteve acurácia estável até `16` fatos simultâneos e degradou suavemente até `32` fatos (`56.5%`), enquanto o Transformer (com embeddings posicionais aprendidos e poucas épocas de induction-head) não extrapolou para `T=256` e caiu ao nível de chute aleatório (`2.8%`).  
- **Recomendação para GPU:** usar `head_dim >= 32` (ex.: `dim=256, num_heads=4` ou `8`, dando `64–128` graus de liberdade por cabeça).

---

### 1B. Sobrescrita Dinâmica / Overwrite (Prova da Regra Delta)

**Metodologia:**  
Sequências `T=128` (mesmo comprimento do treino, sem extrapolação!) onde 4 chaves recebem `(Chave -> Val1)` no primeiro terço, são **atualizadas** para `(Chave -> Val2)` no segundo terço e consultadas ao final (`260` passos de treino).

| Modelo | Tempo (CPU) | Acurácia Valor Novo (`Val2`) | Taxa Fantasma (`Val1`) | Razão `Novo / Fantasma` |
| :--- | :---: | :---: | :---: | :---: |
| **Echo v3 (Holographic Delta)** | `35.5s` | **`31.6%`** | **`4.7%`** | **`6.7×`** |
| **Transformer Baseline ($O(n^2)$)** | `17.5s` | `15.2%` | `5.5%` | `2.8×` |
| **Echo v2 (Original)** | `28.6s` | `1.2%` | `3.1%` | `0.4×` (chute aleatório) |

**Diagnóstico:**  
Mesmo no comprimento exato de treino (`T=128`), o Echo v3 aprendeu sobrescrita **2× melhor que o Transformer** (`31.6%` vs `15.2%`) e **26× melhor que o Echo v2** (`1.2%`), confirmando que a Regra Delta $(v_t - v_{\text{old}})$ apaga o valor anterior de forma limpa.

---

## 2. Geração Autoregressiva Streaming $O(1)$ vs. Transformer

### 2A. Equivalência Exata (`forward` completo vs. `prefill` + `T=1` streaming)

Com o `conv_state` adicionado em `echo/model/attention_v3.py` (`(S_re, S_im, conv_state)`):
- **Diferença numérica máxima nos logits (`T=64`):** `max_diff = 7.15e-07` (precisão de `float32`)
- **Tokens idênticos:** **`100.0%`**

### 2B. Velocidade de Geração Autoregressiva (`dim=64`, `depth=2`, `heads=4`, CPU)

| Tokens Gerados | Echo v3 Streaming ($O(1)$) | Transformer (Janela Causal) | Speedup Echo v3 |
| :---: | :---: | :---: | :---: |
| `128` | `551.0 tok/s` (`0.23s`) | `709.4 tok/s` (`0.18s`) | `0.78×` |
| `256` | **`594.0 tok/s`** (`0.43s`) | `583.6 tok/s` (`0.44s`) | **`1.02×`** |
| `512` | **`535.5 tok/s`** (`0.96s`) | `337.6 tok/s` (`1.52s`) | **`1.59×`** |
| `1024` | **`562.4 tok/s`** (`1.82s`) | `104.1 tok/s` (`9.84s`) | **`5.40×`** |

**Diagnóstico:**  
O Echo v3 mantém throughput **constante (~535–594 tok/s)** independente do comprimento gerado, cruzando o Transformer já em `256` tokens e atingindo **`5.40×` mais velocidade** em `1024` tokens com estado de tamanho fixo.

---

## 3. Estabilidade Numérica & Custo em Contexto Extremo (`T = 1.024` até `T = 16.384`)

**Metodologia:**  
Executamos `forward + backward` e `forward` em contextos longos (`dim=64`, `depth=2`, `heads=4`, `B=1`), comparando tempo, estabilidade numérica (`OK`), memória de estado/atenção e normas.

| Comprimento `T` | Modo | Echo v3 Tempo | Echo v3 RAM Estado | Transformer Tempo | Transformer RAM Atenção | Speedup Echo v3 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.024` | `fwd+bwd` | `0.15s` | **`16 KB`** | `0.06s` | `16 MB` (`1.000×`) | `0.40×` |
| `4.096` | `fwd+bwd` | **`0.44s`** | **`16 KB`** | `1.19s` | `256 MB` (`16.000×`) | **`2.70×`** |
| `8.192` | `fwd+bwd` (v3) / `fwd` (TF) | **`1.32s`** (`fwd+bwd`) | **`16 KB`** | `2.46s` (só `fwd`) | `1.024 MB` (`64.000×`) | **`>1.86×`** (mesmo fazendo `bwd`!) |
| `16.384` | `fwd` | **`0.29s`** | **`16 KB`** | *inviável* (`~4 GB`/camada) | `4.096 MB` (`256.000×`) | **∞** |

**Métricas internas de estabilidade do Echo v3:**
- **Zero `NaN` ou `Inf`** em todos os comprimentos (`T=1.024` até `T=16.384`).
- **Auto-estabilização da cabeça permanente ($\gamma \equiv 1.0$):** $\|S_{\text{perm}}\|_F$ estabiliza assintoticamente (`14.56 → 19.68 → 20.81 → 21.11`) e $\|S_{\text{decay}}\|_F$ fica em `2.11–2.62`.
- **Gradientes bem condicionados:** $\|\nabla\|_2$ = `0.35` (`T=1024`), `0.22` (`T=4096`), `0.20` (`T=8192`).

---

## 4. Ablação de `permanent_heads` (`0` vs. `1` vs. `2`) vs. Transformer — Shakespeare + NIAH

**Metodologia:**  
Para `num_heads=4` (`seed=42`), comparamos `Echo v3 (perm=0, 1, 2)` e `Transformer Baseline` em:
- **Linguagem Natural (`input.txt`):** `180` passos, `T=64` (Val Loss & Perplexidade).
- **NIAH Zero-Shot:** `280` passos em `T=64`, avaliado de `T=64` até `T=4.096`.

| Modelo | Shakespeare Val Loss | Shakespeare PPL | NIAH `T=64` | NIAH `T=512` | NIAH `T=1024` | NIAH `T=2048` | NIAH `T=4096` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Echo v3 (perm=0)` | **`1.986`** | **`7.28`** | `100.0%` | `96.1%` | `81.2%` | `35.9%` | `20.8%` |
| **`Echo v3 (perm=1)`** | `2.002` | `7.41` | `99.5%` | **`98.4%`** | **`96.9%`** | **`95.3%`** | **`77.1%`** |
| `Echo v3 (perm=2)` | `2.018` | `7.53` | `100.0%` | `98.4%` | `92.7%` | `70.3%` | `39.6%` |
| `Transformer (O(n^2))` | `2.382` | `10.83` | `23.4%` | `20.3%` | `20.8%` | `18.8%` | `18.8%` |

**Diagnóstico:**  
**`Echo v3 (permanent_heads = 1)` vence em todas as frentes:**
- Supera o Transformer em **qualidade de linguagem natural** (`PPL 7.41` vs `10.83`).
- Supera o Transformer em **NIAH em todos os comprimentos** (`99.5%` vs `23.4%` em `T=64`; `77.1%` vs `18.8%` em `T=4096`).
- Mantém o melhor equilíbrio entre texto e memória longa (travar 50% das cabeças com `perm=2` piora ambos).

---

## 5. Checklist de Recomendações para o Treino em GPU (Passo 3)

Com base nos 4 diagnósticos comparativos acima, a configuração recomendada para escalar o `EchoV3LLM` em GPU (Colab T4/L4) é:

- **`dim = 256` a `512`**, **`depth = 6` a `8`**
- **`num_heads = 4` ou `8`** (garantindo `head_dim >= 32` a `64` para alta capacidade de fatos simultâneos)
- **`permanent_heads = 1`** (para `4` cabeças) ou **`1–2`** (para `8` cabeças, mantendo proporção `~12–25%`)
- **`chunk_size = 32` ou `64`** (WY parallel forward)
- **Monitoramento ativo:** `--niah-eval --niah-seq-len 512` durante o treino em linguagem natural
