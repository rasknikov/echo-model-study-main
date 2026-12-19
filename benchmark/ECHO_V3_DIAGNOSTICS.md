# Echo v3 — Diagnósticos Pré-Treino & Benchmarks

> **Script reprodutível:** [`benchmark/pretrain_diagnostics_v3.py`](pretrain_diagnostics_v3.py)  
> **Ambiente de execução:** CPU (`Python 3.14`, PyTorch, Echo v3 com Chunkwise Parallel WY `chunk_size=32` e `conv_state` streaming)  
> **Tempo total da bateria:** `239.0s`

Este documento registra a bateria de 4 diagnósticos executados antes do treino em larga escala (GPU/Colab) para validar capacidade de memória, sobrescrita pela Regra Delta, geração autoregressiva $O(1)$, estabilidade numérica em contextos extremos e escolha ótima de `permanent_heads`.

---

## 1. Capacidade / Saturação do Estado $S_t$ e Sobrescrita Dinâmica (Overwrite)

### 1A. Capacidade de Memória Simultânea (`4` a `32` agulhas)

**Metodologia:**  
Treinamos um `EchoV3LLM` pequeno (`dim=64`, `depth=2`, `num_heads=4`, `head_dim=16`, `permanent_heads=1`) por apenas `300` passos em `T=128` variando entre `4, 8, 12, 16` agulhas (`loss=0.7116`, `41.6s`), e avaliamos em `T=256` de `4` até `32` agulhas simultâneas (extrapolando 2× no número de fatos).

| Agulhas Simultâneas (`T=256`) | Acurácia Echo v3 | Observação |
| :---: | :---: | :--- |
| `4` | `77.6%` | Dentro da faixa de treino |
| `8` | **`79.7%`** | Pico de acurácia |
| `12` | `73.3%` | Estável |
| `16` | `72.4%` | Estável no limite do treino |
| `24` | `62.8%` | Extrapolação 1,5× em fatos — degradação suave |
| `32` | `56.5%` | Extrapolação 2× em fatos (fronteira teórica $2d = 32$) |

**Diagnóstico:**  
Com `head_dim = d = 16`, o estado complexo $S_t \in \mathbb{C}^{d \times d}$ possui $2d = 32$ graus de liberdade reais por cabeça. O modelo manteve acurácia estável até `16` fatos simultâneos e degradou suavemente (sem colapso) até `32` fatos.  
- **Recomendação para GPU:** usar `head_dim >= 32` (ex.: `dim=256, num_heads=4` ou `8`, dando `64–128` graus de liberdade por cabeça) para multiplicar a capacidade de fatos simultâneos.

---

### 1B. Sobrescrita Dinâmica / Overwrite (Prova da Regra Delta)

**Metodologia:**  
Sequências `T=128` onde 4 chaves recebem `(Chave -> Val1)` no primeiro terço, depois são **atualizadas** para `(Chave -> Val2)` no segundo terço e consultadas ao final. Medimos a acurácia no **Valor Novo (`Val2`)** versus a taxa de **"Fantasma" (`Val1`)** após `260` passos de treino.

| Modelo | Tempo (CPU) | Acurácia Valor Novo (`Val2`) | Taxa Fantasma (`Val1`) | Razão `Novo / Fantasma` |
| :--- | :---: | :---: | :---: | :---: |
| **Echo v3 (Holographic Delta)** | `35.5s` | **`31.6%`** | `4.7%` | **`6.7×`** |
| **Echo v2 (Original)** | `28.6s` | `1.2%` | `3.1%` | `0.4×` (chute aleatório `3.1%`) |

**Diagnóstico:**  
Enquanto o Echo v2 não consegue aprender sobrescrita (fica no nível de chute aleatório `1/32 = 3.1%`), o Echo v3 aprende a atualizar a memória com quase **7× mais preferência pelo valor novo do que pelo valor antigo**, confirmando empiricamente que o termo $(v_t - v_{\text{old}})$ da Regra Delta apaga o valor anterior em vez de somar ruído.

---

## 2. Geração Autoregressiva Streaming $O(1)$ vs. Transformer

### 2A. Equivalência Exata (`forward` completo vs. `prefill` + `T=1` streaming)

Durante a preparação deste teste, foi identificado e corrigido um detalhe importante em `echo/model/attention_v3.py`: a convolução causal local (`k=2`) precisava preservar o último token (`conv_state`) no estado retornado (`(S_re, S_im, conv_state)`). Com a correção aplicada:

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

## 3. Estabilidade Numérica em Contexto Extremo (`T = 1.024` até `T = 16.384`)

**Metodologia:**  
Executamos `forward + backward` até `T=8.192` e `forward` em `T=16.384` no `EchoV3LLM` (`dim=64`, `depth=2`, `heads=4`, `permanent_heads=1`), monitorando finitude (`NaN`/`Inf`), norma Frobenius do estado final da cabeça permanente ($\|S_{\text{perm}}\|_F$) vs. cabeças com decaimento ($\|S_{\text{decay}}\|_F$) e norma global dos gradientes ($\|\nabla\|_2$).

| Comprimento `T` | Modo | Estável (`OK`) | Tempo (CPU) | $\|S_{\text{perm}}\|_F$ ($\gamma=1$) | $\|S_{\text{decay}}\|_F$ ($\gamma<1$) | $\|\nabla\|_2$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1.024` | `fwd+bwd` | **`True`** | `0.15s` | `14.56` | `2.62` | `0.35` |
| `4.096` | `fwd+bwd` | **`True`** | `0.44s` | `19.68` | `2.35` | `0.22` |
| `8.192` | `fwd+bwd` | **`True`** | `1.32s` | `20.81` | `2.11` | `0.20` |
| `16.384` | `fwd` | **`True`** | `0.29s` | `21.11` | `2.59` | `n/a` |

**Diagnóstico:**  
- **Zero `NaN` ou `Inf`** em todos os comprimentos, inclusive com `backward` em `T=8.192`.
- **Auto-estabilização da Regra Delta:** mesmo na cabeça permanente ($\gamma \equiv 1.0$, sem decaimento exponencial), a norma $\|S_{\text{perm}}\|_F$ **não explode** — ela estabiliza assintoticamente em `~21` porque chaves unitárias ($\|k_t\|_2 = 1$) + atualização Delta atuam como projeção contrativa.
- Os gradientes permanecem perfeitamente bem condicionados (`0.35 → 0.22 → 0.20`).

---

## 4. Ablação de `permanent_heads` (`0` vs. `1` vs. `2`) — Shakespeare + NIAH

**Metodologia:**  
Para `num_heads=4`, comparamos `permanent_heads = 0, 1, 2` em duas tarefas independentes com mesma semente (`seed=42`):
- **Linguagem Natural (`input.txt`):** `180` passos, `T=64` (Val Loss & Perplexidade).
- **NIAH Zero-Shot:** `280` passos em `T=64`, avaliado de `T=64` até `T=4.096`.

| `permanent_heads` | Shakespeare Val Loss | Shakespeare PPL | NIAH `T=64` | NIAH `T=512` | NIAH `T=1024` | NIAH `T=2048` | NIAH `T=4096` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` (0%) | **`1.986`** | **`7.28`** | `100.0%` | `96.1%` | `81.2%` | `35.9%` | `20.8%` |
| **`1` (25%)** | `2.002` | `7.41` | `99.5%` | **`98.4%`** | **`96.9%`** | **`95.3%`** | **`77.1%`** |
| `2` (50%) | `2.018` | `7.53` | `100.0%` | `98.4%` | `92.7%` | `70.3%` | `39.6%` |

**Diagnóstico:**  
**`permanent_heads = 1` (25% das cabeças) é o ponto ótimo claro:**
- Mantém praticamente a mesma qualidade de texto (`PPL 7.41` vs `7.28`, diferença mínima de `0.13`) e ainda supera com folga o Echo v2 (`8.96`) e o Transformer (`10.77`).
- Entrega o melhor resultado em NIAH longo (`95.3%` em `T=2048`, `77.1%` em `T=4096`).
- Travar metade das cabeças (`permanent_heads = 2` em `4` cabeças) piora **tanto** o texto quanto o NIAH longo (`39.6%`), pois reduz a flexibilidade de contexto local/médio.

---

## 5. Checklist de Recomendações para o Treino em GPU (Passo 3)

Com base nos 4 diagnósticos acima, a configuração recomendada para escalar o `EchoV3LLM` em GPU (Colab T4/L4) é:

- **`dim = 256` a `512`**, **`depth = 6` a `8`**
- **`num_heads = 4` ou `8`** (garantindo `head_dim >= 32` a `64` para alta capacidade de fatos simultâneos)
- **`permanent_heads = 1`** (para `4` cabeças) ou **`1–2`** (para `8` cabeças, mantendo proporção `~12–25%`)
- **`chunk_size = 32` ou `64`** (WY parallel forward)
- **Monitoramento ativo:** `--niah-eval --niah-seq-len 512` durante o treino em linguagem natural
