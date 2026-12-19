# ECHO v3 — Handoff & Warm-Up Técnico

> **Propósito deste documento:** Dar contexto completo e imediato para continuar o desenvolvimento, aceleração e treinamento em larga escala do **Echo v3** no workspace `echo-model-study-main`, preservando intacta toda a base do **Echo v2**.

---

## 1. Diagnóstico: Por que o Echo v2 falhava no NIAH?

O `Echo v2` (`echo/model/attention.py`, `echo/model/echo_v2.py`) é $O(n)$ em tempo e $O(1)$ em memória na inferência, mas travava no benchmark **Needle in a Haystack (NIAH)** (`23.3%` em `T=64`, `20.6%` em `T=128`) por **três gargalos estruturais**:

1. **Decaimento fixo (não-seletivo):** `gammas = [0.5, 0.8, 0.95, 0.99]` apaga qualquer agulha em palheiros longos ($0.99^{500} = 0.0065$, $0.99^{2048} \approx 10^{-9}$).
2. **Estado vetorial `(H, d)` em vez de matriz associativa `(H, d, d)`:** Um vetor único de dimensão $d$ não consegue indexar pares `Chave -> Valor` sem sobreposição destrutiva.
3. **Soma aditiva sem apagamento seletivo:** Sem regra de correção (Delta Rule), chaves repetidas ou ruído do palheiro saturam e corrompem a memória antiga.

---

## 2. Arquitetura do Echo v3 (`EchoV3HolographicDeltaAttention`)

O **Echo v3** resolve os três gargalos mantendo complexidade **$O(n)$ em tempo** e **$O(1)$ em memória na inferência** (estado fixo de tamanho `(B, H, d, d)` complexo), sem modificar nenhum arquivo do Echo v2:

1. **Convolução Causal Curta (`k=2`, depthwise) em `k` e `q`:** Permite detectar padrões de 2 tokens consecutivos (como `[Chave] -> [Valor]`) antes de gravar ou consultar o estado.
2. **Estado Holográfico Complexo $S_t \in \mathbb{C}^{H \times d \times d}$ com Regra Delta Gated:**
   - Chaves e consultas são normalizadas na esfera unitária complexa ($\|k_t\|_2 = 1$, $\|q_t\|_2 = 1$) para evitar explosão numérica em contextos longos.
   - Em vez de somar $k_t v_t^\top$, o modelo lê o valor atualmente armazenado naquela chave ($v_{\text{old}} = S_{t-1} k_t^*$) e escreve apenas o erro (surpresa):
     $$S_t = \gamma_t S_{t-1} + \beta_t (v_t - \gamma_t v_{\text{old}}) k_t^\top$$
   - Isso permite sobrescrever memórias antigas com precisão e ignorar tokens irrelevantes do palheiro ($\beta_t \approx 0$).
3. **Selective Gating ($\gamma_t, \beta_t$) + Cabeças Permanentes (`permanent_heads=1`):**
   - Cada token decide o quanto reter ($\gamma_t \in (0, 1)$) e o quanto gravar ($\beta_t \in (0, 1)$).
   - Com `permanent_heads=1`, a primeira cabeça tem $\gamma_t \equiv 1.0$ travado (memória permanente sem decaimento exponencial), enquanto as demais cabeças mantêm $\gamma_t$ seletivo para contexto local/médio.

---

## 3. Arquivos Criados no Projeto

Nenhum arquivo original do `Echo v2` foi alterado. Os novos módulos adicionados são:

- `echo/model/attention_v3.py` — Implementação de `EchoV3HolographicDeltaAttention` (com `permanent_heads`, `conv_kernel=2`, e suporte a `return_state=True` para inferência streaming $O(1)$).
- `echo/model/echo_v3.py` — `EchoV3Block` (RMSNorm + Echo v3 Attention + SwiGLU FFN) e `EchoV3LLM` (drop-in replacement compatível com a interface do `EchoV2LLM`).
- `benchmark/validate_echo_v3.py` — Script reprodutível de validação em CPU cobrindo:
  - **Teste 1:** NIAH / MQAR Zero-Shot de `T=64` até `T=4096` (extrapolação `64×`).
  - **Teste 2:** Linguagem natural real em `input.txt` (Shakespeare), comparando `EchoV2LLM` vs. `EchoV3LLM` vs. `MiniTransformerLLM`.

> **Ambiente Python usado nos testes locais (CPU, sem GPU):**
> `C:\Users\wayne\AppData\Local\Python\pythoncore-3.14-64\python.exe`

---

## 4. Resultados Verificados (CPU)

### 4.1. Teste 0 — NIAH / MQAR Comparativo (`T=64` treino → `T=128` zero-shot, 300 passos)

| Modelo | Complexidade | Acurácia `T=64` (1×) | Acurácia `T=128` (2× zero-shot) |
| :--- | :---: | :---: | :---: |
| **Echo v2 (Original)** | $O(n)$ | `23.3%` | `20.6%` |
| **Transformer Baseline** | $O(n^2)$ | `25.1%` | `22.4%` |
| **Echo v3 (Holographic Delta)** | $O(n)$ | **`99.6%`** | **`99.9%`** |

### 4.2. Teste 1 — Contexto Gigante Zero-Shot até `T=4096` (treinado **apenas** em `T=64`)

Comparação do impacto de `permanent_heads=1` ($\gamma \equiv 1.0$ na cabeça 0):

| Comprimento do Contexto | Extrapolação | Echo v3 (`permanent_heads=0`) | Echo v3 (`permanent_heads=1`) | RAM Estado (Echo v3) | RAM Atenção (Transformer) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `T = 64` | `1×` | `89.5%` | **`100.0%`** | `16 KB` | `128 KB` |
| `T = 512` | `8×` | `91.4%` | **`100.0%`** | `16 KB` | `8 MB` |
| `T = 1024` | `16×` | `65.6%` | **`99.0%`** | `16 KB` | `32 MB` |
| `T = 2048` | `32×` | `32.3%` | **`93.8%`** | `16 KB` | `128 MB` |
| `T = 4096` | `64×` | `18.8%` | **`77.1%`** | **`16 KB`** | **`512 MB`** (`32.000×` maior) |

*Treino do Teste 1: 280 passos em `T=64` (`loss=0.0120`, `106.4s` em CPU). Inferência em `T=4096`: `2.58s` em CPU com estado fixo de `16 KB`.*

### 4.3. Teste 2 — Linguagem Natural Real (`input.txt`, Shakespeare, 150 passos em CPU)

| Modelo | Parâmetros | Tempo de Treino (CPU) | Val Loss | Perplexidade |
| :--- | :---: | :---: | :---: | :---: |
| **Echo v3 (Holographic Delta, $O(n)$)** | `126,545` | `66.9s` | **`2.015`** | **`7.50`** |
| **Echo v2 (Original, $O(n)$)** | `108,481` | `8.3s` | `2.193` | `8.96` |
| **Transformer Baseline ($O(n^2)$)** | `116,673` | `4.9s` | `2.377` | `10.77` |

**Conclusão empírica:** O **Echo v3** superou tanto o **Echo v2** quanto o **Transformer Baseline** em **qualidade de linguagem natural** (`PPL 7.50` vs `8.96` vs `10.77`) e resolveu o **NIAH até `T=4096`** com memória constante de `16 KB`.

---

## 5. Status do Roadmap & Próximos Passos

### Passo 1 (CONCLUÍDO ✅): Chunkwise Parallel Forward (Representação WY)
- Implementado em `echo/model/attention_v3.py` (`_forward_chunkwise`, `chunk_size=32`, via `torch.linalg.solve_triangular`) + `conv_state` para inferência streaming $O(1)$ bit-exata (`max_diff = 7.15e-07`).
- **Ganho verificado em CPU:** `106.4s → 22.7s` no NIAH (`4.7×`), `66.9s → 13.7s` no Shakespeare (`4.9×`), `2.58s → 0.62s` na inferência `T=4096` (`4.2×`), com equivalência numérica exata (`tests/test_echo_v3_chunkwise.py`).

### Passo 2 (CONCLUÍDO ✅): Pipeline Principal, Stress Benchmark e Diagnósticos Pré-Treino
- Integrado em `echo/config.py`, `echo/training/loop.py`, `scripts/train_echo.py` (`--model-version v3`, `--permanent-heads`, `--chunk-size`, `--niah-eval`) e `benchmark/echo_vs_transformer_stress.py` (`--mode v3` / `--mode all_v3`), preservando o Echo v2 intacto (`tests/test_echo_v3_integration.py`).
- Bateria completa de diagnósticos pré-treino (Capacidade, Overwrite, Streaming $O(1)$, Estabilidade até `T=16.384` e Ablação `permanent_heads`) documentada em `benchmark/ECHO_V3_DIAGNOSTICS.md` (`benchmark/pretrain_diagnostics_v3.py`).

### Passo 3 (CONCLUÍDO ✅): Treino Completo em GPU (Google Colab T4, TinyStories, ~31.5M params)
- Executado em `scripts/train_colab_t4_tinystories.py` e `notebooks/echo_v3_colab_t4.ipynb` (param-matched: **Echo v3 `31.75M`** vs. **Transformer `31.43M`**, `32.8M` tokens, GPT-2 BPE 50K, `fp16` AMP com WY em `fp32`).
- **Resultado TinyStories (`T=512`):** Echo v3 venceu o Transformer em todos os checkpoints — **`Val Loss = 1.966` (`PPL = 7.14`)** vs. **`Val Loss = 2.110` (`PPL = 8.25`)** do Transformer (**`-13.5%` PPL**).
- **Stress Benchmark T4 (`T=4096`, 6 camadas):** Echo v3 usou **metade da VRAM** (`4.12 GB` vs. `8.21 GB`; `4.22×` menos na atenção isolada) e foi **`10.6×` mais rápido que o Echo v2** (`1.15s` vs. `12.22s`).
- Relatório completo e gráfico em `benchmark/ECHO_V3_GPU_T4_RESULTS.md` (`benchmark/colab_t4_curves.png`).

### Passo 4 (PRÓXIMO — Opcional): Kernel Triton/CUDA Fundido & Contexto Longo (`T=2048–8192`)
- Fundir o WY chunkwise em Triton (ou `torch.compile`) para eliminar o overhead de ativações em `T=512` e escalar o treino para `T=2048–4096` em GPU.

---

## 6. Comandos Rápidos para Retomar

```powershell
# Reexecutar a validação completa do Echo v3 (NIAH 4096 + input.txt)
python -u benchmark/validate_echo_v3.py

# Reexecutar a bateria de diagnósticos pré-treino
python -u benchmark/pretrain_diagnostics_v3.py

# Treinar Echo v3 no pipeline principal com monitoramento periódico de NIAH
python scripts/train_echo.py --model-version v3 --permanent-heads 1 --chunk-size 32 --niah-eval --niah-seq-len 256
```
