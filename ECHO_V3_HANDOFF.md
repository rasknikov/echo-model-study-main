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

## 5. Gargalo Atual e Próximos Passos (Roadmap)

O único gargalo restante do Echo v3 é **velocidade de treino** (`66.9s` vs `4.9s` do Transformer no Teste 2), porque o `forward()` atual em `echo/model/attention_v3.py` executa a recorrência Delta em um loop Python sequencial `for t in range(T):`.

### Passo 1 (Prioridade Máxima): Implementar Chunkwise Parallel Forward (Representação WY)
- **Objetivo:** Substituir o loop token-a-token no treino por blocos paralelos de tamanho `C = 32` ou `64` (como em *Gated DeltaNet* / *DeltaNet WY representation*).
- **Como funciona:**
  - Dentro de cada chunk de tamanho `C`, as atualizações Delta são combinadas em operações matriciais paralelas (`matmul` em tensor `(B, H, num_chunks, C, C)`).
  - Entre chunks, apenas o estado de fronteira $S_{\text{chunk}}$ é propagado sequencialmente (`T / C` passos em vez de `T` passos).
- **Ganho esperado:** **10× a 20× mais rápido no treino** em CPU e GPU, preservando **100% da equivalência matemática** e mantendo o caminho recorrente $O(1)$ para inferência streaming (`return_state=True`).
- **Validação obrigatória:** Teste unitário garantindo `torch.allclose(out_recurrent, out_chunkwise, atol=1e-4)` antes de treinar.

### Passo 2: Integrar no Pipeline Principal e Benchmarks de Stress
- Conectar `EchoV3LLM` ao loop oficial (`echo/training/loop.py`) e ao benchmark de stress (`benchmark/echo_vs_transformer_stress.py`).
- Adicionar avaliação periódica de NIAH durante o treino de linguagem natural (para monitorar se o modelo mantém memória de longo prazo enquanto aprende texto).

### Passo 3: Treino Completo em GPU (ex.: Google Colab T4 / L4)
- Com o Chunkwise Parallel pronto, escalar o `EchoV3LLM` (`d_model=256–512`, `n_layers=6–8`, `permanent_heads=1 ou 2`) em dataset maior (Shakespeare completo, TinyStories ou OpenWebText-subset) e medir:
  - Curva de Val Loss / Perplexidade vs. Transformer em múltiplos comprimentos de contexto (`T=512, 2048, 8192`).
  - Uso real de VRAM e tokens/s na geração autoregressiva longa.

---

## 6. Comandos Rápidos para Retomar

```powershell
# Reexecutar a validação completa do Echo v3 (NIAH 4096 + input.txt)
python -u benchmark/validate_echo_v3.py
```
