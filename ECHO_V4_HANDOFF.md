# ECHO v4 — Handoff & Roadmap Técnico

> **Contexto:** O **Echo v3+** (`Holographic Gated Delta Attention + RMSNorm + SwiGLU + Chunkwise WY + Windowed Chunk Streaming`) já superou o **Modern Transformer estilo Llama (`RoPE + FlashAttention/SDPA + RMSNorm + SwiGLU`)** em qualidade (`PPL 6.91` vs `7.14` em `T=512`), extrapolação zero-shot `8×` (`PPL 6.06` vs `29.85` em `T=4096`), velocidade de treino em `T=512` (`25.3k` vs `23.6k tok/s`) e VRAM em contexto longo (`106.9 MB` vs `215.8 MB` na atenção em `T=16.384`).
>
> O objetivo do **Echo v4** é consolidar uma arquitetura de produção de próxima geração, preservando intactos todos os módulos do **Echo v2** e **Echo v3**.

---

## 1. Pilares Arquiteturais do Echo v4

### Pilar 1: Kernel Triton 100% Fundido (VRAM $O(1)$ + Velocidade Máxima sem Trade-off)
- **Estado atual (Echo v3 Turbo):** o loop inter-chunk (`for n in range(N):`) já foi movido para Triton (`echo/model/triton_delta.py`), mantendo o estado $S$ na SRAM da GPU e eliminando o *unroll* do `torch.compile`.
- **Evolução no Echo v4:** fundir também a preparação intra-chunk (normalização L2 complexa, `log_g`, `cumsum`, `decay_A`, `solve_triangular` via algoritmo recursivo em blocos na SRAM — estilo *FlashLinearAttention* / *Gated DeltaNet*) para não materializar nenhum tensor `(B, H, N, C, C)` na VRAM global.
- **Meta:** velocidade igual ou superior ao FlashAttention/SDPA já em `T = 2048–4096` com VRAM da atenção `< 80 MB` até `T = 32.768`.

### Pilar 2: Atenção Enxuta com GQA Complexo (`893K → ~590K` params/camada)
- **Problema no Echo v3:** a atenção usa 6 projeções lineares completas (`proj_k_re`, `proj_k_im`, `proj_q_re`, `proj_q_im`, `proj_v`, `out_proj` = $6d^2$ params) contra $4d^2$ do Transformer.
- **Solução no Echo v4:**
  - Aplicar **Grouped-Query Attention (GQA)** nas chaves complexas (`num_kv_heads = num_heads // 2` ou `num_heads // 3`), compartilhando `(k_re, k_im)` entre grupos de cabeças de consulta — igual ao Llama 3.
  - Alternativa complementar: fundir `q_re/q_im` e `k_re/k_im` em projeções únicas (`nn.Linear(dim, 2 * dim)`) para reduzir lançamentos de kernel e cortar ~30% dos parâmetros e ativações da atenção.

### Pilar 3: Refinamentos de Qualidade (`Output Gate` + `conv_kernel=4` + Híbrido Opcional)
- **Output Gate Multiplicativo:** aplicar `y = y * F.silu(self.proj_o_gate(x))` antes de `out_proj` (padrão Mamba2 / Gated DeltaNet), melhorando controle de fluxo e `PPL`.
- **Convolução Causal Local `k=4`:** expandir `conv_kernel` de `2` para `4` (com `conv_state` de 3 tokens no streaming $O(1)$) para capturar n-gramas locais mais ricos.
- **Modo Híbrido Opcional (`hybrid_attn_every=6`):** suportar intercalar 1 camada de `ModernCausalSelfAttention` (FlashAttention + Sliding Window / RoPE) a cada `5–6` camadas Echo v4 (padrão Jamba / MiniMax-01 / Qwen3-Next) para combinar memória infinita $O(1)$ com cópia literal cirúrgica.

### Pilar 4: Escala em Documentos Longos Reais (`T = 2.048 → 8.192`)
- **Dataset:** migrar de `TinyStories` (histórias curtas de ~300 tokens) para documentos longos reais (**FineWeb-Edu**, **PG-19** ou **WikiText-103**), onde a cabeça permanente ($\gamma \equiv 1.0$) e a extrapolação $O(n)$ brilham ainda mais.
- **Benchmark obrigatório:** sempre comparar param-matched contra `ModernTransformerLM` (`RoPE + FlashAttention/SDPA + RMSNorm + SwiGLU`) em:
  1. `Val Loss / PPL` em `T = 2048, 4096, 8192`
  2. `Peak VRAM` (treino e inferência com `batch_size = 16–32` — KV-Cache vs. estado $O(1)$)
  3. `Tokens/s` (treino e geração autoregressiva longa)
  4. `NIAH` multi-agulha em documentos reais longos.

---

## 2. Resultado da Ablação v4-alpha (GQA `6 → 3` + `conv=4` + `o_gate`, T4 TinyStories)

| Modelo | Parâmetros | Best Val (`T=512`) | PPL (`T=512`) | Extrapolação `T=4096` (`8×`) | Atenção VRAM (`T=16K`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 🏆 **Echo v3+** (`6` chaves independentes, `RMSNorm+SwiGLU`) | `31.74M` | **`1.933`** | **`6.91`** | **`PPL 6.06`** (`1.802`) | `109.7 MB` |
| **Echo v4-alpha** (`GQA 3` chaves, `conv=4`, `o_gate`) | `31.29M` | `1.970` | `7.17` | `PPL 6.16` (`1.818`) | **`96.4 MB`** |
| **Modern Transformer** (`RoPE+SDPA+RMSNorm+SwiGLU`) | `31.20M` | `1.965` | `7.14` | `PPL 29.85` (`3.396`) | `203.8 MB` |

![Echo v4 vs Echo v3+ vs Modern Transformer](benchmark/colab_t4_v4_comparison.png)

**Lição empírica registrada:**
- Compartilhar chaves complexas (`GQA 6 → 3`) economizou `12%` de VRAM na atenção (`96.4 MB` em `T=16K`, `2.1×` menos que o FlashAttention), **mas custou `+0.26` de PPL (`6.91 → 7.17`)**, porque na Regra Delta cada cabeça precisa de sua própria chave `k_t` para escrever/apagar sua matriz $S_t$ sem interferência.
- **Kernel Triton WY Prep + Inversão na SRAM (`triton_wy_prep.py`):** validado em `1.97e-06` (`fp32`) e `1.22e-04` (`fp16`), baixou a VRAM da atenção em `T=16.384` para **`90.7 MB`** (`window_chunks=8`, `2.25×` menos que FlashAttention `203.8 MB`) e dobrou a velocidade do bloco em `T=16.384` (`3.28s → 1.68s`, `9.8k tok/s` constantes com `window_chunks=32`, sem `torch.compile`).
- **Comparativo Sincero v3+ vs. v4:**
  - **Qualidade (`PPL` e Extrapolação):** 🏆 **Echo v3+** (`PPL 6.91` em `512` e `6.06` em `4096` vs. `7.17` e `6.16` do v4 com GQA).
  - **Velocidade de treino em `T=512`:** 🏆 **Echo v3+ com `--compile`** (`25.3k tok/s` e `5.99 GB` VRAM vs. `10.3k tok/s` e `6.14 GB` do v4 sem compile).
  - **Eficiência de Kernel & VRAM em `T=16.384` (eager):** 🏆 **Echo v4 Full Triton** (`90.7 MB` na atenção e `1.68s` no bloco com `w=32` vs. `109.7 MB` e `3.38s` do v3 Turbo).
  - **Decisão para v4-beta:** combinar **chaves independentes do v3+** (sem GQA) com o **kernel Triton WY Prep do v4** + testar $\beta_t \in (0, 2)$ (Householder) e/ou modo híbrido `5 Echo + 1 Sliding-Window`.

---

## 3. Arquivos de Referência do Echo v3 / v3 Turbo (Base Intacta)

- `echo/model/attention_v3.py` — Atenção Echo v3 (Chunkwise WY + Windowed Streaming + integração Triton).
- `echo/model/triton_delta.py` — Kernel Triton fundido para recorrência inter-chunk WY (Echo v3 Turbo).
- `echo/model/echo_v3.py` — `EchoV3Block` e `EchoV3LLM` (com `modern_ffn=True` para `RMSNorm + SwiGLU`).
- `benchmark/ECHO_V3_GPU_T4_RESULTS.md` — Todos os resultados verificados na Tesla T4 (4-way + Duelo de Campeões `PPL 6.06` vs `29.85`).
- `benchmark/ECHO_V3_DIAGNOSTICS.md` — Diagnósticos pré-treino (Capacidade, Overwrite, Streaming, Estabilidade `16K`, Ablação `permanent_heads`).
