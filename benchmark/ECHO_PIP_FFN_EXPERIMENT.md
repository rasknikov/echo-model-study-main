# Experimento Controlado: PIP-FFN (100% Echo Ondulatório) vs. SwiGLU vs. GELU

> **Módulo isolado:** [`echo/model/pip_ffn.py`](../echo/model/pip_ffn.py)  
> **Script reprodutível:** [`benchmark/exp_pip_ffn.py`](exp_pip_ffn.py)  
> **Contexto:** Resgatando o neurônio original **PIP / G-PIP (Phase Interference Perceptron)** do histórico do projeto (`perceptron-xor`), testamos substituir o FFN clássico (MLP / perceptron) do **Echo v3** por uma FFN baseada em **interferência de fase complexa** ($|\Psi(x)|^2 = \text{re}^2 + \text{im}^2$), criando um bloco **100% ondulatório/holográfico**.

---

## 1. Formulação das Variantes Testadas (Todas Param-Matched ~`123K` params)

Todas rodaram dentro do mesmo backbone (`EchoV3HolographicDeltaAttention`, `dim=64`, `depth=2`, `num_heads=4`, `permanent_heads=1`, `EchoRMSNorm`, `seed=42`, mesmos batches):

1. **`GELU` (Clássico):** `W_out(GELU(W_in(x)))` (`4×` expansão).
2. **`SwiGLU` (Campeão v3+):** `W_down(SiLU(W_gate(x)) * W_up(x))` (`8/3×` expansão).
3. **`PIP-Energy`:** $\Psi(x) = W_{\text{re}} x + i W_{\text{im}} x$, $h = \log(1 + |\Psi(x)|^2) - \tau$, $y = W_{\text{out}} h$.
4. **`PIP-Modulus`:** $h = \operatorname{SiLU}(\sqrt{|\Psi(x)|^2 + \epsilon} - \tau)$, $y = W_{\text{out}} h$.
5. **`PIP-PhasePure` (Zero pesos de magnitude na expansão!):** pesos puramente de fase $\theta \in [0, 2\pi]$ ($W_{\text{re}} = \cos\theta$, $W_{\text{im}} = \sin\theta$, igual ao `PIPLayer` original!), $h = \operatorname{SiLU}(|\Psi(x)| - \tau)$, $y = W_{\text{out}} h$.

---

## 2. Resultados Empíricos (CPU)

### Teste 1 — Linguagem Natural Real (`input.txt` / Shakespeare, `250` passos, `T=64`)

| FFN | Parâmetros | Tempo (CPU) | Val Loss | **Perplexidade (`PPL`)** | Observação |
| :--- | :---: | :---: | :---: | :---: | :--- |
| 🏆 **SwiGLU (Campeão v3+)** | `123,408` | `25.5s` | **`1.946`** | **`7.00`** | Melhor em texto |
| 🥈 **`PIP-Energy` ($\log(1 + |\Psi|^2) - \tau$)** | `123,760` | **`25.3s`** | **`1.984`** | **`7.27`** | **Superou o GELU clássico!** |
| **GELU (Clássico)** | `121,360` | `26.6s` | `2.004` | `7.42` | Superado pelo `PIP-Energy` |
| **`PIP-Modulus` ($\operatorname{SiLU}(|\Psi| - \tau)$)** | `123,760` | `27.2s` | `2.023` | `7.56` | Empatou com SwiGLU no NIAH `2048` |
| **`PIP-PhasePure` (apenas fases $\theta$)** | `121,872` | **`25.3s`** | `2.064` | `7.88` | Funciona sem nenhum peso linear de magnitude! |

### Teste 2 — NIAH Zero-Shot (`T=64 → T=512 → T=2048`, `250` passos)

| FFN | Tempo (CPU) | `T = 64` (`1×`) | `T = 512` (`8×`) | **`T = 2.048` (`32×`)** |
| :--- | :---: | :---: | :---: | :---: |
| 🏆 **SwiGLU (Campeão v3+)** | `27.1s` | **`98.4%`** | **`99.2%`** | **`95.3%`** |
| 🏆 **`PIP-Modulus` ($\operatorname{SiLU}(|\Psi| - \tau)$)** | `31.5s` | `95.8%` | `98.4%` | **`95.3%`** *(empate exato em `32×`!)* |
| **`PIP-Energy` ($\log(1 + |\Psi|^2) - \tau$)** | `27.1s` | `96.4%` | `95.3%` | `87.5%` |
| **`PIP-PhasePure` (apenas fases $\theta$)** | `27.1s` | `84.4%` | `86.7%` | `56.2%` |

---

## 3. Análise & Veredito Científico

1. **Prova de conceito validada:** Um modelo **100% ondulatório/Echo** (sem perceptron clássico na atenção nem na FFN) funciona de verdade em linguagem natural e memória longa:
   - **`PIP-Energy` superou a FFN GELU clássica** em Shakespeare (`PPL 7.27` vs `7.42`, mais rápido em CPU).
   - **`PIP-Modulus` empatou com o SwiGLU em `95.3%`** na extrapolação NIAH `32×` (`T = 2.048`).
   - Até o **`PIP-PhasePure`** (sem nenhum peso de amplitude na camada de entrada, apenas ângulos $\theta$) bateu `PPL 7.88` (melhor que o Echo v2 `8.96` e o Transformer `10.77`!).
2. **Por que o SwiGLU ainda venceu em texto (`7.00` vs `7.27`)?**
   - Porque $|\Psi(x)|^2 = \text{re}^2 + \text{im}^2$ descarta o **sinal/fase relativa** entre `re` e `im` (é sempre $\ge 0$), enquanto o SwiGLU (`silu(a) * b`) preserva sinal positivo e negativo no produto multiplicativo.
3. **Decisão:** Manter **SwiGLU** como FFN padrão de produção no Echo v3+/v4, e preservar `echo/model/pip_ffn.py` como experimento documentado e base para futuras pesquisas em redes 100% complexas/ondulatórias (ex.: interferência com fase preservada `re * im` ou `cos(phi) * |Psi|`).
