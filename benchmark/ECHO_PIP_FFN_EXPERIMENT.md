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

## 3. Rodada 2 — Removendo a Elevação ao Quadrado (Interferência de Fase com Sinal `+/-`)

Testando a hipótese de remover `re² + im²` para preservar interferência construtiva (`+`) e destrutiva (`-`) diretamente na fase (mesmos `250` passos, `input.txt`, `seed=42`, ~`123.7K` params):

| FFN | Equação | Parâmetros | Tempo (CPU) | Val Loss | **Perplexidade (`PPL`)** | vs. SwiGLU (`7.00`) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 🏆 **`PIP-SiLUCos`** | **$\operatorname{SiLU}(\text{re}) \cdot \cos(\text{im} - \tau)$** | `123,760` | `26.3s` | **`1.941`** | **`6.97`** | **Superou o SwiGLU!** ✅ |
| 🥈 **`PIP-SinMod`** | **$\text{re} \cdot \sin(\text{im} - \tau)$** *(100% onda pura!)* | `123,760` | `25.9s` | **`1.944`** | **`6.99`** | **Superou o SwiGLU!** ✅ |
| 🥉 **SwiGLU (Campeão v3+)** | $\operatorname{SiLU}(W_g x) \cdot (W_u x)$ | `123,408` | `25.5s` | `1.946` | `7.00` | Referência |
| **`PIP-Cross`** | $\text{re} \cdot \text{im}$ | `123,760` | `28.9s` | `1.952` | `7.05` | Quase empatou |
| **`PIP-CosMod`** | $\text{re} \cdot \cos(\text{im} - \tau)$ | `123,760` | **`25.2s`** | `1.962` | `7.12` | Muito melhor que Energy (`7.27`) |

---

## 4. Análise & Veredito Científico

1. **A hipótese de tirar o quadrado foi um acerto em cheio:**
   - **Todas as 4 variantes sem elevação ao quadrado** (`6.97`, `6.99`, `7.05`, `7.12`) superaram `PIP-Energy` com quadrado (`7.27`) e `GELU` (`7.42`).
   - **`PIP-SinMod` ($\text{re} \cdot \sin(\text{im} - \tau)$ → `PPL 6.99`)** e **`PIP-SiLUCos` ($\operatorname{SiLU}(\text{re}) \cdot \cos(\text{im} - \tau)$ → `PPL 6.97`)** **superaram o próprio SwiGLU (`7.00`)** com o mesmo orçamento de parâmetros e mesma velocidade!
   - **Por que `sin(im - tau)` venceu `cos(im - tau)`?** Em torno da inicialização (`im ≈ 0`), $\sin(z) \approx z$ tem derivada máxima ($1$) desde o passo 0, enquanto $\cos(z) \approx 1 - z^2/2$ tem derivada $0$ em $z=0$.
2. **Próximo passo natural:** validar **`PIP-SinMod` / `PIP-SiLUCos`** em escala maior na GPU T4 (TinyStories, 31.7M params) dentro do **Echo v3+**, podendo tornar o Echo **100% ondulatório (atenção + FFN) e ainda melhor que SwiGLU**!
