# Hands-On Plan: Transformer Baseline Modular

Este guia e o roteiro paralelo ao `HANDS_ON_PLAN.md`.

Use referencias como:

- "A respeito da TB-Fase 01, vamos criar a estrutura do Transformer baseline."
- "Na TB-Fase 04, quero entender a causal self-attention linha por linha."
- "Vamos comparar a TB-Fase 07 com o EchoV2LLM."
- "Quero preparar o baseline para benchmark na TB-Fase 12."

O objetivo e criar um Transformer baseline modular, em pe de igualdade com o ECHO v2, para que futuramente os benchmarks comparem arquiteturas diferentes sob as mesmas condicoes.

---

## 0. Por Que Construir Um Transformer Baseline

O ECHO v2 ja esta modularizado em pecas:

```text
data -> vocab -> batch -> model -> training -> metrics -> checkpoint
```

O Transformer baseline deve seguir a mesma disciplina:

```text
data -> vocab -> batch -> transformer model -> same training loop -> same metrics -> same checkpoint
```

Isso importa porque benchmark justo exige:

- mesmo dataset;
- mesmo vocabulario;
- mesmo `block_size`;
- mesmo `batch_size`;
- mesmo otimizador;
- mesmo criterio de loss;
- mesma forma de contar parametros;
- mesmo protocolo de treino;
- mesma medicao de memoria e tokens/s.

Se os modelos tiverem interfaces diferentes, a comparacao fica suja. Por isso o Transformer baseline deve expor o mesmo contrato do ECHO:

```python
logits = model(idx)
```

Entrada:

```text
(batch_size, block_size)
```

Saida:

```text
(batch_size, block_size, vocab_size)
```

---

## 1. Referencias

Referencia modular ja existente:

```text
echo/
  data/
  model/
  training/
  utils/
```

Referencia conceitual do script original:

```text
archive-to-study/echo_v2_final.py
```

O Transformer baseline nao vem pronto no script original. Ele sera construido como baseline classico para comparar contra o ECHO.

Arquitetura de referencia:

```text
Token Embedding
Position Embedding
TransformerBlock x depth
Final LayerNorm
Language Modeling Head
```

Cada bloco Transformer:

```text
LayerNorm
Causal Self-Attention
Residual Connection
LayerNorm
Feed-Forward Network
Residual Connection
```

---

## 2. Estrutura Modular Recomendada

O Transformer baseline deve ficar fora do pacote `echo/`.

Motivo: `echo/` representa uma arquitetura especifica. Se colocarmos o Transformer dentro dele, o projeto fica semanticamente confuso e o baseline parece uma subparte do ECHO. Para benchmark, os modelos devem ficar como pacotes irmaos.

Estrutura alvo:

```text
echo-model-study/
  echo/
    data/
      shakespeare.py
      vocab.py
      batch.py

    model/
      attention.py
      block.py
      echo_v2.py
      sizing.py

    training/
      loop.py
      losses.py
      checkpoint.py

    utils/
      metrics.py
      memory.py
      logging.py

  transformer_baseline/
    __init__.py
    config.py

    data/
      __init__.py
      shakespeare.py
      vocab.py
      batch.py

    model/
      __init__.py
      attention.py
      block.py
      transformer_lm.py
      sizing.py

    training/
      __init__.py
      losses.py
      loop.py
      checkpoint.py

    utils/
      __init__.py
      metrics.py
      memory.py
      logging.py

  scripts/
    train_echo.py
    train_transformer_baseline.py
    smoke_test.py

  tests/
    test_data.py
    test_models_shapes.py
    test_transformer_shapes.py

  HANDS_ON_PLAN.md
  TRANSFORMER_BASELINE_HANDS_ON.md
```

Observacao importante:

```text
transformer-baseline
```

com hifen e bom como nome humano, mas nao e bom como pacote Python.

Em Python, use:

```text
transformer_baseline
```

com underscore.

### Regra De Espelhamento

Sempre que possivel, o baseline deve espelhar a organizacao do ECHO:

| Responsabilidade | ECHO | Transformer Baseline |
| --- | --- | --- |
| Pacote | `echo/` | `transformer_baseline/` |
| Dados | `echo/data/` | `transformer_baseline/data/` |
| Modelo | `echo/model/` | `transformer_baseline/model/` |
| Treino | `echo/training/` | `transformer_baseline/training/` |
| Utils | `echo/utils/` | `transformer_baseline/utils/` |
| Script de treino | `scripts/train_echo.py` | `scripts/train_transformer_baseline.py` |
| Testes de shape | `tests/test_models_shapes.py` | `tests/test_transformer_shapes.py` |
| Checkpoints | `checkpoints/echo/` | `checkpoints/transformer_baseline/` |

No comeco, o Transformer pode espelhar `data`, `training` e `utils` com wrappers finos que reutilizam a implementacao ja validada do ECHO, para nao duplicar codigo de dataset, loss, checkpoint e metricas.

Exemplo de wrapper possivel:

```python
from echo.data.batch import get_batch
```

Isso mantem a estrutura em pe de igualdade sem copiar logica desnecessariamente.

Mais tarde, se o projeto crescer, podemos extrair componentes compartilhados para um pacote neutro como:

```text
common/
```

ou:

```text
core/
```

Mas nesta etapa, o mais importante e separar claramente as arquiteturas.

---

## 3. Regra De Igualdade Com O ECHO

O Transformer baseline deve obedecer o mesmo contrato:

```python
model = TransformerBaselineLM(...)
logits = model(idx)
```

Onde:

```text
idx.shape    == (B, T)
logits.shape == (B, T, vocab_size)
```

Isso permite reutilizar:

- `get_batch`;
- `estimate_loss`;
- `train_model`;
- `count_params`;
- `tokens_per_second`;
- `save_checkpoint`;
- `load_checkpoint`.

O loop atual chama:

```python
project_phases(model)
```

Isso e especifico do ECHO, mas a funcao e segura para o Transformer baseline porque ela so age em modulos que possuem:

```text
proj_Theta
proj_Phi
```

O Transformer baseline nao tera esses atributos, entao nada sera alterado.

---

## TB-Fase 00: Definir O Baseline

### Objetivo

Definir exatamente qual Transformer vamos construir.

### Decisao

Vamos construir um Transformer decoder-only, causal, em nivel de caractere.

Isso significa:

```text
decoder-only
```

O modelo so usa blocos de decoder, como GPT.

```text
causal
```

Cada posicao so pode olhar para o passado e para ela mesma, nunca para o futuro.

```text
character-level
```

Os tokens continuam sendo caracteres, usando o mesmo `build_vocab` do ECHO.

### Componentes

```text
CausalSelfAttention
TransformerBlock
TransformerBaselineLM
```

### Checkpoint Da Fase

A fase esta concluida quando sabemos que o baseline sera:

```text
um modelo de linguagem autoregressivo decoder-only com self-attention causal
```

---

## TB-Fase 01: Criar Estrutura Do Pacote

### Objetivo

Criar a estrutura modular do Transformer baseline.

### Arquivos A Criar

```text
transformer_baseline/__init__.py
transformer_baseline/config.py
transformer_baseline/data/__init__.py
transformer_baseline/data/shakespeare.py
transformer_baseline/data/vocab.py
transformer_baseline/data/batch.py
transformer_baseline/model/__init__.py
transformer_baseline/model/attention.py
transformer_baseline/model/block.py
transformer_baseline/model/transformer_lm.py
transformer_baseline/model/sizing.py
transformer_baseline/training/__init__.py
transformer_baseline/training/losses.py
transformer_baseline/training/loop.py
transformer_baseline/training/checkpoint.py
transformer_baseline/utils/__init__.py
transformer_baseline/utils/metrics.py
transformer_baseline/utils/memory.py
transformer_baseline/utils/logging.py
scripts/train_transformer_baseline.py
tests/test_transformer_shapes.py
```

### Conceitos

- Subpacote Python.
- Separacao entre modelos.
- Espelhamento entre `echo/` e `transformer_baseline/`.
- Reuso controlado de `data`, `training` e `utils` via wrappers.
- Interface comum entre ECHO e Transformer.

### Smoke Test Inicial

Importar o pacote:

```python
from transformer_baseline.model.transformer_lm import TransformerBaselineLM

print("Transformer baseline importado com sucesso")
```

### Comando

```powershell
python -m scripts.smoke_test
```

### Checkpoint Da Fase

A fase esta concluida quando os imports funcionam sem erro.

---

## TB-Fase 02: Causal Self-Attention

### Objetivo

Construir a camada central do Transformer baseline.

### Arquivo

```text
transformer_baseline/model/attention.py
```

### Classe

```python
class CausalSelfAttention(nn.Module):
    ...
```

### Contrato

Entrada:

```text
(B, T, D)
```

Saida:

```text
(B, T, D)
```

### Componentes

```text
q_proj
k_proj
v_proj
out_proj
causal mask
softmax
```

### Ideia

A atencao Transformer cria tres visoes de `x`:

```text
Q = queries
K = keys
V = values
```

Depois calcula:

```text
scores = Q @ K^T / sqrt(head_dim)
```

Aplica mascara causal:

```text
posicao t nao pode ver posicoes futuras
```

Depois:

```text
weights = softmax(scores)
out = weights @ V
```

### Comparacao Com ECHO

ECHO:

```text
memoria causal com psi e gammas
```

Transformer:

```text
matriz de atencao causal entre tokens
```

Ambos recebem e devolvem:

```text
(B, T, D)
```

Mas o mecanismo interno e diferente.

### Conceitos

- Q, K, V.
- Produto matricial.
- `transpose`.
- `matmul`.
- Escala por `sqrt(head_dim)`.
- Mascara causal.
- `softmax`.
- Heads.
- `reshape` / `view`.

### Teste De Shape

```python
import torch
from transformer_baseline.model.attention import CausalSelfAttention

attn = CausalSelfAttention(dim=64, num_heads=4, block_size=32)
x = torch.randn(2, 16, 64)
y = attn(x)

print(y.shape)
assert y.shape == x.shape
```

### Checkpoint Da Fase

A fase esta concluida quando a camada preserva shape:

```text
(2, 16, 64) -> (2, 16, 64)
```

---

## TB-Fase 03: Entender A Mascara Causal

### Objetivo

Entender por que o Transformer baseline nao pode olhar para o futuro.

### Problema

Em modelo de linguagem, se o input e:

```text
T o   b e
```

o modelo deve prever proximos tokens usando apenas o passado.

Ele nao pode usar a resposta futura, senao o treino vira cola.

### Mascara

A matriz de atencao antes da mascara tem shape:

```text
(B, heads, T, T)
```

Cada posicao pode teoricamente olhar para todas as outras.

A mascara causal bloqueia a parte superior da matriz:

```text
permitido:
1 0 0 0
1 1 0 0
1 1 1 0
1 1 1 1
```

Isso significa:

```text
token 0 ve token 0
token 1 ve tokens 0 e 1
token 2 ve tokens 0, 1 e 2
token 3 ve tokens 0, 1, 2 e 3
```

### Conceitos

- Causalidade.
- Futuro bloqueado.
- `torch.tril`.
- `masked_fill`.
- Valor `-inf` antes do softmax.

### Checkpoint Da Fase

A fase esta concluida quando conseguimos explicar:

```text
por que a atencao precisa de mascara em modelo autoregressivo
```

---

## TB-Fase 04: Transformer Block

### Objetivo

Construir um bloco Transformer equivalente, em funcao arquitetural, ao `EchoBlock`.

### Arquivo

```text
transformer_baseline/model/block.py
```

### Classe

```python
class TransformerBlock(nn.Module):
    ...
```

### Estrutura

```text
LayerNorm
CausalSelfAttention
Residual
LayerNorm
FeedForward
Residual
```

### Comparacao Com EchoBlock

EchoBlock:

```text
LayerNorm
MultiFreqResonantAttention
Residual
LayerNorm
FeedForward
Residual
```

TransformerBlock:

```text
LayerNorm
CausalSelfAttention
Residual
LayerNorm
FeedForward
Residual
```

A diferenca principal e a camada de atencao.

### Conceitos

- Bloco residual.
- `LayerNorm`.
- Feed-forward network.
- `GELU`.
- `nn.Sequential`.
- Preservacao de shape.

### Teste De Shape

```python
import torch
from transformer_baseline.model.block import TransformerBlock

block = TransformerBlock(dim=64, num_heads=4, block_size=32)
x = torch.randn(2, 16, 64)
y = block(x)

print(y.shape)
assert y.shape == x.shape
```

### Checkpoint Da Fase

A fase esta concluida quando o bloco Transformer preserva:

```text
(B, T, D)
```

---

## TB-Fase 05: Modelo Completo `TransformerBaselineLM`

### Objetivo

Montar o modelo completo de linguagem.

### Arquivo

```text
transformer_baseline/model/transformer_lm.py
```

### Classe

```python
class TransformerBaselineLM(nn.Module):
    ...
```

### Estrutura

```text
token_emb
pos_emb
blocks
ln_f
lm_head
```

### Comparacao Com EchoV2LLM

EchoV2LLM:

```text
token_emb
EchoBlock x depth
ln_f
lm_head
```

TransformerBaselineLM:

```text
token_emb
pos_emb
TransformerBlock x depth
ln_f
lm_head
```

O Transformer precisa de posicoes explicitas porque self-attention pura nao sabe a ordem dos tokens sozinha.

### Conceitos

- Token embedding.
- Position embedding.
- Stack de blocos.
- Logits.
- Modelo autoregressivo.

### Teste De Shape

```python
import torch
from transformer_baseline.model.transformer_lm import TransformerBaselineLM

model = TransformerBaselineLM(
    vocab_size=65,
    dim=64,
    depth=2,
    num_heads=4,
    block_size=32,
)

idx = torch.randint(0, 65, (8, 32))
logits = model(idx)

print(logits.shape)
assert logits.shape == (8, 32, 65)
```

### Checkpoint Da Fase

A fase esta concluida quando o modelo completo recebe:

```text
(8, 32)
```

e devolve:

```text
(8, 32, 65)
```

---

## TB-Fase 06: Position Embedding

### Objetivo

Entender por que o Transformer baseline precisa de embedding posicional.

### Problema

Self-attention compara tokens entre si, mas sem informacao posicional ela nao sabe naturalmente se um token veio antes ou depois.

Por isso usamos:

```python
token_embedding + position_embedding
```

### Exemplo

Se `idx` tem shape:

```text
(B, T)
```

entao:

```text
token_emb(idx) -> (B, T, D)
pos_emb(pos)   -> (T, D)
```

O PyTorch faz broadcasting:

```text
(B, T, D) + (T, D) -> (B, T, D)
```

### Conceitos

- Posicao do token.
- `torch.arange`.
- Broadcasting.
- Embeddings aprendiveis.

### Checkpoint Da Fase

A fase esta concluida quando conseguimos explicar:

```text
por que token embedding sozinho nao basta para Transformer
```

---

## TB-Fase 07: Smoke Tests Do Baseline

### Objetivo

Criar testes pequenos antes de treinar.

### Arquivo

```text
tests/test_transformer_shapes.py
```

### Smoke Script

```text
scripts/smoke_transformer_baseline.py
```

### Testes

```text
CausalSelfAttention preserva shape
TransformerBlock preserva shape
TransformerBaselineLM retorna logits corretos
```

### Comando

```powershell
python -m pytest tests/test_transformer_shapes.py
```

Se `pytest` ainda nao estiver configurado:

```powershell
python -m scripts.smoke_transformer_baseline
```

### Checkpoint Da Fase

A fase esta concluida quando os testes de shape passam e o smoke script imprime shapes validos para atencao, bloco e modelo.

---

## TB-Fase 08: Sizing Do Transformer

### Objetivo

Permitir que o Transformer baseline seja aproximado ao mesmo alvo de parametros do ECHO.

### Arquivo

```text
transformer_baseline/model/sizing.py
```

### Funcao

```python
find_d_model(target_params, builder, heads, depth, vocab_size, ...)
```

### Como Reusar

O Transformer baseline deve criar um `builder` com a mesma assinatura:

```python
builder(vocab_size, d, depth, heads)
```

Assim:

```python
transformer_d, transformer_p = find_d_model(
    args.target_params,
    transformer_builder,
    args.heads,
    args.depth,
    vocab_size,
)
```

### Observacao

Essa funcao deve seguir a mesma estrategia de `echo/model/sizing.py`.

Opcao pragmatica inicial:

```python
from echo.model.sizing import find_d_model
```

Opcao mais simetrica para benchmark:

```python
from transformer_baseline.model.sizing import find_d_model
```

Para manter os modelos em pe de igualdade visual e organizacional, prefira criar `transformer_baseline/model/sizing.py`, mesmo que a implementacao seja equivalente.

Como o Transformer tem `position embedding` e Q/K/V, o `d_model` encontrado pode ser diferente do ECHO para chegar perto do mesmo numero de parametros.

Isso e esperado.

### Checkpoint Da Fase

A fase esta concluida quando o baseline imprime algo como:

```text
Transformer d_model=... params=...
```

---

## TB-Fase 09: Script `train_transformer_baseline.py`

### Objetivo

Criar o script principal do baseline, equivalente ao `train_echo.py`.

### Arquivo

```text
scripts/train_transformer_baseline.py
```

### Responsabilidade

O script deve:

1. Ler argumentos com `parse_args`.
2. Preparar `save_dir`.
3. Fixar seed.
4. Carregar Tiny Shakespeare.
5. Construir vocabulario.
6. Converter texto para tensor.
7. Separar treino/validacao.
8. Escolher device.
9. Criar `TransformerBaselineLM`.
10. Criar optimizer.
11. Criar scheduler.
12. Chamar `train_model`.
13. Medir tokens/s.
14. Imprimir summary.

### Diferenca Para `train_echo.py`

Trocar:

```python
EchoV2LLM
```

por:

```python
TransformerBaselineLM
```

E garantir que o `save_dir` fique separado, por exemplo:

```text
checkpoints/transformer_baseline
```

### Comando De Treino Curto

```powershell
python -m scripts.train_transformer_baseline --max-iters 5 --eval-interval 2 --eval-iters 1 --target-params 50000 --batch-size 8 --block-size 32 --device cpu
```

### Checkpoint Da Fase

A fase esta concluida quando o baseline treina por poucas iteracoes sem quebrar.

---

## TB-Fase 10: Logs E Checkpoints Separados

### Objetivo

Garantir que ECHO e Transformer nao sobrescrevam os mesmos arquivos.

### Problema

O loop atual salva nomes como:

```text
echo_v2_log.csv
echo_v2_best.pt
```

Para benchmark futuro, o Transformer baseline deve salvar em diretorio proprio.

### Solucao Simples

Usar:

```text
checkpoints/echo/
checkpoints/transformer_baseline/
```

Assim o loop pode continuar usando os mesmos nomes internos sem conflito.

### Solucao Posterior

Mais tarde, podemos parametrizar o loop:

```python
train_model(..., run_name="transformer_baseline")
```

E salvar:

```text
transformer_baseline_log.csv
transformer_baseline_best.pt
```

Mas para manter compatibilidade agora, a solucao por diretorio e suficiente.

### Checkpoint Da Fase

A fase esta concluida quando os dois modelos salvam checkpoints sem sobrescrever um ao outro.

---

## TB-Fase 11: Comparacao De Interface

### Objetivo

Provar que ECHO e Transformer estao em pe de igualdade no codigo.

### Teste Mental

Ambos devem funcionar com:

```python
idx = torch.randint(0, vocab_size, (batch_size, block_size))
logits = model(idx)
```

E ambos devem produzir:

```text
(batch_size, block_size, vocab_size)
```

### Tabela

| Item | ECHO v2 | Transformer Baseline |
| --- | --- | --- |
| Entrada | `(B, T)` | `(B, T)` |
| Saida | `(B, T, vocab_size)` | `(B, T, vocab_size)` |
| Embedding token | Sim | Sim |
| Embedding posicional | Nao inicialmente | Sim |
| Bloco residual | Sim | Sim |
| Normalizacao | LayerNorm | LayerNorm |
| Atencao | MFRA | Causal Self-Attention |
| Feed-forward | Sim | Sim |
| Loss | Cross entropy | Cross entropy |
| Treino | `train_model` | `train_model` |
| Checkpoint | `save_checkpoint` | `save_checkpoint` |

### Checkpoint Da Fase

A fase esta concluida quando ambos os modelos passam pelo mesmo teste de shape.

---

## TB-Fase 12: Preparar Benchmark Futuro

### Objetivo

Preparar o terreno para uma fase posterior de benchmark.

### Benchmark Futuro Deve Comparar

- Parametros.
- Train loss.
- Validation loss.
- Perplexity.
- Pico de memoria.
- Tokens/s.
- Tempo total.
- Mesmo target de parametros.
- Mesmo dataset.
- Mesmo numero de iteracoes.

### Arquivos Futuros Possiveis

```text
scripts/benchmark_models.py
echo/benchmark/
  __init__.py
  runner.py
  report.py
```

### Regra

Antes de benchmark, os modelos precisam estar modularmente prontos.

Benchmark nao deve consertar modelo.

Benchmark deve apenas executar modelos ja comparaveis.

### Checkpoint Da Fase

A fase esta concluida quando existe um treino curto funcional para:

```text
ECHO v2
Transformer baseline
```

usando a mesma base de dados e o mesmo loop.

---

## Glossario Do Transformer Baseline

| Termo | Significado |
| --- | --- |
| Transformer | Arquitetura baseada em self-attention. |
| Decoder-only | Modelo que gera tokens autoregressivamente, como GPT. |
| Autoregressivo | Preve o proximo token usando tokens anteriores. |
| Self-attention | Cada token consulta outros tokens da mesma sequencia. |
| Causal mask | Mascara que impede olhar para tokens futuros. |
| Query | Vetor usado para consultar informacao. |
| Key | Vetor usado para ser comparado com queries. |
| Value | Vetor de conteudo que sera combinado pela atencao. |
| Attention scores | Pontuacoes calculadas por `Q @ K^T`. |
| Softmax | Transforma scores em pesos que somam 1. |
| Position embedding | Vetor aprendido que representa a posicao do token. |
| TransformerBlock | Bloco residual com atencao e feed-forward. |
| LM head | Camada final que transforma vetores em logits do vocabulario. |
| Logits | Pontuacoes brutas antes de probabilidade. |

---

## Ordem Recomendada

1. TB-Fase 00: Definir baseline.
2. TB-Fase 01: Criar estrutura.
3. TB-Fase 02: Causal self-attention.
4. TB-Fase 03: Mascara causal.
5. TB-Fase 04: Transformer block.
6. TB-Fase 05: Modelo completo.
7. TB-Fase 06: Position embedding.
8. TB-Fase 07: Smoke tests.
9. TB-Fase 08: Sizing.
10. TB-Fase 09: Script de treino.
11. TB-Fase 10: Logs/checkpoints separados.
12. TB-Fase 11: Comparacao de interface.
13. TB-Fase 12: Preparar benchmark futuro.

---

## Criterio Final De Sucesso

O Transformer baseline esta pronto quando:

- existe `TransformerBaselineLM`;
- ele recebe `(B, T)` e devolve `(B, T, vocab_size)`;
- os testes de shape passam;
- o treino curto roda;
- ele reutiliza dados, loss, loop, checkpoint e metricas do ECHO;
- checkpoints ficam separados;
- o modelo pode ser comparado contra ECHO por numero de parametros, perplexity, memoria e tokens/s.

Fluxo final esperado:

```text
texto
-> vocabulario
-> tokens
-> batches
-> TransformerBaselineLM
-> logits
-> cross entropy
-> train_model
-> checkpoint
-> metrics
-> benchmark futuro
```
