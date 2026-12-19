# Hands-On Plan: Reconstruindo o ECHO v2 em Modulos

Este guia sera o roteiro oficial do estudo no chat.

Use referencias como:

- "A respeito da Fase 01, vamos criar a estrutura inicial."
- "Na Fase 03, quero entender linha por linha o `get_batch`."
- "Vamos revisar o checkpoint da Fase 07."
- "Quero fazer os exercicios da Fase 05."

O objetivo nao e apenas copiar o script original. O objetivo e reconstruir o projeto aos poucos, entendendo Python, PyTorch, Machine Learning e organizacao de codigo a partir de um modelo funcional.

---

## 0. Referencia Principal

Script original:

```text
archive-to-study/echo_v2_final.py
```

Mapa do script original:

| Bloco | Linhas aproximadas | Conteudo |
| --- | ---: | --- |
| Imports | 1-12 | Bibliotecas padrao, PyTorch e funcoes auxiliares |
| Data | 15-54 | Download do texto, vocabulario, batch e avaliacao de loss |
| Modelo ECHO v2 | 57-166 | `MultiFreqResonantAttention`, `EchoBlock`, `EchoV2LLM` |
| Utils | 169-268 | Memoria, parametros, fases, throughput e CSV |
| Treino | 270-337 | Loop de treino, validacao, checkpoint e early stopping |
| Busca de dimensao | 339-350 | `find_d_model` |
| CLI / main | 352-436 | Argumentos, dados, modelo, otimizador, treino e resumo |

Sempre que uma fase mencionar "script original", a referencia e esse arquivo.

---

## 1. Estrutura Final Esperada

Ao final do hands-on, o projeto deve ficar parecido com isto:

```text
echo-model-study/
  archive-to-study/
    echo_v2_final.py

  echo/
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
      echo_v2.py

    training/
      __init__.py
      losses.py
      loop.py
      checkpoint.py

    utils/
      __init__.py
      device.py
      memory.py
      metrics.py
      logging.py

  scripts/
    train_echo.py
    smoke_test.py

  tests/
    test_data.py
    test_model_shapes.py

  HANDS_ON_PLAN.md
  README.md
```

Observacao: vamos usar `data/`, nao `datas/`, porque `data` e o nome mais comum em projetos Python/ML.

---

## 2. Regras Do Estudo

1. Sempre comecar uma fase olhando o trecho equivalente no script original.
2. Criar um modulo pequeno por vez.
3. Escrever codigo suficiente para rodar um teste minimo.
4. Explicar o codigo linha por linha no chat.
5. Rodar um comando simples de verificacao.
6. So seguir para a fase seguinte quando o checkpoint da fase atual estiver funcionando.

Principio central:

> Cada fase deve produzir uma parte executavel do projeto, mesmo que pequena.

---

## Fase 00: Rodar O Script Original

### Objetivo

Ver o comportamento do modelo monolitico antes de modularizar.

### Referencia

Arquivo:

```text
archive-to-study/echo_v2_final.py
```

Blocos envolvidos:

- `main`
- `get_shakespeare_data`
- `build_vocab`
- `get_batch`
- `EchoV2LLM`
- `train_model`

### Comando

```powershell
python archive-to-study/echo_v2_final.py --max-iters 5 --eval-interval 2 --eval-iters 1 --target-params 50000 --batch-size 8 --block-size 32 --device cpu
```

### O Que Observar

- Se o dataset foi baixado.
- Qual device foi usado: CPU ou CUDA.
- Quantos parametros o modelo tem.
- Como aparecem `train_loss`, `val_loss`, `ppl`, `lr`.
- Se arquivos de checkpoint/log foram criados.

### Conceitos

- Script executavel.
- Argumentos de linha de comando.
- Dataset de texto.
- Treino curto.
- Loss e perplexity.

### Checkpoint Da Fase

A fase esta concluida quando o script original roda por poucas iteracoes sem quebrar.

---

## Fase 01: Criar A Estrutura Do Pacote

### Objetivo

Transformar o projeto em um pacote Python organizado.

### Arquivos A Criar

```text
echo/__init__.py
echo/data/__init__.py
echo/model/__init__.py
echo/training/__init__.py
echo/utils/__init__.py
scripts/train_echo.py
scripts/smoke_test.py
tests/test_data.py
tests/test_model_shapes.py
```

### Conceitos

- O que e um pacote Python.
- O que e um modulo.
- Por que `__init__.py` existe.
- Diferenca entre codigo de biblioteca e script executavel.
- Imports absolutos, como `from echo.data.vocab import build_vocab`.

### Exercicio

Criar um `scripts/smoke_test.py` temporario que apenas importe o pacote:

```python
import echo

print("echo package importado com sucesso")
```

### Comando

```powershell
python -m scripts.smoke_test
```

### Checkpoint Da Fase

A fase esta concluida quando `python -m scripts.smoke_test` consegue importar `echo` sem erro.

### Observacao Sobre Imports

Evite rodar este teste como:

```powershell
python scripts/smoke_test.py
```

Quando executamos um arquivo diretamente dentro da pasta `scripts/`, o Python usa essa pasta como ponto inicial de importacao. Nesse caso, ele procura o pacote `echo` dentro de `scripts/`, nao na raiz do projeto.

Quando usamos:

```powershell
python -m scripts.smoke_test
```

o comando e executado a partir da raiz do projeto, e o Python consegue encontrar o pacote `echo/`.

---

## Fase 02: Dataset Shakespeare

### Objetivo

Extrair a funcao de carregamento do Tiny Shakespeare.

### Referencia No Script Original

Funcao:

```python
get_shakespeare_data(path, download=True)
```

Linhas aproximadas:

```text
19-27
```

### Arquivo Novo

```text
echo/data/shakespeare.py
```

### Responsabilidade Do Modulo

Esse modulo deve saber:

- Onde buscar o texto.
- Como baixar o arquivo se ele nao existir.
- Como abrir o arquivo com encoding correto.
- Como devolver o texto bruto como `str`.

### Codigo Base A Reconstruir

```python
def get_shakespeare_data(path, download=True):
    if not os.path.exists(path):
        if not download:
            raise FileNotFoundError(path)
        print("Downloading Tiny Shakespeare...")
        url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
        urllib.request.urlretrieve(url, path)
    with open(path, "r", encoding="utf-8") as f:
        return f.read()
```

### Conceitos

- Caminho de arquivo.
- `os.path.exists`.
- Download com `urllib.request.urlretrieve`.
- `FileNotFoundError`.
- `with open(...)`.
- Encoding UTF-8.
- Retorno de texto.

### Exercicio

Criar um teste manual em `scripts/smoke_test.py`:

```python
from echo.data.shakespeare import get_shakespeare_data

text = get_shakespeare_data("input.txt")
print(type(text))
print(len(text))
print(text[:100])
```

### Checkpoint Da Fase

A fase esta concluida quando o script imprime:

- tipo `str`;
- tamanho maior que zero;
- primeiros caracteres do texto.

---

## Fase 03: Vocabulario

### Objetivo

Transformar texto em IDs numericos e IDs numericos de volta em caracteres.

### Referencia No Script Original

Funcao:

```python
build_vocab(text)
```

Linhas aproximadas:

```text
30-34
```

### Arquivo Novo

```text
echo/data/vocab.py
```

### Codigo Base A Reconstruir

```python
def build_vocab(text):
    chars = sorted(list(set(text)))
    stoi = {ch: i for i, ch in enumerate(chars)}
    itos = {i: ch for ch, i in stoi.items()}
    return stoi, itos
```

### Explicacao Linha Por Linha

```python
chars = sorted(list(set(text)))
```

Pega todos os caracteres unicos do texto e ordena. Isso cria um vocabulario deterministico.

```python
stoi = {ch: i for i, ch in enumerate(chars)}
```

Cria um dicionario de caractere para numero. Exemplo: `"a" -> 39`.

```python
itos = {i: ch for ch, i in stoi.items()}
```

Cria o dicionario inverso. Exemplo: `39 -> "a"`.

```python
return stoi, itos
```

Devolve os dois mapas.

### Conceitos

- `set`.
- `list`.
- `sorted`.
- `enumerate`.
- Dict comprehension.
- Tokenizacao em nivel de caractere.
- Diferenca entre texto bruto e tensor numerico.

### Exercicio

```python
from echo.data.vocab import build_vocab

text = "banana"
stoi, itos = build_vocab(text)

print(stoi)
print(itos)
print([stoi[ch] for ch in text])
print("".join(itos[i] for i in [stoi[ch] for ch in text]))
```

### Checkpoint Da Fase

A fase esta concluida quando conseguimos:

- criar `stoi`;
- criar `itos`;
- codificar uma string;
- decodificar os IDs de volta para a string original.

---

## Fase 04: Tensores E Batches

### Objetivo

Criar pequenos lotes de treino a partir do texto convertido para IDs.

### Referencia No Script Original

Funcao:

```python
get_batch(data, block_size, batch_size, device)
```

Linhas aproximadas:

```text
37-41
```

### Arquivo Novo

```text
echo/data/batch.py
```

### Codigo Base A Reconstruir

```python
def get_batch(data, block_size, batch_size, device):
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i : i + block_size] for i in ix])
    y = torch.stack([data[i + 1 : i + block_size + 1] for i in ix])
    return x.to(device), y.to(device)
```

### Explicacao Conceitual

Se `x` contem:

```text
To be or not to b
```

Entao `y` contem o mesmo trecho deslocado uma posicao:

```text
o be or not to be
```

O modelo recebe um contexto e aprende a prever o proximo token.

### Conceitos

- Tensor.
- Shape.
- Batch.
- Sequencia.
- Context window.
- `block_size`.
- `batch_size`.
- `torch.randint`.
- `torch.stack`.
- `.to(device)`.

### Exercicio

Criar um tensor pequeno:

```python
import torch
from echo.data.batch import get_batch

data = torch.arange(20)
x, y = get_batch(data, block_size=5, batch_size=3, device="cpu")

print(x)
print(y)
print(x.shape)
print(y.shape)
```

### Checkpoint Da Fase

A fase esta concluida quando:

- `x.shape == (batch_size, block_size)`;
- `y.shape == (batch_size, block_size)`;
- `y` e `x` deslocado uma posicao no tempo.

---

## Fase 05: Primeira Avaliacao De Loss

### Objetivo

Entender como medir o erro do modelo sem treinar.

### Referencia No Script Original

Funcao:

```python
estimate_loss(model, data, block_size, batch_size, device, eval_iters)
```

Linhas aproximadas:

```text
44-54
```

### Arquivo Novo

```text
echo/training/losses.py
```

### Codigo Base A Reconstruir

```python
def estimate_loss(model, data, block_size, batch_size, device, eval_iters):
    model.eval()
    losses = []
    with torch.no_grad():
        for _ in range(eval_iters):
            xb, yb = get_batch(data, block_size, batch_size, device)
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), yb.view(-1))
            losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)
```

### Conceitos

- `model.eval()`.
- `model.train()`.
- `torch.no_grad()`.
- Logits.
- Cross entropy.
- Achatamento com `.view`.
- `loss.item()`.
- Media de multiplas avaliacoes.

### Observacao Importante

Esta fase depende de um modelo. Antes do ECHO completo, podemos usar um modelo falso ou esperar a Fase 08. No chat, podemos escolher uma destas opcoes:

- criar um `DummyModel` didatico;
- deixar `estimate_loss` pronto e testar depois.

### Checkpoint Da Fase

A fase esta concluida quando entendemos a funcao e ela esta importavel, mesmo que o teste completo venha apos a criacao do modelo.

---

## Fase 06: Atencao Ressonante Multi-Frequencia

### Objetivo

Reconstruir a parte central do ECHO v2: `MultiFreqResonantAttention`.

### Referencia No Script Original

Classe:

```python
MultiFreqResonantAttention(nn.Module)
```

Linhas aproximadas:

```text
61-116
```

### Arquivo Novo

```text
echo/model/attention.py
```

### Responsabilidade Do Modulo

Receber um tensor:

```text
(B, T, D)
```

E devolver outro tensor:

```text
(B, T, D)
```

Onde:

- `B` = batch size;
- `T` = tamanho da sequencia;
- `D` = dimensao do embedding.

### Conceitos

- `nn.Module`.
- `super().__init__()`.
- Validacao de hiperparametros.
- `dim`.
- `num_heads`.
- `head_dim`.
- `nn.Linear`.
- `register_buffer`.
- `F.softplus`.
- `torch.polar`.
- Tensores complexos.
- EMA causal.
- `reshape`.
- Projecao final.

### Ponto Matematico Central

O ECHO cria uma memoria complexa causal:

```python
psi = gamma * psi + complex_key_t
```

Isso significa:

- `psi` guarda uma memoria acumulada;
- `gamma` controla o quanto do passado permanece;
- cada head pode ter um `gamma` diferente;
- valores proximos de `1.0` guardam memoria longa;
- valores menores esquecem mais rapido.

### Teste De Shape

```python
import torch
from echo.model.attention import MultiFreqResonantAttention

attn = MultiFreqResonantAttention(dim=64, num_heads=4)
x = torch.randn(2, 16, 64)
y = attn(x)

print(y.shape)
assert y.shape == x.shape
```

### Checkpoint Da Fase

A fase esta concluida quando:

- a classe instancia sem erro;
- o forward roda;
- a saida tem o mesmo shape da entrada;
- entendemos o papel de `A`, `Theta`, `Phi`, `gammas`, `psi` e `out_proj`.

---

## Fase 07: Bloco ECHO

### Objetivo

Construir um bloco neural completo combinando atencao, normalizacao, residual e feed-forward.

### Referencia No Script Original

Classe:

```python
EchoBlock(nn.Module)
```

Linhas aproximadas:

```text
119-140
```

### Arquivo Novo

```text
echo/model/block.py
```

### Codigo Conceitual

```python
x = x + self.attn(self.ln1(x))
x = x + self.ffwd(self.ln2(x))
```

### Conceitos

- `LayerNorm`.
- Residual connection.
- Feed-forward network.
- `nn.Sequential`.
- `nn.GELU`.
- Expansao `4 * dim`.
- Composicao de modulos.

### Por Que Esse Bloco Existe

A atencao mistura informacao ao longo do tempo.

O feed-forward transforma cada posicao individualmente.

A conexao residual ajuda o gradiente a fluir e preserva informacao da entrada.

### Teste De Shape

```python
import torch
from echo.model.block import EchoBlock

block = EchoBlock(dim=64, num_heads=4)
x = torch.randn(2, 16, 64)
y = block(x)

print(y.shape)
assert y.shape == x.shape
```

### Checkpoint Da Fase

A fase esta concluida quando o bloco preserva shape e conseguimos explicar as duas linhas do `forward`.

---

## Fase 08: Modelo Completo `EchoV2LLM`

### Objetivo

Montar o modelo de linguagem completo.

### Referencia No Script Original

Classe:

```python
EchoV2LLM(nn.Module)
```

Linhas aproximadas:

```text
143-166
```

### Arquivo Novo

```text
echo/model/echo_v2.py
```

### Responsabilidade Do Modelo

Receber IDs de tokens:

```text
(batch_size, block_size)
```

Produzir logits:

```text
(batch_size, block_size, vocab_size)
```

### Componentes

- `nn.Embedding`: transforma IDs em vetores.
- `EchoBlock`: processa a sequencia.
- `nn.LayerNorm`: normalizacao final.
- `nn.Linear`: converte vetores em logits do vocabulario.

### Teste De Shape

```python
import torch
from echo.model.echo_v2 import EchoV2LLM

model = EchoV2LLM(vocab_size=65, dim=64, depth=2, num_heads=4)
idx = torch.randint(0, 65, (8, 32))
logits = model(idx)

print(logits.shape)
assert logits.shape == (8, 32, 65)
```

### Conceitos

- Modelo de linguagem.
- Embedding.
- Logits.
- Vocabulario.
- Profundidade (`depth`).
- Largura (`dim`).
- Heads.

### Checkpoint Da Fase

A fase esta concluida quando o modelo completo roda um forward pass e devolve logits com o shape correto.

---

## Fase 09: Metricas E Utilitarios

### Objetivo

Separar funcoes auxiliares que nao pertencem diretamente aos dados, ao modelo ou ao loop de treino.

### Referencia No Script Original

Funcoes/classes:

```python
MemoryTracker
count_params
project_phases
tokens_per_second
log_row
```

Linhas aproximadas:

```text
173-268
```

### Arquivos Novos

```text
echo/utils/memory.py
echo/utils/metrics.py
echo/utils/logging.py
```

### Divisao Sugerida

```text
memory.py
  MemoryTracker

metrics.py
  count_params
  project_phases
  tokens_per_second

logging.py
  log_row
```

### Conceitos

- Medicao de memoria.
- Diferenca entre CPU RAM e GPU VRAM.
- `psutil`.
- `resource`.
- `tracemalloc`.
- Contagem de parametros treinaveis.
- CSV.
- Throughput em tokens/s.
- Projecao de fases para intervalo `[-pi, pi]`.

### Checkpoint Da Fase

A fase esta concluida quando as funcoes estao separadas e importaveis, e `count_params(model)` retorna um numero coerente para o `EchoV2LLM`.

---

## Fase 10: Configuracao

### Objetivo

Separar os hiperparametros do script principal.

### Referencia No Script Original

Trecho:

```python
parser = argparse.ArgumentParser()
parser.add_argument(...)
```

Linhas aproximadas:

```text
353-383
```

### Arquivo Novo

```text
echo/config.py
```

### Primeira Versao

Podemos comecar usando `argparse`, igual ao original.

### Versao Posterior

Depois podemos evoluir para:

```python
from dataclasses import dataclass

@dataclass
class TrainConfig:
    data_path: str = "input.txt"
    save_dir: str = "checkpoints"
    target_params: int = 1_500_000
    depth: int = 4
    heads: int = 4
    batch_size: int = 64
    block_size: int = 128
    max_iters: int = 2000
```

### Conceitos

- Hiperparametros.
- Valores padrao.
- CLI.
- `argparse`.
- `dataclass`.
- Separacao entre configuracao e logica.

### Checkpoint Da Fase

A fase esta concluida quando `scripts/train_echo.py` consegue ler os mesmos argumentos principais do script original.

---

## Fase 11: Loop De Treino

### Objetivo

Reconstruir o treinamento do ECHO em um modulo proprio.

### Referencia No Script Original

Funcao:

```python
train_model(model, optimizer, scheduler, train_data, val_data, args, device)
```

Linhas aproximadas:

```text
270-337
```

### Arquivo Novo

```text
echo/training/loop.py
```

### Passos Do Loop

1. Gerar batch.
2. Rodar forward pass.
3. Calcular loss.
4. Zerar gradientes.
5. Rodar backpropagation.
6. Aplicar gradient clipping.
7. Atualizar pesos.
8. Projetar fases.
9. Avaliar periodicamente.
10. Salvar checkpoint quando melhorar.
11. Parar cedo se nao melhorar.

### Conceitos

- `optimizer.zero_grad(set_to_none=True)`.
- `loss.backward()`.
- `torch.nn.utils.clip_grad_norm_`.
- `optimizer.step()`.
- Scheduler.
- Validation loss.
- Early stopping.
- Checkpoint.
- `torch.save`.

### Checkpoint Da Fase

A fase esta concluida quando o treino modular roda poucas iteracoes e produz loss, log CSV e checkpoint.

---

## Fase 12: Checkpoints

### Objetivo

Separar a responsabilidade de salvar e carregar estado de treino.

### Referencia No Script Original

Trecho:

```python
torch.save({
    "model": model.state_dict(),
    "optimizer": optimizer.state_dict(),
    "iter": it,
    "val_loss": val_loss,
}, ckpt_path)
```

Linhas aproximadas:

```text
311-316
```

### Arquivo Novo

```text
echo/training/checkpoint.py
```

### Funcoes Sugeridas

```python
def save_checkpoint(path, model, optimizer, iteration, val_loss):
    ...

def load_checkpoint(path, model, optimizer=None, device="cpu"):
    ...
```

### Conceitos

- `state_dict`.
- Persistencia.
- Retomar treino.
- Separar pesos do modelo e estado do otimizador.

### Checkpoint Da Fase

A fase esta concluida quando conseguimos salvar um checkpoint e carregar os pesos de volta em outro modelo.

---

## Fase 13: Busca De `d_model`

### Objetivo

Reconstruir a funcao que escolhe a dimensao do modelo para aproximar um numero alvo de parametros.

### Referencia No Script Original

Funcao:

```python
find_d_model(target_params, builder, heads, depth, vocab_size, min_d=32, max_d=512, tol=0.02)
```

Linhas aproximadas:

```text
339-350
```

### Arquivo Sugerido

```text
echo/utils/metrics.py
```

Ou, se ficar mais claro:

```text
echo/model/sizing.py
```

### Conceitos

- Busca simples.
- Parametros treinaveis.
- Tolerancia.
- Funcao construtora (`builder`).
- Trade-off entre tamanho do modelo e custo de treino.

### Checkpoint Da Fase

A fase esta concluida quando `find_d_model` retorna uma dimensao divisivel por `heads` e uma contagem de parametros proxima do alvo.

---

## Fase 14: Script Principal Modular

### Objetivo

Criar o novo ponto de entrada do projeto.

### Referencia No Script Original

Funcao:

```python
main()
```

Linhas aproximadas:

```text
352-436
```

### Arquivo Novo

```text
scripts/train_echo.py
```

### Responsabilidade Do Script

O script deve orquestrar os modulos:

1. Ler argumentos.
2. Preparar diretorio de saida.
3. Fixar seed.
4. Carregar texto.
5. Criar vocabulario.
6. Converter texto para tensor.
7. Separar treino e validacao.
8. Escolher device.
9. Criar modelo.
10. Criar otimizador.
11. Criar scheduler.
12. Treinar.
13. Medir tokens/s.
14. Imprimir resumo.

### Comando Esperado

```powershell
python scripts/train_echo.py --max-iters 5 --eval-interval 2 --eval-iters 1 --target-params 50000 --batch-size 8 --block-size 32 --device cpu
```

### Checkpoint Da Fase

A fase esta concluida quando o novo script modular produz comportamento equivalente ao monolitico em treino curto.

---

## Fase 15: Testes Automatizados

### Objetivo

Criar testes pequenos para garantir que os modulos nao quebrem.

### Arquivos

```text
tests/test_data.py
tests/test_model_shapes.py
```

### Testes Sugeridos

`tests/test_data.py`:

- `build_vocab` cria mapas consistentes.
- texto codificado pode ser decodificado.
- `get_batch` retorna shapes corretos.

`tests/test_model_shapes.py`:

- `MultiFreqResonantAttention` preserva shape.
- `EchoBlock` preserva shape.
- `EchoV2LLM` retorna logits `(B, T, vocab_size)`.

### Conceitos

- Teste unitario.
- `assert`.
- Teste de shape.
- Teste de regressao.
- Como testar ML sem treinar um modelo grande.

### Comando

```powershell
python -m pytest
```

Se `pytest` nao estiver instalado, podemos comecar com:

```powershell
python scripts/smoke_test.py
```

### Checkpoint Da Fase

A fase esta concluida quando os testes rodam e validam as partes principais do projeto.

---

## Fase 16: README Do Projeto

### Objetivo

Documentar o projeto modular para que outra pessoa consiga entender e rodar.

### Arquivo

```text
README.md
```

### Conteudo Sugerido

- O que e o projeto.
- De onde veio o script original.
- Como instalar dependencias.
- Como rodar treino curto.
- Como rodar testes.
- Estrutura de pastas.
- Proximos estudos.

### Checkpoint Da Fase

A fase esta concluida quando o README explica como rodar o projeto sem depender do historico do chat.

---

## Fase 17: Geracao De Texto

### Objetivo

Adicionar uma funcao para gerar texto com o modelo treinado.

### Referencia Indireta No Script Original

Funcao relacionada:

```python
tokens_per_second(model, device, block_size, gen_tokens=256)
```

Linhas aproximadas:

```text
242-258
```

Ela ja faz uma geracao greedy interna, mas so mede velocidade. Podemos transformar isso em geracao real.

### Arquivo Sugerido

```text
echo/model/generate.py
```

Ou:

```text
echo/utils/generation.py
```

### Conceitos

- Inferencia.
- Greedy decoding.
- Sampling.
- Temperature.
- Top-k.
- Conversao ID -> texto.

### Checkpoint Da Fase

A fase esta concluida quando conseguimos carregar um checkpoint e gerar alguns caracteres.

---

## Fase 18: Melhorias Controladas

### Objetivo

Explorar melhorias sem perder a conexao com o script original.

### Ideias

- Trocar Tiny Shakespeare por outro texto.
- Adicionar dropout.
- Adicionar posicoes, se fizer sentido experimentalmente.
- Melhorar logs.
- Salvar configuracao junto com checkpoint.
- Comparar CPU vs CUDA.
- Adicionar notebook de exploracao.
- Criar graficos de loss.

### Regra

Toda melhoria deve responder:

1. Qual problema resolve?
2. Qual arquivo muda?
3. Como vamos medir se funcionou?
4. Como voltar ao comportamento original se necessario?

---

## Glossario Inicial

| Termo | Significado |
| --- | --- |
| Token | Unidade numerica processada pelo modelo. Neste projeto, cada caractere vira um token. |
| Vocabulario | Conjunto de tokens possiveis. |
| `stoi` | String to integer: caractere para ID. |
| `itos` | Integer to string: ID para caractere. |
| Batch | Grupo de exemplos treinados ao mesmo tempo. |
| `block_size` | Tamanho do contexto usado pelo modelo. |
| Embedding | Vetor aprendido que representa um token. |
| Logits | Pontuacoes brutas antes de virar probabilidade. |
| Loss | Erro usado para treinar o modelo. |
| Cross entropy | Funcao de erro comum em classificacao e linguagem. |
| Perplexity | Medida derivada da loss; menor geralmente e melhor. |
| Forward pass | Passar dados pelo modelo para obter predicoes. |
| Backpropagation | Calculo dos gradientes para atualizar pesos. |
| Optimizer | Algoritmo que atualiza os parametros do modelo. |
| Scheduler | Ajusta learning rate durante o treino. |
| Checkpoint | Arquivo salvo com estado do modelo e treino. |
| CUDA | Plataforma para usar GPU NVIDIA. |
| Head | Uma subdivisao da dimensao do modelo para processar informacao em paralelo. |
| Gamma | No ECHO, controla o quanto da memoria passada e preservado. |
| EMA | Exponential moving average, uma media movel exponencial. |

---

## Como Pedir A Proxima Acao No Chat

Exemplos de prompts uteis:

```text
A respeito da Fase 01, crie a estrutura inicial e explique cada arquivo.
```

```text
Vamos fazer a Fase 03. Quero escrever `build_vocab` junto com explicacao linha por linha.
```

```text
Na Fase 06, me explique primeiro a matematica da atencao ressonante antes de escrever codigo.
```

```text
Revise o checkpoint da Fase 08 e rode um teste de shape.
```

```text
Estou na Fase 11. Explique o loop de treino como se eu estivesse aprendendo PyTorch agora.
```

---

## Ordem Recomendada Resumida

1. Fase 00: Rodar script original.
2. Fase 01: Criar estrutura.
3. Fase 02: Dataset.
4. Fase 03: Vocabulario.
5. Fase 04: Batches.
6. Fase 08: Modelo completo, passando por Fases 06 e 07.
7. Fase 05: Loss, agora com modelo real.
8. Fase 09: Utils.
9. Fase 10: Config.
10. Fase 11: Loop de treino.
11. Fase 12: Checkpoints.
12. Fase 13: Sizing.
13. Fase 14: Script principal.
14. Fase 15: Testes.
15. Fase 16: README.
16. Fase 17: Geracao.
17. Fase 18: Melhorias.

Observacao: A Fase 05 aparece antes no plano conceitual, mas pode ser testada melhor depois que o modelo existir.

---

## Criterio Final De Sucesso

O hands-on esta completo quando:

- o projeto modular roda um treino curto;
- o comportamento e equivalente ao script original;
- cada modulo tem responsabilidade clara;
- os principais shapes sao testados;
- conseguimos explicar o caminho completo:

```text
texto -> vocabulario -> tokens -> batches -> modelo -> logits -> loss -> treino -> checkpoint -> geracao
```
