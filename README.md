# PIBIC - Continual Learning

Experimentos de **Aprendizado Contínuo** (Continual Learning) comparando estratégias clássicas em benchmarks de classificação de imagens.

## Contexto

O principal desafio do Aprendizado Contínuo é o **Esquecimento Catastrófico** (*Catastrophic Forgetting*): ao aprender novas tarefas sequencialmente, redes neurais tendem a sobrescrever os pesos que eram importantes para tarefas anteriores, degradando drasticamente o desempenho já adquirido. Diversas estratégias foram propostas para mitigar esse fenômeno — desde regularização de pesos até replay de exemplos antigos — mas o grau e o padrão de esquecimento variam conforme a estratégia, o dataset e a ordem das tarefas.

### Pergunta de Pesquisa

> Como o esquecimento se manifesta ao longo do treinamento contínuo e quais classes e tarefas são mais afetadas em diferentes estratégias de Continual Learning?

## Estrutura do Projeto

```
src/
  config.py              # Hiperparâmetros e configuração do experimento ativo
  main.py                # Loop de treino principal (multi-seed, com checkpoint)
  runner.py              # Execução programática (usado pelo notebook)
  run_experiments.ipynb   # Notebook plug-and-play para rodar todos os experimentos
  models.py              # Arquiteturas: SimpleMLP (MNIST/FMNIST), SlimResNet18 (CIFAR)
  strategies.py          # Benchmarks e estratégias via Avalanche
  utils.py               # Checkpoint, logging e backup/merge de CSVs
  hyperparam_search.py   # Busca de hiperparâmetros (random/grid search)
  results/               # Resultados organizados por dataset/estratégia/seed
analises/                # Notebooks e scripts de análise
```

## Datasets

| Dataset   | Classes | Tarefas | Modelo       |
|-----------|---------|---------|--------------|
| MNIST     | 10      | 5       | SimpleMLP    |
| FMNIST    | 10      | 5       | SimpleMLP    |
| CIFAR-10  | 10      | 5       | SlimResNet18 |
| CIFAR-100 | 100     | 10      | SlimResNet18 |

## Estratégias

- **Naive** -- Fine-tuning sequencial sem proteção contra esquecimento.
- **EWC** (Elastic Weight Consolidation) -- Regularização baseada na matriz de Fisher.
- **LwF** (Learning without Forgetting) -- Destilação de conhecimento entre tarefas.
- **Replay** -- Armazena exemplos antigos em buffer de memória.
- **DER** (Dark Experience Replay) -- Replay com logits armazenados.

## Instalação

```bash
pip install -r requirements.txt
```

## Uso

Existem duas formas de rodar os experimentos: o **notebook plug-and-play** (recomendado) ou a execução **manual via terminal**.

---

### Opção A: Notebook plug-and-play (recomendado)

Abra `src/run_experiments.ipynb` e execute célula a célula. Cada célula roda uma combinação **dataset + estratégia** completa (5 seeds), usando automaticamente os melhores hiperparâmetros (`best_params.json`) encontrados na busca do MNIST.

1. Execute a célula de **Setup**.
2. Execute as células das combinações desejadas (ou todas com *Run All*).

> - Seeds já concluídas são **puladas automaticamente**.
> - Se a execução parar no meio, basta rodar a mesma célula novamente — o **checkpoint** retoma de onde parou.
> - GPU é detectada automaticamente quando disponível.

---

### Opção B: Execução manual via terminal

Para quem preferir controle total, o fluxo manual segue três etapas:

#### 1. Busca de hiperparâmetros

Verifique se já existe um `best_params.json` para a combinação desejada:

```bash
cat src/results/mnist/hyperparam_search/ewc/best_params.json
```

Os resultados da busca já estão versionados no repositório para todas as estratégias do MNIST.
Se o arquivo já existir, **pule para o passo 2**.

Caso contrário, execute a busca:

```bash
cd src
python hyperparam_search.py --dataset mnist --strategy ewc --n_trials 50
```

A busca testa combinações aleatórias com 1 seed e salva os resultados em
`results/{dataset}/hyperparam_search/{strategy}/`. Ao final, o arquivo
`best_params.json` contém a melhor combinação encontrada.

#### 2. Configurar o experimento

Edite `src/config.py` com os valores do `best_params.json`. Por exemplo:

```python
DATASET = 'mnist'
STRATEGY = 'ewc'
SEEDS = [0, 42, 1337, 2024, 999]
EPOCHS = 20
BATCH_SIZE = 64
LR = 0.005
EWC_LAMBDA = 400.0
```

#### 3. Treinar

```bash
cd src
python main.py
```

O treino executa todas as seeds sequencialmente. Cada seed gera:
- `model_task_N.pth` -- pesos do modelo após cada tarefa
- `eval_results.csv` -- acurácia e forgetting por tarefa
- `training_results.csv` -- loss e acurácia por época
- `log.txt` -- log textual completo

O sistema de **checkpoint** permite retomar execuções interrompidas sem perda de dados.

## Resultados

Os resultados ficam organizados em `src/results/`:

```
results/{dataset}/{strategy}/seed_{N}/
  eval_results.csv
  training_results.csv
  model_task_0.pth ... model_task_K.pth
```

### Métricas

- **Average Accuracy** -- acurácia média sobre todas as tarefas após o treino final.
- **Forgetting** -- queda média de desempenho nas tarefas anteriores.
- **BWT** (Backward Transfer) -- transferência negativa para tarefas já aprendidas.

## Reprodutibilidade

Cada experimento é executado com 5 seeds fixas (`0, 42, 1337, 2024, 999`) para estimar média e desvio padrão das métricas.
