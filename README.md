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

O fluxo completo de um experimento segue três etapas: buscar os melhores hiperparâmetros, configurar o experimento final e treinar com todas as seeds.

### 1. Busca de hiperparâmetros

Antes de treinar, verifique se já existe um `best_params.json` para a combinação desejada:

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

### 2. Configurar o experimento

Consulte o `best_params.json` gerado e copie os valores para `src/config.py`.
Por exemplo, se a busca para EWC no MNIST retornou:

```json
"best_params": {
    "batch_size": 64,
    "epochs": 20,
    "ewc_lambda": 400.0,
    "lr": 0.005
}
```

Atualize `config.py` com:

```python
DATASET = 'mnist'
STRATEGY = 'ewc'
SEEDS = [0, 42, 1337, 2024, 999]
EPOCHS = 20
BATCH_SIZE = 64
LR = 0.005
EWC_LAMBDA = 400.0
```

### 3. Treinar

Com os hiperparâmetros configurados, execute o treino completo:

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
