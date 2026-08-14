# Continual Learning — Análise Estrutural do Esquecimento Catastrófico

Repositório com o código e os resultados dos experimentos de **Aprendizado Contínuo** (*Continual Learning*) desenvolvidos no PIBIC 25/26, comparando estratégias clássicas em benchmarks de classificação de imagens.

## Contexto

O principal desafio do Aprendizado Contínuo é o **Esquecimento Catastrófico** (*Catastrophic Forgetting*): ao aprender novas tarefas sequencialmente, redes neurais tendem a sobrescrever os pesos que eram importantes para tarefas anteriores, degradando drasticamente o desempenho já adquirido. Diversas estratégias foram propostas para mitigar esse fenômeno — desde regularização de pesos até replay de exemplos antigos — mas o grau e o padrão de esquecimento variam conforme a estratégia, o dataset e a ordem das tarefas.

### Pergunta de Pesquisa

> Como o esquecimento se manifesta ao longo do treinamento contínuo e quais classes e tarefas são mais afetadas em diferentes estratégias de Continual Learning?

Para respondê-la, os experimentos vão além da métrica convencional de acurácia média, utilizando matrizes de confusão evolutivas, projeções de espaço latente (t-SNE) e forgetting maps. O passo a passo para reproduzir os resultados está em [workflow.md](workflow.md).

## Estrutura do Projeto

```
src/
  config.py                  # Hiperparâmetros e configuração do experimento ativo
  main.py                    # Loop de treino principal (multi-seed, com checkpoint)
  runner.py                  # Execução programática (usado pelo notebook)
  run_experiments.ipynb      # Notebook plug-and-play para rodar todos os experimentos
  models.py                  # Arquiteturas: SimpleMLP (MNIST/FMNIST), SlimResNet18 (CIFAR)
  strategies.py              # Benchmarks e estratégias via Avalanche
  utils.py                   # Checkpoint, logging e backup/merge de CSVs
  hyperparam_search.py       # Busca de hiperparâmetros (random/grid search)
  extractors.py              # Extração de métricas por classe, matrizes de confusão e embeddings
  plot_tsne.py               # Projeções t-SNE individuais por estratégia/dataset
  plot_article_figures.py    # Gera as figuras do artigo
  friedman_cd_diagrams.py    # Teste de Friedman + diagramas de CD (ranking de estratégias)
notebooks/                   # Pipeline de análise em 5 etapas (extração -> tabelas -> visualização)
results/                     # Resultados por dataset/estratégia/seed + dados de análise
figures_article/             # Figuras geradas para o artigo
workflow.md                  # Guia de reprodução dos experimentos
requirements.txt             # Dependências
```

## Datasets

| Dataset   | Classes | Tarefas | Modelo       |
|-----------|---------|---------|--------------|
| MNIST     | 10      | 5       | SimpleMLP    |
| FMNIST    | 10      | 5       | SimpleMLP    |
| CIFAR-10  | 10      | 5       | SlimResNet18 |
| CIFAR-100 | 100     | 10      | SlimResNet18 |

Todos no cenário **Class-Incremental (Split-Task)**: as classes são divididas em experiências sequenciais sem sobreposição, com ordem fixada por seed.

## Estratégias

- **Naive** — fine-tuning sequencial sem proteção contra esquecimento.
- **EWC** (*Elastic Weight Consolidation*) — regularização baseada na matriz de Fisher.
- **LwF** (*Learning without Forgetting*) — destilação de conhecimento entre tarefas.
- **Replay** (ER) — armazena exemplos antigos em buffer de memória.
- **DER** (DER++) — replay com logits armazenados.

Implementadas via [Avalanche](https://avalanche.continual.ai/).

## Instalação

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

O `requirements.txt` usa PyTorch com CUDA 12.4; para CPU, ajuste o `--index-url` conforme a [documentação do PyTorch](https://pytorch.org/get-started/locally/). As etapas de análise também usam `pandas`, `matplotlib`, `seaborn`, `scikit-learn`, `jupyter` e `autorank`.

## Uso

Existem duas formas de rodar os experimentos: o **notebook plug-and-play** (recomendado) ou a execução **manual via terminal**. O guia completo, incluindo a geração das análises e figuras, está em [workflow.md](workflow.md).

### Opção A: Notebook plug-and-play (recomendado)

Abra `src/run_experiments.ipynb` e execute célula a célula. Cada célula roda uma combinação **dataset + estratégia** completa (5 seeds), usando automaticamente os melhores hiperparâmetros (`best_params.json`) encontrados na busca do MNIST.

> - Seeds já concluídas são **puladas automaticamente**.
> - Se a execução parar no meio, basta rodar a mesma célula novamente — o **checkpoint** retoma de onde parou.
> - GPU é detectada automaticamente quando disponível.

### Opção B: Execução manual via terminal

#### 1. Busca de hiperparâmetros

Verifique se já existe um `best_params.json` para a combinação desejada (os resultados da busca do MNIST já estão versionados):

```bash
cat results/mnist/hyperparam_search/ewc/best_params.json
```

Se o arquivo já existir, **pule para o passo 2**. Caso contrário, execute a busca:

```bash
cd src
python hyperparam_search.py --dataset mnist --strategy ewc --n_trials 50
```

A busca testa combinações aleatórias com 1 seed e salva os resultados em `results/{dataset}/hyperparam_search/{strategy}/`. Ao final, o arquivo `best_params.json` contém a melhor combinação encontrada.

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

- `model_task_N.pth` — pesos do modelo após cada tarefa
- `eval_results.csv` — acurácia e forgetting por tarefa
- `training_results.csv` — loss e acurácia por época
- `log.txt` — log textual completo

O sistema de **checkpoint** permite retomar execuções interrompidas sem perda de dados.

## Análise e Figuras

Após o treino, o pipeline de análise gera os artefatos usados no artigo:

1. **Extração** (`src/extractors.py`): métricas por classe, matrizes de confusão e embeddings para cada checkpoint, salvos em `results/analysis_data/`.
2. **Tabelas de pesquisa** (`notebooks/01` a `04`): consolidam $A_k$, $F_k$, BWT e forgetting maps por tarefa.
3. **Visualização** (`notebooks/05`, `src/plot_tsne.py`, `src/plot_article_figures.py`): curvas de desempenho, forgetting maps, matrizes de confusão e t-SNE, salvos em `figures_article/`.
4. **Ranking estatístico** (`src/friedman_cd_diagrams.py`): teste de Friedman e diagramas de Critical Difference comparando as estratégias.

Cada camada de visualização responde a um aspecto da pergunta de pesquisa:

- **Matrizes de confusão evolutivas** (ao final de cada tarefa): distinguem erros *inter-task* (classes antigas confundidas com novas, indicando esquecimento temporal) de erros *intra-task* (confusão entre classes semanticamente similares).
- **Forgetting map**: identifica qual tarefa treinada causou o colapso de cada tarefa anterior.
- **Curvas de desempenho por tarefa**: mostram o momento e o padrão do esquecimento (abrupto, gradual ou estável).
- **Projeções t-SNE**: revelam geometricamente se as classes esquecidas perderam separabilidade no espaço de representações ou foram sobrepostas por classes novas.

A triangulação desses artefatos permite separar o esquecimento **semântico** (ex.: confundir "Pullover" com "Casaco" no FMNIST) do **viés temporal** (classes antigas reclassificadas como pertencentes à tarefa mais recente).

## Resultados

Os resultados ficam organizados em `results/` (na raiz do projeto):

```
results/{dataset}/{strategy}/seed_{N}/
  eval_results.csv
  training_results.csv
  model_task_0.pth ... model_task_K.pth
```

Os CSVs de resultados e as tabelas consolidadas (`analysis_data/task_tables/`) estão versionados; os pesos dos modelos (`.pth`) e demais artefatos de análise não são versionados e podem ser regenerados seguindo o [workflow.md](workflow.md).

### Métricas

- **Average Accuracy** ($A_k$) — acurácia média sobre todas as tarefas após o treino final.
- **Forgetting** ($F_k$) — queda média de desempenho nas tarefas anteriores.
- **BWT** (*Backward Transfer*) — transferência (negativa) do aprendizado atual para tarefas já aprendidas.

## Reprodutibilidade

Cada experimento é executado com 5 seeds fixas (`0, 42, 1337, 2024, 999`) para estimar média e desvio padrão das métricas. A ordem das classes em cada benchmark é determinada pela seed, garantindo que todos os métodos sejam avaliados sob a mesma sequência de tarefas.
