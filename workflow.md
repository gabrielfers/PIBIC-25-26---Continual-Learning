# Workflow de Reprodução

Guia passo a passo para reproduzir os experimentos e as figuras do artigo, partindo do zero.

## Pré-requisitos

- Python 3.10+
- GPU com CUDA 12.4 (opcional; sem GPU os experimentos rodam em CPU, porém muito mais lentos)

## 1. Ambiente

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt

# Dependências das etapas de análise
pip install pandas matplotlib seaborn scikit-learn jupyter autorank
```

## 2. Busca de hiperparâmetros

Os `best_params.json` do MNIST já estão versionados em `results/mnist/hyperparam_search/`. Para reproduzir a busca (ou buscar para outro dataset):

```bash
cd src
python hyperparam_search.py --dataset mnist --strategy all --n_trials 20
```

Saída: `results/{dataset}/hyperparam_search/{strategy}/search_results.csv` e `best_params.json`.

## 3. Treinamento

Todos os comandos abaixo assumem o diretório `src/` como diretório de trabalho. Os resultados são sempre salvos em `results/`, na raiz do projeto.

### Opção A: Notebook (recomendado)

Abra `src/run_experiments.ipynb`, execute a célula de Setup e depois as células das combinações desejadas. Os melhores hiperparâmetros são carregados automaticamente; seeds já concluídas são puladas e execuções interrompidas retomam do checkpoint.

### Opção B: Terminal

Edite `src/config.py` com os valores do `best_params.json` da combinação desejada e execute:

```bash
python main.py
```

Saída por seed em `results/{dataset}/{strategy}/seed_{N}/`:

| Arquivo | Conteúdo |
|---|---|
| `model_task_K.pth` | pesos após a tarefa K (usados nas análises) |
| `eval_results.csv` | acurácia/forgetting/BWT por tarefa |
| `training_results.csv` | loss e acurácia por época |
| `log.txt` | log completo do Avalanche |

Para reproduzir o artigo completo, repita para as 20 combinações (4 datasets x 5 estratégias).

## 4. Extração dos artefatos de análise

Com os pesos treinados, gere métricas por classe, matrizes de confusão e embeddings para cada checkpoint:

```bash
python extractors.py --dataset all --strategy all --checkpoints all
```

Saída em `results/analysis_data/{classes,confusion,embeddings}/{dataset}/{strategy}/seed_{N}/`.

Use `--checkpoints last` para processar apenas o checkpoint final (mais rápido).

## 5. Tabelas de pesquisa

Execute em ordem os notebooks da pasta `notebooks/` (raiz do repositório):

1. `01_extract_class_metrics.ipynb` — métricas por classe
2. `02_extract_confusion_matrices.ipynb` — matrizes de confusão evolutivas
3. `03_extract_embeddings_for_tsne.ipynb` — embeddings para t-SNE
4. `04_build_task_level_research_tables.ipynb` — tabelas $A_k$, $F_k$, BWT e forgetting map

As tabelas consolidadas saem em `results/analysis_data/task_tables/`.

## 6. Figuras

A partir de `src/`:

```bash
python plot_tsne.py               # t-SNE individuais em results/analysis_data/tsne/
python plot_article_figures.py    # figuras do artigo em figures_article/ (raiz)
python friedman_cd_diagrams.py    # diagramas de Critical Difference (teste de Friedman)
```

O notebook `05_visualize_research_results.ipynb` gera as visualizações complementares (curvas de desempenho por tarefa, resumos gerais).

## Resumo do fluxo

```
hyperparam_search.py          -> best_params.json
main.py / run_experiments.ipynb -> pesos + CSVs por seed
extractors.py                 -> métricas por classe, confusão, embeddings
notebooks/01-04               -> tabelas de pesquisa
plot_tsne.py + plot_article_figures.py -> figuras do artigo
friedman_cd_diagrams.py       -> ranking estatístico das estratégias
```
