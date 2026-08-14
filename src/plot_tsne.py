"""
Gera t-SNE individuais (um arquivo por estratégia/dataset) para o artigo.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE

BASE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "analysis_data")
EMB_DIR = os.path.join(BASE_DIR, "embeddings")
OUT_DIR = os.path.join(BASE_DIR, "tsne")

os.makedirs(OUT_DIR, exist_ok=True)

STRATEGY_LABELS = {
    "der":    "DER++",
    "replay": "ER",
    "ewc":    "EWC",
    "naive":  "Naive",
    "lwf":    "LwF",
}

DATASET_LABELS = {
    "cifar10":  "CIFAR-10",
    "cifar100": "CIFAR-100",
    "mnist":    "MNIST",
    "fmnist":   "Fashion-MNIST",
}


def load_embeddings(dataset, strategy, seed, task):
    """Carrega features e labels salvos pelo extractors.py para um checkpoint."""
    path = os.path.join(EMB_DIR, dataset, strategy, f"seed_{seed}",
                        f"embeddings_task_{task}.npz")
    data = np.load(path)
    return data["features"], data["labels"]


def stratified_sample(features, labels, n=2000, random_state=42):
    """Amostra n pontos mantendo o número de exemplos por classe balanceado."""
    rng = np.random.default_rng(random_state)
    classes = np.unique(labels)
    per_class = max(1, n // len(classes))
    idx = []
    for c in classes:
        c_idx = np.where(labels == c)[0]
        chosen = rng.choice(c_idx, size=min(per_class, len(c_idx)), replace=False)
        idx.append(chosen)
    idx = np.concatenate(idx)
    if len(idx) > n:
        idx = rng.choice(idx, size=n, replace=False)
    return features[idx], labels[idx]


def run_tsne(features):
    """Projeta os embeddings para 2D com t-SNE (parâmetros fixos para reprodutibilidade)."""
    tsne = TSNE(
        n_components=2,
        perplexity=30,
        max_iter=1000,
        random_state=42,
        init="pca",
        learning_rate="auto",
    )
    return tsne.fit_transform(features)


def plot_single(ax, emb2d, labels, classes_per_task, n_tasks, title):
    """Desenha a projeção colorida por tarefa no eixo dado."""
    cmap = plt.get_cmap("tab10")
    task_ids = labels // classes_per_task
    for t in range(n_tasks):
        mask = task_ids == t
        ax.scatter(
            emb2d[mask, 0], emb2d[mask, 1],
            c=[cmap(t)],
            marker="o",
            alpha=0.5,
            s=10,
            label=f"Tarefa {t + 1}",
        )
    ax.set_title(title, fontsize=16)
    ax.legend(loc="lower right", fontsize=13, markerscale=1.5)
    ax.set_facecolor("white")
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_xlabel("")
    ax.set_ylabel("")
    for spine in ax.spines.values():
        spine.set_visible(False)


def make_individual_plot(dataset, strategy, task, classes_per_task, n_tasks, out_file):
    """Gera o t-SNE de uma estratégia/dataset a partir do checkpoint final."""
    if os.path.exists(out_file):
        print(f"  [skip] já existe.")
        return

    strategy_label = STRATEGY_LABELS.get(strategy, strategy.upper())
    dataset_label  = DATASET_LABELS.get(dataset, dataset.upper())

    print(f"  Carregando {dataset}/{strategy}/seed_0/task_{task} ...")
    features, labels = load_embeddings(dataset, strategy, seed=0, task=task)

    if np.isnan(features).any() or features.var() == 0:
        print(f"  [skip] embeddings inválidos (NaN ou variância zero) — checkpoint corrompido.")
        return

    if len(features) > 2000:
        print(f"  Amostrando 2000 de {len(features)} pontos ...")
        features, labels = stratified_sample(features, labels, n=2000)

    print(f"  Rodando t-SNE ({len(features)} pontos) ...")
    emb2d = run_tsne(features)

    fig, ax = plt.subplots(figsize=(7, 6))
    fig.patch.set_facecolor("white")
    title = f"{dataset_label} — {strategy_label} — após tarefa {task + 1}"
    plot_single(ax, emb2d, labels, classes_per_task, n_tasks, title)

    plt.tight_layout()
    plt.savefig(out_file, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  [ok] Salvo em {out_file}")


def main():
    """Gera os painéis de t-SNE para todas as combinações do artigo."""
    targets = [
        # (dataset, strategy, task, classes_per_task, n_tasks)
        ("cifar10",  "naive",  4, 2,  5),
        ("cifar10",  "ewc",    4, 2,  5),
        ("cifar10",  "lwf",    4, 2,  5),
        ("cifar10",  "replay", 4, 2,  5),
        ("cifar10",  "der",    4, 2,  5),

        ("mnist",    "naive",  4, 2,  5),
        ("mnist",    "ewc",    4, 2,  5),
        ("mnist",    "lwf",    4, 2,  5),
        ("mnist",    "replay", 4, 2,  5),
        ("mnist",    "der",    4, 2,  5),

        ("fmnist",   "naive",  4, 2,  5),
        ("fmnist",   "ewc",    4, 2,  5),
        ("fmnist",   "lwf",    4, 2,  5),
        ("fmnist",   "replay", 4, 2,  5),
        ("fmnist",   "der",    4, 2,  5),

        ("cifar100", "naive",  9, 10, 10),
        ("cifar100", "ewc",    9, 10, 10),
        ("cifar100", "lwf",    9, 10, 10),
        ("cifar100", "replay", 9, 10, 10),
        ("cifar100", "der",    9, 10, 10),
    ]

    for dataset, strategy, task, cpt, n_tasks in targets:
        label = STRATEGY_LABELS.get(strategy, strategy.upper())
        print(f"\n=== {dataset.upper()} — {label} (tarefa {task + 1}) ===")
        out_file = os.path.join(OUT_DIR, f"tsne_{dataset}_{strategy}_task{task}.png")
        make_individual_plot(dataset, strategy, task, cpt, n_tasks, out_file)

    print("\nConcluído! Arquivos gerados em:", OUT_DIR)


if __name__ == "__main__":
    main()
