"""
Gera as figuras do artigo com fontes legíveis para minipage LaTeX (~49% da largura).
Saída: figures_article/ (raiz do projeto)
"""

import shutil
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Caminhos
SRC_DIR      = Path(__file__).parent
PROJECT_ROOT = SRC_DIR.parent
DATA_ROOT    = PROJECT_ROOT / "results" / "analysis_data"
OUT_DIR      = PROJECT_ROOT / "figures_article"
OUT_DIR.mkdir(exist_ok=True)

SEEDS = [0, 42, 1337, 2024, 999]
N_TASKS = {"cifar10": 5, "cifar100": 5}

STRAT_LABEL = {"naive": "Naive", "ewc": "EWC", "lwf": "LwF",
               "der": "DER++", "replay": "ER"}
COLORS = {
    "naive":  "#7f7f7f",
    "ewc":    "#1f77b4",
    "lwf":    "#ff7f0e",
    "der":    "#2ca02c",
    "replay": "#9467bd",
}

# Estilo global dos gráficos
mpl.rcParams.update({
    "font.size":        14,
    "axes.titlesize":   15,
    "axes.labelsize":   14,
    "xtick.labelsize":  12,
    "ytick.labelsize":  12,
    "legend.fontsize":  12,
    "figure.titlesize": 16,
    "font.family":      "serif",
    "axes.grid":        True,
    "grid.alpha":       0.25,
    "axes.spines.top":  False,
    "axes.spines.right":False,
    "savefig.dpi":      200,
    "savefig.bbox":     "tight",
})


def save(fig, name):
    """Salva a figura em figures_article/ e fecha."""
    out = OUT_DIR / f"{name}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[ok] figures_article/{name}.png gerado")


# Grupo 1: comparação entre datasets (cross_dataset_a.png e cross_dataset_f.png)
def plot_cross_dataset():
    """Gráficos de barras de A_k e F_k médios por dataset e estratégia."""
    mpl.rcParams.update({
        "font.size":       13,
        "axes.titlesize":  14,
        "axes.labelsize":  13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
    })

    agg_df  = pd.read_csv(DATA_ROOT / "task_tables" / "aggregate_summary.csv")
    datasets = sorted(agg_df["dataset"].unique())
    strategies = ["naive", "ewc", "lwf", "der", "replay"]

    for metric, suffix, ylabel in [
        ("A_k_mean", "a", "$A_k$ médio"),
        ("F_k_mean", "f", "$F_k$ médio"),
    ]:
        pivot = agg_df.pivot_table(
            index="dataset", columns="strategy", values=metric, aggfunc="first"
        )
        so = [s for s in strategies if s in pivot.columns]
        pivot = pivot.reindex(index=datasets, columns=so)
        pivot.columns = [STRAT_LABEL[s] for s in pivot.columns]

        fig, ax = plt.subplots(figsize=(9, 5))
        pivot.plot.bar(
            ax=ax,
            color=[COLORS[s] for s in so],
            edgecolor="white",
            linewidth=0.3,
        )
        ax.set_title(f"Comparação entre Datasets — {ylabel}")
        ax.set_ylabel(ylabel)
        ax.set_xticklabels([d.upper() for d in datasets], rotation=0)
        ax.legend(
            title="Estratégia",
            bbox_to_anchor=(1.01, 1),
            loc="upper left",
            fontsize=12,
            title_fontsize=12,
            frameon=True,
        )
        fig.tight_layout()
        save(fig, f"cross_dataset_{suffix}")


# Grupo 2: forgetting maps (fmap_cifar10_naive.png e fmap_cifar10_der.png)
def plot_fmaps():
    """Heatmaps de delta-forgetting por par (tarefa avaliada, tarefa treinada)."""
    fmap_df = pd.read_csv(DATA_ROOT / "task_tables" / "forgetting_map_long.csv")

    for strat in ["naive", "der"]:
        sub = fmap_df[
            (fmap_df["dataset"] == "cifar10") & (fmap_df["strategy"] == strat)
        ]
        if sub.empty:
            print(f"[warn] sem dados fmap cifar10/{strat}")
            continue

        agg = (
            sub.groupby(["train_task", "eval_task"])["delta_forgetting"]
            .mean()
            .reset_index()
        )
        nt = int(max(agg["train_task"].max(), agg["eval_task"].max())) + 1
        mat = np.full((nt, nt), np.nan)
        for _, r in agg.iterrows():
            mat[int(r["eval_task"]), int(r["train_task"])] = r["delta_forgetting"]

        with mpl.rc_context({
            "font.size":        16,
            "axes.titlesize":   17,
            "axes.labelsize":   15,
            "xtick.labelsize":  13,
            "ytick.labelsize":  13,
        }):
            fig, ax = plt.subplots(figsize=(7, 6))
            sns.heatmap(
                mat,
                annot=True,
                fmt=".3f",
                cmap="Reds",
                ax=ax,
                vmin=0,
                vmax=1,
                cbar_kws={"label": "$\\Delta$ Forgetting", "shrink": 0.8},
                linewidths=0.5,
                linecolor="white",
                xticklabels=range(nt),
                yticklabels=range(nt),
                annot_kws={"size": 13},
            )
        ax.collections[0].colorbar.ax.tick_params(labelsize=13)
        ax.collections[0].colorbar.set_label("$\\Delta$ Forgetting", fontsize=14)
        ax.set_xlabel("Tarefa treinada", fontsize=15)
        ax.set_ylabel("Tarefa avaliada", fontsize=15)
        ax.tick_params(axis="both", labelsize=13)
        ax.set_title(
            f"Forgetting Map — CIFAR-10 / {STRAT_LABEL[strat]}",
            fontsize=17,
            pad=12,
        )
        fig.tight_layout()
        save(fig, f"fmap_cifar10_{strat}")


# Grupos 3 e 4: matrizes de confusão
def load_mean_cm(ds, strat, task_idx):
    """Carrega a matriz de confusão do checkpoint e tira a média entre seeds."""
    cms = []
    for seed in SEEDS:
        fp = (
            DATA_ROOT
            / "confusion"
            / ds
            / strat
            / f"seed_{seed}"
            / f"confusion_task_{task_idx}.npy"
        )
        if fp.exists():
            try:
                cms.append(np.load(fp).astype(float))
            except Exception:
                pass
    return np.mean(cms, axis=0) if cms else None


def plot_confusion(ds, strat, task_idx):
    """Heatmap da matriz de confusão normalizada (classes ou blocos de tarefa)."""
    cm = load_mean_cm(ds, strat, task_idx)
    if cm is None:
        print(f"[warn] sem dados confusion {ds}/{strat}/t{task_idx}")
        return

    rs = cm.sum(axis=1, keepdims=True)
    rs[rs == 0] = 1
    cm_n = cm / rs
    nc = cm_n.shape[0]

    if nc <= 20:
        # CIFAR-10: 10 classes individuais
        rc = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 14,
              "xtick.labelsize": 12, "ytick.labelsize": 12}
        with mpl.rc_context(rc):
            fig, ax = plt.subplots(figsize=(8, 7))
            sns.heatmap(
                cm_n,
                ax=ax,
                cmap="Blues",
                vmin=0,
                vmax=1,
                cbar_kws={"label": "Proporção", "shrink": 0.8},
                square=True,
                linewidths=0.2,
                linecolor="white",
                annot=True,
                fmt=".2f",
                annot_kws={"size": 11},
            )
        ax.set_xlabel("Classe Prevista", fontsize=14)
        ax.set_ylabel("Classe Real", fontsize=14)
        ax.tick_params(axis="both", labelsize=12)
        ax.collections[0].colorbar.ax.tick_params(labelsize=12)
        ax.collections[0].colorbar.set_label("Proporção", fontsize=13)
    else:
        # CIFAR-100: blocos de tarefa
        nt = N_TASKS.get(ds, 5)
        cpt = nc // nt
        blk = np.zeros((nt, nt))
        for i in range(nt):
            for j in range(nt):
                blk[i, j] = cm_n[i * cpt:(i + 1) * cpt, j * cpt:(j + 1) * cpt].mean()

        rc = {"font.size": 15, "axes.titlesize": 16, "axes.labelsize": 14,
              "xtick.labelsize": 13, "ytick.labelsize": 13}
        with mpl.rc_context(rc):
            fig, ax = plt.subplots(figsize=(8, 7))
            sns.heatmap(
                blk,
                ax=ax,
                cmap="Blues",
                vmin=0,
                vmax=max(blk.max() * 1.1, 0.01),
                cbar_kws={"label": "Proporção média", "shrink": 0.8},
                square=True,
                linewidths=0.8,
                linecolor="white",
                annot=True,
                fmt=".3f",
                annot_kws={"size": 13},
                xticklabels=[f"T{t}" for t in range(nt)],
                yticklabels=[f"T{t}" for t in range(nt)],
            )
        ax.set_xlabel("Bloco de Tarefa Previsto", fontsize=14)
        ax.set_ylabel("Bloco de Tarefa Real", fontsize=14)
        ax.tick_params(axis="both", labelsize=13)
        ax.collections[0].colorbar.ax.tick_params(labelsize=13)
        ax.collections[0].colorbar.set_label("Proporção média", fontsize=13)

    ax.set_title(
        f"Confusão — {ds.upper()} / {STRAT_LABEL[strat]} | Após tarefa {task_idx}",
        fontsize=16,
    )
    fig.tight_layout()
    save(fig, f"confusion_{ds}_{strat}_t{task_idx}")


# Figura 5: t-SNE
def plot_tsne():
    """Re-gera o t-SNE com fontes maiores e copia para figures_article/."""
    import importlib.util, sys
    tsne_src = SRC_DIR / "plot_tsne.py"
    spec = importlib.util.spec_from_file_location("plot_tsne", tsne_src)
    mod  = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    tsne_out = PROJECT_ROOT / "results" / "analysis_data" / "tsne" / "tsne_cifar10_naive_vs_der.png"
    # força re-geração apagando o arquivo anterior
    if tsne_out.exists():
        tsne_out.unlink()
    mod.main()

    dst = OUT_DIR / "tsne_cifar10_naive_vs_der.png"
    shutil.copy(tsne_out, dst)
    print(f"[ok] figures_article/tsne_cifar10_naive_vs_der.png gerado")


def main():
    """Gera todas as figuras na ordem em que aparecem no artigo."""
    print("=== Grupo 1: cross_dataset ===")
    plot_cross_dataset()

    print("\n=== Grupo 2: forgetting maps cifar10 ===")
    plot_fmaps()

    print("\n=== Grupo 3: confusion cifar10 ===")
    plot_confusion("cifar10", "naive", 4)
    plot_confusion("cifar10", "der", 4)

    print("\n=== Grupo 4: confusion cifar100 ===")
    plot_confusion("cifar100", "naive", 9)
    plot_confusion("cifar100", "ewc", 9)

    print("\n=== Figura 5: t-SNE CIFAR-10 ===")
    plot_tsne()

    print(f"\nConcluído! 9 figuras em: {OUT_DIR}")


if __name__ == "__main__":
    main()
