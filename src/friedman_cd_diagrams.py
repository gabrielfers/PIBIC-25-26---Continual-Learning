from pathlib import Path

import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
matplotlib.rcParams['font.family'] = 'DejaVu Sans'

from autorank import autorank, plot_stats, create_report

# Resultados e figuras ficam na raiz do projeto
ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = ROOT / 'results' / 'analysis_data' / 'task_tables' / 'seed_summary.csv'
FIG_DIR = ROOT / 'figures_article'

df = pd.read_csv(CSV_PATH)

strategy_labels = {
    'naive':  'Naive',
    'ewc':    'EWC',
    'lwf':    'LwF',
    'replay': 'ER',
    'der':    'DER++',
}
df['strategy'] = df['strategy'].map(strategy_labels)
strategies = ['Naive', 'EWC', 'LwF', 'ER', 'DER++']


def build_pivot(metric):
    """Monta a tabela dataset x estratégia para a métrica dada."""
    pivot = df.pivot_table(
        index=['dataset', 'seed'],
        columns='strategy',
        values=metric,
    )[strategies]
    pivot.columns.name = None
    return pivot.reset_index(drop=True)


def save_cd_diagram(result, filename):
    """Salva o diagrama de Critical Difference em figures_article/."""
    fig, ax = plt.subplots(figsize=(5, 2.5))
    plot_stats(result, allow_insignificant=True, ax=ax)
    fig.savefig(filename, dpi=300, bbox_inches='tight', transparent=False)
    plt.close(fig)
    print(f"Saved: {filename}")


# F_k (menor = melhor)
print("=" * 60)
print("F_k — Forgetting (lower is better)")
pivot_fk = build_pivot('F_k')
result_fk = autorank(pivot_fk, alpha=0.05, verbose=True, order='ascending')
print(create_report(result_fk))

save_cd_diagram(
    result_fk,
    filename=FIG_DIR / 'friedman_ranking_forgetting.png',
)

# A_k (maior = melhor)
print("=" * 60)
print("A_k — Accuracy (higher is better)")
pivot_ak = build_pivot('A_k')
result_ak = autorank(pivot_ak, alpha=0.05, verbose=True, order='descending')
print(create_report(result_ak))

save_cd_diagram(
    result_ak,
    filename=FIG_DIR / 'friedman_ranking_accuracy.png',
)
