# Uso:
#   python hyperparam_search.py --dataset mnist --strategy ewc --n_trials 20
#   python hyperparam_search.py --dataset cifar10 --strategy all --n_trials 15

import os
import csv
import json
import time
import random

import argparse
import itertools
from datetime import datetime
from pathlib import Path

import torch
from avalanche.logging import CSVLogger
from avalanche.training.plugins import EvaluationPlugin
from avalanche.evaluation.metrics import accuracy_metrics, forgetting_metrics, bwt_metrics, loss_metrics

from models import get_model
from strategies import get_benchmark, get_strategy

# Resultados ficam na raiz do projeto, independentemente do cwd
RESULTS_ROOT = Path(__file__).resolve().parent.parent / 'results'

# Faixas de busca por estratégia (valores frequentes na literatura de CL)
SEARCH_SPACES = {
    'naive': {
        'lr':         [0.001, 0.005, 0.01, 0.05],
        'epochs':     [5, 10, 20],
        'batch_size': [32, 64],
    },
    'ewc': {
        'lr':           [0.001, 0.005, 0.01],
        'epochs':       [5, 10, 20],
        'batch_size':   [32, 64],
        'ewc_lambda':   [10.0, 100.0, 400.0, 1000.0, 5000.0],
    },
    'lwf': {
        'lr':           [0.001, 0.005, 0.01],
        'epochs':       [5, 10, 20],
        'batch_size':   [32, 64],
        'alpha':        [0.5, 1.0, 2.0, 5.0],
        'temperature':  [1.0, 2.0, 4.0],
    },
    'replay': {
        'lr':           [0.001, 0.005, 0.01],
        'epochs':       [5, 10, 20],
        'batch_size':   [32, 64],
        'mem_size':     [200, 500, 1000, 2000],
    },
    'der': {
        'lr':           [0.001, 0.005, 0.01],
        'epochs':       [5, 10, 20],
        'batch_size':   [32, 64],
        'alpha':        [0.1, 0.3, 0.5, 1.0],
        'beta':         [0.5, 1.0],
        'mem_size':     [200, 500, 1000, 2000],
    },
}

SEARCH_SEED = 42
NUM_WORKERS = 2


def sample_params(strategy_name, n_trials):
    """Random search sem repetição; se budget >= total de combos, faz grid search."""
    space = SEARCH_SPACES[strategy_name]
    keys = sorted(space.keys())
    total = 1
    for k in keys:
        total *= len(space[k])

    if n_trials >= total:
        print(f"  Budget ({n_trials}) >= total ({total}): grid search completo.")
        combos = list(itertools.product(*[space[k] for k in keys]))
        return [dict(zip(keys, combo)) for combo in combos]

    seen, samples = set(), []
    random.seed(SEARCH_SEED)
    while len(samples) < n_trials:
        combo = tuple(random.choice(space[k]) for k in keys)
        if combo not in seen:
            seen.add(combo)
            samples.append(dict(zip(keys, combo)))
    return samples


def make_eval_plugin(log_dir=None):
    loggers = [CSVLogger(log_dir)] if log_dir else []
    return EvaluationPlugin(
        accuracy_metrics(minibatch=False, epoch=False, experience=True, stream=True),
        forgetting_metrics(experience=True, stream=True),
        bwt_metrics(experience=True, stream=True),
        loss_metrics(minibatch=False, epoch=False, experience=True, stream=True),
        loggers=loggers,
    )


def extract_final_metrics(results):
    """Extrai accuracy, forgetting e BWT médios do stream de teste (última avaliação)."""
    acc = fgt = bwt = None
    for k, v in results.items():
        if 'Top1_Acc_Stream/eval_phase/test_stream' in k:
            acc = v
        if 'StreamForgetting/eval_phase/test_stream' in k:
            fgt = v
        if 'StreamBWT/eval_phase/test_stream' in k:
            bwt = v
    return acc, fgt, bwt


def run_single_experiment(dataset, strategy_name, params, seed, log_dir=None):
    """Treina todas as tarefas sequencialmente e retorna (avg_accuracy, avg_forgetting, avg_bwt)."""
    if log_dir:
        os.makedirs(log_dir, exist_ok=True)

    benchmark = get_benchmark(dataset, seed)
    model = get_model(dataset)
    strategy = get_strategy(strategy_name, model, make_eval_plugin(log_dir), params)

    # Treina tarefa a tarefa; results da última eval contém as métricas finais
    results = None
    for exp in benchmark.train_stream:
        strategy.train(exp, num_workers=NUM_WORKERS)
        results = strategy.eval(benchmark.test_stream, num_workers=NUM_WORKERS)
        if log_dir:
            torch.save(model.state_dict(), os.path.join(log_dir, f'model_task_{exp.current_experience}.pth'))

    return extract_final_metrics(results)


def fmt(v):
    return f"{v:.4f}" if v is not None else "N/A"


def run_search(dataset, strategy_name, n_trials):
    """Testa N combinações (random search) com 1 seed e salva CSV + best_params.json."""
    print(f"\n{'=' * 60}")
    print(f"  BUSCA: {dataset.upper()} + {strategy_name.upper()} | {n_trials} trials")
    print(f"{'=' * 60}\n")

    param_combos = sample_params(strategy_name, n_trials)
    param_keys = sorted(SEARCH_SPACES[strategy_name].keys())

    search_dir = str(RESULTS_ROOT / dataset / 'hyperparam_search' / strategy_name)
    os.makedirs(search_dir, exist_ok=True)

    fieldnames = ['trial', 'avg_accuracy', 'avg_forgetting', 'avg_bwt', 'time_seconds'] + param_keys
    best_acc, best_trial = -1, None

    with open(os.path.join(search_dir, 'search_results.csv'), 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()

        for i, params in enumerate(param_combos, 1):
            param_str = ', '.join(f"{k}={params[k]}" for k in param_keys)
            print(f"  Trial {i}/{len(param_combos)}: {param_str}")

            t0 = time.time()
            avg_acc, avg_fgt, avg_bwt = run_single_experiment(dataset, strategy_name, params, SEARCH_SEED)
            elapsed = time.time() - t0

            row = dict(trial=i, avg_accuracy=fmt(avg_acc), avg_forgetting=fmt(avg_fgt), avg_bwt=fmt(avg_bwt), time_seconds=f"{elapsed:.1f}")
            row.update(params)
            writer.writerow(row)
            f.flush()

            print(f"    -> Acc: {fmt(avg_acc)} | Fgt: {fmt(avg_fgt)} | BWT: {fmt(avg_bwt)} | {elapsed:.0f}s")

            acc_val = avg_acc or 0
            if acc_val > best_acc:
                best_acc = acc_val
                best_trial = {**params, 'trial': i, 'avg_accuracy': acc_val, 'avg_forgetting': avg_fgt, 'avg_bwt': avg_bwt}

    if not best_trial:
        print("\n  Nenhum resultado válido.")
        return None

    best_params = {k: best_trial[k] for k in param_keys}
    best_info = {
        'strategy': strategy_name,
        'dataset': dataset,
        'search_seed': SEARCH_SEED,
        'n_trials': len(param_combos),
        'best_trial': best_trial['trial'],
        'best_avg_accuracy': best_trial['avg_accuracy'],
        'best_avg_forgetting': best_trial['avg_forgetting'],
        'best_avg_bwt': best_trial['avg_bwt'],
        'best_params': best_params,
        'timestamp': datetime.now().isoformat(),
    }

    best_file = os.path.join(search_dir, 'best_params.json')
    with open(best_file, 'w') as f:
        json.dump(best_info, f, indent=2)

    print(f"\n  >>> MELHOR: Trial {best_trial['trial']} | Acc: {best_acc:.4f}")
    print(f"  >>> Params: {best_params}")
    print(f"\n  Copie os valores de best_params para config.py e execute main.py para treinar com múltiplas seeds.")
    return best_trial


def main():
    parser = argparse.ArgumentParser(description='Busca de hiperparâmetros para estratégias de Continual Learning.')
    parser.add_argument('--dataset', default='mnist', choices=['mnist', 'fmnist', 'cifar10', 'cifar100'])
    parser.add_argument('--strategy', default='ewc', choices=['naive', 'ewc', 'lwf', 'replay', 'der', 'all'])
    parser.add_argument('--n_trials', type=int, default=20)
    parser.add_argument('--threads', type=int, default=8)
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    strategies = list(SEARCH_SPACES.keys()) if args.strategy == 'all' else [args.strategy]

    for strat in strategies:
        run_search(args.dataset, strat, args.n_trials)


if __name__ == '__main__':
    main()
