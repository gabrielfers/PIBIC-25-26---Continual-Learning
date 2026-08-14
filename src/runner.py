"""
Runner: executa experimentos de forma programática, sem editar config.py manualmente.

Uso típico (dentro do notebook):
    from runner import run_experiment
    run_experiment('mnist', 'ewc')   # carrega best_params.json automaticamente
"""

import os
import json
import torch
from pathlib import Path

import config
from models import get_model
from strategies import get_benchmark, get_strategy
from utils import (
    make_eval_plugin, checkpoint_path, save_checkpoint,
    load_checkpoint, remove_checkpoint, seed_is_complete,
    backup_csvs, merge_csvs, NUM_EXPERIENCES,
)

# Resultados ficam na raiz do projeto, independentemente do cwd
RESULTS_ROOT = Path(__file__).resolve().parent.parent / 'results'

# Mapeia nomes dos hiperparâmetros específicos de cada estratégia
_STRATEGY_PARAM_KEYS = {
    'naive':  [],
    'ewc':    ['ewc_lambda'],
    'lwf':    ['alpha', 'temperature'],
    'replay': ['mem_size'],
    'der':    ['alpha', 'beta', 'mem_size'],
}


def load_best_params(dataset: str, strategy: str) -> dict:
    """
    Carrega best_params.json da busca de hiperparâmetros.
    Prefere params dataset-específicos se disponíveis; caso contrário usa MNIST.
    """
    dataset_path = RESULTS_ROOT / dataset / 'hyperparam_search' / strategy / 'best_params.json'
    mnist_path   = RESULTS_ROOT / 'mnist' / 'hyperparam_search' / strategy / 'best_params.json'

    if os.path.exists(dataset_path):
        path = dataset_path
        print(f"  [info] Usando best_params específico de {dataset.upper()}")
    elif os.path.exists(mnist_path):
        path = mnist_path
        if dataset != 'mnist':
            print(f"  [info] Usando best_params do MNIST para {dataset.upper()}")
    else:
        raise FileNotFoundError(
            f"Arquivo não encontrado: {mnist_path}\n"
            f"Execute a busca de hiperparâmetros no MNIST antes:\n"
            f"  python hyperparam_search.py --dataset mnist --strategy {strategy}"
        )

    with open(path) as f:
        data = json.load(f)
    return data['best_params']


def _apply_config(dataset: str, strategy: str, params: dict):
    """Atualiza as variáveis globais de config.py para que utils.py e demais módulos funcionem."""
    config.DATASET = dataset
    config.STRATEGY = strategy
    config.LR = params.get('lr', config.LR)
    config.BATCH_SIZE = params.get('batch_size', config.BATCH_SIZE)
    config.EPOCHS = params.get('epochs', config.EPOCHS)
    config.EWC_LAMBDA = params.get('ewc_lambda', config.EWC_LAMBDA)
    config.LWF_ALPHA = params.get('alpha', config.LWF_ALPHA)
    config.LWF_TEMP = params.get('temperature', config.LWF_TEMP)
    config.DER_ALPHA = params.get('alpha', config.DER_ALPHA)
    config.DER_BETA = params.get('beta', config.DER_BETA)
    if 'mem_size' in params:
        config.BUFFER_SIZES[dataset] = params['mem_size']


def _build_params(dataset: str, strategy: str, best: dict) -> dict:
    """Monta o dicionário de parâmetros para get_strategy()."""
    params = {
        'lr': best.get('lr', 0.001),
        'batch_size': best.get('batch_size', 32),
        'epochs': best.get('epochs', 10),
        'device': config.DEVICE,
    }
    for key in _STRATEGY_PARAM_KEYS.get(strategy, []):
        if key in best:
            params[key] = best[key]
    return params


def _run_seed(dataset, strategy, seed, params):
    """Treina uma seed completa com checkpoint de retomada."""
    log_dir = str(RESULTS_ROOT / dataset / strategy / f'seed_{seed}')

    if seed_is_complete(log_dir):
        print(f"  [skip] Seed {seed} já concluída.")
        return

    benchmark = get_benchmark(dataset, seed)
    model = get_model(dataset)
    resuming = os.path.exists(checkpoint_path(log_dir))

    if resuming:
        backup_csvs(log_dir)

    strategy_obj = get_strategy(strategy, model, make_eval_plugin(log_dir, append=resuming), params)
    start_from = load_checkpoint(log_dir, strategy_obj) + 1

    for exp in benchmark.train_stream:
        task = exp.current_experience
        if task < start_from:
            continue

        print(f"  Tarefa {task} - Classes: {exp.classes_in_this_experience}")
        strategy_obj.train(exp, num_workers=config.NUM_WORKERS)
        strategy_obj.eval(benchmark.test_stream, num_workers=config.NUM_WORKERS)

        torch.save(model.state_dict(), os.path.join(log_dir, f'model_task_{task}.pth'))
        save_checkpoint(log_dir, strategy_obj, task)

    if resuming:
        merge_csvs(log_dir)

    remove_checkpoint(log_dir)


def run_experiment(dataset: str, strategy: str, seeds: list = None):
    """
    Executa o experimento completo para uma combinação dataset + estratégia.

    - Carrega automaticamente best_params.json
    - Roda todas as seeds (com checkpoint/retomada)
    - Pula seeds já concluídas

    Parâmetros:
        dataset:  'mnist', 'fmnist', 'cifar10', 'cifar100'
        strategy: 'naive', 'ewc', 'lwf', 'replay', 'der'
        seeds:    lista de seeds (default: config.SEEDS)
    """
    if seeds is None:
        seeds = config.SEEDS

    best = load_best_params(dataset, strategy)
    _apply_config(dataset, strategy, best)
    params = _build_params(dataset, strategy, best)

    print(f"{'='*60}")
    print(f"  {dataset.upper()} + {strategy.upper()}")
    print(f"  Params: {best}")
    print(f"  Device: {config.DEVICE}")
    print(f"  Seeds:  {seeds}")
    print(f"{'='*60}")

    for seed in seeds:
        print(f"\n>>> Seed {seed}")
        _run_seed(dataset, strategy, seed, params)

    print(f"\n--- {dataset.upper()} + {strategy.upper()} finalizado ---\n")
