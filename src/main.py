import os
import torch
from pathlib import Path

import config
from models import get_model
from strategies import get_benchmark, get_strategy
from utils import (
    make_eval_plugin, checkpoint_path, save_checkpoint,
    load_checkpoint, remove_checkpoint, seed_is_complete,
    backup_csvs, merge_csvs,
)

# Resultados ficam na raiz do projeto, independentemente do cwd
RESULTS_ROOT = Path(__file__).resolve().parent.parent / 'results'


# Hiperparâmetros específicos de cada estratégia (além dos gerais em config.py)
STRATEGY_PARAMS = {
    'naive': {},
    'ewc': {'ewc_lambda': config.EWC_LAMBDA},
    'lwf': {'alpha': config.LWF_ALPHA, 'temperature': config.LWF_TEMP},
    'replay': {'mem_size': config.BUFFER_SIZES[config.DATASET]},
    'der': {'alpha': config.DER_ALPHA, 'beta': config.DER_BETA, 'mem_size': config.BUFFER_SIZES[config.DATASET]},
}


def build_params():
    params = dict(lr=config.LR, batch_size=config.BATCH_SIZE, epochs=config.EPOCHS, device=config.DEVICE)
    params.update(STRATEGY_PARAMS.get(config.STRATEGY, {}))
    return params


# --- Treino ---

def run_seed(seed, params):
    log_dir = str(RESULTS_ROOT / config.DATASET / config.STRATEGY / f'seed_{seed}')

    if seed_is_complete(log_dir):
        print(f"  [skip] Seed {seed} já concluída.")
        return

    benchmark = get_benchmark(config.DATASET, seed)
    model = get_model(config.DATASET)
    resuming = os.path.exists(checkpoint_path(log_dir))

    # Protege os CSVs antigos antes que o CSVLogger os sobrescreva
    if resuming:
        backup_csvs(log_dir)

    strategy = get_strategy(config.STRATEGY, model, make_eval_plugin(log_dir, append=resuming), params)

    # Retoma da tarefa seguinte à última salva (-1 → começa do zero)
    start_from = load_checkpoint(log_dir, strategy) + 1

    for exp in benchmark.train_stream:
        task = exp.current_experience
        if task < start_from:
            continue  # tarefa já concluída anteriormente

        print(f"Tarefa {task} - Classes: {exp.classes_in_this_experience}")
        strategy.train(exp, num_workers=config.NUM_WORKERS)
        strategy.eval(benchmark.test_stream, num_workers=config.NUM_WORKERS)

        # Salva pesos por tarefa (útil para análise, ex: t-SNE) e checkpoint de retomada
        torch.save(model.state_dict(), os.path.join(log_dir, f'model_task_{task}.pth'))
        save_checkpoint(log_dir, strategy, task)

    # Mescla os dados antigos dos CSVs com os novos da retomada
    if resuming:
        merge_csvs(log_dir)

    remove_checkpoint(log_dir)


def main():
    print(f"--- INICIANDO: {config.DATASET.upper()} + {config.STRATEGY.upper()} ---")

    params = build_params()
    for seed in config.SEEDS:
        print(f"\n>>> Executando Seed: {seed}")
        run_seed(seed, params)

    print("\n--- Experimento Finalizado ---")


if __name__ == '__main__':
    main()