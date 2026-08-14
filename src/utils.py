"""Funções utilitárias: checkpoint, backup/merge de CSVs e logging de avaliação."""

import os
import torch
from avalanche.logging import InteractiveLogger, TextLogger, CSVLogger
from avalanche.training.plugins import EvaluationPlugin
from avalanche.evaluation.metrics import accuracy_metrics, forgetting_metrics, bwt_metrics, loss_metrics

import config


# Tarefas por dataset — usadas para detectar se uma seed já foi concluída
NUM_EXPERIENCES = {'mnist': 5, 'fmnist': 5, 'cifar10': 5, 'cifar100': 10}

# Nomes dos CSVs gerados pelo Avalanche CSVLogger
_CSV_NAMES = ('eval_results.csv', 'training_results.csv')


# --- Avaliação ---

def make_eval_plugin(log_dir, append=False):
    """Cria o EvaluationPlugin do Avalanche com loggers interativo, texto e CSV."""
    os.makedirs(log_dir, exist_ok=True)
    return EvaluationPlugin(
        accuracy_metrics(minibatch=False, epoch=True, experience=True, stream=True),
        forgetting_metrics(experience=True, stream=True),
        bwt_metrics(experience=True, stream=True),
        loss_metrics(minibatch=False, epoch=True, experience=True, stream=True),
        loggers=[
            InteractiveLogger(),
            TextLogger(open(os.path.join(log_dir, 'log.txt'), 'a' if append else 'w')),
            CSVLogger(log_dir),
        ],
    )


# --- Checkpoint ---

def _find_replay_plugin(strategy):
    """Busca o plugin que possui buffer de replay (DER/Replay), ou retorna None."""
    for plugin in getattr(strategy, 'plugins', []):
        if hasattr(getattr(plugin, 'storage_policy', None), 'buffer'):
            return plugin
    return None


def checkpoint_path(log_dir):
    return os.path.join(log_dir, 'checkpoint.pt')


def save_checkpoint(log_dir, strategy, task_idx):
    """Salva modelo, otimizador e (se houver) buffer de replay."""
    ckpt = {
        'task_idx': task_idx,
        'model_state': strategy.model.state_dict(),
        'optimizer_state': strategy.optimizer.state_dict(),
    }
    plugin = _find_replay_plugin(strategy)
    if plugin is not None:
        ckpt['buffer'] = plugin.storage_policy.buffer

    torch.save(ckpt, checkpoint_path(log_dir))
    print(f"  [checkpoint] salvo após tarefa {task_idx}")


def load_checkpoint(log_dir, strategy):
    """Restaura modelo, otimizador e buffer. Retorna o índice da última tarefa concluída, ou -1."""
    path = checkpoint_path(log_dir)
    if not os.path.exists(path):
        return -1

    ckpt = torch.load(path, map_location=config.DEVICE, weights_only=False)
    strategy.model.load_state_dict(ckpt['model_state'])
    strategy.optimizer.load_state_dict(ckpt['optimizer_state'])

    if 'buffer' in ckpt:
        plugin = _find_replay_plugin(strategy)
        if plugin is not None:
            plugin.storage_policy.buffer = ckpt['buffer']

    task_idx = ckpt['task_idx']
    print(f"  [checkpoint] retomando após tarefa {task_idx}")
    return task_idx


def remove_checkpoint(log_dir):
    """Remove o checkpoint intermediário após conclusão da seed."""
    path = checkpoint_path(log_dir)
    if os.path.exists(path):
        os.remove(path)


def seed_is_complete(log_dir):
    """Verifica se todos os model_task_N.pth da seed já existem."""
    n = NUM_EXPERIENCES.get(config.DATASET, 5)
    return all(
        os.path.exists(os.path.join(log_dir, f'model_task_{i}.pth'))
        for i in range(n)
    )


# --- Backup / Merge dos CSVs (proteção contra sobrescrita do CSVLogger) ---

def backup_csvs(log_dir):
    """Move CSVs existentes para .bak antes de criar o CSVLogger (que os sobrescreve)."""
    for fname in _CSV_NAMES:
        src = os.path.join(log_dir, fname)
        bak = src + '.bak'
        # Se já existe .bak de uma retomada anterior, o .csv atual é parcial → descarta
        if os.path.exists(bak):
            if os.path.exists(src):
                os.remove(src)
            continue
        if os.path.exists(src):
            os.rename(src, bak)


def merge_csvs(log_dir):
    """Prefixa os dados antigos (.bak) nos CSVs novos gerados pelo CSVLogger."""
    for fname in _CSV_NAMES:
        csv_path = os.path.join(log_dir, fname)
        bak_path = csv_path + '.bak'
        if not os.path.exists(bak_path):
            continue

        old_lines = open(bak_path).read().strip().splitlines()
        old_data = old_lines[1:] if len(old_lines) > 1 else []  # sem cabeçalho
        if not old_data:
            os.remove(bak_path)
            continue

        new_content = open(csv_path).read().strip() if os.path.exists(csv_path) else ''
        new_lines = new_content.splitlines() if new_content else []
        header = new_lines[0] if new_lines else old_lines[0]
        new_data = new_lines[1:] if len(new_lines) > 1 else []

        with open(csv_path, 'w') as f:
            f.write(header + '\n')
            for line in old_data:
                f.write(line + '\n')
            for line in new_data:
                f.write(line + '\n')

        os.remove(bak_path)
        print(f"  [csv-merge] {fname}: {len(old_data)} linhas restauradas + {len(new_data)} novas")
