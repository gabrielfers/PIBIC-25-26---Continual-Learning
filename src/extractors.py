"""Pipeline unificado de extração para as análises pós-treino.

Para cada (dataset, estratégia, seed, checkpoint), faz uma única passada de
inferência sobre os loaders de teste e gera artefatos de:
- acurácia / forgetting por classe
- matriz de confusão
- amostras de embeddings (penúltima camada)
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

import config
from models import get_model
from strategies import get_benchmark

NUM_CLASSES_BY_DATASET = {
    "mnist": 10,
    "fmnist": 10,
    "cifar10": 10,
    "cifar100": 100,
}

DATASETS = ["mnist", "fmnist", "cifar10", "cifar100"]
STRATEGIES = ["naive", "ewc", "lwf", "replay", "der"]

RESULTS_ROOT = Path(__file__).resolve().parent.parent / "results"
ANALYSIS_ROOT = RESULTS_ROOT / "analysis_data"


def _extract_features_and_logits(model: torch.nn.Module, x: torch.Tensor, dataset: str):
    """Extrai embeddings da penúltima camada e logits, conforme a arquitetura."""
    if dataset in ("mnist", "fmnist"):
        layers = list(model.features.children())
        h = x
        for layer in layers[:-1]:
            h = layer(h)
        logits = layers[-1](h)
        return h, logits

    net = model.net
    h = net.conv1(x)
    h = net.bn1(h)
    h = net.relu(h)
    h = net.maxpool(h)
    h = net.layer1(h)
    h = net.layer2(h)
    h = net.layer3(h)
    h = net.layer4(h)
    h = net.avgpool(h)
    feat = torch.flatten(h, 1)
    logits = net.fc(feat)
    return feat, logits


def _forgetting_matrix(acc_matrix: np.ndarray) -> np.ndarray:
    """Forgetting por classe: melhor acurácia histórica menos a acurácia atual."""
    if acc_matrix.shape[0] == 0:
        return np.zeros_like(acc_matrix)
    peak = np.maximum.accumulate(acc_matrix, axis=0)
    return peak - acc_matrix


def _resolve_checkpoint_spec(spec: str, available_tasks: list[int]) -> list[int]:
    """Converte a spec de checkpoints ('all', 'last', 'mid' ou índices) em lista de tarefas."""
    if not spec or spec == "all":
        return available_tasks

    target: list[int] = []
    for item in spec.split(","):
        item = item.strip().lower()
        if not item:
            continue
        if item == "last":
            target.append(available_tasks[-1])
        elif item == "mid":
            target.append(available_tasks[len(available_tasks) // 2])
        else:
            target.append(int(item))

    valid_set = set(available_tasks)
    return sorted(set([x for x in target if x in valid_set]))


def _sample_embeddings(
    features: np.ndarray,
    labels: np.ndarray,
    preds: np.ndarray,
    scores: np.ndarray,
    num_classes: int,
    samples_per_class: int,
    max_points: int,
):
    """Amostra embeddings com limite por classe para manter o t-SNE balanceado."""
    per_class = np.zeros(num_classes, dtype=np.int64)
    keep = []

    for idx, cls in enumerate(labels):
        cls_i = int(cls)
        if cls_i < 0 or cls_i >= num_classes:
            continue
        if per_class[cls_i] >= samples_per_class:
            continue
        keep.append(idx)
        per_class[cls_i] += 1
        if len(keep) >= max_points:
            break

    if not keep:
        feat_dim = features.shape[1] if features.ndim == 2 else 0
        return (
            np.zeros((0, feat_dim), dtype=np.float32),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.int64),
            np.zeros((0,), dtype=np.float32),
        )

    keep_idx = np.asarray(keep, dtype=np.int64)
    return (
        features[keep_idx].astype(np.float32, copy=False),
        labels[keep_idx].astype(np.int64, copy=False),
        preds[keep_idx].astype(np.int64, copy=False),
        scores[keep_idx].astype(np.float32, copy=False),
    )


def _build_test_loaders(dataset: str, seed: int, batch_size: int, num_workers: int):
    """Cria um DataLoader por experiência do test_stream do benchmark."""
    benchmark = get_benchmark(dataset, seed)
    return [
        DataLoader(
            exp.dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=num_workers,
        )
        for exp in benchmark.test_stream
    ]


def _run_checkpoint_inference(
    model: torch.nn.Module,
    dataset: str,
    test_loaders: Iterable[DataLoader],
    num_classes: int,
    device: str,
    progress_prefix: str = "",
):
    """Roda inferência em todos os loaders e acumula acertos, confusão e embeddings."""
    model.eval()

    class_correct = np.zeros(num_classes, dtype=np.int64)
    class_total = np.zeros(num_classes, dtype=np.int64)
    conf = np.zeros((num_classes, num_classes), dtype=np.int64)

    feat_chunks = []
    label_chunks = []
    pred_chunks = []
    score_chunks = []

    with torch.no_grad():
        for loader_idx, loader in enumerate(test_loaders, start=1):
            for x, y, *_ in loader:
                x = x.to(device)
                y = y.to(device)

                feat, logits = _extract_features_and_logits(model, x, dataset)
                probs = torch.softmax(logits, dim=1)
                pred = torch.argmax(logits, dim=1)
                score = probs.gather(1, pred.unsqueeze(1)).squeeze(1)

                y_cpu = y.detach().cpu().to(torch.int64)
                pred_cpu = pred.detach().cpu().to(torch.int64)

                total = torch.bincount(y_cpu, minlength=num_classes).numpy()
                correct_mask = (y_cpu == pred_cpu).to(torch.int64)
                correct = torch.bincount(y_cpu, weights=correct_mask, minlength=num_classes).numpy().astype(np.int64)

                class_total += total
                class_correct += correct

                idx = (y_cpu * num_classes + pred_cpu).numpy()
                conf += np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)

                feat_chunks.append(feat.detach().cpu().numpy().astype(np.float32, copy=False))
                label_chunks.append(y_cpu.numpy())
                pred_chunks.append(pred_cpu.numpy())
                score_chunks.append(score.detach().cpu().numpy().astype(np.float32, copy=False))

            print(f"{progress_prefix} loader {loader_idx}/{len(test_loaders)} concluido")

    class_acc = np.divide(
        class_correct,
        class_total,
        out=np.zeros_like(class_correct, dtype=np.float64),
        where=class_total > 0,
    )

    features = np.concatenate(feat_chunks, axis=0) if feat_chunks else np.zeros((0, 0), dtype=np.float32)
    labels = np.concatenate(label_chunks, axis=0) if label_chunks else np.zeros((0,), dtype=np.int64)
    preds = np.concatenate(pred_chunks, axis=0) if pred_chunks else np.zeros((0,), dtype=np.int64)
    scores = np.concatenate(score_chunks, axis=0) if score_chunks else np.zeros((0,), dtype=np.float32)

    return class_acc, conf, features, labels, preds, scores


def extract_combo(
    dataset: str,
    strategy: str,
    seeds: list[int] | None = None,
    checkpoint_spec: str = "all",
    samples_per_class: int = 25,
    max_points: int = 2000,
):
    """Extrai todos os artefatos de uma combinação dataset + estratégia (todas as seeds)."""
    if dataset not in NUM_CLASSES_BY_DATASET:
        raise ValueError(f"dataset invalido: {dataset}")
    if strategy not in STRATEGIES:
        raise ValueError(f"strategy invalida: {strategy}")

    if seeds is None:
        seeds = config.SEEDS

    num_classes = NUM_CLASSES_BY_DATASET[dataset]
    batch_size = config.BATCH_SIZE
    num_workers = config.NUM_WORKERS
    device = config.DEVICE

    cls_root = ANALYSIS_ROOT / "classes" / dataset / strategy
    conf_root = ANALYSIS_ROOT / "confusion" / dataset / strategy
    emb_root = ANALYSIS_ROOT / "embeddings" / dataset / strategy
    cls_root.mkdir(parents=True, exist_ok=True)
    conf_root.mkdir(parents=True, exist_ok=True)
    emb_root.mkdir(parents=True, exist_ok=True)

    print("=" * 80)
    print(f"Extraindo artefatos unificados | {dataset.upper()} + {strategy.upper()}")
    print(f"Device: {device} | Seeds: {seeds} | Checkpoints: {checkpoint_spec}")
    print("=" * 80)

    all_rows = []
    all_final_rows = []
    total_start = time.time()

    for seed_idx, seed in enumerate(seeds, start=1):
        seed_start = time.time()
        seed_dir = RESULTS_ROOT / dataset / strategy / f"seed_{seed}"
        print(f"[seed {seed_idx}/{len(seeds)}] seed_{seed}")

        if not seed_dir.exists():
            print(f"  [skip] {seed_dir} nao encontrado")
            continue

        ckpts = sorted(seed_dir.glob("model_task_*.pth"))
        train_tasks = sorted([int(p.stem.split("_")[-1]) for p in ckpts])
        if not train_tasks:
            print("  [skip] sem checkpoints")
            continue

        target_tasks = _resolve_checkpoint_spec(checkpoint_spec, train_tasks)
        if not target_tasks:
            print(f"  [skip] nenhum checkpoint valido para spec '{checkpoint_spec}'")
            continue

        test_loaders = _build_test_loaders(dataset, seed, batch_size, num_workers)
        model = get_model(dataset).to(device)

        class_acc_history = []
        processed_tasks = []

        seed_cls_out = cls_root / f"seed_{seed}"
        seed_conf_out = conf_root / f"seed_{seed}"
        seed_emb_out = emb_root / f"seed_{seed}"
        seed_cls_out.mkdir(parents=True, exist_ok=True)
        seed_conf_out.mkdir(parents=True, exist_ok=True)
        seed_emb_out.mkdir(parents=True, exist_ok=True)

        for task_idx, train_task in enumerate(target_tasks, start=1):
            ckpt_start = time.time()
            print(f"  [ckpt {task_idx}/{len(target_tasks)}] task_{train_task}")
            state = torch.load(seed_dir / f"model_task_{train_task}.pth", map_location=device)
            model.load_state_dict(state)

            class_acc, conf, features, labels, preds, scores = _run_checkpoint_inference(
                model=model,
                dataset=dataset,
                test_loaders=test_loaders,
                num_classes=num_classes,
                device=device,
                progress_prefix="    [eval]",
            )

            class_acc_history.append(class_acc)
            processed_tasks.append(train_task)

            np.save(seed_conf_out / f"confusion_task_{train_task}.npy", conf)
            df_conf = pd.DataFrame(conf, columns=[f"pred_{i}" for i in range(num_classes)])
            df_conf.index = [f"true_{i}" for i in range(num_classes)]
            df_conf.to_csv(seed_conf_out / f"confusion_task_{train_task}.csv")

            emb_feat, emb_labels, emb_preds, emb_scores = _sample_embeddings(
                features=features,
                labels=labels,
                preds=preds,
                scores=scores,
                num_classes=num_classes,
                samples_per_class=samples_per_class,
                max_points=max_points,
            )
            np.savez_compressed(
                seed_emb_out / f"embeddings_task_{train_task}.npz",
                features=emb_feat,
                labels=emb_labels,
                preds=emb_preds,
                scores=emb_scores,
            )

            ckpt_elapsed = time.time() - ckpt_start
            print(f"    [ok] ckpt task_{train_task} salvo em {ckpt_elapsed:.1f}s")

        if not class_acc_history:
            print("  [skip] sem checkpoints processados")
            continue

        class_acc_history_np = np.stack(class_acc_history, axis=0)
        class_fgt_history_np = _forgetting_matrix(class_acc_history_np)

        rows = []
        for i, train_task in enumerate(processed_tasks):
            for cls in range(num_classes):
                rows.append([
                    dataset,
                    strategy,
                    seed,
                    int(train_task),
                    cls,
                    float(class_acc_history_np[i, cls]),
                    float(class_fgt_history_np[i, cls]),
                ])

        df_class = pd.DataFrame(
            rows,
            columns=[
                "dataset",
                "strategy",
                "seed",
                "train_task",
                "class_id",
                "class_accuracy",
                "class_forgetting",
            ],
        )
        df_class.to_csv(seed_cls_out / "class_metrics.csv", index=False)

        final_idx = len(processed_tasks) - 1
        final_rows = []
        for cls in range(num_classes):
            final_rows.append([
                dataset,
                strategy,
                seed,
                cls,
                float(class_acc_history_np[final_idx, cls]),
                float(class_fgt_history_np[final_idx, cls]),
            ])

        df_final = pd.DataFrame(
            final_rows,
            columns=[
                "dataset",
                "strategy",
                "seed",
                "class_id",
                "final_class_accuracy",
                "final_class_forgetting",
            ],
        )
        df_final = df_final.sort_values("final_class_accuracy", ascending=False)
        df_final.to_csv(seed_cls_out / "final_class_ranking.csv", index=False)

        all_rows.append(df_class)
        all_final_rows.append(df_final)

        seed_elapsed = time.time() - seed_start
        print(f"  [ok] seed_{seed} concluida em {seed_elapsed:.1f}s")

    if all_rows:
        agg = (
            pd.concat(all_rows, ignore_index=True)
            .groupby(["dataset", "strategy", "train_task", "class_id"], as_index=False)
            .agg(
                class_accuracy_mean=("class_accuracy", "mean"),
                class_accuracy_std=("class_accuracy", "std"),
                class_forgetting_mean=("class_forgetting", "mean"),
                class_forgetting_std=("class_forgetting", "std"),
            )
        )
        agg.to_csv(cls_root / "aggregate_class_metrics.csv", index=False)

    if all_final_rows:
        final_all = pd.concat(all_final_rows, ignore_index=True)
        final_all.to_csv(cls_root / "all_final_class_ranking.csv", index=False)

    total_elapsed = time.time() - total_start
    print(f"[done] {dataset}+{strategy} em {total_elapsed:.1f}s")


def extract_all(
    datasets: list[str] | None = None,
    strategies: list[str] | None = None,
    seeds: list[int] | None = None,
    checkpoint_spec: str = "all",
    samples_per_class: int = 25,
    max_points: int = 2000,
):
    """Executa extract_combo para cada par dataset x estratégia selecionado."""
    if datasets is None:
        datasets = DATASETS
    if strategies is None:
        strategies = STRATEGIES

    for dataset in datasets:
        for strategy in strategies:
            extract_combo(
                dataset=dataset,
                strategy=strategy,
                seeds=seeds,
                checkpoint_spec=checkpoint_spec,
                samples_per_class=samples_per_class,
                max_points=max_points,
            )


def _parse_args():
    parser = argparse.ArgumentParser(description="Unified post-training extractors")
    parser.add_argument("--dataset", type=str, default="all", help="mnist|fmnist|cifar10|cifar100|all")
    parser.add_argument("--strategy", type=str, default="all", help="naive|ewc|lwf|replay|der|all")
    parser.add_argument("--seeds", type=int, nargs="*", default=None, help="Subset de seeds")
    parser.add_argument(
        "--checkpoints",
        type=str,
        default="all",
        help="all | csv de indices (ex: 0,2,last)",
    )
    parser.add_argument("--samples-per-class", type=int, default=25)
    parser.add_argument("--max-points", type=int, default=2000)
    return parser.parse_args()


def main():
    args = _parse_args()

    datasets = DATASETS if args.dataset == "all" else [args.dataset]
    strategies = STRATEGIES if args.strategy == "all" else [args.strategy]

    extract_all(
        datasets=datasets,
        strategies=strategies,
        seeds=args.seeds,
        checkpoint_spec=args.checkpoints,
        samples_per_class=args.samples_per_class,
        max_points=args.max_points,
    )


if __name__ == "__main__":
    main()
