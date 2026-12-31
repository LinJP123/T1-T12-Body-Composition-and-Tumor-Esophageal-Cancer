from __future__ import annotations

import argparse
import csv
import shutil
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter

from data import EsophagealCancerDataset
from multimodal_risk_network import MultiModalRiskNetwork


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train multimodal binary pCR classifier.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parent / "configs" / "clinical.yaml")
    return parser.parse_args()


def load_config(config_path: Path) -> dict[str, Any]:
    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)
    if config.get("mode", "train") != "train":
        raise ValueError("External test configuration. Run predict.py --config configs/external_test.yaml instead.")
    for section in ("experiment", "data", "dataloader", "model", "train"):
        if section not in config:
            raise ValueError(f"Missing {section!r} section in {config_path}")
    data_dir = Path(config["data"]["crop_dir"]).resolve()
    if any(part.casefold() == "hb" for part in data_dir.parts):
        raise ValueError("HB is reserved for external testing. Use FC data for training.")
    return config


def resolve_device(device_name: str) -> torch.device:
    if device_name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_name)


def move_batch_to_device(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    tensor_keys = {
        "image",
        "tumor_mask",
        "fat_mask",
        "muscle_mask",
        "clinical_features",
        "body_features",
        "label",
    }
    return {key: value.to(device) if key in tensor_keys else value for key, value in batch.items()}


def label_counts(dataset: EsophagealCancerDataset, indices: list[int]) -> tuple[int, int]:
    labels = dataset.labels[indices]
    positive_count = int((labels == 1).sum())
    negative_count = int((labels == 0).sum())
    return positive_count, negative_count


def binary_auc(scores: torch.Tensor, labels: torch.Tensor) -> float | None:
    scores_cpu = scores.detach().flatten().cpu()
    labels_cpu = labels.detach().flatten().cpu().int()
    positive_scores = scores_cpu[labels_cpu == 1]
    negative_scores = scores_cpu[labels_cpu == 0]
    positive_count = int(positive_scores.numel())
    negative_count = int(negative_scores.numel())
    if positive_count == 0 or negative_count == 0:
        return None

    wins = 0.0
    for score in positive_scores:
        wins += float((score > negative_scores).sum())
        wins += 0.5 * float((score == negative_scores).sum())
    return wins / float(positive_count * negative_count)


def youden_threshold(scores: torch.Tensor, labels: torch.Tensor) -> tuple[float, float]:
    scores_cpu = scores.detach().flatten().cpu()
    labels_cpu = labels.detach().flatten().cpu().float()
    if int((labels_cpu == 1).sum()) == 0 or int((labels_cpu == 0).sum()) == 0:
        return 0.5, 0.0

    thresholds = torch.unique(scores_cpu).sort().values
    best_threshold = float(thresholds[0])
    best_youden = -float("inf")
    for threshold in thresholds:
        predictions = (scores_cpu >= threshold).float()
        positives = labels_cpu == 1
        negatives = labels_cpu == 0
        tp = int(((predictions == 1) & positives).sum())
        tn = int(((predictions == 0) & negatives).sum())
        fp = int(((predictions == 1) & negatives).sum())
        fn = int(((predictions == 0) & positives).sum())
        sensitivity = tp / float(tp + fn) if tp + fn > 0 else 0.0
        specificity = tn / float(tn + fp) if tn + fp > 0 else 0.0
        youden = sensitivity + specificity - 1.0
        if youden > best_youden:
            best_youden = youden
            best_threshold = float(threshold)
    return best_threshold, best_youden


def classification_metrics(scores: torch.Tensor, labels: torch.Tensor, threshold: float | None = None) -> dict[str, Any]:
    scores_cpu = scores.detach().flatten().cpu()
    labels_cpu = labels.detach().flatten().cpu().float()
    if threshold is None:
        threshold, youden = youden_threshold(scores_cpu, labels_cpu)
    else:
        _, youden = youden_threshold(scores_cpu, labels_cpu)
    predictions = (scores_cpu >= threshold).float()
    positives = labels_cpu == 1
    negatives = labels_cpu == 0
    tp = int(((predictions == 1) & positives).sum())
    tn = int(((predictions == 0) & negatives).sum())
    fp = int(((predictions == 1) & negatives).sum())
    fn = int(((predictions == 0) & positives).sum())
    total = max(int(labels_cpu.numel()), 1)
    return {
        "accuracy": float((predictions == labels_cpu).sum()) / total,
        "auc": binary_auc(scores_cpu, labels_cpu),
        "sensitivity": None if tp + fn == 0 else tp / float(tp + fn),
        "specificity": None if tn + fp == 0 else tn / float(tn + fp),
        "threshold": threshold,
        "youden_index": youden,
        "positive_count": int(positives.sum()),
        "negative_count": int(negatives.sum()),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def save_split_csv(
    dataset: EsophagealCancerDataset,
    indices: list[int],
    output_path: Path,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["dataset_index", "case_id", "label"])
        writer.writeheader()
        for index in indices:
            writer.writerow(
                {
                    "dataset_index": index,
                    "case_id": dataset.case_ids[index],
                    "label": int(dataset.labels[index]),
                }
            )


def save_split_csvs(
    dataset: EsophagealCancerDataset,
    train_indices: list[int],
    val_indices: list[int],
    output_dir: Path,
) -> tuple[Path, Path]:
    train_path = output_dir / "train_split.csv"
    val_path = output_dir / "val_split.csv"
    save_split_csv(dataset, train_indices, train_path)
    save_split_csv(dataset, val_indices, val_path)
    return train_path, val_path


def write_metrics_csv(metrics: list[dict[str, Any]], output_path: Path) -> None:
    if not metrics:
        return
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(metrics[0].keys())
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)


def write_prediction_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["ID", "label", "pred_probability"]
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_checkpoint(
    output_path: Path,
    model: MultiModalRiskNetwork,
    optimizer: torch.optim.Optimizer,
    config: dict[str, Any],
    dataset: EsophagealCancerDataset,
    epoch: int,
    metrics: dict[str, Any],
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "metrics": {k: str(v) if isinstance(v, Path) else v for k, v in metrics.items()},
            "preprocessing": dataset.preprocessing,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": config,
            "active_modalities": dataset.active_modalities,
            "use_image_channel": dataset.use_image,
            "clinical_num_features": dataset.clinical_num_features,
            "body_num_features": dataset.body_num_features,
            "clinical_feature_names": dataset.clinical_encoding.feature_columns,
            "body_feature_names": dataset.body_feature_columns,
            "target": "pCR",
        },
        output_path,
    )


def best_metric_value(
    epoch_metrics: dict[str, Any],
    best_metric: str,
    has_validation: bool,
) -> tuple[float | None, bool, str]:
    metric = best_metric.lower()
    key_prefix = "val" if has_validation else "train"
    key = f"{key_prefix}_{metric}"
    if key not in epoch_metrics:
        raise ValueError(
            'experiment.best_metric must be one of "loss", "auc", "accuracy", '
            '"sensitivity", or "specificity".'
        )
    value = epoch_metrics.get(key)
    higher_is_better = metric != "loss"
    return (None if value is None else float(value)), higher_is_better, key


def stratified_train_val_indices(
    labels: torch.Tensor,
    val_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    indices = list(range(len(labels)))
    if val_ratio <= 0:
        return indices, []

    label_values = labels.cpu().numpy().astype(int)
    try:
        from sklearn.model_selection import train_test_split

        train_indices, val_indices = train_test_split(
            indices,
            test_size=val_ratio,
            random_state=seed,
            stratify=label_values,
        )
        return list(train_indices), list(val_indices)
    except Exception:
        generator = torch.Generator().manual_seed(seed)
        train_indices: list[int] = []
        val_indices: list[int] = []
        for label_value in sorted(set(label_values.tolist())):
            group = [index for index in indices if int(label_values[index]) == int(label_value)]
            order = torch.randperm(len(group), generator=generator).tolist()
            shuffled = [group[i] for i in order]
            val_count = max(1, round(len(shuffled) * val_ratio))
            val_indices.extend(shuffled[:val_count])
            train_indices.extend(shuffled[val_count:])
        return train_indices, val_indices


def stratified_kfold_indices(
    labels: torch.Tensor,
    n_splits: int,
    seed: int,
) -> list[tuple[list[int], list[int]]]:
    indices = list(range(len(labels)))
    label_values = labels.cpu().numpy().astype(int)
    try:
        from sklearn.model_selection import StratifiedKFold

        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        return [
            (train_index.tolist(), val_index.tolist())
            for train_index, val_index in splitter.split(indices, label_values)
        ]
    except Exception:
        generator = torch.Generator().manual_seed(seed)
        folds: list[list[int]] = [[] for _ in range(n_splits)]
        for label_value in sorted(set(label_values.tolist())):
            group = [index for index in indices if int(label_values[index]) == int(label_value)]
            order = torch.randperm(len(group), generator=generator).tolist()
            for position, group_index in enumerate(order):
                folds[position % n_splits].append(group[group_index])

        splits: list[tuple[list[int], list[int]]] = []
        all_indices = set(indices)
        for fold_indices in folds:
            val_indices = sorted(fold_indices)
            train_indices = sorted(all_indices - set(val_indices))
            splits.append((train_indices, val_indices))
        return splits


def make_dataloader(
    dataset: EsophagealCancerDataset,
    indices: list[int],
    dataloader_config: dict[str, Any],
    shuffle: bool,
) -> DataLoader | None:
    if not indices:
        return None
    return DataLoader(
        Subset(dataset, indices),
        batch_size=int(dataloader_config.get("batch_size", 8)),
        shuffle=shuffle,
        num_workers=int(dataloader_config.get("num_workers", 0)),
        drop_last=False,
    )


def build_model(
    dataset: EsophagealCancerDataset,
    model_config: dict[str, Any],
    device: torch.device,
) -> MultiModalRiskNetwork:
    embed_dim = int(model_config["embed_dim"])
    image_encoder_num_heads = int(model_config["image_encoder_num_heads"])
    fusion_num_heads = int(model_config["fusion_num_heads"])
    for key, num_heads in (
        ("image_encoder_num_heads", image_encoder_num_heads),
        ("fusion_num_heads", fusion_num_heads),
    ):
        if num_heads <= 0:
            raise ValueError(f"model.{key} must be positive, got {num_heads}.")
        if embed_dim % num_heads != 0:
            raise ValueError(
                f"model.embed_dim ({embed_dim}) must be divisible by model.{key} ({num_heads})."
            )

    return MultiModalRiskNetwork(
        clinical_in_features=dataset.clinical_num_features,
        volume_in_features=dataset.body_num_features,
        input_size=tuple(model_config["input_size"]),
        patch_size=tuple(model_config["patch_size"]),
        embed_dim=embed_dim,
        image_encoder_depth=int(model_config["image_encoder_depth"]),
        image_encoder_num_heads=image_encoder_num_heads,
        fusion_depth=int(model_config["fusion_depth"]),
        fusion_num_heads=fusion_num_heads,
        risk_hidden_dim=int(model_config["risk_hidden_dim"]),
        dropout=float(model_config["dropout"]),
        active_modalities=dataset.active_modalities,
        use_image_channel=dataset.use_image,
    ).to(device)


def run_epoch(
    model: MultiModalRiskNetwork,
    dataloader: DataLoader,
    device: torch.device,
    criterion: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    max_batches: int,
) -> dict[str, Any]:
    is_train = optimizer is not None
    model.train(is_train)
    running_loss = 0.0
    batch_count = 0
    all_scores: list[torch.Tensor] = []
    all_labels: list[torch.Tensor] = []

    for batch_idx, raw_batch in enumerate(dataloader):
        if max_batches > 0 and batch_idx >= max_batches:
            break

        batch = move_batch_to_device(raw_batch, device)
        labels = batch["label"].float().view(-1)
        with torch.set_grad_enabled(is_train):
            scores, logits = model(
                image=batch.get("image"),
                tumor_mask=batch.get("tumor_mask"),
                fat_mask=batch.get("fat_mask"),
                muscle_mask=batch.get("muscle_mask"),
                clinical_features=batch.get("clinical_features"),
                volume_features=batch.get("body_features"),
                return_logit=True,
            )
            logits = logits.view(-1)
            loss = criterion(logits, labels)
            if is_train:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()

        running_loss += float(loss.detach().cpu())
        batch_count += 1
        all_scores.append(scores.detach().view(-1).cpu())
        all_labels.append(labels.detach().view(-1).cpu())

    mean_loss = running_loss / max(batch_count, 1)
    if not all_labels:
        return {"loss": mean_loss, "batches": batch_count}

    scores_tensor = torch.cat(all_scores, dim=0)
    labels_tensor = torch.cat(all_labels, dim=0)
    metrics = classification_metrics(scores_tensor, labels_tensor)
    metrics.update(
        {
            "loss": mean_loss,
            "batches": batch_count,
            "score_min": float(scores_tensor.min()),
            "score_max": float(scores_tensor.max()),
        }
    )
    return metrics


@torch.no_grad()
def collect_epoch_predictions(
    model: MultiModalRiskNetwork,
    dataloader: DataLoader,
    device: torch.device,
) -> list[dict[str, Any]]:
    model.eval()
    rows: list[dict[str, Any]] = []
    for raw_batch in dataloader:
        batch = move_batch_to_device(raw_batch, device)
        scores = model(
            image=batch.get("image"),
            tumor_mask=batch.get("tumor_mask"),
            fat_mask=batch.get("fat_mask"),
            muscle_mask=batch.get("muscle_mask"),
            clinical_features=batch.get("clinical_features"),
            volume_features=batch.get("body_features"),
        )
        case_ids = raw_batch["case_id"]
        labels = raw_batch["label"].detach().view(-1).cpu()
        probabilities = scores.detach().view(-1).cpu()
        for case_id, label, probability in zip(case_ids, labels, probabilities):
            rows.append(
                {
                    "ID": case_id,
                    "label": int(float(label)),
                    "pred_probability": float(probability),
                }
            )
    return rows


def write_tensorboard_hparams(
    writer: SummaryWriter,
    config: dict[str, Any],
    dataset: EsophagealCancerDataset,
    train_indices: list[int],
    val_indices: list[int],
    device: torch.device,
    train_positive_count: int,
    train_negative_count: int,
    val_positive_count: int,
    val_negative_count: int,
) -> None:
    data_config = config["data"]
    dataloader_config = config["dataloader"]
    model_config = config["model"]
    train_config = config["train"]
    experiment_config = config["experiment"]
    cv_config = config.get("cross_validation", {})
    hparams = {
        "experiment/name": experiment_config.get("name", "default_experiment"),
        "experiment/best_metric": experiment_config.get("best_metric"),
        "cross_validation/enabled": cv_config.get("enabled", False),
        "cross_validation/n_splits": cv_config.get("n_splits", 5),
        "data/cases": len(dataset),
        "data/train_cases": len(train_indices),
        "data/val_cases": len(val_indices),
        "data/train_positive_count": train_positive_count,
        "data/train_negative_count": train_negative_count,
        "data/val_positive_count": val_positive_count,
        "data/val_negative_count": val_negative_count,
        "data/active_modalities": "x".join(dataset.active_modalities),
        "data/use_image_channel": dataset.use_image,
        "data/use_body_features": data_config.get("use_body_features", True),
        "data/label_name": data_config.get("label_name"),
        "data/label_path": data_config.get("label_path"),
        "data/target_column": data_config.get("target_column", "pCR"),
        "dataloader/batch_size": dataloader_config.get("batch_size"),
        "dataloader/num_workers": dataloader_config.get("num_workers"),
        "model/embed_dim": model_config.get("embed_dim"),
        "model/image_encoder_depth": model_config.get("image_encoder_depth"),
        "model/fusion_depth": model_config.get("fusion_depth"),
        "model/dropout": model_config.get("dropout"),
        "train/epochs": train_config.get("epochs"),
        "train/seed": train_config.get("seed"),
        "train/val_ratio": train_config.get("val_ratio"),
        "train/lr": train_config.get("lr"),
        "train/weight_decay": train_config.get("weight_decay"),
        "train/max_batches": train_config.get("max_batches"),
        "train/device": str(device),
        "train/use_pos_weight": train_config.get("use_pos_weight", True),
        "train/early_stopping_enabled": train_config.get("early_stopping", {}).get("enabled", False),
        "train/early_stopping_patience": train_config.get("early_stopping", {}).get("patience", 8),
        "train/early_stopping_min_delta": train_config.get("early_stopping", {}).get("min_delta", 0.0),
    }
    writer.add_hparams(hparams, {"hparams/initialized": 1.0}, run_name="hparams")


def write_tensorboard_epoch_metrics(writer: SummaryWriter, epoch_metrics: dict[str, Any]) -> None:
    epoch = int(epoch_metrics["epoch"])
    for split in ("train", "val"):
        for metric in (
            "loss",
            "auc",
            "accuracy",
            "sensitivity",
            "specificity",
            "threshold",
            "youden_index",
            "score_min",
            "score_max",
        ):
            value = epoch_metrics.get(f"{split}_{metric}")
            if value is not None:
                writer.add_scalar(f"{metric}/{split}", float(value), epoch)
    writer.add_scalar("best/is_best", float(epoch_metrics.get("is_best", 0)), epoch)


def clean_legacy_root_outputs(experiment_dir: Path) -> None:
    for legacy_output_path in (
        experiment_dir / "best_checkpoint.pt",
        experiment_dir / "last_checkpoint.pt",
        experiment_dir / "epoch_metrics.csv",
        experiment_dir / "train_val_split.csv",
        experiment_dir / "epoch_dropped_cases.csv",
        experiment_dir / "epoch_case_usage.csv",
    ):
        if legacy_output_path.is_file():
            legacy_output_path.unlink()


def train_one_split(
    args: argparse.Namespace,
    config: dict[str, Any],
    dataset: EsophagealCancerDataset,
    train_indices: list[int],
    val_indices: list[int],
    experiment_dir: Path,
    device: torch.device,
    run_seed: int,
    run_name: str,
) -> dict[str, Any]:
    dataloader_config = config["dataloader"]
    model_config = config["model"]
    train_config = config["train"]
    experiment_config = config["experiment"]

    experiment_dir.mkdir(parents=True, exist_ok=True)
    clean_legacy_root_outputs(experiment_dir)
    config_dir = experiment_dir / "config"
    checkpoint_dir = experiment_dir / "checkpoints"
    metrics_dir = experiment_dir / "metrics"
    prediction_dir = metrics_dir / "epoch_predictions"
    split_dir = experiment_dir / "splits"
    tensorboard_run_dir = experiment_dir / "tensorboard" / "run"
    for output_dir in (config_dir, checkpoint_dir, metrics_dir, prediction_dir, split_dir, tensorboard_run_dir):
        output_dir.mkdir(parents=True, exist_ok=True)

    config_used_path = config_dir / "config_used.yaml"
    best_checkpoint_path = checkpoint_dir / "best_checkpoint.pt"
    last_checkpoint_path = checkpoint_dir / "last_checkpoint.pt"
    metrics_csv_path = metrics_dir / "epoch_metrics.csv"
    shutil.copy2(args.config, config_used_path)
    train_split_path, val_split_path = save_split_csvs(dataset, train_indices, val_indices, split_dir)

    dataset.fit_preprocessing(train_indices)
    torch.manual_seed(run_seed)
    train_loader = make_dataloader(dataset, train_indices, dataloader_config, shuffle=bool(dataloader_config.get("shuffle", True)))
    train_eval_loader = make_dataloader(dataset, train_indices, dataloader_config, shuffle=False)
    val_loader = make_dataloader(dataset, val_indices, dataloader_config, shuffle=False)
    if train_loader is None:
        raise ValueError("Training split is empty")
    if train_eval_loader is None:
        raise ValueError("Training evaluation split is empty")

    model = build_model(dataset, model_config, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_config["lr"]),
        weight_decay=float(train_config["weight_decay"]),
    )

    train_positive_count, train_negative_count = label_counts(dataset, train_indices)
    val_positive_count, val_negative_count = label_counts(dataset, val_indices) if val_indices else (0, 0)
    pos_weight = None
    if bool(train_config.get("use_pos_weight", True)):
        pos_weight = torch.tensor(
            [train_negative_count / max(train_positive_count, 1)],
            dtype=torch.float32,
            device=device,
        )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    print(f"config: {args.config}")
    print(f"run_name: {run_name}")
    print(f"experiment_dir: {experiment_dir}")
    print(f"device: {device}")
    print(f"cases: {len(dataset)}")
    print(f"train_cases: {len(train_indices)}")
    print(f"val_cases: {len(val_indices)}")
    print(f"train_positive_count: {train_positive_count}")
    print(f"train_negative_count: {train_negative_count}")
    print(f"val_positive_count: {val_positive_count}")
    print(f"val_negative_count: {val_negative_count}")
    print(f"active_modalities: {dataset.active_modalities}")
    print(f"use_image_channel: {dataset.use_image}")
    print(f"body_num_features: {dataset.body_num_features}")
    print(f"use_pos_weight: {bool(train_config.get('use_pos_weight', True))}")
    print(f"pos_weight: {None if pos_weight is None else float(pos_weight.item())}")

    tensorboard_writer = SummaryWriter(log_dir=str(tensorboard_run_dir))
    write_tensorboard_hparams(
        tensorboard_writer,
        config,
        dataset,
        train_indices,
        val_indices,
        device,
        train_positive_count,
        train_negative_count,
        val_positive_count,
        val_negative_count,
    )

    epochs = int(train_config["epochs"])
    max_batches = int(train_config.get("max_batches", -1))
    best_metric = str(experiment_config.get("best_metric", "auc"))
    best_value = None
    best_epoch = None
    best_metric_key = None
    best_epoch_metrics: dict[str, Any] | None = None
    epoch_metrics_log: list[dict[str, Any]] = []
    early_stopping_config = train_config.get("early_stopping", {})
    early_stopping_enabled = bool(early_stopping_config.get("enabled", False))
    early_stopping_patience = int(early_stopping_config.get("patience", 8))
    early_stopping_min_delta = float(early_stopping_config.get("min_delta", 0.0))
    epochs_without_improvement = 0
    completed_epoch = 0

    for epoch in range(epochs):
        completed_epoch = epoch + 1
        print(f"epoch {epoch + 1}/{epochs}")
        train_stats = run_epoch(model, train_loader, device, criterion, optimizer, max_batches)
        val_stats = run_epoch(model, val_loader, device, criterion, None, -1) if val_loader is not None else None
        epoch_label = f"epoch_{epoch + 1:03d}"
        train_prediction_path = prediction_dir / f"{epoch_label}_train_predictions.csv"
        write_prediction_csv(
            collect_epoch_predictions(model, train_eval_loader, device),
            train_prediction_path,
        )
        val_prediction_path = None
        if val_loader is not None:
            val_prediction_path = prediction_dir / f"{epoch_label}_val_predictions.csv"
            write_prediction_csv(
                collect_epoch_predictions(model, val_loader, device),
                val_prediction_path,
            )
        print(
            f"train: batches={train_stats['batches']}, loss={train_stats['loss']:.4f}, "
            f"auc={train_stats.get('auc')}, acc={train_stats.get('accuracy')}, "
            f"threshold={train_stats.get('threshold')}, "
            f"pos={train_stats.get('positive_count')}, neg={train_stats.get('negative_count')}, "
            f"score_range=({train_stats.get('score_min'):.4f},{train_stats.get('score_max'):.4f})"
        )
        if val_stats:
            print(
                f"val: batches={val_stats['batches']}, loss={val_stats['loss']:.4f}, "
                f"auc={val_stats.get('auc')}, acc={val_stats.get('accuracy')}, "
                f"threshold={val_stats.get('threshold')}, "
                f"pos={val_stats.get('positive_count')}, neg={val_stats.get('negative_count')}, "
                f"score_range=({val_stats.get('score_min'):.4f},{val_stats.get('score_max'):.4f})"
            )

        epoch_metrics = {
            "epoch": epoch + 1,
            "train_loss": train_stats.get("loss"),
            "train_batches": train_stats.get("batches"),
            "train_auc": train_stats.get("auc"),
            "train_accuracy": train_stats.get("accuracy"),
            "train_sensitivity": train_stats.get("sensitivity"),
            "train_specificity": train_stats.get("specificity"),
            "train_threshold": train_stats.get("threshold"),
            "train_youden_index": train_stats.get("youden_index"),
            "train_positive_count": train_stats.get("positive_count"),
            "train_negative_count": train_stats.get("negative_count"),
            "train_score_min": train_stats.get("score_min"),
            "train_score_max": train_stats.get("score_max"),
            "val_loss": val_stats.get("loss") if val_stats else None,
            "val_batches": val_stats.get("batches") if val_stats else None,
            "val_auc": val_stats.get("auc") if val_stats else None,
            "val_accuracy": val_stats.get("accuracy") if val_stats else None,
            "val_sensitivity": val_stats.get("sensitivity") if val_stats else None,
            "val_specificity": val_stats.get("specificity") if val_stats else None,
            "val_threshold": val_stats.get("threshold") if val_stats else None,
            "val_youden_index": val_stats.get("youden_index") if val_stats else None,
            "val_positive_count": val_stats.get("positive_count") if val_stats else None,
            "val_negative_count": val_stats.get("negative_count") if val_stats else None,
            "val_score_min": val_stats.get("score_min") if val_stats else None,
            "val_score_max": val_stats.get("score_max") if val_stats else None,
            "train_predictions_csv": train_prediction_path,
            "val_predictions_csv": val_prediction_path,
        }
        current_value, higher_is_better, metric_key = best_metric_value(
            epoch_metrics,
            best_metric=best_metric,
            has_validation=val_loader is not None,
        )
        is_best = False
        if current_value is not None:
            is_best = (
                best_value is None
                or (higher_is_better and current_value > best_value + early_stopping_min_delta)
                or (not higher_is_better and current_value < best_value - early_stopping_min_delta)
            )
        if is_best:
            best_value = current_value
            best_epoch = epoch + 1
            best_metric_key = metric_key
            best_epoch_metrics = dict(epoch_metrics)
            save_checkpoint(best_checkpoint_path, model, optimizer, config, dataset, epoch + 1, epoch_metrics)
            print(f"best saved: epoch={best_epoch}, {best_metric_key}={best_value:.4f}")

        epoch_metrics["is_best"] = int(is_best)
        epoch_metrics["best_metric_key"] = metric_key
        epoch_metrics_log.append(epoch_metrics)
        write_metrics_csv(epoch_metrics_log, metrics_csv_path)
        write_tensorboard_epoch_metrics(tensorboard_writer, epoch_metrics)
        tensorboard_writer.flush()
        if is_best:
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if early_stopping_enabled and epochs_without_improvement >= early_stopping_patience:
            print(
                f"early stopping: no improvement in {best_metric_key} "
                f"for {early_stopping_patience} epochs"
            )
            break

    save_checkpoint(
        last_checkpoint_path,
        model,
        optimizer,
        config,
        dataset,
        completed_epoch,
        epoch_metrics_log[-1] if epoch_metrics_log else {},
    )
    tensorboard_writer.close()
    print(f"config_used: {config_used_path}")
    print(f"best_checkpoint: {best_checkpoint_path}")
    print(f"last_checkpoint: {last_checkpoint_path}")
    print(f"metrics_csv: {metrics_csv_path}")
    print(f"epoch_predictions_dir: {prediction_dir}")
    print(f"train_split_csv: {train_split_path}")
    print(f"val_split_csv: {val_split_path}")
    print(f"tensorboard_dir: {tensorboard_run_dir}")

    return {
        "run_name": run_name,
        "experiment_dir": str(experiment_dir),
        "train_cases": len(train_indices),
        "val_cases": len(val_indices),
        "train_positive_count": train_positive_count,
        "train_negative_count": train_negative_count,
        "val_positive_count": val_positive_count,
        "val_negative_count": val_negative_count,
        "best_epoch": best_epoch,
        "completed_epoch": completed_epoch,
        "best_metric_key": best_metric_key,
        "best_metric_value": best_value,
        "best_train_loss": best_epoch_metrics.get("train_loss") if best_epoch_metrics else None,
        "best_train_auc": best_epoch_metrics.get("train_auc") if best_epoch_metrics else None,
        "best_train_accuracy": best_epoch_metrics.get("train_accuracy") if best_epoch_metrics else None,
        "best_val_loss": best_epoch_metrics.get("val_loss") if best_epoch_metrics else None,
        "best_val_auc": best_epoch_metrics.get("val_auc") if best_epoch_metrics else None,
        "best_val_accuracy": best_epoch_metrics.get("val_accuracy") if best_epoch_metrics else None,
        "best_checkpoint": str(best_checkpoint_path),
        "last_checkpoint": str(last_checkpoint_path),
    }


def write_cross_validation_summary(summaries: list[dict[str, Any]], output_path: Path) -> None:
    write_metrics_csv(summaries, output_path)
    val_aucs = [float(summary["best_val_auc"]) for summary in summaries if summary.get("best_val_auc") is not None]
    if not val_aucs:
        return
    values = torch.tensor(val_aucs, dtype=torch.float32)
    aggregate_path = output_path.with_name("cross_validation_aggregate.csv")
    aggregate = [
        {
            "metric": "best_val_auc",
            "fold_count": len(val_aucs),
            "mean": float(values.mean()),
            "std": float(values.std(unbiased=False)) if len(val_aucs) > 1 else 0.0,
            "min": float(values.min()),
            "max": float(values.max()),
        }
    ]
    write_metrics_csv(aggregate, aggregate_path)


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    train_config = config["train"]
    experiment_config = config["experiment"]
    device = resolve_device(str(train_config["device"]))
    seed = int(train_config["seed"])
    torch.manual_seed(seed)

    experiment_dir = Path(experiment_config.get("output_root", "experiments")) / str(
        experiment_config.get("name", "default_experiment")
    )
    experiment_dir.mkdir(parents=True, exist_ok=True)
    clean_legacy_root_outputs(experiment_dir)

    dataset = EsophagealCancerDataset(**config["data"])
    labels = torch.from_numpy(dataset.labels)
    cv_config = config.get("cross_validation", {})
    use_cross_validation = bool(cv_config.get("enabled", False))

    if use_cross_validation:
        n_splits = int(cv_config.get("n_splits", 5))
        if n_splits < 2:
            raise ValueError("cross_validation.n_splits must be >= 2")
        splits = stratified_kfold_indices(labels=labels, n_splits=n_splits, seed=seed)
        root_config_dir = experiment_dir / "config"
        root_metrics_dir = experiment_dir / "metrics"
        root_config_dir.mkdir(parents=True, exist_ok=True)
        root_metrics_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.config, root_config_dir / "config_used.yaml")
        print(f"cross_validation: enabled, n_splits={n_splits}")
        summaries: list[dict[str, Any]] = []
        for fold_index, (train_indices, val_indices) in enumerate(splits, start=1):
            fold_dir = experiment_dir / f"fold_{fold_index}"
            print(f"fold {fold_index}/{n_splits}")
            summaries.append(
                train_one_split(
                    args=args,
                    config=config,
                    dataset=dataset,
                    train_indices=train_indices,
                    val_indices=val_indices,
                    experiment_dir=fold_dir,
                    device=device,
                    run_seed=seed + fold_index - 1,
                    run_name=f"fold_{fold_index}",
                )
            )
        summary_path = root_metrics_dir / "cross_validation_summary.csv"
        write_cross_validation_summary(summaries, summary_path)
        print(f"cross_validation_summary_csv: {summary_path}")
        print(f"cross_validation_aggregate_csv: {summary_path.with_name('cross_validation_aggregate.csv')}")
        return

    train_indices, val_indices = stratified_train_val_indices(
        labels=labels,
        val_ratio=float(train_config["val_ratio"]),
        seed=seed,
    )
    train_one_split(
        args=args,
        config=config,
        dataset=dataset,
        train_indices=train_indices,
        val_indices=val_indices,
        experiment_dir=experiment_dir,
        device=device,
        run_seed=seed,
        run_name="single_split",
    )


if __name__ == "__main__":
    main()
