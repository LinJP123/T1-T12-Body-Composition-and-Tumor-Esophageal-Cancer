from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import torch
import yaml
from torch.utils.data import DataLoader


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict pCR probability with a trained checkpoint.")
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).resolve().parent / "configs" / "external_test.yaml",
        help="External test settings. Explicit command-line arguments override the YAML values.",
    )
    parser.add_argument(
        "--experiment-dir",
        type=Path,
        default=None,
        help="FC experiment directory containing checkpoints/best_checkpoint.pt.",
    )
    parser.add_argument(
        "--crop-dir",
        type=Path,
        default=None,
        help="Prepared external test data directory.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output CSV path. Defaults to <experiment-dir>/predictions/best_checkpoint_predictions.csv.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help='Prediction device, e.g. auto, cpu or cuda.',
    )
    args = parser.parse_args()
    with args.config.open("r", encoding="utf-8") as file:
        settings = yaml.safe_load(file)
    if not isinstance(settings, dict) or settings.get("mode") != "external_test":
        parser.error("Expected mode: external_test in the prediction configuration.")
    for key in ("experiment_dir", "crop_dir"):
        value = getattr(args, key) or settings.get(key)
        if not value:
            parser.error(f"Missing {key} in {args.config}")
        setattr(args, key, Path(value))
    args.device = args.device or settings.get("device", "auto")
    return args


def external_data_config(training_data: dict[str, Any], crop_dir: Path) -> dict[str, Any]:
    source = Path(training_data["crop_dir"]).resolve()
    if source == crop_dir.resolve() or any(part.casefold() == "hb" for part in source.parts):
        raise ValueError("Expected an FC checkpoint and a separate external test cohort.")
    data = dict(training_data, crop_dir=str(crop_dir))
    for key in ("clinical_path", "label_path", "label_name", "body_feature_name",
                "image_dir_name", "tummor_mask_dir_name", "fat_mask_dir_name", "muscle_mask_dir_name"):
        if data.get(key) and Path(data[key]).is_absolute():
            data[key] = Path(data[key]).name
    if data.get("body_feature_path"):
        data["body_feature_path"] = str(crop_dir / Path(data["body_feature_path"]).name)
    return data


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


def build_model(
    dataset: Any,
    model_config: dict[str, Any],
    device: torch.device,
) -> torch.nn.Module:
    from multimodal_risk_network import MultiModalRiskNetwork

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


def write_prediction_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.DictWriter(file, fieldnames=["ID", "label", "pred_probability"])
        writer.writeheader()
        writer.writerows(rows)


@torch.no_grad()
def predict(
    model: torch.nn.Module,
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


def main() -> None:
    args = parse_args()
    from data import EsophagealCancerDataset

    experiment_dir = args.experiment_dir
    checkpoint_path = experiment_dir / "checkpoints" / "best_checkpoint.pt"
    output_path = args.output or experiment_dir / "predictions" / "best_checkpoint_predictions.csv"

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = checkpoint["config"]
    device = resolve_device(args.device)
    dataset = EsophagealCancerDataset(**external_data_config(config["data"], args.crop_dir))
    dataset.restore_preprocessing(checkpoint)
    dataloader = DataLoader(
        dataset,
        batch_size=int(config["dataloader"].get("batch_size", 8)),
        shuffle=False,
        num_workers=int(config["dataloader"].get("num_workers", 0)),
        drop_last=False,
    )

    model = build_model(dataset, config["model"], device)
    model.load_state_dict(checkpoint["model_state_dict"])

    rows = predict(model, dataloader, device)
    write_prediction_csv(rows, output_path)

    print(f"external_test_config: {args.config}")
    print(f"checkpoint: {checkpoint_path}")
    print(f"crop_dir: {args.crop_dir}")
    print(f"device: {device}")
    print(f"cases: {len(rows)}")
    print(f"predictions_csv: {output_path}")


if __name__ == "__main__":
    main()
