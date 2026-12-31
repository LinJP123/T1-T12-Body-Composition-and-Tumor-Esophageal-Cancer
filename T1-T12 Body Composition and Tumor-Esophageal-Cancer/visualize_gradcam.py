from __future__ import annotations

import argparse
import csv
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from PIL import Image

from data import EsophagealCancerDataset
from train import build_model, move_batch_to_device, resolve_device


IMAGE_MODALITY_ENCODERS = {
    "image": "image_encoder",
    "tumor": "tumor_encoder",
    "fat": "fat_encoder",
    "muscle": "muscle_encoder",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export Grad-CAM overlays for enabled image branches.")
    parser.add_argument(
        "experiment_dir",
        type=Path,
        nargs="?",
        default=Path('experiments/smat_tc'),
        help=(
            "Experiment directory. Defaults inside it: config/config_used.yaml, "
            "checkpoints/best_checkpoint.pt, splits/val_split.csv, output/."
        ),
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Path to best_checkpoint.pt or last_checkpoint.pt.",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional config override. Defaults to checkpoint config.")
    parser.add_argument("--case-id", type=str, default=None, help="Case ID to visualize. Defaults to dataset index.")
    parser.add_argument("--index", type=int, default=0, help="Dataset index used when --case-id is not provided.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to experiment_dir/output.",
    )
    parser.add_argument("--top-k-slices", type=int, default=3, help="Save this many highest-activation slices per modality.")
    parser.add_argument(
        "--all-val",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="When experiment_dir is given, export all cases in splits/val_split.csv by default.",
    )
    parser.add_argument("--device", type=str, default="auto")
    return parser.parse_args()


def resolve_paths(args: argparse.Namespace) -> argparse.Namespace:
    if args.experiment_dir is None:
        if args.checkpoint is None:
            raise ValueError("Provide experiment_dir or --checkpoint")
        return args

    experiment_dir = args.experiment_dir
    if args.config is None:
        args.config = experiment_dir / "config" / "config_used.yaml"
    if args.checkpoint is None:
        args.checkpoint = experiment_dir / "checkpoints" / "best_checkpoint.pt"
    if args.output_dir is None:
        args.output_dir = experiment_dir / "output"
    args.split_csv = experiment_dir / "splits" / "val_split.csv"
    return args


def load_config(args: argparse.Namespace, checkpoint: dict[str, Any]) -> dict[str, Any]:
    if args.config is not None:
        with args.config.open("r", encoding="utf-8") as file:
            return yaml.safe_load(file)
    if "config" not in checkpoint:
        raise ValueError("Checkpoint does not contain config; pass --config explicitly.")
    return checkpoint["config"]


def find_case_index(dataset: EsophagealCancerDataset, case_id: str | None, fallback_index: int) -> int:
    if case_id is None:
        if fallback_index < 0 or fallback_index >= len(dataset):
            raise IndexError(f"--index must be in [0, {len(dataset) - 1}], got {fallback_index}")
        return fallback_index
    if case_id not in dataset.case_ids:
        raise ValueError(f"case_id {case_id!r} not found")
    return dataset.case_ids.index(case_id)


def read_split_case_ids(split_csv: Path) -> list[str]:
    with split_csv.open("r", encoding="utf-8-sig", newline="") as file:
        return [row["case_id"] for row in csv.DictReader(file)]


def make_batch(sample: dict[str, Any]) -> dict[str, Any]:
    batch: dict[str, Any] = {}
    for key, value in sample.items():
        if torch.is_tensor(value):
            batch[key] = value.unsqueeze(0)
        else:
            batch[key] = [value]
    return batch


def normalize_to_uint8(array: np.ndarray) -> np.ndarray:
    array = array.astype(np.float32)
    min_value = float(array.min())
    max_value = float(array.max())
    if max_value <= min_value:
        return np.zeros_like(array, dtype=np.uint8)
    array = (array - min_value) / (max_value - min_value)
    return np.clip(array * 255.0, 0, 255).astype(np.uint8)


def mask_for_modality(sample: dict[str, Any], modality: str) -> np.ndarray | None:
    key = f"{modality}_mask"
    if key not in sample:
        return None
    return sample[key].squeeze(0).detach().cpu().numpy()


def gaussian_red_alpha(heat: np.ndarray) -> np.ndarray:
    heat = np.clip(heat.astype(np.float32), 0.0, 1.0)
    return np.exp(-((1.0 - heat) ** 2) / (2.0 * 0.28 ** 2))


def overlay_heatmap(
    base_slice: np.ndarray,
    heat_slice: np.ndarray,
    mask_slice: np.ndarray | None = None,
    heat_alpha: float = 0.55,
    mask_alpha: float = 0.38,
) -> Image.Image:
    base_u8 = normalize_to_uint8(base_slice)
    heat = heat_slice.astype(np.float32)
    heat_max = float(heat.max())
    if heat_max > 0:
        heat = heat / heat_max
    heat = np.clip(heat, 0.0, 1.0)

    blend = np.stack([base_u8, base_u8, base_u8], axis=-1).astype(np.float32)

    if mask_slice is not None:
        mask = mask_slice.astype(np.float32) > 0
        gold_rgb = np.zeros_like(blend)
        gold_rgb[..., 0] = 255.0
        gold_rgb[..., 1] = 215.0
        gold_rgb[..., 2] = 0.0
        blend[mask] = blend[mask] * (1.0 - mask_alpha) + gold_rgb[mask] * mask_alpha

    heat_overlay_alpha = heat_alpha * gaussian_red_alpha(heat)
    red_rgb = np.zeros_like(blend)
    red_rgb[..., 0] = 255.0
    red_rgb[..., 1] = 20.0
    red_rgb[..., 2] = 20.0
    blend = blend * (1.0 - heat_overlay_alpha[..., None]) + red_rgb * heat_overlay_alpha[..., None]
    return Image.fromarray(np.clip(blend, 0, 255).astype(np.uint8))


def branch_base_volume(sample: dict[str, Any], modality: str) -> np.ndarray:
    if "image" in sample:
        return sample["image"].squeeze(0).detach().cpu().numpy()
    key = f"{modality}_mask"
    if key in sample:
        return sample[key].squeeze(0).detach().cpu().numpy()
    raise ValueError(f"No image or {key} available for overlay base")


def model_forward(model: torch.nn.Module, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
    return model(
        image=batch.get("image"),
        tumor_mask=batch.get("tumor_mask"),
        fat_mask=batch.get("fat_mask"),
        muscle_mask=batch.get("muscle_mask"),
        clinical_features=batch.get("clinical_features"),
        volume_features=batch.get("body_features"),
        return_logit=True,
    )


def gradcam_for_modality(
    model: torch.nn.Module,
    batch: dict[str, Any],
    modality: str,
    input_size: tuple[int, int, int],
) -> tuple[np.ndarray, float]:
    encoder_name = IMAGE_MODALITY_ENCODERS[modality]
    encoder = getattr(model, encoder_name)
    patch_embed = encoder.encoder.patch_embed
    saved: dict[str, torch.Tensor] = {}

    def forward_hook(_module: torch.nn.Module, _inputs: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        output.retain_grad()
        saved["activation"] = output

    handle = patch_embed.register_forward_hook(forward_hook)
    try:
        model.zero_grad(set_to_none=True)
        score, logit = model_forward(model, batch)
        logit.sum().backward()
        activation = saved["activation"]
        gradient = activation.grad
        if gradient is None:
            raise RuntimeError(f"No gradient captured for {modality}")
        weights = gradient.mean(dim=(2, 3, 4), keepdim=True)
        cam = torch.relu((weights * activation).sum(dim=1, keepdim=True))
        cam = torch.nn.functional.interpolate(
            cam,
            size=input_size,
            mode="trilinear",
            align_corners=False,
        )
        cam = cam.squeeze().detach().cpu().numpy().astype(np.float32)
        cam_max = float(cam.max())
        if cam_max > 0:
            cam /= cam_max
        return cam, float(score.detach().cpu().flatten()[0])
    finally:
        handle.remove()


def save_modality_outputs(
    sample: dict[str, Any],
    modality: str,
    cam: np.ndarray,
    score: float,
    output_dir: Path,
    top_k_slices: int,
) -> list[int]:
    base = branch_base_volume(sample, modality)
    mask = mask_for_modality(sample, modality)
    slice_strength = cam.reshape(cam.shape[0], -1).mean(axis=1)
    top_indices = np.argsort(slice_strength)[::-1][: max(top_k_slices, 1)]
    modality_dir = output_dir / modality
    modality_dir.mkdir(parents=True, exist_ok=True)

    for rank, z_index in enumerate(top_indices, start=1):
        mask_slice = None if mask is None else mask[int(z_index)]
        overlay = overlay_heatmap(base[int(z_index)], cam[int(z_index)], mask_slice=mask_slice)
        output_path = modality_dir / f"rank{rank}_z{int(z_index):02d}_score{score:.4f}.png"
        overlay.save(output_path)

    np.save(modality_dir / "gradcam_volume.npy", cam)
    return [int(index) for index in top_indices]


def export_one_case(
    args: argparse.Namespace,
    model: torch.nn.Module,
    dataset: EsophagealCancerDataset,
    config: dict[str, Any],
    device: torch.device,
    case_id: str | None,
    index: int,
) -> Path:
    case_index = find_case_index(dataset, case_id, index)
    sample = dataset[case_index]
    batch = move_batch_to_device(make_batch(sample), device)

    output_dir = args.output_dir / str(sample["case_id"])
    output_dir.mkdir(parents=True, exist_ok=True)

    input_size = tuple(int(value) for value in config["model"]["input_size"])
    image_modalities = [
        modality
        for modality in dataset.active_modalities
        if modality in IMAGE_MODALITY_ENCODERS and hasattr(model, IMAGE_MODALITY_ENCODERS[modality])
    ]
    if not image_modalities:
        raise ValueError("No enabled image modality found for Grad-CAM")

    summary_path = output_dir / "summary.txt"
    with summary_path.open("w", encoding="utf-8") as file:
        file.write(f"checkpoint: {args.checkpoint}\n")
        file.write(f"case_id: {sample['case_id']}\n")
        file.write(f"label: {float(sample['label'])}\n")
        file.write(f"active_modalities: {dataset.active_modalities}\n")

    for modality in image_modalities:
        cam, score = gradcam_for_modality(model, batch, modality, input_size)
        top_slices = save_modality_outputs(sample, modality, cam, score, output_dir, args.top_k_slices)
        with summary_path.open("a", encoding="utf-8") as file:
            file.write(f"{modality}: score={score:.6f}, top_slices={top_slices}\n")
        print(f"{sample['case_id']} {modality}: score={score:.4f}, output={output_dir / modality}")

    return output_dir


def main() -> None:
    args = resolve_paths(parse_args())
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    config = load_config(args, checkpoint)
    device = resolve_device(args.device)
    dataset = EsophagealCancerDataset(**config["data"])

    dataset.restore_preprocessing(checkpoint)
    model = build_model(dataset, config["model"], device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    if args.experiment_dir is not None and args.all_val and args.case_id is None:
        case_ids = read_split_case_ids(args.split_csv)
        for case_id in case_ids:
            export_one_case(args, model, dataset, config, device, case_id=case_id, index=args.index)
        print(f"output: {args.output_dir}")
        return

    output_dir = export_one_case(args, model, dataset, config, device, case_id=args.case_id, index=args.index)
    print(f"summary: {output_dir / 'summary.txt'}")


if __name__ == "__main__":
    main()
