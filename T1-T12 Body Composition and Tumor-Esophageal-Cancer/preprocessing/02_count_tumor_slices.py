from __future__ import annotations

import csv
from pathlib import Path

import nibabel as nib
import numpy as np


MASK_DIR = Path("process_data/FC/003_tummor_mask")
OUTPUT_CSV = MASK_DIR / "label1_slice_counts.csv"

AXIS = 2


def count_slices_with_label1(mask_data: np.ndarray, axis: int) -> int:
    if axis < 0:
        axis += mask_data.ndim
    if axis < 0 or axis >= mask_data.ndim:
        raise ValueError(f"axis={axis} is invalid for mask shape={mask_data.shape}")

    reduce_axes = tuple(dim for dim in range(mask_data.ndim) if dim != axis)
    return int(np.count_nonzero(np.any(mask_data == 1, axis=reduce_axes)))


def count_mask_labels(mask_path: Path, axis: int) -> dict[str, object]:
    mask_img = nib.load(str(mask_path))
    mask_data = np.asanyarray(mask_img.dataobj)

    if axis < 0:
        axis += mask_data.ndim
    if axis < 0 or axis >= mask_data.ndim:
        raise ValueError(f"axis={axis} is invalid for {mask_path.name} shape={mask_data.shape}")

    label1_slice_count = count_slices_with_label1(mask_data, axis=axis)

    return {
        "file_name": mask_path.name,
        "case_id": mask_path.name.removesuffix(".nii.gz"),
        "shape": "x".join(str(size) for size in mask_data.shape),
        "slice_axis": axis,
        "total_slices": int(mask_data.shape[axis]),
        "label1_slice_count": label1_slice_count,
        "has_label1": int(label1_slice_count > 0),
    }


def write_csv(rows: list[dict[str, object]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "file_name",
        "case_id",
        "shape",
        "slice_axis",
        "total_slices",
        "label1_slice_count",
        "has_label1",
    ]
    with output_csv.open("w", newline="", encoding="utf-8-sig") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    mask_paths = sorted(MASK_DIR.glob("*.nii.gz"))
    if not mask_paths:
        raise FileNotFoundError(f"No .nii.gz files found in {MASK_DIR}")

    rows = [count_mask_labels(mask_path, axis=AXIS) for mask_path in mask_paths]
    write_csv(rows, OUTPUT_CSV)

    total_label1 = sum(int(row["label1_slice_count"]) for row in rows)
    cases_with_label1 = sum(int(row["has_label1"]) for row in rows)
    print(f"masks={len(rows)}")
    print(f"cases_with_label1={cases_with_label1}")
    print(f"total_label1_slices={total_label1}")
    print(f"output_csv={OUTPUT_CSV}")


if __name__ == "__main__":
    main()
