from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np


ORIGIN_DIR = Path("origin_data/FC")
PROCESS_DIR = Path("process_data/FC")

AXIS = 2

OVERWRITE = False

STRICT_SHAPE = False


def build_paths(origin_fc_dir: Path, process_fc_dir: Path) -> dict[str, Path]:
    return {
        "origin_image_dir": origin_fc_dir / "image",
        "origin_tumor_mask_dir": origin_fc_dir / "tummor_mask",
        "reference_mask_dir": process_fc_dir / "001_mask_T1-12",
        "output_image_dir": process_fc_dir / "002_image",
        "output_tumor_mask_dir": process_fc_dir / "003_tummor_mask",
    }


def nonzero_slice_indices(mask_data: np.ndarray, axis: int) -> np.ndarray:
    reduce_axes = tuple(i for i in range(mask_data.ndim) if i != axis)
    return np.where(np.any(mask_data != 0, axis=reduce_axes))[0]


def extract_selected_slices(data: np.ndarray, axis: int, indices: np.ndarray) -> np.ndarray:
    return np.take(data, indices, axis=axis)


def selected_volume_affine(source_affine: np.ndarray, axis: int, first_index: int) -> np.ndarray:
    affine = source_affine.copy()
    affine[:3, 3] = source_affine[:3, 3] + source_affine[:3, axis] * first_index
    return affine


def save_selected_volume(
    source_img: nib.Nifti1Image,
    axis: int,
    indices: np.ndarray,
    output_path: Path,
    overwrite: bool,
) -> bool:
    if output_path.exists() and not overwrite:
        return False

    data = np.asanyarray(source_img.dataobj)
    selected_data = extract_selected_slices(data, axis=axis, indices=indices)
    affine = selected_volume_affine(source_img.affine, axis=axis, first_index=int(indices[0]))
    header = source_img.header.copy()
    header.set_data_shape(selected_data.shape)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(selected_data, affine, header), str(output_path))
    return True


def validate_pair_shapes(
    case_name: str,
    ref_shape: tuple[int, ...],
    image_shape: tuple[int, ...],
    tumor_shape: tuple[int, ...],
    strict_shape: bool,
) -> bool:
    if ref_shape == image_shape == tumor_shape:
        return True

    message = (
        f"[shape mismatch] {case_name}: "
        f"reference={ref_shape}, image={image_shape}, tumor_mask={tumor_shape}"
    )
    if strict_shape:
        raise ValueError(message)

    print(message + " -> skipped")
    return False


def process_case(
    ref_mask_path: Path,
    origin_image_dir: Path,
    origin_tumor_mask_dir: Path,
    output_image_dir: Path,
    output_tumor_mask_dir: Path,
    axis: int,
    overwrite: bool,
    strict_shape: bool,
) -> tuple[int, int, int]:
    case_name = ref_mask_path.name
    origin_image_path = origin_image_dir / case_name
    origin_tumor_mask_path = origin_tumor_mask_dir / case_name
    image_output = output_image_dir / case_name
    tumor_output = output_tumor_mask_dir / case_name

    if image_output.exists() and tumor_output.exists() and not overwrite:
        print(f"[processed] {case_name} -> skipped")
        return 0, 0, 1

    if not origin_image_path.exists():
        print(f"[missing image] {case_name} -> skipped")
        return 0, 0, 0
    if not origin_tumor_mask_path.exists():
        print(f"[missing tumor_mask] {case_name} -> skipped")
        return 0, 0, 0

    ref_img = nib.load(str(ref_mask_path))
    image_img = nib.load(str(origin_image_path))
    tumor_img = nib.load(str(origin_tumor_mask_path))

    if axis < 0:
        axis += len(ref_img.shape)
    if axis < 0 or axis >= len(ref_img.shape):
        raise ValueError(f"axis={axis} is invalid for {case_name} shape={ref_img.shape}")

    if not validate_pair_shapes(
        case_name=case_name,
        ref_shape=ref_img.shape,
        image_shape=image_img.shape,
        tumor_shape=tumor_img.shape,
        strict_shape=strict_shape,
    ):
        return 0, 0, 0

    ref_data = np.asanyarray(ref_img.dataobj)
    slice_indices = nonzero_slice_indices(ref_data, axis=axis)
    if len(slice_indices) == 0:
        print(f"[empty reference mask] {case_name} -> skipped")
        return 0, 0, 0

    image_saved = save_selected_volume(
        source_img=image_img,
        axis=axis,
        indices=slice_indices,
        output_path=image_output,
        overwrite=overwrite,
    )
    tumor_saved = save_selected_volume(
        source_img=tumor_img,
        axis=axis,
        indices=slice_indices,
        output_path=tumor_output,
        overwrite=overwrite,
    )
    saved = int(image_saved or tumor_saved)
    skipped_existing = int(not image_saved and not tumor_saved)

    print(
        f"[ok] {case_name}: nonzero_slices={len(slice_indices)}, "
        f"saved_patient_file={saved}, skipped_existing={skipped_existing}"
    )
    return saved, len(slice_indices), 0


def main() -> None:
    paths = build_paths(ORIGIN_DIR, PROCESS_DIR)

    print(f"origin_image_dir={paths['origin_image_dir']}")
    print(f"origin_tumor_mask_dir={paths['origin_tumor_mask_dir']}")
    print(f"reference_mask_dir={paths['reference_mask_dir']}")
    print(f"output_image_dir={paths['output_image_dir']}")
    print(f"output_tumor_mask_dir={paths['output_tumor_mask_dir']}")

    ref_paths = sorted(paths["reference_mask_dir"].glob("*.nii.gz"))
    if not ref_paths:
        raise FileNotFoundError(f"No .nii.gz files found in {paths['reference_mask_dir']}")

    total_saved = 0
    total_selected = 0
    total_processed_skipped = 0
    for ref_mask_path in ref_paths:
        saved, selected, processed_skipped = process_case(
            ref_mask_path=ref_mask_path,
            origin_image_dir=paths["origin_image_dir"],
            origin_tumor_mask_dir=paths["origin_tumor_mask_dir"],
            output_image_dir=paths["output_image_dir"],
            output_tumor_mask_dir=paths["output_tumor_mask_dir"],
            axis=AXIS,
            overwrite=OVERWRITE,
            strict_shape=STRICT_SHAPE,
        )
        total_saved += saved
        total_selected += selected
        total_processed_skipped += processed_skipped

    print(
        f"Finished. cases={len(ref_paths)}, "
        f"selected_slices={total_selected}, "
        f"saved_patient_pairs={total_saved}, "
        f"processed_skipped={total_processed_skipped}"
    )


if __name__ == "__main__":
    main()
