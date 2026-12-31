from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import SimpleITK as sitk


ROOT_DIR = Path("process_data/FC")

IMAGE_DIR = ROOT_DIR / "002_image"
TUMOR_MASK_DIR = ROOT_DIR / "003_tummor_mask"
BODY_MASK_DIR = ROOT_DIR / "004_Fat_muscel_masks"
OUTPUT_DIR = ROOT_DIR / "005_crop_data"

TARGET_XY_SIZE = (128, 128)
TARGET_Z_SIZE = 24
Z_SLICES_BEFORE_CENTER = 12
Z_SLICES_AFTER_CENTER = 11

TUMOR_LABEL = 1
MUSCLE_LABEL = 1
FAT_LABELS = (2, 3, 4)
SAT_LABEL = 2
IMAT_LABEL = 3
VAT_LABEL = 4

OVERWRITE = True
STRICT_SPACE = True


def read_image_and_array(path: Path) -> tuple[sitk.Image, np.ndarray]:
    image = sitk.ReadImage(str(path))
    array = sitk.GetArrayFromImage(image)
    if array.ndim != 3:
        raise ValueError(f"{path.name} must be a 3D NIfTI file, got shape={array.shape}")
    return image, array


def validate_same_space(case_name: str, images: list[sitk.Image]) -> None:
    reference = images[0]
    for image in images[1:]:
        if reference.GetSize() != image.GetSize():
            raise ValueError(f"{case_name}: size mismatch: {reference.GetSize()} vs {image.GetSize()}")
        if not np.allclose(reference.GetSpacing(), image.GetSpacing(), atol=1e-6):
            raise ValueError(f"{case_name}: spacing mismatch")
        if not np.allclose(reference.GetOrigin(), image.GetOrigin(), atol=1e-5):
            raise ValueError(f"{case_name}: origin mismatch")
        if not np.allclose(reference.GetDirection(), image.GetDirection(), atol=1e-6):
            raise ValueError(f"{case_name}: direction mismatch")


def make_resample_reference(source: sitk.Image, target_xy_size: tuple[int, int]) -> sitk.Image:
    old_size = source.GetSize()
    old_spacing = source.GetSpacing()
    new_size = (int(target_xy_size[0]), int(target_xy_size[1]), int(old_size[2]))
    new_spacing = (
        old_spacing[0] * old_size[0] / new_size[0],
        old_spacing[1] * old_size[1] / new_size[1],
        old_spacing[2],
    )

    reference = sitk.Image(new_size, source.GetPixelID())
    reference.SetSpacing(new_spacing)
    reference.SetOrigin(source.GetOrigin())
    reference.SetDirection(source.GetDirection())
    return reference


def resample_image(source: sitk.Image, reference: sitk.Image, interpolator: int) -> sitk.Image:
    resampler = sitk.ResampleImageFilter()
    resampler.SetReferenceImage(reference)
    resampler.SetTransform(sitk.Transform())
    resampler.SetInterpolator(interpolator)
    resampler.SetDefaultPixelValue(0)
    resampler.SetOutputPixelType(source.GetPixelID())
    return resampler.Execute(source)


def image_from_array(array_zyx: np.ndarray, reference: sitk.Image) -> sitk.Image:
    image = sitk.GetImageFromArray(array_zyx)
    image.CopyInformation(reference)
    return image


def binary_image_from_array(array_zyx: np.ndarray, reference: sitk.Image) -> sitk.Image:
    return image_from_array(array_zyx.astype(np.uint8), reference)


def tumor_center_z_start(tumor_mask_zyx: np.ndarray) -> int:
    z_has_tumor = np.any(tumor_mask_zyx == TUMOR_LABEL, axis=(1, 2))
    tumor_z_indices = np.where(z_has_tumor)[0]
    if tumor_z_indices.size == 0:
        raise ValueError("tumor mask has no slices with label=1")

    z_min = int(tumor_z_indices[0])
    z_max = int(tumor_z_indices[-1])
    z_center = (z_min + z_max) // 2
    return z_center - Z_SLICES_BEFORE_CENTER


def take_z_slices_with_padding(array_zyx: np.ndarray, z_start: int, z_size: int) -> np.ndarray:
    output = np.zeros((z_size, array_zyx.shape[1], array_zyx.shape[2]), dtype=array_zyx.dtype)

    src_z0 = max(z_start, 0)
    src_z1 = min(z_start + z_size, array_zyx.shape[0])
    if src_z0 >= src_z1:
        return output

    dst_z0 = src_z0 - z_start
    dst_z1 = dst_z0 + (src_z1 - src_z0)
    output[dst_z0:dst_z1] = array_zyx[src_z0:src_z1]
    return output


def z_sliced_reference(reference: sitk.Image, z_start: int, z_size: int) -> sitk.Image:
    size = reference.GetSize()
    sliced = sitk.Image((size[0], size[1], z_size), reference.GetPixelID())
    sliced.SetSpacing(reference.GetSpacing())
    sliced.SetDirection(reference.GetDirection())
    sliced.SetOrigin(reference.TransformContinuousIndexToPhysicalPoint((0.0, 0.0, float(z_start))))
    return sliced


def write_image(image: sitk.Image, output_path: Path, overwrite: bool) -> None:
    if output_path.exists() and not overwrite:
        return

    output_path.parent.mkdir(parents=True, exist_ok=True)
    sitk.WriteImage(image, str(output_path), useCompression=True)


def body_composition_features(
    case_name: str,
    body_mask_zyx: np.ndarray,
    tumor_mask_zyx: np.ndarray,
    image: sitk.Image,
) -> dict[str, object]:
    spacing_x, spacing_y, spacing_z = image.GetSpacing()
    voxel_area = float(spacing_x * spacing_y)
    voxel_volume = float(spacing_x * spacing_y * spacing_z)

    sm_count = int(np.count_nonzero(body_mask_zyx == MUSCLE_LABEL))
    sat_count = int(np.count_nonzero(body_mask_zyx == SAT_LABEL))
    imat_count = int(np.count_nonzero(body_mask_zyx == IMAT_LABEL))
    vat_count = int(np.count_nonzero(body_mask_zyx == VAT_LABEL))
    tumor_count = int(np.count_nonzero(tumor_mask_zyx == TUMOR_LABEL))

    sm_area = sm_count * voxel_area
    sat_area = sat_count * voxel_area
    imat_area = imat_count * voxel_area
    vat_area = vat_count * voxel_area
    total_fat_area = sat_area + imat_area + vat_area
    tumor_area = tumor_count * voxel_area

    sm_volume = sm_count * voxel_volume
    sat_volume = sat_count * voxel_volume
    imat_volume = imat_count * voxel_volume
    vat_volume = vat_count * voxel_volume
    total_fat_volume = sat_volume + imat_volume + vat_volume
    tumor_volume = tumor_count * voxel_volume
    total_volume = sm_volume + total_fat_volume

    def ratio(volume: float) -> float:
        return volume / total_volume if total_volume > 0 else 0.0

    return {
        "case_id": case_name.removesuffix(".nii.gz"),
        "file_name": case_name,
        "voxel_area": voxel_area,
        "voxel_volume": voxel_volume,
        "Tumor_area": tumor_area,
        "Tumor_volume": tumor_volume,
        "Muscle_area": sm_area,
        "Muscle_volume": sm_volume,
        "SM_area": sm_area,
        "SAT_area": sat_area,
        "IMAT_area": imat_area,
        "VAT_area": vat_area,
        "Total_fat_area": total_fat_area,
        "SM_volume": sm_volume,
        "SAT_volume": sat_volume,
        "IMAT_volume": imat_volume,
        "VAT_volume": vat_volume,
        "Total_fat_volume": total_fat_volume,
        "SM_ratio": ratio(sm_volume),
        "VAT_ratio": ratio(vat_volume),
        "SAT_ratio": ratio(sat_volume),
        "IMAT_ratio": ratio(imat_volume),
    }


def write_features_csv(rows: list[dict[str, object]], output_path: Path) -> None:
    fieldnames = [
        "case_id",
        "file_name",
        "voxel_area",
        "voxel_volume",
        "Tumor_area",
        "Tumor_volume",
        "Muscle_area",
        "Muscle_volume",
        "SM_area",
        "SAT_area",
        "IMAT_area",
        "VAT_area",
        "Total_fat_area",
        "SM_volume",
        "SAT_volume",
        "IMAT_volume",
        "VAT_volume",
        "Total_fat_volume",
        "SM_ratio",
        "VAT_ratio",
        "SAT_ratio",
        "IMAT_ratio",
    ]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with output_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
    except PermissionError:
        fallback_path = output_path.with_name(f"{output_path.stem}_with_area.csv")
        with fallback_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"[warning] {output_path} is locked. Wrote CSV to {fallback_path}")


def process_case(mask_path: Path) -> dict[str, object]:
    case_name = mask_path.name
    image_path = IMAGE_DIR / case_name
    body_mask_path = BODY_MASK_DIR / case_name

    if not image_path.exists():
        raise FileNotFoundError(f"Missing CT image for {case_name}: {image_path}")
    if not body_mask_path.exists():
        raise FileNotFoundError(f"Missing body mask for {case_name}: {body_mask_path}")

    ct_img, _ = read_image_and_array(image_path)
    tumor_img, tumor_mask_zyx = read_image_and_array(mask_path)
    body_img, body_mask_zyx = read_image_and_array(body_mask_path)
    validate_same_space(case_name, [ct_img, tumor_img, body_img])

    reference = make_resample_reference(ct_img, TARGET_XY_SIZE)
    resampled_ct = resample_image(ct_img, reference, sitk.sitkLinear)
    resampled_tumor = resample_image(tumor_img, reference, sitk.sitkNearestNeighbor)
    resampled_body = resample_image(body_img, reference, sitk.sitkNearestNeighbor)

    tumor_array = sitk.GetArrayFromImage(resampled_tumor)
    body_array = sitk.GetArrayFromImage(resampled_body)
    ct_array = sitk.GetArrayFromImage(resampled_ct)

    z_start = tumor_center_z_start(tumor_array)
    sliced_reference = z_sliced_reference(reference, z_start, TARGET_Z_SIZE)
    sliced_ct_array = take_z_slices_with_padding(ct_array, z_start, TARGET_Z_SIZE)
    sliced_tumor_array = take_z_slices_with_padding(tumor_array, z_start, TARGET_Z_SIZE)
    sliced_body_array = take_z_slices_with_padding(body_array, z_start, TARGET_Z_SIZE)

    sliced_ct = image_from_array(sliced_ct_array, sliced_reference)
    tumor_mask = binary_image_from_array(sliced_tumor_array == TUMOR_LABEL, sliced_reference)
    fat_mask = binary_image_from_array(np.isin(sliced_body_array, FAT_LABELS), sliced_reference)
    muscle_mask = binary_image_from_array(sliced_body_array == MUSCLE_LABEL, sliced_reference)

    write_image(sliced_ct, OUTPUT_DIR / "image" / case_name, OVERWRITE)
    write_image(tumor_mask, OUTPUT_DIR / "tummor_mask" / case_name, OVERWRITE)
    write_image(fat_mask, OUTPUT_DIR / "fat_mask" / case_name, OVERWRITE)
    write_image(muscle_mask, OUTPUT_DIR / "muscle_mask" / case_name, OVERWRITE)

    return body_composition_features(case_name, body_mask_zyx, tumor_mask_zyx, body_img)


def main() -> None:
    mask_paths = sorted(TUMOR_MASK_DIR.glob("*.nii.gz"))
    if not mask_paths:
        raise FileNotFoundError(f"No .nii.gz files found in {TUMOR_MASK_DIR}")

    feature_rows = []
    skipped = 0
    for index, mask_path in enumerate(mask_paths, start=1):
        try:
            feature_rows.append(process_case(mask_path))
            print(f"[{index}/{len(mask_paths)}] ok: {mask_path.name}")
        except Exception as exc:
            if STRICT_SPACE:
                raise
            skipped += 1
            print(f"[{index}/{len(mask_paths)}] skipped: {mask_path.name}: {exc}")

    write_features_csv(feature_rows, OUTPUT_DIR / "body_composition_features.csv")
    print(f"processed={len(feature_rows)}")
    print(f"skipped={skipped}")
    print(f"output_dir={OUTPUT_DIR}")


if __name__ == "__main__":
    main()
