from __future__ import annotations

import csv
import argparse
import zipfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import yaml
from torch.utils.data import DataLoader, Dataset


@dataclass(frozen=True)
class ClinicalEncoding:
    feature_columns: list[str]
    continuous_columns: list[str]
    categorical_columns: list[str]
    means: dict[str, float]
    stds: dict[str, float]


def _xlsx_column_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    index = 0
    for char in letters:
        index = index * 26 + ord(char.upper()) - ord("A") + 1
    return index - 1


def _read_xlsx_without_openpyxl(path: Path) -> pd.DataFrame:
    ns = {"a": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    with zipfile.ZipFile(path) as archive:
        shared_strings: list[str] = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("a:si", ns):
                shared_strings.append("".join(text.text or "" for text in item.findall(".//a:t", ns)))

        sheet = ET.fromstring(archive.read("xl/worksheets/sheet1.xml"))
        rows: list[list[str]] = []
        for row in sheet.findall(".//a:sheetData/a:row", ns):
            values: list[str] = []
            for cell in row.findall("a:c", ns):
                index = _xlsx_column_index(cell.attrib.get("r", "A1"))
                while len(values) <= index:
                    values.append("")

                value_node = cell.find("a:v", ns)
                value = "" if value_node is None else value_node.text or ""
                if cell.attrib.get("t") == "s" and value:
                    value = shared_strings[int(value)]
                values[index] = value
            rows.append(values)

    if not rows:
        return pd.DataFrame()
    header = [str(column).strip() for column in rows[0]]
    width = len(header)
    data = [row + [""] * (width - len(row)) for row in rows[1:]]
    return pd.DataFrame(data, columns=header).dropna(how="all")


def read_excel_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    try:
        return pd.read_excel(path)
    except ImportError:
        return _read_xlsx_without_openpyxl(path)


def _case_number_from_case_id(case_id: str) -> str:
    return str(case_id).removesuffix(".nii.gz").split("_")[0]


def _case_id_from_file_name(file_name: str) -> str:
    return str(file_name).removesuffix(".nii.gz")


def _fit_numeric(train: pd.DataFrame) -> dict[str, Any]:
    values = train.apply(pd.to_numeric, errors="coerce").astype(float)
    medians = values.median().fillna(0.0)
    filled = values.fillna(medians)
    return {
        "columns": list(train.columns),
        "medians": medians.to_dict(),
        "means": filled.mean().to_dict(),
        "stds": filled.std(ddof=0).replace(0, 1.0).to_dict(),
    }


def _transform_numeric(df: pd.DataFrame, stats: dict[str, Any], standardize: bool) -> pd.DataFrame:
    values = df[stats["columns"]].apply(pd.to_numeric, errors="coerce").astype(float)
    values = values.fillna(stats["medians"])
    if standardize and not values.empty:
        values = (values - pd.Series(stats["means"])) / pd.Series(stats["stds"])
    return values[stats["columns"]]


def _category(value: Any) -> str:
    if pd.isna(value) or value == "":
        return "missing"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _is_enabled_path_value(value: str | Path | None) -> bool:
    return value is not None and str(value).strip() != ""


class EsophagealCancerDataset(Dataset):
    def __init__(
        self,
        crop_dir: str | Path,
        label_path: str | Path | None = None,
        label_name: str | Path | None = None,
        clinical_path: str | Path | None = None,
        body_feature_path: str | Path | None = None,
        body_feature_name: str | Path | None = None,
        image_dir_name: str | None = None,
        use_tumor_mask: bool = True,
        tummor_mask_dir_name: str | None = None,
        use_fat_mask: bool = True,
        fat_mask_dir_name: str | None = None,
        use_muscle_mask: bool = True,
        muscle_mask_dir_name: str | None = None,
        use_body_features: bool = True,
        use_clinical: bool = False,
        id_column: str = "Number",
        target_column: str = "pCR",
        continuous_clinical_columns: list[str] | None = None,
        categorical_clinical_columns: list[str] | None = None,
        body_feature_columns: list[str] | None = None,
        normalize_ct: bool = True,
        ct_clip: tuple[float, float] | None = (-200.0, 300.0),
        ct_window_center: float | None = None,
        ct_window_width: float | None = None,
        standardize_features: bool = True,
    ) -> None:
        self.crop_dir = Path(crop_dir)
        if not _is_enabled_path_value(label_path) and _is_enabled_path_value(label_name):
            label_path = label_name
        if not _is_enabled_path_value(label_path):
            raise ValueError("Either data.label_path or data.label_name must be provided")
        label_path = Path(label_path)
        if not label_path.is_absolute():
            label_path = self.crop_dir / label_path
        if _is_enabled_path_value(clinical_path):
            clinical_path = Path(clinical_path)
            if not clinical_path.is_absolute():
                clinical_path = self.crop_dir / clinical_path
        if not _is_enabled_path_value(body_feature_path) and _is_enabled_path_value(body_feature_name):
            body_feature_path = self.crop_dir / str(body_feature_name)
        self.use_image = _is_enabled_path_value(image_dir_name)
        self.use_tumor_mask = bool(use_tumor_mask) and _is_enabled_path_value(tummor_mask_dir_name)
        self.use_fat_mask = bool(use_fat_mask) and _is_enabled_path_value(fat_mask_dir_name)
        self.use_muscle_mask = bool(use_muscle_mask) and _is_enabled_path_value(muscle_mask_dir_name)
        self.use_clinical = bool(use_clinical) and _is_enabled_path_value(clinical_path)
        self.use_body_features = bool(use_body_features) and _is_enabled_path_value(body_feature_path)
        self.image_dir = self.crop_dir / str(image_dir_name) if self.use_image else None
        self.tumor_mask_dir = self.crop_dir / str(tummor_mask_dir_name) if self.use_tumor_mask else None
        self.fat_mask_dir = self.crop_dir / str(fat_mask_dir_name) if self.use_fat_mask else None
        self.muscle_mask_dir = self.crop_dir / str(muscle_mask_dir_name) if self.use_muscle_mask else None
        self.normalize_ct = normalize_ct
        self.ct_clip = ct_clip
        self.ct_window_center = ct_window_center
        self.ct_window_width = ct_window_width
        self.standardize_features = standardize_features

        label_df = read_excel_table(label_path)
        if label_df.empty:
            raise ValueError(f"No rows found in label file: {label_path}")
        for column in (id_column, target_column):
            if column not in label_df.columns:
                raise ValueError(f"Label column {column!r} not found. Columns={list(label_df.columns)}")
        label_df[id_column] = label_df[id_column].map(lambda value: str(value).strip().split(".")[0])
        label_df[target_column] = pd.to_numeric(label_df[target_column], errors="coerce")
        label_df = label_df.dropna(subset=[target_column])
        label_df[target_column] = label_df[target_column].astype(int)
        invalid_labels = sorted(set(label_df[target_column]) - {0, 1})
        if invalid_labels:
            raise ValueError(f"Target column {target_column!r} must contain only 0/1 labels. Got={invalid_labels}")
        label_case_numbers = set(label_df[id_column])

        case_sources: list[set[str]] = [label_case_numbers]
        case_id_by_number: dict[str, str] = {}

        for directory in (self.image_dir, self.tumor_mask_dir, self.fat_mask_dir, self.muscle_mask_dir):
            if directory is None:
                continue
            case_ids = sorted(_case_id_from_file_name(path.name) for path in directory.glob("*.nii.gz"))
            source = {_case_number_from_case_id(case_id) for case_id in case_ids}
            case_sources.append(source)
            for case_id in case_ids:
                case_id_by_number.setdefault(_case_number_from_case_id(case_id), case_id)

        clinical_df = pd.DataFrame()
        if self.use_clinical:
            clinical_df = read_excel_table(clinical_path)
            if clinical_df.empty:
                raise ValueError(f"No rows found in clinical file: {clinical_path}")
            if id_column not in clinical_df.columns:
                raise ValueError(f"Clinical id column {id_column!r} not found. Columns={list(clinical_df.columns)}")
            clinical_df[id_column] = clinical_df[id_column].map(lambda value: str(value).strip().split(".")[0])
            case_sources.append(set(clinical_df[id_column]))

        body_df = pd.DataFrame()
        if self.use_body_features:
            body_df = pd.read_csv(body_feature_path)
            body_df["case_id"] = body_df["case_id"].map(_case_id_from_file_name)
            body_df["case_number"] = body_df["case_id"].map(_case_number_from_case_id)
            case_sources.append(set(body_df["case_number"]))
            for case_id in body_df["case_id"]:
                case_id_by_number.setdefault(_case_number_from_case_id(case_id), case_id)

        if len(case_sources) <= 1:
            raise ValueError("At least one input modality must be enabled besides the clinical label table")

        matched_numbers = sorted(set.intersection(*case_sources))
        if not matched_numbers:
            raise ValueError("No matched cases across enabled inputs and clinical label table")

        self.case_ids = [case_id_by_number.get(number, number) for number in matched_numbers]
        self.case_numbers = matched_numbers
        self.label_df = label_df.set_index(id_column).loc[matched_numbers].reset_index()
        self.clinical_df = (
            clinical_df.set_index(id_column).loc[matched_numbers].reset_index()
            if self.use_clinical else pd.DataFrame({id_column: matched_numbers})
        )
        self.body_df = (
            body_df.set_index("case_number").loc[matched_numbers].reset_index()
            if self.use_body_features else pd.DataFrame({"case_number": matched_numbers})
        )
        self.labels = self.label_df[target_column].to_numpy(dtype=np.float32)

        self.clinical_predictors = self.clinical_df.drop(columns=[id_column, target_column], errors="ignore")
        self.continuous_columns = continuous_clinical_columns
        self.categorical_columns = categorical_clinical_columns
        self.requested_body_columns = body_feature_columns
        self.preprocessing = None
        self.clinical_features = np.zeros((len(self), 0), dtype=np.float32)
        self.body_features = np.zeros((len(self), 0), dtype=np.float32)
        self.clinical_encoding = ClinicalEncoding([], [], [], {}, {})
        self.body_feature_columns = []

        self.active_modalities = []
        if self.use_tumor_mask:
            self.active_modalities.append("tumor")
        if self.use_fat_mask:
            self.active_modalities.append("fat")
        if self.use_muscle_mask:
            self.active_modalities.append("muscle")
        if self.use_image and not any((self.use_tumor_mask, self.use_fat_mask, self.use_muscle_mask)):
            self.active_modalities.append("image")
        if self.use_clinical:
            self.active_modalities.append("clinical")
        if self.use_body_features:
            self.active_modalities.append("body")

    def fit_preprocessing(self, train_indices: list[int]) -> None:
        if not train_indices:
            raise ValueError("Training split is empty")
        state = {"standardize": self.standardize_features}
        if self.use_clinical:
            train = self.clinical_predictors.iloc[train_indices]
            cont = self.continuous_columns
            if cont is None:
                cont = [c for c in ("Age", "BMI") if c in train]
            cat = self.categorical_columns
            if cat is None:
                cat = [c for c in train if c not in cont]
            state["clinical"] = _fit_numeric(train[cont])
            state["levels"] = {c: sorted(train[c].map(_category).unique().tolist()) for c in cat}
        if self.use_body_features:
            train = self.body_df.iloc[train_indices]
            columns = self.requested_body_columns
            if columns is None:
                columns = [c for c in train if c not in {"case_id", "case_number", "file_name"}]
            state["body"] = _fit_numeric(train[columns])
        self._apply_preprocessing(state)

    def restore_preprocessing(self, checkpoint: dict[str, Any]) -> None:
        if checkpoint["active_modalities"] != self.active_modalities:
            raise ValueError("Input modalities differ from the training checkpoint")
        if not (self.use_clinical or self.use_body_features):
            return
        if "preprocessing" not in checkpoint:
            raise ValueError("Missing training transforms. Retrain this tabular model with the updated code.")
        self._apply_preprocessing(checkpoint["preprocessing"])
        if (self.clinical_encoding.feature_columns != checkpoint["clinical_feature_names"]
                or self.body_feature_columns != checkpoint["body_feature_names"]):
            raise ValueError("Feature order differs from the training checkpoint")

    def _apply_preprocessing(self, state: dict[str, Any]) -> None:
        if self.use_clinical:
            df = self.clinical_predictors
            stats = state["clinical"]
            values = _transform_numeric(df, stats, state["standardize"])
            levels = state["levels"]
            if levels:
                # Unseen categories map to all zeros.
                categories = pd.DataFrame({
                    col: pd.Categorical(df[col].map(_category), categories=allowed)
                    for col, allowed in levels.items()
                }, index=df.index)
                values = pd.concat([values, pd.get_dummies(categories, dtype=float)], axis=1)
            self.clinical_features = values.to_numpy(dtype=np.float32)
            self.clinical_encoding = ClinicalEncoding(
                list(values.columns), stats["columns"], list(levels), stats["means"], stats["stds"]
            )
        if self.use_body_features:
            self.body_feature_columns = state["body"]["columns"]
            body = _transform_numeric(self.body_df, state["body"], state["standardize"])
            self.body_features = body.to_numpy(dtype=np.float32)
        self.preprocessing = state

    def __len__(self) -> int:
        return len(self.case_ids)

    @property
    def clinical_num_features(self) -> int:
        return int(self.clinical_features.shape[1])

    @property
    def body_num_features(self) -> int:
        return int(self.body_features.shape[1])

    @property
    def tabular_num_features(self) -> int:
        return self.clinical_num_features + self.body_num_features

    @property
    def tabular_feature_names(self) -> list[str]:
        return self.clinical_encoding.feature_columns + self.body_feature_columns

    def _read_volume_tensor(self, path: Path, is_mask: bool = False) -> torch.Tensor:
        array = sitk.GetArrayFromImage(sitk.ReadImage(str(path))).astype(np.float32)
        if is_mask:
            array = (array > 0).astype(np.float32)
        else:
            if self.ct_window_center is not None and self.ct_window_width is not None:
                window_min = float(self.ct_window_center) - float(self.ct_window_width) / 2.0
                window_max = float(self.ct_window_center) + float(self.ct_window_width) / 2.0
                if window_max == window_min:
                    raise ValueError("ct_window_width must be non-zero")
                array = (array - window_min) / (window_max - window_min)
                array = np.clip(array, 0.0, 1.0)
                array = array * 255.0
            elif self.ct_clip is not None:
                array = np.clip(array, self.ct_clip[0], self.ct_clip[1])
            if self.normalize_ct:
                mean = float(array.mean())
                std = float(array.std() or 1.0)
                array = (array - mean) / std
        return torch.from_numpy(array).unsqueeze(0)

    def __getitem__(self, index: int) -> dict[str, Any]:
        if self.preprocessing is None and (self.use_clinical or self.use_body_features):
            raise RuntimeError("Fit or restore training transforms before loading samples")
        case_id = self.case_ids[index]
        file_name = f"{case_id}.nii.gz"
        sample: dict[str, Any] = {
            "case_id": case_id,
            "label": torch.tensor(float(self.labels[index]), dtype=torch.float32),
        }
        image = None
        if self.use_image:
            image = self._read_volume_tensor(self.image_dir / file_name, is_mask=False)
            sample["image"] = image
        if self.use_tumor_mask:
            tumor_mask = self._read_volume_tensor(self.tumor_mask_dir / file_name, is_mask=True)
            sample["tumor_mask"] = tumor_mask
            if image is not None:
                sample["tumor_input"] = torch.cat([image, tumor_mask], dim=0)
        if self.use_fat_mask:
            fat_mask = self._read_volume_tensor(self.fat_mask_dir / file_name, is_mask=True)
            sample["fat_mask"] = fat_mask
            if image is not None:
                sample["fat_input"] = torch.cat([image, fat_mask], dim=0)
        if self.use_muscle_mask:
            muscle_mask = self._read_volume_tensor(self.muscle_mask_dir / file_name, is_mask=True)
            sample["muscle_mask"] = muscle_mask
            if image is not None:
                sample["muscle_input"] = torch.cat([image, muscle_mask], dim=0)
        if self.use_clinical:
            sample["clinical_features"] = torch.from_numpy(self.clinical_features[index])
        if self.use_body_features:
            sample["body_features"] = torch.from_numpy(self.body_features[index])
        if self.use_clinical or self.use_body_features:
            sample["tabular_features"] = torch.cat(
                [
                    torch.from_numpy(self.clinical_features[index]),
                    torch.from_numpy(self.body_features[index]),
                ],
                dim=0,
            )
        return sample


def _demo() -> None:
    parser = argparse.ArgumentParser(description="Preview dataset batches.")
    parser.add_argument("--config", type=Path, default=Path(__file__).resolve().parents[1] / "configs" / "clinical.yaml")
    args = parser.parse_args()

    with args.config.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file)

    if config.get("mode") == "external_test":
        parser.error("Use predict.py for external testing with frozen preprocessing.")
    data_config = config["data"]
    dataloader_config = config.get("dataloader", {})
    num_epochs = 2
    dataset = EsophagealCancerDataset(**data_config)
    dataset.fit_preprocessing(list(range(len(dataset))))  # Preview only. Training fits each split separately.
    dataloader = DataLoader(
        dataset,
        batch_size=int(dataloader_config.get("batch_size", 2)),
        shuffle=False,
        num_workers=int(dataloader_config.get("num_workers", 0)),
    )

    print(f"config: {args.config}")
    print(f"crop_dir: {data_config['crop_dir']}")
    print(f"image_dir_name: {data_config.get('image_dir_name')}")
    print(f"use_tumor_mask: {data_config.get('use_tumor_mask', True)}")
    print(f"tummor_mask_dir_name: {data_config.get('tummor_mask_dir_name')}")
    print(f"use_fat_mask: {data_config.get('use_fat_mask', True)}")
    print(f"fat_mask_dir_name: {data_config.get('fat_mask_dir_name')}")
    print(f"use_muscle_mask: {data_config.get('use_muscle_mask', True)}")
    print(f"muscle_mask_dir_name: {data_config.get('muscle_mask_dir_name')}")
    print(f"use_clinical: {data_config.get('use_clinical', True)}")
    print(f"use_body_features: {data_config.get('use_body_features', True)}")
    print(f"active_modalities: {dataset.active_modalities}")
    print(f"use_image_channel: {dataset.use_image}")
    print(f"label_name: {data_config.get('label_name')}")
    print(f"label_path: {data_config.get('label_path')}")
    print(f"target_column: {data_config.get('target_column', 'pCR')}")
    print(f"clinical_path: {data_config.get('clinical_path')}")
    print(f"body_feature_name: {data_config.get('body_feature_name')}")
    print(f"body_feature_path: {data_config.get('body_feature_path')}")
    print(f"cases: {len(dataset)}")
    print(f"positive_count: {int((dataset.labels == 1).sum())}")
    print(f"negative_count: {int((dataset.labels == 0).sum())}")
    print(f"clinical_num_features: {dataset.clinical_num_features}")
    print(f"body_num_features: {dataset.body_num_features}")
    print(f"tabular_num_features: {dataset.tabular_num_features}")
    print(f"first_10_tabular_features: {dataset.tabular_feature_names[:10]}")

    for epoch in range(num_epochs):
        print(f"epoch {epoch + 1}/{num_epochs}")
        for batch_idx, batch in enumerate(dataloader):
            print(
                f"  batch {batch_idx + 1}: "
                f"case_id={batch['case_id']} "
                f"image={tuple(batch['image'].shape) if 'image' in batch else None} "
                f"tumor_mask={tuple(batch['tumor_mask'].shape) if 'tumor_mask' in batch else None} "
                f"fat_mask={tuple(batch['fat_mask'].shape) if 'fat_mask' in batch else None} "
                f"muscle_mask={tuple(batch['muscle_mask'].shape) if 'muscle_mask' in batch else None} "
                f"clinical_features={tuple(batch['clinical_features'].shape) if 'clinical_features' in batch else None} "
                f"body_features={tuple(batch['body_features'].shape) if 'body_features' in batch else None} "
                f"tabular_features={tuple(batch['tabular_features'].shape) if 'tabular_features' in batch else None} "
                f"label={tuple(batch['label'].shape)}"
            )
            if batch_idx >= 2:
                print("  ...")
                break


if __name__ == "__main__":
    _demo()
