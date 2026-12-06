"""Pembacaan artefak model yang dibekukan (dataset, metrik, laporan)."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"

REQUIRED_FILES = (
    "dataset.csv",
    "classifier.joblib",
    "model_metadata.json",
    "metrics.json",
    "model_comparison.json",
    "threshold_analysis.json",
)

DEPOT_REQUIRED_FILES = (
    "depot_ml_metrics.json",
    "delivery_eta.joblib",
    "water_tabular.joblib",
    "water_image.joblib",
    "mobilenet_v3_small.onnx",
    "Food_Delivery_Times.csv",
    "water_potability.csv",
)

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


class ArtifactError(RuntimeError):
    """Artefak tidak ditemukan atau formatnya tidak sesuai."""


def artifact_path(name: str) -> Path:
    return ARTIFACTS_DIR / name


def load_dataset() -> pd.DataFrame:
    path = artifact_path("dataset.csv")
    if not path.exists():
        raise ArtifactError(f"Dataset tidak ditemukan: {path}")

    frame = pd.read_csv(path)
    missing = {"text", "label"} - set(frame.columns)
    if missing:
        raise ArtifactError(
            f"Dataset harus memiliki kolom {sorted(missing)}; ditemukan {list(frame.columns)}."
        )
    if frame[["text", "label"]].isna().any().any():
        raise ArtifactError("Dataset memiliki baris dengan teks atau label kosong.")

    frame = frame.copy()
    frame["text"] = frame["text"].astype(str).str.strip()
    frame["label"] = frame["label"].astype(str).str.strip()
    frame = frame[(frame["text"] != "") & (frame["label"] != "")]
    return frame.reset_index(drop=True)


def load_json(name: str) -> dict:
    path = artifact_path(name)
    if not path.exists():
        raise ArtifactError(f"Artefak JSON tidak ditemukan: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ArtifactError(f"JSON tidak valid: {path}") from exc


def load_text(name: str) -> str:
    path = artifact_path(name)
    if not path.exists():
        raise ArtifactError(f"Laporan tidak ditemukan: {path}")
    return path.read_text(encoding="utf-8")


def missing_artifacts() -> list[str]:
    return [name for name in REQUIRED_FILES if not artifact_path(name).exists()]


def missing_depot_artifacts() -> list[str]:
    return [name for name in DEPOT_REQUIRED_FILES if not artifact_path(name).exists()]


def load_delivery_dataset() -> pd.DataFrame:
    path = artifact_path("Food_Delivery_Times.csv")
    if not path.exists():
        raise ArtifactError(f"Dataset Delivery ETA tidak ditemukan: {path}")
    return pd.read_csv(path)


def load_water_tabular_dataset() -> pd.DataFrame:
    path = artifact_path("water_potability.csv")
    if not path.exists():
        raise ArtifactError(f"Dataset Water Potability tidak ditemukan: {path}")
    return pd.read_csv(path)


def list_water_images() -> list[dict[str, str]]:
    base = artifact_path("water-images")
    if not base.exists():
        return []
    rows: list[dict[str, str]] = []
    for split in ("train", "test"):
        for folder, label in (("Clean-samples", "CLEAN"), ("Dirty-samples", "DIRTY")):
            folder_path = base / split / folder
            if not folder_path.exists():
                continue
            for file_path in sorted(folder_path.iterdir()):
                if file_path.is_file() and file_path.suffix.lower() in IMAGE_EXTENSIONS:
                    rows.append(
                        {
                            "split": split,
                            "label": label,
                            "name": file_path.name,
                            "path": str(file_path),
                        }
                    )
    return rows
