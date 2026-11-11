"""Wrapper inferensi untuk pipeline scikit-learn yang dibekukan."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib

from .preprocessing import normalize_text

DEFAULT_THRESHOLD = 0.60
MAX_TEXT_LENGTH = 500


class ModelNotAvailable(RuntimeError):
    """Model gagal dimuat atau artefaknya tidak lengkap."""


@dataclass(frozen=True)
class Prediction:
    text: str
    normalized_text: str
    label: str
    confidence: float
    needs_clarification: bool
    threshold: float
    model_version: str
    alternatives: tuple[dict[str, float | str], ...]


@dataclass(frozen=True)
class IntentModel:
    pipeline: Any
    metadata: dict[str, Any]
    threshold: float = DEFAULT_THRESHOLD

    @classmethod
    def load(
        cls,
        model_path: str | Path,
        metadata_path: str | Path | None = None,
        threshold: float | None = None,
    ) -> "IntentModel":
        model_path = Path(model_path)
        if not model_path.exists():
            raise ModelNotAvailable(f"File model tidak ditemukan: {model_path}")

        try:
            pipeline = joblib.load(model_path)
        except Exception as exc:  # joblib dapat melempar beberapa tipe error
            raise ModelNotAvailable(f"Model gagal dimuat: {exc}") from exc

        metadata: dict[str, Any] = {}
        if metadata_path is not None and Path(metadata_path).exists():
            try:
                metadata = json.loads(Path(metadata_path).read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                metadata = {}

        active_threshold = float(
            threshold
            if threshold is not None
            else metadata.get("confidence_threshold", DEFAULT_THRESHOLD)
        )
        return cls(pipeline=pipeline, metadata=metadata, threshold=active_threshold)

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("model_version", "unknown"))

    def predict(self, text: str) -> Prediction:
        value = (text or "").strip()
        if not value:
            raise ValueError("Teks tidak boleh kosong.")
        if len(value) > MAX_TEXT_LENGTH:
            raise ValueError(
                f"Teks melebihi {MAX_TEXT_LENGTH} karakter ({len(value)} karakter)."
            )

        normalized = normalize_text(value)
        probabilities = self.pipeline.predict_proba([normalized])[0]
        classes = [str(label) for label in self.pipeline.classes_]

        ranked = sorted(
            (
                {"label": label, "confidence": float(probability)}
                for label, probability in zip(classes, probabilities)
            ),
            key=lambda item: float(item["confidence"]),
            reverse=True,
        )
        best = ranked[0]

        return Prediction(
            text=value,
            normalized_text=normalized,
            label=str(best["label"]),
            confidence=float(best["confidence"]),
            needs_clarification=float(best["confidence"]) < self.threshold,
            threshold=self.threshold,
            model_version=self.model_version,
            alternatives=tuple(ranked[:3]),
        )
