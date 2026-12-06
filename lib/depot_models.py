"""Wrapper inferensi artefak Depot ML (Delivery ETA, Water Tabular & Visual MobileNetV3 ONNX)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

from .artifacts import artifact_path
from .constants import WATER_TABULAR_COLS

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - fallback jika onnxruntime belum terpasang
    ort = None  # type: ignore[assignment]

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DELIVERY_COLS = [
    "Distance_km",
    "Preparation_Time_min",
    "Courier_Experience_yrs",
    "Weather",
    "Traffic_Level",
    "Time_of_Day",
    "Vehicle_Type",
]


def _extract_color_features_and_stats(image: Image.Image) -> tuple[np.ndarray, dict[str, float]]:
    rgb_img = ImageOps.exif_transpose(image).convert("RGB")
    w, h = rgb_img.size
    crop_w, crop_h = max(int(w * 0.8), 1), max(int(h * 0.8), 1)
    left = (w - crop_w) // 2
    top = (h - crop_h) // 2
    prepared = rgb_img.crop((left, top, left + crop_w, top + crop_h)).resize(
        (128, 128), Image.Resampling.BILINEAR
    )

    rgb = np.asarray(prepared, dtype=np.float32) / 255.0
    hsv = np.asarray(prepared.convert("HSV"), dtype=np.float32) / 255.0

    r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
    h_ch, s_ch, v_ch = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    yellowness = float(np.mean((r + g) * 0.5 - b))
    red_green_diff = float(np.mean(r - g))
    blue_ratio = float(np.mean(b / (r + g + b + 1e-5)))

    gx = np.abs(np.diff(lum, axis=1, prepend=lum[:, :1]))
    gy = np.abs(np.diff(lum, axis=0, prepend=lum[:1, :]))
    grad = np.sqrt(gx**2 + gy**2)

    features = np.array(
        [
            float(np.mean(r)),
            float(np.mean(g)),
            float(np.mean(b)),
            float(np.std(r)),
            float(np.std(g)),
            float(np.std(b)),
            float(np.mean(h_ch)),
            float(np.mean(s_ch)),
            float(np.mean(v_ch)),
            float(np.std(h_ch)),
            float(np.std(s_ch)),
            float(np.std(v_ch)),
            float(np.percentile(lum, 10)),
            float(np.percentile(lum, 50)),
            float(np.percentile(lum, 90)),
            yellowness,
            red_green_diff,
            blue_ratio,
            float(np.mean(grad)),
            float(np.std(grad)),
        ],
        dtype=np.float64,
    )

    stats = {
        "brightness": round(float(np.mean(lum)), 4),
        "saturation": round(float(np.mean(s_ch)), 4),
        "yellowness": round(yellowness, 4),
        "blueRatio": round(blue_ratio, 4),
        "sharpness": round(float(np.mean(grad)), 4),
    }
    return features, stats


class DepotModelsBundle:
    """Kumpulan artefak ML operasional depot untuk dashboard Streamlit."""

    def __init__(
        self,
        delivery_artifact: dict[str, Any],
        water_tabular_artifact: dict[str, Any],
        water_image_artifact: dict[str, Any],
        onnx_session: Any | None,
    ) -> None:
        self.delivery_artifact = delivery_artifact
        self.water_tabular_artifact = water_tabular_artifact
        self.water_image_artifact = water_image_artifact
        self.onnx_session = onnx_session

    @classmethod
    def load(cls) -> "DepotModelsBundle":
        delivery_art = joblib.load(artifact_path("delivery_eta.joblib"))
        water_tab_art = joblib.load(artifact_path("water_tabular.joblib"))
        water_img_art = joblib.load(artifact_path("water_image.joblib"))

        onnx_path: Path = artifact_path("mobilenet_v3_small.onnx")
        onnx_session = None
        if ort is not None and onnx_path.exists():
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            opts.enable_mem_pattern = False
            onnx_session = ort.InferenceSession(
                str(onnx_path),
                sess_options=opts,
                providers=["CPUExecutionProvider"],
            )

        return cls(
            delivery_artifact=delivery_art,
            water_tabular_artifact=water_tab_art,
            water_image_artifact=water_img_art,
            onnx_session=onnx_session,
        )

    def predict_delivery_eta(
        self,
        *,
        distance_km: float,
        preparation_time_min: float,
        courier_experience_yrs: float,
        weather: str,
        traffic_level: str,
        time_of_day: str,
        vehicle_type: str,
    ) -> dict[str, Any]:
        row = pd.DataFrame(
            [
                {
                    "Distance_km": distance_km,
                    "Preparation_Time_min": preparation_time_min,
                    "Courier_Experience_yrs": courier_experience_yrs,
                    "Weather": weather,
                    "Traffic_Level": traffic_level,
                    "Time_of_Day": time_of_day,
                    "Vehicle_Type": vehicle_type,
                }
            ],
            columns=DELIVERY_COLS,
        )
        pred = float(self.delivery_artifact["pipeline"].predict(row)[0])
        mae = float(self.delivery_artifact["metrics"]["mae"])
        estimated = max(5, round(pred))
        return {
            "estimated_minutes": estimated,
            "min_minutes": max(5, round(pred - mae)),
            "max_minutes": max(estimated + 2, round(pred + mae)),
            "selected_model": self.delivery_artifact["selected_model"],
            "mae_minutes": round(mae, 1),
        }

    def predict_water_tabular(self, values: dict[str, float | None]) -> dict[str, Any]:
        medians = self.water_tabular_artifact["medians"]
        measured = [col for col in WATER_TABULAR_COLS if values.get(col) is not None]
        imputed = [col for col in WATER_TABULAR_COLS if values.get(col) is None]

        row = pd.DataFrame(
            [
                {
                    col: float(values[col]) if values.get(col) is not None else medians[col]
                    for col in WATER_TABULAR_COLS
                }
            ],
            columns=WATER_TABULAR_COLS,
        )
        potable_prob = float(self.water_tabular_artifact["pipeline"].predict_proba(row)[0, 1])

        reasons: list[str] = []
        severity = 0
        ph = values.get("ph")
        tds = values.get("Solids")
        turb = values.get("Turbidity")

        if ph is not None:
            if ph < 6.0 or ph > 9.0:
                severity = max(severity, 2)
                reasons.append(f"pH {ph:.2f} di luar batas aman (6,5–8,5).")
            elif ph < 6.5 or ph > 8.5:
                severity = max(severity, 1)
                reasons.append(f"pH {ph:.2f} sedikit keluar rentang ideal Permenkes.")
            else:
                reasons.append(f"pH {ph:.2f} berada dalam rentang ideal (6,5–8,5).")

        if tds is not None:
            if tds > 500:
                severity = max(severity, 2)
                reasons.append(f"TDS {tds:.0f} ppm melebihi baku mutu air minum (500 ppm).")
            elif tds > 200:
                severity = max(severity, 1)
                reasons.append(f"TDS {tds:.0f} ppm meningkat; cek membran RO.")
            else:
                reasons.append(f"TDS {tds:.0f} ppm tergolong baik (< 200 ppm).")

        if turb is not None:
            if turb > 5:
                severity = max(severity, 2)
                reasons.append(f"Kekeruhan {turb:.2f} NTU tinggi (> 5 NTU).")
            elif turb > 3:
                severity = max(severity, 1)
                reasons.append(f"Kekeruhan {turb:.2f} NTU mendekati ambang (3 NTU).")

        if len(measured) >= 4 and potable_prob < 0.35:
            severity = max(severity, 1)
            reasons.append(f"Skor ML potabilitas rendah ({potable_prob:.0%}).")

        status_label = ["AMAN", "WASPADA", "PERLU_TINDAKAN"][severity]
        return {
            "potable_probability": round(potable_prob, 4),
            "predicted_potable": potable_prob >= 0.5,
            "measured_features": measured,
            "imputed_features": imputed,
            "risk_status": status_label,
            "reasons": reasons,
        }

    def predict_water_image(self, image: Image.Image) -> dict[str, Any]:
        color_vec, stats = _extract_color_features_and_stats(image)
        needs_mobilenet = bool(self.water_image_artifact.get("use_mobilenet"))

        if needs_mobilenet:
            if self.onnx_session is None:
                raise RuntimeError(
                    "Model visual memerlukan onnxruntime + mobilenet_v3_small.onnx."
                )
            rgb_resized = ImageOps.exif_transpose(image).convert("RGB").resize(
                (224, 224), Image.Resampling.BILINEAR
            )
            arr = np.asarray(rgb_resized, dtype=np.float32) / 255.0
            arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
            tensor = np.ascontiguousarray(np.transpose(arr, (2, 0, 1))[None, ...], dtype=np.float32)
            input_name = self.onnx_session.get_inputs()[0].name
            output_name = self.onnx_session.get_outputs()[0].name
            raw_emb = self.onnx_session.run([output_name], {input_name: tensor})[0][0].astype(
                np.float64
            )
            emb = raw_emb / max(float(np.linalg.norm(raw_emb)), 1e-8)
            vec = np.concatenate([emb, color_vec])
        else:
            vec = color_vec

        probs = self.water_image_artifact["pipeline"].predict_proba(vec.reshape(1, -1))[0]
        clean_prob = float(probs[0])
        dirty_prob = float(probs[1])
        if dirty_prob >= 0.65:
            visual_label = "DIRTY"
        elif clean_prob >= 0.65:
            visual_label = "CLEAN"
        else:
            visual_label = "UNCERTAIN"
        return {
            "visual_label": visual_label,
            "clean_probability": round(clean_prob, 4),
            "dirty_probability": round(dirty_prob, 4),
            "stats": stats,
            "backbone": self.water_image_artifact.get("backbone", "color_stats_only"),
        }
