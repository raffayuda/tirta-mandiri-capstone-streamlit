"""Dashboard Data Science — Ekosistem ML Depot Air Minum Tirta Mandiri.

Dashboard ini membaca artefak model beku di folder ``artifacts/`` (termasuk
backbone ``mobilenet_v3_small.onnx`` via ONNX Runtime) sehingga dapat di-deploy
mandiri tanpa backend Express atau database.
"""

from __future__ import annotations

import base64
import io
import time
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from lib.artifacts import (
    ArtifactError,
    artifact_path,
    list_water_images,
    load_dataset,
    load_delivery_dataset,
    load_json,
    load_text,
    load_water_tabular_dataset,
    missing_artifacts,
    missing_depot_artifacts,
)
from lib.charts import (
    alternatives_chart,
    clarification_bars,
    class_distribution,
    confusion_matrix_figure,
    delivery_scatter_chart,
    delivery_traffic_boxplot,
    depot_candidate_bar,
    model_comparison,
    per_class_metrics,
    threshold_curve,
    water_image_probs_chart,
    water_image_stats_chart,
    water_tabular_distribution,
    word_count_box,
    word_count_histogram,
)
from lib.constants import (
    DELIVERY_TIME_OPTIONS,
    DELIVERY_TRAFFIC_OPTIONS,
    DELIVERY_VEHICLE_OPTIONS,
    DELIVERY_WEATHER_OPTIONS,
    DEPOT_MODEL_NAMES,
    LABELS,
    LABEL_ID,
    MODEL_NAMES,
    WATER_TABULAR_COLS,
    WATER_TABULAR_LABELS,
)
from lib.depot_models import DepotModelsBundle
from lib.model import IntentModel, ModelNotAvailable

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

st.set_page_config(
    page_title="Dashboard Data Science — Depot Air Tirta Mandiri",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1240px; }
      [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
      #MainMenu, footer { visibility: hidden; }
      .hero {
        border: 1px solid #134E4A;
        border-radius: 22px;
        padding: 30px 34px;
        background:
          radial-gradient(circle at 88% 12%, rgba(45, 212, 191, .28), transparent 32%),
          linear-gradient(135deg, #0F172A 0%, #134E4A 58%, #0F766E 100%);
        color: #F8FAFC;
        margin-bottom: 1.1rem;
      }
      .hero .kicker {
        font-size: .72rem;
        letter-spacing: .18em;
        text-transform: uppercase;
        color: #99F6E4;
        font-weight: 700;
      }
      .hero h1 {
        font-size: 2.1rem;
        line-height: 1.14;
        margin: .55rem 0 .55rem;
        color: #FFFFFF;
        font-weight: 750;
        letter-spacing: -.025em;
      }
      .hero p {
        margin: 0;
        max-width: 860px;
        color: #CCFBF1;
        font-size: .96rem;
        line-height: 1.6;
      }
      .hero .meta { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 18px; }
      .hero .chip {
        border: 1px solid rgba(204, 251, 241, .32);
        background: rgba(15, 23, 42, .26);
        color: #F0FDFA;
        padding: 5px 11px;
        border-radius: 999px;
        font-size: .76rem;
        white-space: nowrap;
      }
      div[data-testid="stMetric"] {
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 12px 16px;
        background: #FFFFFF;
        box-shadow: 0 6px 20px rgba(15, 23, 42, .035);
      }
      div[data-testid="stMetricLabel"] p {
        font-size: .75rem;
        text-transform: uppercase;
        letter-spacing: .06em;
        color: #64748B;
      }
      div[data-testid="stMetricValue"] { color: #0F172A; }
      .step {
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 16px;
        background: #FFFFFF;
        height: 100%;
      }
      .step-num {
        display: inline-flex;
        align-items: center;
        justify-content: center;
        width: 27px;
        height: 27px;
        border-radius: 999px;
        background: #CCFBF1;
        color: #0F766E;
        font-weight: 700;
        font-size: .8rem;
        margin-bottom: 9px;
      }
      .step strong { display: block; color: #0F172A; font-size: .92rem; margin-bottom: 4px; }
      .step p { color: #64748B; font-size: .82rem; line-height: 1.45; margin: 0; }
      .pill {
        display: inline-block;
        padding: 6px 13px;
        border-radius: 999px;
        font-weight: 700;
        font-size: .88rem;
        margin-bottom: 8px;
      }
      .empty {
        border: 1px dashed #CBD5E1;
        border-radius: 14px;
        padding: 30px 20px;
        color: #64748B;
        text-align: center;
        background: #F8FAFC;
        font-size: .9rem;
      }
      @media (max-width: 700px) {
        .hero { padding: 22px 20px; border-radius: 18px; }
        .hero h1 { font-size: 1.58rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _artifact_signature(*names: str) -> tuple[tuple[int, int], ...]:
    """Kunci versi berkas (mtime_ns, size) untuk membatalkan cache saat artefak di-push ulang."""
    sigs: list[tuple[int, int]] = []
    for name in names:
        path = artifact_path(name)
        if path.exists():
            st_res = path.stat()
            sigs.append((st_res.st_mtime_ns, st_res.st_size))
        else:
            sigs.append((0, 0))
    return tuple(sigs)


@st.cache_data(show_spinner=False)
def _cached_dataset(version: tuple[tuple[int, int], ...]) -> pd.DataFrame:
    return load_dataset()


def get_dataset() -> pd.DataFrame:
    return _cached_dataset(_artifact_signature("dataset.csv"))


@st.cache_data(show_spinner=False)
def _cached_delivery_dataset(version: tuple[tuple[int, int], ...]) -> pd.DataFrame:
    return load_delivery_dataset()


def get_delivery_dataset() -> pd.DataFrame:
    return _cached_delivery_dataset(_artifact_signature("Food_Delivery_Times.csv"))


@st.cache_data(show_spinner=False)
def _cached_water_tabular_dataset(version: tuple[tuple[int, int], ...]) -> pd.DataFrame:
    return load_water_tabular_dataset()


def get_water_tabular_dataset() -> pd.DataFrame:
    return _cached_water_tabular_dataset(_artifact_signature("water_potability.csv"))


@st.cache_data(show_spinner=False)
def _cached_water_image_catalog(catalog_signature: tuple[int, int]) -> list[dict[str, str]]:
    return list_water_images()


def get_water_image_catalog() -> list[dict[str, str]]:
    base = artifact_path("water-images")
    if not base.exists():
        sig = (0, 0)
    else:
        files = [p for p in base.rglob("*") if p.is_file()]
        sig = (len(files), sum(p.stat().st_size for p in files))
    return _cached_water_image_catalog(sig)


@st.cache_data(show_spinner=False)
def _cached_json(name: str, version: tuple[tuple[int, int], ...]) -> dict:
    return load_json(name)


def get_json(name: str) -> dict:
    return _cached_json(name, _artifact_signature(name))


@st.cache_data(show_spinner=False)
def _cached_text(name: str, version: tuple[tuple[int, int], ...]) -> str:
    return load_text(name)


def get_text(name: str) -> str:
    return _cached_text(name, _artifact_signature(name))


@st.cache_resource(show_spinner=False)
def _cached_model(version: tuple[tuple[int, int], ...]) -> IntentModel:
    return IntentModel.load(
        artifact_path("classifier.joblib"),
        artifact_path("model_metadata.json"),
    )


def get_model() -> IntentModel:
    return _cached_model(_artifact_signature("classifier.joblib", "model_metadata.json"))


@st.cache_resource(show_spinner=False)
def _cached_depot_models(version: tuple[tuple[int, int], ...]) -> DepotModelsBundle:
    return DepotModelsBundle.load()


def get_depot_models() -> DepotModelsBundle:
    return _cached_depot_models(
        _artifact_signature(
            "delivery_eta.joblib",
            "water_tabular.joblib",
            "water_image.joblib",
            "mobilenet_v3_small.onnx",
        )
    )


def pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def delta_pp(value: float | None, baseline: float | None) -> str | None:
    if value is None or baseline is None:
        return None
    return f"{(value - baseline) * 100:+.1f} pp"


@st.cache_data(show_spinner=False)
def _path_to_data_uri(path_str: str, max_side: int = 720) -> str:
    with Image.open(path_str) as img:
        return _pil_to_data_uri(img, max_side=max_side)


def _pil_to_data_uri(image: Image.Image, max_side: int = 720) -> str:
    """Konversi gambar menjadi inline data URI agar tidak bergantung pada route /media/."""
    rgb = ImageOps.exif_transpose(image).convert("RGB")
    if max(rgb.size) > max_side:
        rgb.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=88, optimize=True)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


def image_to_data_uri(source: Image.Image | str | Path, max_side: int = 720) -> str:
    if isinstance(source, (str, Path)):
        return _path_to_data_uri(str(source), max_side=max_side)
    return _pil_to_data_uri(source, max_side=max_side)


def render_step_cards(steps: list[tuple[str, str, str]]) -> None:
    for column, (number, title, description) in zip(st.columns(len(steps), gap="medium"), steps):
        column.markdown(
            f"""
            <div class="step">
              <span class="step-num">{number}</span>
              <strong>{title}</strong>
              <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_ecosystem_overview(
    *,
    dataset: pd.DataFrame,
    metadata: dict[str, Any],
    metrics: dict[str, Any],
    depot_metrics: dict[str, Any] | None,
) -> None:
    test_f1 = metrics.get("test_metrics", {}).get("macro_f1")
    holdout_acc = metrics.get("holdout_metrics", {}).get("accuracy")

    deliv_info = (depot_metrics or {}).get("delivery_eta", {})
    wt_info = (depot_metrics or {}).get("water_tabular", {})
    wi_info = (depot_metrics or {}).get("water_image", {})

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "1 · NLP Intent Chatbot",
        pct(test_f1),
        delta=f"Holdout {pct(holdout_acc)}",
        help="TF-IDF word (1–2) + Logistic Regression untuk 6 maksud pelanggan.",
    )
    k2.metric(
        "2 · Delivery ETA",
        f"{deliv_info.get('test_metrics', {}).get('mae', 0):.2f} mnt MAE" if deliv_info else "—",
        delta=f"R² {deliv_info.get('test_metrics', {}).get('r2', 0):.1%}" if deliv_info else None,
        help="Ridge Regression pada 1.000 riwayat pengantaran.",
    )
    k3.metric(
        "3 · Water Tabular",
        pct(wt_info.get("test_metrics", {}).get("roc_auc")) if wt_info else "—",
        delta=f"Acc {pct(wt_info.get('test_metrics', {}).get('accuracy'))}" if wt_info else None,
        help="Extra Trees pada 3.276 sampel uji kimia air (ROC-AUC).",
    )
    wi_cross = (wi_info or {}).get("cross_dataset_metrics")
    k4.metric(
        "4 · Water Vision ONNX",
        pct(wi_cross.get("mean_macro_f1")) if wi_cross else (pct(wi_info.get("test_metrics", {}).get("accuracy")) if wi_info else "—"),
        delta=(
            f"Cross AUC {pct(wi_cross.get('mean_roc_auc'))} | Int. {pct(wi_info.get('test_metrics', {}).get('accuracy'))}"
            if wi_cross
            else (f"ROC-AUC {pct(wi_info.get('test_metrics', {}).get('roc_auc'))}" if wi_info else None)
        ),
        help=(
            "MobileNetV3-Small ONNX (576 dim) + 20 fitur warna/tepi. "
            "Skor utama memakai rata-rata Macro-F1 lintas dataset (Kaggle <-> Roboflow) karena split test internal memiliki near-duplicate."
        ),
    )

    st.subheader("Inventaris 4 Model Produksi & Artefak")
    summary_rows = [
        {
            "Model": "1. Klasifikasi Intent Pelanggan",
            "Jenis": "NLP Multiclass Classification",
            "Algoritma": MODEL_NAMES.get(
                metadata.get("selected_model", ""), metadata.get("selected_model", "—")
            ),
            "Dataset": f"{len(dataset)} pesan sintetis (6 kelas)",
            "Metrik Test Utama": f"Macro F1 {pct(test_f1)} | Acc {pct(metrics.get('test_metrics', {}).get('accuracy'))}",
            "Artefak": "classifier.joblib",
        },
        {
            "Model": "2. Estimasi Waktu Pengantaran",
            "Jenis": "Tabular Regression",
            "Algoritma": DEPOT_MODEL_NAMES.get(
                deliv_info.get("selected_model", ""), deliv_info.get("selected_model", "—")
            ),
            "Dataset": f"{deliv_info.get('rows', 1000)} baris Food_Delivery_Times",
            "Metrik Test Utama": f"MAE {deliv_info.get('test_metrics', {}).get('mae', '—')} mnt | R² {deliv_info.get('test_metrics', {}).get('r2', '—')}",
            "Artefak": "delivery_eta.joblib",
        },
        {
            "Model": "3. Potabilitas Kualitas Air",
            "Jenis": "Tabular Binary Classification",
            "Algoritma": DEPOT_MODEL_NAMES.get(
                wt_info.get("selected_model", ""), wt_info.get("selected_model", "—")
            ),
            "Dataset": f"{wt_info.get('rows', 3276)} baris water_potability",
            "Metrik Test Utama": f"ROC-AUC {pct(wt_info.get('test_metrics', {}).get('roc_auc'))} | Acc {pct(wt_info.get('test_metrics', {}).get('accuracy'))}",
            "Artefak": "water_tabular.joblib",
        },
        {
            "Model": "4. Inspeksi Visual Air & Filter",
            "Jenis": "Computer Vision (Transfer Learning)",
            "Algoritma": (
                f"MobileNetV3-Small ONNX + Color (596 dim) + "
                f"{DEPOT_MODEL_NAMES.get(wi_info.get('selected_model', ''), wi_info.get('selected_model', '—'))}"
            ),
            "Dataset": f"{wi_info.get('train_rows', 187)} train ({wi_info.get('augmented_train_rows', 1122)} aug) / {wi_info.get('test_rows', 73)} test (Kaggle + Roboflow)",
            "Metrik Test Utama": (
                f"Cross F1 {pct(wi_cross.get('mean_macro_f1'))} | Cross AUC {pct(wi_cross.get('mean_roc_auc'))} "
                f"(Int. {pct(wi_info.get('test_metrics', {}).get('accuracy'))})"
                if wi_cross
                else f"Acc {pct(wi_info.get('test_metrics', {}).get('accuracy'))} | ROC-AUC {pct(wi_info.get('test_metrics', {}).get('roc_auc'))}"
            ),
            "Artefak": "mobilenet_v3_small.onnx + water_image.joblib",
        },
    ]
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")

    st.subheader("Peran Masing-Masing Model dalam Sistem Operasional")
    render_step_cards(
        [
            (
                "01",
                "Routing Bot WA & Telegram",
                "Menentukan maksud pesan sebelum meneruskan ke LLM Agentic / balasan aturan depot.",
            ),
            (
                "02",
                "Estimasi Tiba Pesanan",
                "Menghitung prakiraan menit pengantaran (± MAE) otomatis tiap order antar masuk.",
            ),
            (
                "03",
                "Pemantauan Lab pH & TDS",
                "Menilai kelayakan air dari alat ukur + aturan Permenkes dengan imputasi median otomatis.",
            ),
            (
                "04",
                "Deteksi Foto Sampel / Filter",
                "Inferensi MobileNetV3-Small ONNX ringan di CPU (3,54 MB) untuk upload & kamera web.",
            ),
        ]
    )


def render_nlp_intent_domain(
    *,
    dataset: pd.DataFrame,
    metadata: dict[str, Any],
    metrics: dict[str, Any],
    comparison: dict[str, Any],
    threshold_data: dict[str, Any],
) -> None:
    test_metrics = metrics.get("test_metrics", {})
    holdout_metrics = metrics.get("holdout_metrics", {})
    per_class = test_metrics.get("per_class", {})
    split = metadata.get("split", {})
    snapshot = metadata.get("dataset", {})

    test_acc = test_metrics.get("accuracy")
    test_f1 = test_metrics.get("macro_f1")
    holdout_acc = holdout_metrics.get("accuracy")
    holdout_f1 = holdout_metrics.get("macro_f1")
    model_version = str(metadata.get("model_version", "unknown"))
    trained_at = str(metadata.get("trained_at", ""))[:10] or "—"

    counts = dataset["label"].value_counts().reindex(LABELS).fillna(0).astype(int)
    data_view = dataset.copy()
    data_view["word_count"] = data_view["text"].str.split().str.len()
    data_view["label_id"] = data_view["label"].map(lambda label: LABEL_ID.get(label, label))

    snapshot_total = int(snapshot.get("total_rows", 0) or 0)
    snapshot_per_class = snapshot.get("per_class", {})
    row_diff = len(dataset) - snapshot_total if snapshot_total else 0

    selected_model = comparison.get("selected_model") or metadata.get("selected_model")
    candidates = comparison.get("candidates", {})
    comparison_rows = []
    for name, values in candidates.items():
        comparison_rows.append(
            {
                "Model": MODEL_NAMES.get(name, name),
                "Accuracy": values.get("accuracy"),
                "Macro F1": values.get("macro_f1"),
                "Weighted F1": values.get("weighted_f1"),
                "Brier": values.get("brier"),
                "Status": "Terpilih" if name == selected_model else "Kandidat",
            }
        )
    comparison_df = pd.DataFrame(comparison_rows)
    if not comparison_df.empty:
        comparison_df["Label"] = comparison_df["Macro F1"].map(
            lambda value: f"{float(value):.1%}"
        )

    threshold_df = pd.DataFrame(threshold_data.get("rows", []))
    active_threshold = float(
        threshold_data.get("active_threshold", metadata.get("confidence_threshold", 0.6))
    )
    suggested_threshold = float(threshold_data.get("suggested_threshold", active_threshold))
    active_row = None
    if not threshold_df.empty:
        matches = threshold_df[threshold_df["threshold"].round(2) == round(active_threshold, 2)]
        if not matches.empty:
            active_row = matches.iloc[0]

    overview_tab, dataset_tab, evaluation_tab, demo_tab, method_tab = st.tabs(
        ["Ringkasan", "Dataset", "Evaluasi Model", "Coba Model", "Metodologi"]
    )

    with overview_tab:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Baris dataset", f"{len(dataset):,}".replace(",", "."))
        c2.metric("Kelas intent", str(len(LABELS)))
        c3.metric(
            "Akurasi test",
            pct(test_acc),
            help="Akurasi pada 131 baris test dari split stratified 80:20.",
        )
        c4.metric(
            "Macro F1 test",
            pct(test_f1),
            help="Rata-rata F1 enam kelas tanpa memihak kelas mayoritas.",
        )
        st.caption(
            f"Model {model_version} · dilatih {trained_at} · snapshot training "
            f"{snapshot_total or '—'} baris · dataset tersedia {len(dataset)} baris."
        )

        h1, h2, h3, h4 = st.columns(4)
        h1.metric(
            "Akurasi holdout",
            pct(holdout_acc),
            delta=delta_pp(holdout_acc, test_acc),
            help="Holdout berisi 50 variasi kalimat baru yang tidak dipakai training.",
        )
        h2.metric(
            "Macro F1 holdout",
            pct(holdout_f1),
            delta=delta_pp(holdout_f1, test_f1),
            help="Ekspektasi yang lebih realistis untuk pesan pelanggan nyata.",
        )
        h3.metric("Ambang aktif", f"{active_threshold:.2f}")
        h4.metric(
            "Cakupan ambang",
            pct(float(active_row["coverage"]) if active_row is not None else None),
        )

        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Distribusi kelas")
            st.plotly_chart(
                class_distribution(counts),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="overview_class_distribution",
            )
        with right:
            st.subheader("Perbandingan kandidat model")
            if comparison_df.empty:
                st.warning("Data perbandingan model tidak tersedia.")
            else:
                st.plotly_chart(
                    model_comparison(comparison_df),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key="overview_model_comparison",
                )

    with dataset_tab:
        word_counts = data_view["word_count"]
        imbalance = float(counts.max()) / float(counts.min()) if int(counts.min()) > 0 else None
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Total pesan", f"{len(dataset):,}".replace(",", "."))
        d2.metric("Teks duplikat", str(int(dataset["text"].duplicated().sum())))
        d3.metric("Rata-rata kata", f"{word_counts.mean():.1f}")
        d4.metric("Rasio kelas", f"{imbalance:.2f}×" if imbalance is not None else "—")

        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Jumlah pesan per kelas")
            st.plotly_chart(
                class_distribution(counts),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="dataset_class_distribution",
            )
        with right:
            st.subheader("Sebaran panjang pesan")
            st.plotly_chart(
                word_count_histogram(data_view),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="dataset_word_histogram",
            )

        st.subheader("Panjang pesan per kelas")
        st.plotly_chart(
            word_count_box(data_view),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="dataset_word_box",
        )

        st.subheader("Snapshot training vs dataset saat ini")
        drift_rows = [
            {
                "Kelas": LABEL_ID.get(label, label),
                "Snapshot training": int(snapshot_per_class.get(label, 0)),
                "Dataset saat ini": int(counts.get(label, 0)),
                "Selisih": int(counts.get(label, 0)) - int(snapshot_per_class.get(label, 0)),
            }
            for label in LABELS
        ]
        st.dataframe(pd.DataFrame(drift_rows), hide_index=True, width="stretch")
        if snapshot_total and row_diff:
            st.caption(
                f"Model {model_version} dilatih pada snapshot {snapshot_total} baris ({row_diff:+d} selisih)."
            )

        st.subheader("Jelajahi data")
        f1, f2 = st.columns([2, 1], gap="medium")
        selected_labels = f1.multiselect(
            "Filter kelas",
            LABELS,
            default=LABELS,
            format_func=lambda label: LABEL_ID.get(label, label),
        )
        query = f2.text_input("Cari teks", placeholder="mis. harga galon")
        filtered = data_view[data_view["label"].isin(selected_labels)].copy()
        if query.strip():
            filtered = filtered[
                filtered["text"].str.contains(query.strip(), case=False, regex=False, na=False)
            ]
        st.dataframe(
            filtered[["text", "label_id", "word_count"]].rename(
                columns={"text": "Teks", "label_id": "Kelas", "word_count": "Kata"}
            ),
            hide_index=True,
            width="stretch",
            height=340,
        )

    with evaluation_tab:
        st.subheader("Perbandingan kandidat model")
        if not comparison_df.empty:
            comparison_table = comparison_df.sort_values("Macro F1", ascending=False).copy()
            for column in ("Accuracy", "Macro F1", "Weighted F1"):
                comparison_table[column] = comparison_table[column].map(
                    lambda value: f"{float(value):.2%}"
                )
            comparison_table["Brier"] = comparison_table["Brier"].map(
                lambda value: f"{float(value):.4f}"
            )
            st.dataframe(
                comparison_table[
                    ["Model", "Status", "Accuracy", "Macro F1", "Weighted F1", "Brier"]
                ],
                hide_index=True,
                width="stretch",
            )
            st.plotly_chart(
                model_comparison(comparison_df),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="evaluation_model_comparison",
            )

        st.divider()
        st.subheader("Metrik per kelas & Confusion Matrix")
        per_class_rows = [
            {
                "Kelas": LABEL_ID.get(label, label),
                "Precision": float(per_class.get(label, {}).get("precision", 0)),
                "Recall": float(per_class.get(label, {}).get("recall", 0)),
                "F1": float(per_class.get(label, {}).get("f1_score", 0)),
                "Support": int(per_class.get(label, {}).get("support", 0)),
            }
            for label in LABELS
        ]
        per_class_df = pd.DataFrame(per_class_rows)
        st.plotly_chart(
            per_class_metrics(per_class_df),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="evaluation_per_class_metrics",
        )

        confusion = test_metrics.get("confusion_matrix", [])
        confusion_labels = [
            LABEL_ID.get(label, label) for label in metadata.get("labels", LABELS)
        ]
        if confusion:
            st.plotly_chart(
                confusion_matrix_figure(confusion, confusion_labels),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="evaluation_confusion_matrix",
            )

        report_columns = st.columns(2)
        try:
            with report_columns[0].expander("Classification report (test)"):
                st.code(get_text("classification_report.txt"), language="text")
        except ArtifactError:
            pass
        try:
            with report_columns[1].expander("Holdout report"):
                st.code(get_text("holdout_report.txt"), language="text")
        except ArtifactError:
            pass

        if not threshold_df.empty:
            st.divider()
            st.subheader("Ambang keputusan")
            t1, t2 = st.columns(2, gap="large")
            with t1:
                st.plotly_chart(
                    threshold_curve(
                        threshold_df, active=active_threshold, suggested=suggested_threshold
                    ),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key="evaluation_threshold_curve",
                )
            with t2:
                st.plotly_chart(
                    clarification_bars(threshold_df, active=active_threshold),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key="evaluation_clarification_bars",
                )

    with demo_tab:
        st.subheader("Uji model Intent secara langsung")
        model = None
        try:
            model = get_model()
        except ModelNotAvailable as exc:
            st.error(f"Model gagal dimuat: {exc}")

        examples = (
            "Berapa harga galon isi ulang?",
            "Saya mau pesan dua galon, antar ke Jalan Melati nomor 10",
            "Depot buka jam berapa hari Minggu?",
            "Galon yang saya terima bocor, bagaimana ini?",
            "Apakah depot punya cabang di daerah lain?",
            "Halo, selamat pagi",
        )

        input_column, result_column = st.columns([1.05, 1], gap="large")
        with input_column:
            example = st.selectbox(
                "Contoh pesan", examples, index=None, placeholder="Pilih contoh untuk diisi…", key="demo_example"
            )
            st.button(
                "Gunakan contoh",
                on_click=lambda: st.session_state.update(
                    {"demo_text": st.session_state.get("demo_example", "")}
                ),
                disabled=example is None,
                width="stretch",
            )
            text = st.text_area(
                "Pesan pelanggan",
                key="demo_text",
                height=140,
                max_chars=500,
                placeholder="Contoh: berapa harga galon isi ulang?",
            )

        with result_column:
            st.markdown("#### Hasil prediksi")
            if model is None:
                st.info("Model belum tersedia.")
            elif not text.strip():
                st.markdown(
                    '<div class="empty">Masukkan pesan untuk melihat hasil intent.</div>',
                    unsafe_allow_html=True,
                )
            else:
                try:
                    prediction = model.predict(text)
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    render_label = LABEL_ID.get(prediction.label, prediction.label)
                    bg, fg = ("#FEF3C7", "#B45309") if prediction.needs_clarification else ("#CCFBF1", "#0F766E")
                    st.markdown(
                        f'<span class="pill" style="background:{bg};color:{fg}">{render_label}</span>',
                        unsafe_allow_html=True,
                    )
                    st.metric("Confidence", f"{prediction.confidence:.1%}")
                    st.progress(min(max(prediction.confidence, 0.0), 1.0))
                    st.plotly_chart(
                        alternatives_chart(prediction.alternatives),
                        width="stretch",
                        config=PLOTLY_CONFIG,
                        key="demo_alternatives",
                    )
                    with st.expander("Teks setelah normalisasi"):
                        st.code(prediction.normalized_text or "(kosong)", language="text")

    with method_tab:
        st.subheader("Metodologi Intent Classification")
        render_step_cards(
            [
                ("01", "Data", f"{len(dataset)} pesan sintetis bahasa Indonesia (6 kelas)."),
                ("02", "Preprocessing", "Casefold, buang URL/simbol, seragamkan singkatan, token <angka>."),
                ("03", "Model", "TF-IDF word n-gram (1–2) + Logistic Regression vs NB/SVC/char n-gram."),
                ("04", "Routing", f"Confidence ≥ {active_threshold:.2f} lanjut AI; < {active_threshold:.2f} klarifikasi."),
            ]
        )
        st.caption(f"Split test stratified 80:20 sebanyak {split.get('test_rows', '—')} baris + 50 baris holdout.")


def render_delivery_eta_domain(
    *, depot_metrics: dict[str, Any], bundle: DepotModelsBundle
) -> None:
    df = get_delivery_dataset()
    eta_info = depot_metrics.get("delivery_eta", {})
    test_m = eta_info.get("test_metrics", {})

    tab_eda, tab_eval, tab_demo = st.tabs(
        ["Eksplorasi Data (1.000 Baris)", "Evaluasi Model Regresi", "Simulasi Prediksi ETA"]
    )

    with tab_eda:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total sampel", f"{len(df):,}".replace(",", "."))
        c2.metric("Rata-rata ETA", f"{df['Delivery_Time_min'].mean():.1f} menit")
        c3.metric("Rata-rata jarak", f"{df['Distance_km'].mean():.2f} km")
        c4.metric("Kolom ber-NaN", str(int((df.isna().sum() > 0).sum())))

        left, right = st.columns(2, gap="large")
        with left:
            st.subheader("Jarak vs Waktu Antar (berdasarkan Cuaca)")
            st.plotly_chart(
                delivery_scatter_chart(df),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="deliv_scatter",
            )
        with right:
            st.subheader("Sebaran Waktu per Tingkat Kemacetan")
            st.plotly_chart(
                delivery_traffic_boxplot(df),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="deliv_box",
            )

        with st.expander("Lihat cuplikan dataset Food_Delivery_Times.csv"):
            st.dataframe(df.head(25), hide_index=True, width="stretch")

    with tab_eval:
        c1, c2, c3, c4 = st.columns(4)
        selected_key = eta_info.get("selected_model", "ridge")
        c1.metric("Model terpilih", DEPOT_MODEL_NAMES.get(selected_key, selected_key))
        c2.metric("MAE Test", f"{test_m.get('mae', 0):.3f} mnt")
        c3.metric("RMSE Test", f"{test_m.get('rmse', 0):.3f} mnt")
        c4.metric("R² Score", f"{test_m.get('r2', 0):.4f}")

        comp = eta_info.get("comparison", {})
        if comp:
            rows = [
                {
                    "Model": DEPOT_MODEL_NAMES.get(k, k),
                    "MAE (menit)": v.get("mae"),
                    "RMSE (menit)": v.get("rmse"),
                    "R²": v.get("r2"),
                    "Status": "Terpilih" if k == selected_key else "Kandidat",
                }
                for k, v in comp.items()
            ]
            st.dataframe(
                pd.DataFrame(rows).sort_values("MAE (menit)"), hide_index=True, width="stretch"
            )
            st.plotly_chart(
                depot_candidate_bar(
                    comp,
                    DEPOT_MODEL_NAMES,
                    selected_key=selected_key,
                    metric_key="mae",
                    metric_label="MAE dalam menit (makin kecil makin akurat)",
                    is_pct=False,
                ),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="deliv_compare_bar",
            )

    with tab_demo:
        st.subheader("Simulasi Prakiraan Waktu Pengantaran Galon")
        col1, col2 = st.columns([1.1, 1], gap="large")
        with col1:
            distance_km = st.slider("Jarak ke pelanggan (km)", 0.5, 25.0, 4.5, 0.5)
            prep_min = st.slider("Waktu persiapan / isi galon (menit)", 3, 30, 10, 1)
            courier_yrs = st.slider("Pengalaman kurir (tahun)", 0, 15, 3, 1)
            c_a, c_b = st.columns(2)
            weather = c_a.selectbox("Cuaca", DELIVERY_WEATHER_OPTIONS)
            traffic = c_b.selectbox("Lalu lintas", DELIVERY_TRAFFIC_OPTIONS, index=1)
            time_of_day = c_a.selectbox("Waktu", DELIVERY_TIME_OPTIONS, index=1)
            vehicle = c_b.selectbox("Kendaraan", DELIVERY_VEHICLE_OPTIONS)

        with col2:
            res = bundle.predict_delivery_eta(
                distance_km=distance_km,
                preparation_time_min=float(prep_min),
                courier_experience_yrs=float(courier_yrs),
                weather=weather,
                traffic_level=traffic,
                time_of_day=time_of_day,
                vehicle_type=vehicle,
            )
            st.metric("Estimasi Waktu Tiba", f"±{res['estimated_minutes']} menit")
            st.metric("Rentang Estimasi (± MAE)", f"{res['min_minutes']} – {res['max_minutes']} menit")
            st.info(
                f"Model **{DEPOT_MODEL_NAMES.get(res['selected_model'], res['selected_model'])}** "
                f"(MAE test {res['mae_minutes']} menit) menggunakan ColumnTransformer "
                "(StandardScaler + OneHotEncoder)."
            )


def render_water_tabular_domain(
    *, depot_metrics: dict[str, Any], bundle: DepotModelsBundle
) -> None:
    df = get_water_tabular_dataset()
    wt_info = depot_metrics.get("water_tabular", {})
    test_m = wt_info.get("test_metrics", {})

    tab_eda, tab_eval, tab_demo = st.tabs(
        ["Eksplorasi Lab Air (3.276 Sampel)", "Evaluasi Klasifikasi", "Simulasi Uji pH & TDS"]
    )

    with tab_eda:
        potable_rate = float(df["Potability"].mean())
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total sampel lab", f"{len(df):,}".replace(",", "."))
        c2.metric("Layak minum (label 1)", pct(potable_rate))
        c3.metric("Tidak layak (label 0)", pct(1.0 - potable_rate))
        c4.metric("Fitur kimia/fisika", str(len(WATER_TABULAR_COLS)))

        selected_col = st.selectbox(
            "Pilih parameter untuk melihat distribusi Layak vs Tidak Layak Minum",
            WATER_TABULAR_COLS,
            format_func=lambda c: WATER_TABULAR_LABELS.get(c, c),
        )
        st.plotly_chart(
            water_tabular_distribution(df, selected_col),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="wt_dist",
        )

        missing_df = (
            df[WATER_TABULAR_COLS]
            .isna()
            .sum()
            .reset_index()
            .rename(columns={"index": "Fitur", 0: "Jumlah Nilai Kosong"})
        )
        missing_df["Fitur"] = missing_df["Fitur"].map(lambda c: WATER_TABULAR_LABELS.get(c, c))
        with st.expander("Ringkasan nilai hilang (ditangani SimpleImputer median saat inferensi)"):
            st.dataframe(missing_df, hide_index=True, width="stretch")

    with tab_eval:
        selected_key = wt_info.get("selected_model", "extra_trees")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model terpilih", DEPOT_MODEL_NAMES.get(selected_key, selected_key))
        c2.metric("ROC-AUC Test", pct(test_m.get("roc_auc")))
        c3.metric("Akurasi Test", pct(test_m.get("accuracy")))
        c4.metric("Macro F1 Test", pct(test_m.get("macro_f1")))

        comp = wt_info.get("comparison", {})
        if comp:
            rows = [
                {
                    "Model": DEPOT_MODEL_NAMES.get(k, k),
                    "ROC-AUC": f"{float(v.get('roc_auc', 0)):.2%}",
                    "Accuracy": f"{float(v.get('accuracy', 0)):.2%}",
                    "Macro F1": f"{float(v.get('macro_f1', 0)):.2%}",
                    "Status": "Terpilih" if k == selected_key else "Kandidat",
                }
                for k, v in comp.items()
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.plotly_chart(
                depot_candidate_bar(
                    comp,
                    DEPOT_MODEL_NAMES,
                    selected_key=selected_key,
                    metric_key="roc_auc",
                    metric_label="ROC-AUC Test Set",
                ),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="wt_compare_bar",
            )

    with tab_demo:
        st.subheader("Simulasi Cek Kualitas Air (Alat Ukur Depot + Model Tabular)")
        st.caption(
            "Anda dapat mengisi pH, TDS, dan Kekeruhan saja seperti operasional harian depot "
            "(fitur lab lain otomatis diimputasi dengan median training), atau melengkapi semua 9 parameter."
        )
        col1, col2 = st.columns([1.05, 1], gap="large")
        medians = bundle.water_tabular_artifact["medians"]

        with col1:
            ph = st.number_input("pH air (ideal 6,5–8,5)", 0.0, 14.0, 7.2, 0.1)
            solids = st.number_input("TDS / Solids (ppm, ideal < 200)", 0.0, 50000.0, 55.0, 10.0)
            turbidity = st.number_input("Kekeruhan / Turbidity (NTU, ideal ≤ 3)", 0.0, 50.0, 1.2, 0.1)
            use_full_lab = st.checkbox("Sertakan 6 parameter lab tambahan (opsional)")

            inputs: dict[str, float | None] = {col: None for col in WATER_TABULAR_COLS}
            inputs["ph"] = float(ph)
            inputs["Solids"] = float(solids)
            inputs["Turbidity"] = float(turbidity)

            if use_full_lab:
                inputs["Hardness"] = st.number_input("Hardness (mg/L)", 0.0, 600.0, float(medians["Hardness"]), 5.0)
                inputs["Chloramines"] = st.number_input("Chloramines (ppm)", 0.0, 30.0, float(medians["Chloramines"]), 0.2)
                inputs["Sulfate"] = st.number_input("Sulfate (mg/L)", 0.0, 700.0, float(medians["Sulfate"]), 5.0)
                inputs["Conductivity"] = st.number_input("Conductivity (µS/cm)", 0.0, 1500.0, float(medians["Conductivity"]), 10.0)
                inputs["Organic_carbon"] = st.number_input("Organic Carbon (ppm)", 0.0, 50.0, float(medians["Organic_carbon"]), 0.5)
                inputs["Trihalomethanes"] = st.number_input("Trihalomethanes (µg/L)", 0.0, 200.0, float(medians["Trihalomethanes"]), 1.0)

        with col2:
            res = bundle.predict_water_tabular(inputs)
            status_map = {
                "AMAN": ("#CCFBF1", "#0F766E", "STATUS: AMAN"),
                "WASPADA": ("#FEF3C7", "#B45309", "STATUS: WASPADA"),
                "PERLU_TINDAKAN": ("#FEE2E2", "#B91C1C", "STATUS: PERLU TINDAKAN"),
            }
            bg, fg, label = status_map[res["risk_status"]]
            st.markdown(
                f'<span class="pill" style="background:{bg};color:{fg}">{label}</span>',
                unsafe_allow_html=True,
            )
            st.metric("Probabilitas Layak Minum (ML)", f"{res['potable_probability']:.1%}")
            st.progress(min(max(res["potable_probability"], 0.0), 1.0))
            for reason in res["reasons"]:
                st.write(f"• {reason}")
            st.caption(
                f"Fitur diukur langsung: {len(res['measured_features'])}/9 · "
                f"Diimputasi median: {len(res['imputed_features'])}/9."
            )


def render_water_vision_domain(
    *, depot_metrics: dict[str, Any], bundle: DepotModelsBundle
) -> None:
    wi_info = depot_metrics.get("water_image", {})
    test_m = wi_info.get("test_metrics", {})
    catalog = get_water_image_catalog()

    tab_eda, tab_eval, tab_demo = st.tabs(
        ["Dataset & Augmentasi", "Evaluasi & Arsitektur MobileNetV3 ONNX", "Uji Foto / Kamera Langsung"]
    )

    with tab_eda:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Foto train asli", str(wi_info.get("train_rows", 187)))
        c2.metric("Sampel train (aug 6×)", str(wi_info.get("augmented_train_rows", 1122)))
        c3.metric("Foto test internal", str(wi_info.get("test_rows", 73)))
        c4.metric("Dimensi fitur", str(wi_info.get("feature_dim", 596)))

        st.subheader("Contoh Dataset Foto Air Bersih vs Kotor")
        clean_imgs = [item for item in catalog if item["label"] == "CLEAN"][:3]
        dirty_imgs = [item for item in catalog if item["label"] == "DIRTY"][:3]

        col_c, col_d = st.columns(2, gap="large")
        with col_c:
            st.markdown("**Kelas Bersih (`CLEAN`)**")
            cols = st.columns(max(len(clean_imgs), 1))
            for col, item in zip(cols, clean_imgs):
                col.image(
                    image_to_data_uri(item["path"], max_side=480),
                    caption=f"{item['split']}/{item['name']}",
                    width="stretch",
                )
        with col_d:
            st.markdown("**Kelas Kotor / Keruh (`DIRTY`)**")
            cols = st.columns(max(len(dirty_imgs), 1))
            for col, item in zip(cols, dirty_imgs):
                col.image(
                    image_to_data_uri(item["path"], max_side=480),
                    caption=f"{item['split']}/{item['name']}",
                    width="stretch",
                )

        st.info(
            "Strategi dataset terbatas: **hanya split train** diaugmentasi 6 variasi deterministik "
            "(Original, Mirror Horizontal, Flip Vertikal, Center Zoom 85%, Brightness 0.92× & 1.08×) "
            f"sehingga {wi_info.get('train_rows', 187)} gambar train menghasilkan "
            f"**{wi_info.get('augmented_train_rows', 1122)} vektor latih**, sedangkan "
            f"{wi_info.get('test_rows', 73)} gambar test internal tetap murni."
        )

    with tab_eval:
        selected_key = wi_info.get("selected_model", "logistic_regression")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Classifier head", DEPOT_MODEL_NAMES.get(selected_key, selected_key))
        c2.metric("Akurasi Test Internal", pct(test_m.get("accuracy")))
        c3.metric("Macro F1 Test Internal", pct(test_m.get("macro_f1")))
        c4.metric("ROC-AUC Test Internal", pct(test_m.get("roc_auc")))

        cross_m = wi_info.get("cross_dataset_metrics")
        sim_audit = wi_info.get("similarity_audit")
        if cross_m:
            st.markdown("##### Benchmark Generalisasi Lintas Dataset (`Kaggle ↔ Roboflow`)")
            rf_kg = cross_m.get("rf_to_kaggle", {})
            kg_rf = cross_m.get("kaggle_to_rf", {})
            x1, x2, x3, x4 = st.columns(4)
            x1.metric(
                "Mean Cross Macro-F1",
                pct(cross_m.get("mean_macro_f1")),
                delta=f"Criterion: {wi_info.get('selection_criterion', 'cross_dataset_mean_macro_f1')}",
            )
            x2.metric("Mean Cross ROC-AUC", pct(cross_m.get("mean_roc_auc")))
            x3.metric(
                "Roboflow → Kaggle (61)",
                pct(rf_kg.get("accuracy")),
                delta=f"F1 {pct(rf_kg.get('macro_f1'))} | AUC {pct(rf_kg.get('roc_auc'))}",
            )
            x4.metric(
                "Kaggle → Roboflow (199)",
                pct(kg_rf.get("accuracy")),
                delta=f"F1 {pct(kg_rf.get('macro_f1'))} | AUC {pct(kg_rf.get('roc_auc'))}",
            )

            cross_cmp = cross_m.get("comparison", {})
            if cross_cmp:
                cross_rows = [
                    {
                        "Kandidat Model": DEPOT_MODEL_NAMES.get(k, k),
                        "RF → Kaggle Acc": round(v["rf_to_kaggle"]["accuracy"] * 100, 2),
                        "RF → Kaggle F1": round(v["rf_to_kaggle"]["macro_f1"] * 100, 2),
                        "Kaggle → RF Acc": round(v["kaggle_to_rf"]["accuracy"] * 100, 2),
                        "Kaggle → RF AUC": round(v["kaggle_to_rf"]["roc_auc"] * 100, 2),
                        "Mean Cross Macro-F1 (%)": round(v["mean_macro_f1"] * 100, 2),
                        "Mean Cross ROC-AUC (%)": round(v["mean_roc_auc"] * 100, 2),
                    }
                    for k, v in cross_cmp.items()
                ]
                st.dataframe(
                    pd.DataFrame(cross_rows).sort_values("Mean Cross Macro-F1 (%)", ascending=False),
                    use_container_width=True,
                    hide_index=True,
                )

        if sim_audit and sim_audit.get("overall"):
            ov = sim_audit["overall"]
            rf_s = sim_audit.get("roboflow") or {}
            kg_s = sim_audit.get("kaggle") or {}
            st.info(
                f"**Audit Anti-Overfit (Near-Duplicate Cosine Similarity):** Pada split test internal (`{ov.get('query_rows', 73)}` foto vs `{ov.get('ref_rows', 187)}` train), "
                f"**{ov.get('gt_095_count', 0)}/{ov.get('query_rows', 73)} foto ({ov.get('gt_095_ratio', 0)*100:.1f}%)** memiliki cosine similarity `> 0.95` "
                f"(mean max `{ov.get('mean_max_cosine', 0):.4f}`; Roboflow `{rf_s.get('gt_095_count', 0)}/{rf_s.get('query_rows', 59)}`, Kaggle `{kg_s.get('gt_095_count', 0)}/{kg_s.get('query_rows', 14)}`). "
                "Oleh karena itu, `SVM (RBF)` yang mencetak `100%` di test internal sebenarnya overfit saat diuji lintas domain, sehingga pipeline memilih **`Logistic Regression`** yang paling stabil pada uji lintas kamera."
            )

        render_step_cards(
            [
                ("01", "ONNX Backbone (3,54 MB)", "MobileNetV3-Small ImageNet tanpa head -> 576-dim L2-normalized embedding."),
                ("02", "Fitur Kalibrasi Warna", "20 statistik RGB/HSV, luminansi p10/p50/p90, yellowness, & gradien tepi."),
                ("03", "Classifier Ringan", "StandardScaler + Random Forest / SVM RBF / LogReg dilatih pada 596 fitur."),
                ("04", "Optimasi Render (512 MB)", "onnxruntime CPU (1 thread, mem_pattern=False) — inferensi ~27 ms tanpa PyTorch."),
            ]
        )

        comp = wi_info.get("comparison", {})
        if comp:
            st.subheader(f"Perbandingan Classifier Head (pada {wi_info.get('test_rows', 73)} gambar test internal)")
            rows = [
                {
                    "Model": DEPOT_MODEL_NAMES.get(k, k),
                    "Accuracy": f"{float(v.get('accuracy', 0)):.2%}",
                    "Macro F1": f"{float(v.get('macro_f1', 0)):.2%}",
                    "ROC-AUC": f"{float(v.get('roc_auc', 0)):.2%}",
                    "Status": "Terpilih" if k == selected_key else "Kandidat",
                }
                for k, v in comp.items()
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
            st.plotly_chart(
                depot_candidate_bar(
                    comp,
                    DEPOT_MODEL_NAMES,
                    selected_key=selected_key,
                    metric_key="macro_f1",
                    metric_label="Macro F1 pada Test Set Visual",
                ),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="wi_compare_bar",
            )

    with tab_demo:
        st.subheader("Uji Inspeksi Visual Live (MobileNetV3-Small ONNX)")
        source_mode = st.radio(
            "Sumber gambar uji",
            ["Pilih contoh dataset test", "Unggah file gambar", "Ambil foto kamera"],
            horizontal=True,
        )

        image_to_predict: Image.Image | None = None
        image_caption = ""

        if source_mode == "Pilih contoh dataset test":
            test_items = [item for item in catalog if item["split"] == "test"]
            if test_items:
                chosen = st.selectbox(
                    "Pilih foto dari test set (tidak terlihat saat training)",
                    test_items,
                    format_func=lambda it: f"[{it['label']}] {it['name']}",
                )
                if chosen:
                    image_to_predict = Image.open(chosen["path"])
                    image_caption = f"Aktual dataset: {chosen['label']} ({chosen['name']})"
            else:
                st.warning("Folder sample water-images belum tersedia di artifacts/.")
        elif source_mode == "Unggah file gambar":
            uploaded = st.file_uploader(
                "Unggah foto sampel air atau katrid filter",
                type=["jpg", "jpeg", "png", "webp"],
            )
            if uploaded is not None:
                image_to_predict = Image.open(uploaded)
                image_caption = uploaded.name
        else:
            camera_photo = st.camera_input("Arahkan kamera ke sampel air atau katrid filter")
            if camera_photo is not None:
                image_to_predict = Image.open(camera_photo)
                image_caption = "Tangkapan kamera langsung"

        if image_to_predict is None:
            st.markdown(
                '<div class="empty">Pilih contoh foto, unggah gambar, atau ambil foto dari kamera untuk melihat prediksi MobileNetV3-Small.</div>',
                unsafe_allow_html=True,
            )
        else:
            col_img, col_res = st.columns([0.9, 1.1], gap="large")
            with col_img:
                st.image(
                    image_to_data_uri(image_to_predict, max_side=720),
                    caption=image_caption,
                    width="stretch",
                )
            with col_res:
                t0 = time.perf_counter()
                pred = bundle.predict_water_image(image_to_predict)
                latency_ms = (time.perf_counter() - t0) * 1000

                label = pred["visual_label"]
                is_dirty = label == "DIRTY"
                if label == "DIRTY":
                    bg, fg = "#FEE2E2", "#B91C1C"
                    verdict = "TERDETEKSI KOTOR / KERUH (DIRTY)"
                    score_shown = pred["dirty_probability"]
                elif label == "CLEAN":
                    bg, fg = "#CCFBF1", "#0F766E"
                    verdict = "TAMPAK JERNIH / BERSIH (CLEAN)"
                    score_shown = pred["clean_probability"]
                else:
                    bg, fg = "#FEF3C7", "#B45309"
                    verdict = "KURANG YAKIN / RAGU-RAGU (AMBIL FOTO ULANG)"
                    score_shown = max(pred["clean_probability"], pred["dirty_probability"])
                st.markdown(
                    f'<span class="pill" style="background:{bg};color:{fg}">{verdict}</span>',
                    unsafe_allow_html=True,
                )
                m1, m2 = st.columns(2)
                m1.metric("Skor Keyakinan", f"{score_shown:.1%}")
                m2.metric("Waktu Inferensi CPU", f"{latency_ms:.1f} ms")
                st.caption(f"Backbone aktif: `{pred['backbone']}`")

                st.plotly_chart(
                    water_image_probs_chart(pred["clean_probability"], pred["dirty_probability"]),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key="wi_probs",
                )
                st.plotly_chart(
                    water_image_stats_chart(pred["stats"]),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key="wi_stats",
                )


# ---------------------------------------------------------------------------
# Entrypoint Aplikasi
# ---------------------------------------------------------------------------
missing_core = missing_artifacts()
if missing_core:
    st.error(
        "Artefak inti NLP belum lengkap: "
        + ", ".join(missing_core)
        + ". Salin artefak dari services/message-classifier sesuai README."
    )
    st.stop()

try:
    dataset = get_dataset()
    metadata = get_json("model_metadata.json")
    metrics = get_json("metrics.json")
    comparison = get_json("model_comparison.json")
    threshold_data = get_json("threshold_analysis.json")
except ArtifactError as exc:
    st.error(str(exc))
    st.stop()

missing_depot = missing_depot_artifacts()
depot_metrics = get_json("depot_ml_metrics.json") if not missing_depot else None
depot_bundle = get_depot_models() if not missing_depot else None

test_f1 = metrics.get("test_metrics", {}).get("macro_f1")
deliv_mae = (depot_metrics or {}).get("delivery_eta", {}).get("test_metrics", {}).get("mae")
wt_auc = (depot_metrics or {}).get("water_tabular", {}).get("test_metrics", {}).get("roc_auc")
wi_acc = (depot_metrics or {}).get("water_image", {}).get("test_metrics", {}).get("accuracy")
model_version = str(metadata.get("model_version", "unknown"))

st.markdown(
    f"""
    <div class="hero">
      <div class="kicker">Data Science · Capstone Asah 2026</div>
      <h1>Ekosistem Machine Learning Depot Air Tirta Mandiri</h1>
      <p>
        Dashboard evaluasi terpadu untuk empat model kecerdasan buatan operasional depot:
        klasifikasi intent pesan pelanggan (NLP), prediksi ETA pengantaran kurir, potabilitas air
        tabular, serta inspeksi visual sampel air & katrid filter dengan <strong>MobileNetV3-Small ONNX</strong>.
      </p>
      <div class="meta">
        <span class="chip">Intent NLP · F1 {pct(test_f1)}</span>
        <span class="chip">Delivery ETA · MAE {f"{deliv_mae:.1f} mnt" if deliv_mae is not None else "—"}</span>
        <span class="chip">Water Tabular · AUC {pct(wt_auc)}</span>
        <span class="chip">MobileNetV3 Vision · Acc {pct(wi_acc)}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

domain_options = [
    "Ringkasan 4 Model",
    "1 · Intent NLP",
    "2 · Delivery ETA",
    "3 · Kualitas Air Tabular",
    "4 · Inspeksi Visual (MobileNetV3)",
]
selected_domain = st.segmented_control(
    "Pilih Modul Model",
    domain_options,
    default="Ringkasan 4 Model",
    label_visibility="collapsed",
) or "Ringkasan 4 Model"

if selected_domain == "Ringkasan 4 Model":
    render_ecosystem_overview(
        dataset=dataset,
        metadata=metadata,
        metrics=metrics,
        depot_metrics=depot_metrics,
    )
elif selected_domain == "1 · Intent NLP":
    render_nlp_intent_domain(
        dataset=dataset,
        metadata=metadata,
        metrics=metrics,
        comparison=comparison,
        threshold_data=threshold_data,
    )
elif missing_depot or depot_metrics is None or depot_bundle is None:
    st.warning(
        "Artefak Depot ML belum lengkap di `artifacts/`: "
        + ", ".join(missing_depot)
    )
elif selected_domain == "2 · Delivery ETA":
    render_delivery_eta_domain(depot_metrics=depot_metrics, bundle=depot_bundle)
elif selected_domain == "3 · Kualitas Air Tabular":
    render_water_tabular_domain(depot_metrics=depot_metrics, bundle=depot_bundle)
elif selected_domain == "4 · Inspeksi Visual (MobileNetV3)":
    render_water_vision_domain(depot_metrics=depot_metrics, bundle=depot_bundle)

st.divider()
st.caption(
    f"Dashboard Data Science · Capstone Asah 2026 · NLP Intent v{model_version} + "
    "Depot ML (Ridge, ExtraTrees, MobileNetV3-Small ONNX) · Deploy Streamlit mandiri."
)
