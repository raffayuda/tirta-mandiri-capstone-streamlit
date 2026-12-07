"""Dashboard Data Science — Ekosistem ML Depot Air Minum Tirta Mandiri.

Menampilkan ringkasan performa, evaluasi model, serta simulasi interaktif untuk
empat model ML operasional depot secara ringan dan mandiri dari ``artifacts/``.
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
    load_water_tabular_dataset,
    missing_artifacts,
    missing_depot_artifacts,
)
from lib.charts import (
    alternatives_chart,
    class_distribution,
    confusion_matrix_figure,
    delivery_scatter_chart,
    threshold_curve,
    water_image_probs_chart,
    water_image_stats_chart,
    water_tabular_distribution,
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
    page_title="Dashboard AI & ML — Depot Air Tirta Mandiri",
    page_icon="💧",
    layout="wide",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
      .block-container { padding-top: 1.8rem; padding-bottom: 2.5rem; max-width: 1180px; }
      [data-testid="stToolbar"], [data-testid="stDecoration"] { display: none; }
      #MainMenu, footer { visibility: hidden; }
      .hero {
        border: 1px solid #134E4A;
        border-radius: 20px;
        padding: 26px 32px;
        background:
          radial-gradient(circle at 88% 12%, rgba(45, 212, 191, .28), transparent 32%),
          linear-gradient(135deg, #0F172A 0%, #134E4A 58%, #0F766E 100%);
        color: #F8FAFC;
        margin-bottom: 1rem;
      }
      .hero .kicker {
        font-size: .72rem;
        letter-spacing: .16em;
        text-transform: uppercase;
        color: #99F6E4;
        font-weight: 700;
      }
      .hero h1 {
        font-size: 1.95rem;
        line-height: 1.18;
        margin: .45rem 0 .45rem;
        color: #FFFFFF;
        font-weight: 750;
        letter-spacing: -.02em;
      }
      .hero p {
        margin: 0;
        max-width: 780px;
        color: #CCFBF1;
        font-size: .94rem;
        line-height: 1.55;
      }
      div[data-testid="stMetric"] {
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 12px 16px;
        background: #FFFFFF;
        box-shadow: 0 6px 20px rgba(15, 23, 42, .035);
      }
      div[data-testid="stMetricLabel"] p {
        font-size: .74rem;
        text-transform: uppercase;
        letter-spacing: .06em;
        color: #64748B;
      }
      div[data-testid="stMetricValue"] { color: #0F172A; }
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
        padding: 28px 20px;
        color: #64748B;
        text-align: center;
        background: #F8FAFC;
        font-size: .9rem;
      }
      @media (max-width: 700px) {
        .hero { padding: 20px 18px; border-radius: 16px; }
        .hero h1 { font-size: 1.48rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def _artifact_signature(*names: str) -> tuple[tuple[int, int], ...]:
    """Kunci versi berkas (mtime_ns, size) untuk membatalkan cache saat artefak diperbarui."""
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


@st.cache_data(show_spinner=False)
def _path_to_data_uri(path_str: str, max_side: int = 720) -> str:
    with Image.open(path_str) as img:
        return _pil_to_data_uri(img, max_side=max_side)


def _pil_to_data_uri(image: Image.Image, max_side: int = 720) -> str:
    """Konversi gambar menjadi inline data URI agar tampil andal di Streamlit Cloud."""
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
    wi_cross = (wi_info or {}).get("cross_dataset_metrics")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric(
        "1 · NLP Intent Bot",
        pct(test_f1),
        delta=f"Holdout {pct(holdout_acc)}",
        help="Klasifikasi 6 maksud pesan pelanggan (TF-IDF + Logistic Regression).",
    )
    k2.metric(
        "2 · Delivery ETA",
        f"{deliv_info.get('test_metrics', {}).get('mae', 0):.2f} mnt" if deliv_info else "—",
        delta=f"R² {deliv_info.get('test_metrics', {}).get('r2', 0):.2f}" if deliv_info else None,
        help="Rata-rata kesalahan estimasi waktu pengantaran (Ridge Regression).",
    )
    k3.metric(
        "3 · Water Tabular",
        pct(wt_info.get("test_metrics", {}).get("roc_auc")) if wt_info else "—",
        delta=f"Acc {pct(wt_info.get('test_metrics', {}).get('accuracy'))}" if wt_info else None,
        help="ROC-AUC potabilitas kimia air (Extra Trees).",
    )
    k4.metric(
        "4 · Water Vision",
        pct(wi_cross.get("mean_accuracy")) if wi_cross else (pct(wi_info.get("test_metrics", {}).get("accuracy")) if wi_info else "—"),
        delta=f"F1 {pct(wi_cross.get('mean_macro_f1'))} | AUC {pct(wi_cross.get('mean_roc_auc'))}" if wi_cross else None,
        help="Akurasi rata-rata uji beda kamera (Kaggle ↔ Roboflow) dengan MobileNetV3 ONNX + Logistic Regression.",
    )

    wi_algo = DEPOT_MODEL_NAMES.get(wi_info.get("selected_model", ""), wi_info.get("selected_model", "—"))
    summary_rows = [
        {
            "Model": "1. Intent Pesan Pelanggan",
            "Algoritma Terpilih": MODEL_NAMES.get(metadata.get("selected_model", ""), "—"),
            "Dataset": f"{len(dataset)} pesan (6 kelas)",
            "Skor Utama": f"Macro-F1 {pct(test_f1)}",
            "Peran di Sistem": "Routing otomatis chatbot WhatsApp & Telegram",
        },
        {
            "Model": "2. Estimasi Waktu Pengantaran",
            "Algoritma Terpilih": DEPOT_MODEL_NAMES.get(deliv_info.get("selected_model", ""), "—"),
            "Dataset": f"{deliv_info.get('rows', 1000)} riwayat antar",
            "Skor Utama": f"MAE {deliv_info.get('test_metrics', {}).get('mae', 0):.2f} menit",
            "Peran di Sistem": "Prakiraan lama pengiriman order galon",
        },
        {
            "Model": "3. Potabilitas Kualitas Air",
            "Algoritma Terpilih": DEPOT_MODEL_NAMES.get(wt_info.get("selected_model", ""), "—"),
            "Dataset": f"{wt_info.get('rows', 3276)} sampel uji air",
            "Skor Utama": f"ROC-AUC {pct(wt_info.get('test_metrics', {}).get('roc_auc'))}",
            "Peran di Sistem": "Evaluasi kelayakan parameter pH, TDS & lab",
        },
        {
            "Model": "4. Inspeksi Visual Air & Filter",
            "Algoritma Terpilih": f"MobileNetV3 ONNX + {wi_algo}",
            "Dataset": f"{wi_info.get('train_rows', 187)} latih / {wi_info.get('test_rows', 73)} uji",
            "Skor Utama": (
                f"Acc {pct(wi_cross.get('mean_accuracy'))} | F1 {pct(wi_cross.get('mean_macro_f1'))} | AUC {pct(wi_cross.get('mean_roc_auc'))}"
                if wi_cross
                else f"Acc {pct(wi_info.get('test_metrics', {}).get('accuracy'))}"
            ),
            "Peran di Sistem": "Deteksi cepat kejernihan foto air & katrid filter",
        },
    ]
    st.subheader("Ringkasan 4 Model Aktif")
    st.dataframe(pd.DataFrame(summary_rows), hide_index=True, width="stretch")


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
    selected_model = comparison.get("selected_model") or metadata.get("selected_model", "")
    active_threshold = float(
        threshold_data.get("active_threshold", metadata.get("confidence_threshold", 0.6))
    )
    suggested_threshold = float(threshold_data.get("suggested_threshold", active_threshold))

    tab_eval, tab_demo = st.tabs(["Performa & Data", "Uji Pesan Live"])

    with tab_eval:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model Terpilih", MODEL_NAMES.get(selected_model, selected_model))
        c2.metric("Macro F1 Test", pct(test_metrics.get("macro_f1")))
        c3.metric("Holdout Informal", pct(holdout_metrics.get("macro_f1")))
        c4.metric("Ambang Routing", f"{active_threshold:.2f}")

        candidates = comparison.get("candidates", {})
        comp_rows = [
            {
                "Model": MODEL_NAMES.get(name, name),
                "Accuracy": f"{float(values.get('accuracy', 0)):.2%}",
                "Macro F1": f"{float(values.get('macro_f1', 0)):.2%}",
                "Status": "Terpilih" if name == selected_model else "Kandidat",
            }
            for name, values in candidates.items()
        ]
        comp_df = pd.DataFrame(comp_rows)

        left, right = st.columns([1.05, 1], gap="large")
        with left:
            st.subheader("Perbandingan Kandidat Model")
            if not comp_df.empty:
                st.dataframe(comp_df.sort_values("Macro F1", ascending=False), hide_index=True, width="stretch")
            st.caption(
                f"Total dataset: {len(dataset)} pesan unik ({len(LABELS)} kelas, split 80:20). "
                f"Pesan dengan keyakinan < {active_threshold:.2f} diteruskan untuk klarifikasi admin."
            )
        with right:
            confusion = test_metrics.get("confusion_matrix", [])
            confusion_labels = [LABEL_ID.get(label, label) for label in metadata.get("labels", LABELS)]
            if confusion:
                st.subheader("Confusion Matrix (Test Set)")
                st.plotly_chart(
                    confusion_matrix_figure(confusion, confusion_labels, height=340),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key="nlp_cm",
                )

        with st.expander("Lihat Distribusi Kelas, Kurva Ambang & Contoh Dataset"):
            d_left, d_right = st.columns(2, gap="large")
            counts = dataset["label"].value_counts().reindex(LABELS).fillna(0).astype(int)
            with d_left:
                st.plotly_chart(
                    class_distribution(counts, height=300),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key="nlp_class_dist",
                )
            with d_right:
                threshold_df = pd.DataFrame(threshold_data.get("rows", []))
                if not threshold_df.empty:
                    st.plotly_chart(
                        threshold_curve(threshold_df, active=active_threshold, suggested=suggested_threshold),
                        width="stretch",
                        config=PLOTLY_CONFIG,
                        key="nlp_threshold_curve",
                    )

            data_view = dataset.copy()
            data_view["Kelas"] = data_view["label"].map(lambda l: LABEL_ID.get(l, l))
            query = st.text_input("Cari contoh kalimat di dataset", placeholder="mis. harga galon")
            filtered = data_view if not query.strip() else data_view[
                data_view["text"].str.contains(query.strip(), case=False, regex=False, na=False)
            ]
            st.dataframe(
                filtered[["text", "Kelas"]].rename(columns={"text": "Pesan"}),
                hide_index=True,
                width="stretch",
                height=260,
            )

    with tab_demo:
        st.subheader("Uji Klasifikasi Pesan Pelanggan")
        try:
            model = get_model()
        except ModelNotAvailable as exc:
            st.error(f"Model gagal dimuat: {exc}")
            return

        examples = (
            "Berapa harga galon isi ulang?",
            "Saya mau pesan dua galon, antar ke Jalan Melati nomor 10",
            "Depot buka jam berapa hari Minggu?",
            "Galon yang saya terima bocor, bagaimana ini?",
            "Apakah depot punya cabang di daerah lain?",
            "Halo, selamat pagi",
        )

        col_in, col_out = st.columns([1.05, 1], gap="large")
        with col_in:
            example = st.selectbox(
                "Contoh pesan", examples, index=None, placeholder="Pilih contoh…", key="demo_example"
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
                "Ketik pesan pelanggan",
                key="demo_text",
                height=130,
                max_chars=500,
                placeholder="Contoh: berapa harga galon isi ulang?",
            )

        with col_out:
            if not text.strip():
                st.markdown('<div class="empty">Masukkan pesan untuk melihat prediksi intent.</div>', unsafe_allow_html=True)
            else:
                try:
                    prediction = model.predict(text)
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    render_label = LABEL_ID.get(prediction.label, prediction.label)
                    bg, fg = ("#FEF3C7", "#B45309") if prediction.needs_clarification else ("#CCFBF1", "#0F766E")
                    st.markdown(f'<span class="pill" style="background:{bg};color:{fg}">{render_label}</span>', unsafe_allow_html=True)
                    st.metric("Confidence", f"{prediction.confidence:.1%}")
                    st.plotly_chart(
                        alternatives_chart(prediction.alternatives, height=250),
                        width="stretch",
                        config=PLOTLY_CONFIG,
                        key="demo_alternatives",
                    )


def render_delivery_eta_domain(
    *, depot_metrics: dict[str, Any], bundle: DepotModelsBundle
) -> None:
    df = get_delivery_dataset()
    eta_info = depot_metrics.get("delivery_eta", {})
    test_m = eta_info.get("test_metrics", {})
    selected_key = eta_info.get("selected_model", "ridge")

    tab_eval, tab_demo = st.tabs(["Evaluasi Model", "Simulasi Prediksi ETA"])

    with tab_eval:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model Terpilih", DEPOT_MODEL_NAMES.get(selected_key, selected_key))
        c2.metric("MAE Test", f"{test_m.get('mae', 0):.2f} mnt")
        c3.metric("R² Score", f"{test_m.get('r2', 0):.3f}")
        c4.metric("Total Data", f"{len(df):,}".replace(",", "."))

        left, right = st.columns([1, 1.1], gap="large")
        with left:
            st.subheader("Perbandingan Model Regresi")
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
                st.dataframe(pd.DataFrame(rows).sort_values("MAE (menit)"), hide_index=True, width="stretch")
        with right:
            st.subheader("Hubungan Jarak & Waktu Antar")
            st.plotly_chart(
                delivery_scatter_chart(df, height=320),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="deliv_scatter",
            )

        with st.expander("Lihat Contoh Data Pengantaran (20 Baris Pertama)"):
            st.dataframe(df.head(20), hide_index=True, width="stretch")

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
            st.caption(
                f"Menggunakan **{DEPOT_MODEL_NAMES.get(res['selected_model'], res['selected_model'])}** "
                f"(MAE test {res['mae_minutes']} menit)."
            )


def render_water_tabular_domain(
    *, depot_metrics: dict[str, Any], bundle: DepotModelsBundle
) -> None:
    df = get_water_tabular_dataset()
    wt_info = depot_metrics.get("water_tabular", {})
    test_m = wt_info.get("test_metrics", {})
    selected_key = wt_info.get("selected_model", "extra_trees")

    tab_eval, tab_demo = st.tabs(["Evaluasi & Sebaran Data", "Simulasi Uji pH & TDS"])

    with tab_eval:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Model Terpilih", DEPOT_MODEL_NAMES.get(selected_key, selected_key))
        c2.metric("ROC-AUC Test", pct(test_m.get("roc_auc")))
        c3.metric("Akurasi Test", pct(test_m.get("accuracy")))
        c4.metric("Total Sampel", f"{len(df):,}".replace(",", "."))

        left, right = st.columns([1, 1.1], gap="large")
        with left:
            st.subheader("Perbandingan Model Tabular")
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
            st.caption(
                "Berfungsi sebagai indikator pendukung aturan Permenkes (pH 6,5–8,5 & TDS). "
                "Parameter lab yang belum diukur otomatis diimputasi median training."
            )
        with right:
            selected_col = st.selectbox(
                "Sebaran parameter kimia/fisika",
                WATER_TABULAR_COLS,
                format_func=lambda c: WATER_TABULAR_LABELS.get(c, c),
            )
            st.plotly_chart(
                water_tabular_distribution(df, selected_col, height=310),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="wt_dist",
            )

    with tab_demo:
        st.subheader("Simulasi Cek Kualitas Air (Alat Ukur Depot + Model Tabular)")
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
            st.markdown(f'<span class="pill" style="background:{bg};color:{fg}">{label}</span>', unsafe_allow_html=True)
            st.metric("Probabilitas Layak Minum", f"{res['potable_probability']:.1%}")
            st.progress(min(max(res["potable_probability"], 0.0), 1.0))
            for reason in res["reasons"]:
                st.write(f"• {reason}")


def render_water_vision_domain(
    *, depot_metrics: dict[str, Any], bundle: DepotModelsBundle
) -> None:
    wi_info = depot_metrics.get("water_image", {})
    cross_m = wi_info.get("cross_dataset_metrics") or {}
    selected_key = wi_info.get("selected_model", "logistic_regression")
    catalog = get_water_image_catalog()

    tab_eval, tab_demo = st.tabs(["Evaluasi & Sampel Foto", "Uji Foto / Kamera Langsung"])

    with tab_eval:
        short_model = "Logistic Reg." if selected_key == "logistic_regression" else DEPOT_MODEL_NAMES.get(selected_key, selected_key)
        total_imgs = wi_info.get("train_rows", 187) + wi_info.get("test_rows", 73)
        rf_to_kg_top = (cross_m.get("rf_to_kaggle") or {}).get("accuracy")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric(
            "Model Terpilih",
            short_model,
            delta=f"{total_imgs} foto ({wi_info.get('train_rows', 187)}/{wi_info.get('test_rows', 73)})",
        )
        c2.metric(
            "Accuracy (Beda Kamera)",
            pct(cross_m.get("mean_accuracy")) if cross_m else pct(wi_info.get("test_metrics", {}).get("accuracy")),
            delta=f"Toples → Alami: {pct(rf_to_kg_top)}" if rf_to_kg_top is not None else None,
            help="Rata-rata akurasi uji silang antar sumber foto berbeda (Kaggle ↔ Roboflow).",
        )
        c3.metric(
            "Macro F1 (Beda Kamera)",
            pct(cross_m.get("mean_macro_f1")) if cross_m else pct(wi_info.get("test_metrics", {}).get("macro_f1")),
            delta="Kriteria seleksi utama",
            help="Metrik utama untuk memilih model paling seimbang pada kamera/sumber berbeda.",
        )
        c4.metric(
            "ROC-AUC (Beda Kamera)",
            pct(cross_m.get("mean_roc_auc")) if cross_m else pct(wi_info.get("test_metrics", {}).get("roc_auc")),
            delta=f"Acc Internal: {pct(wi_info.get('test_metrics', {}).get('accuracy'))}",
        )

        st.subheader("Perbandingan Model — Uji Beda Kamera vs Uji Sejenis")
        comp = wi_info.get("comparison", {})
        cross_cmp = cross_m.get("comparison", {})
        if comp:
            rows = []
            for k, v in comp.items():
                xc = cross_cmp.get(k, {})
                rf_kg = xc.get("rf_to_kaggle", {})
                status_label = "Terpilih" if k == selected_key else ("Overfit" if k == "svm_rbf" and xc else "Kandidat")
                row = {
                    "Kandidat Model": DEPOT_MODEL_NAMES.get(k, k),
                    "Accuracy (Beda Kamera)": f"{xc.get('mean_accuracy', 0):.1%}" if xc else "—",
                    "Macro F1 (Beda Kamera)": f"{xc.get('mean_macro_f1', 0):.1%}" if xc else "—",
                    "ROC-AUC (Beda Kamera)": f"{xc.get('mean_roc_auc', 0):.1%}" if xc else "—",
                    "Toples → Alami": f"{rf_kg.get('accuracy', 0):.1%}" if rf_kg else "—",
                    "Uji Sejenis (Internal)": f"{float(v.get('accuracy', 0)):.1%}",
                    "Status": status_label,
                }
                rows.append(row)
            st.dataframe(
                pd.DataFrame(rows).sort_values("Macro F1 (Beda Kamera)", ascending=False),
                hide_index=True,
                width="stretch",
            )

        st.caption(
            "Metrik utama (`Accuracy`, `Macro F1`, `ROC-AUC`) diukur lewat **uji silang antar sumber kamera berbeda (`Kaggle ↔ Roboflow`)** "
            "agar mencerminkan foto baru di lapangan. Kolom *Uji Sejenis (Internal)* tinggi (`98,6%–100,0%`) karena foto ujinya satu sesi dengan data latih."
        )

        st.subheader("Contoh Sampel Data (Bersih vs Kotor)")
        clean_imgs = [item for item in catalog if item["label"] == "CLEAN"][:3]
        dirty_imgs = [item for item in catalog if item["label"] == "DIRTY"][:3]
        col_c, col_d = st.columns(2, gap="large")
        with col_c:
            st.markdown("**Bersih (`CLEAN`)**")
            for col, item in zip(st.columns(max(len(clean_imgs), 1)), clean_imgs):
                col.image(image_to_data_uri(item["path"], max_side=400), caption=item["name"], width="stretch")
        with col_d:
            st.markdown("**Kotor / Keruh (`DIRTY`)**")
            for col, item in zip(st.columns(max(len(dirty_imgs), 1)), dirty_imgs):
                col.image(image_to_data_uri(item["path"], max_side=400), caption=item["name"], width="stretch")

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
                    "Pilih foto dari test set",
                    test_items,
                    format_func=lambda it: f"[{it['label']}] {it['name']}",
                )
                if chosen:
                    image_to_predict = Image.open(chosen["path"])
                    image_caption = f"Label dataset: {chosen['label']} ({chosen['name']})"
            else:
                st.warning("Folder sample water-images belum tersedia.")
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
                '<div class="empty">Pilih contoh foto, unggah gambar, atau gunakan kamera untuk melihat hasil deteksi.</div>',
                unsafe_allow_html=True,
            )
        else:
            col_img, col_res = st.columns([0.9, 1.1], gap="large")
            with col_img:
                st.image(image_to_data_uri(image_to_predict, max_side=720), caption=image_caption, width="stretch")
            with col_res:
                t0 = time.perf_counter()
                pred = bundle.predict_water_image(image_to_predict)
                latency_ms = (time.perf_counter() - t0) * 1000

                label = pred["visual_label"]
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
                    verdict = "KURANG YAKIN (AMBIL FOTO ULANG)"
                    score_shown = max(pred["clean_probability"], pred["dirty_probability"])

                st.markdown(f'<span class="pill" style="background:{bg};color:{fg}">{verdict}</span>', unsafe_allow_html=True)
                m1, m2 = st.columns(2)
                m1.metric("Keyakinan", f"{score_shown:.1%}")
                m2.metric("Waktu CPU", f"{latency_ms:.0f} ms")

                st.plotly_chart(
                    water_image_probs_chart(pred["clean_probability"], pred["dirty_probability"], height=190),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key="wi_probs",
                )
                with st.expander("Detail Statistik Warna & Ketajaman"):
                    st.plotly_chart(
                        water_image_stats_chart(pred["stats"], height=240),
                        width="stretch",
                        config=PLOTLY_CONFIG,
                        key="wi_stats",
                    )


# ---------------------------------------------------------------------------
# Entrypoint Aplikasi
# ---------------------------------------------------------------------------
missing_core = missing_artifacts()
if missing_core:
    st.error("Artefak inti NLP belum lengkap: " + ", ".join(missing_core))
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
model_version = str(metadata.get("model_version", "unknown"))

st.markdown(
    """
    <div class="hero">
      <div class="kicker">Data Science · Capstone Asah 2026</div>
      <h1>Dashboard AI & ML — Depot Air Tirta Mandiri</h1>
      <p>
        Evaluasi performa dan simulasi interaktif 4 model operasional depot:
        Intent Chatbot (NLP), Estimasi Pengantaran (ETA), Potabilitas Air Tabular, dan Inspeksi Visual Air (MobileNetV3 ONNX).
      </p>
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
    st.warning("Artefak Depot ML belum lengkap di `artifacts/`: " + ", ".join(missing_depot))
elif selected_domain == "2 · Delivery ETA":
    render_delivery_eta_domain(depot_metrics=depot_metrics, bundle=depot_bundle)
elif selected_domain == "3 · Kualitas Air Tabular":
    render_water_tabular_domain(depot_metrics=depot_metrics, bundle=depot_bundle)
elif selected_domain == "4 · Inspeksi Visual (MobileNetV3)":
    render_water_vision_domain(depot_metrics=depot_metrics, bundle=depot_bundle)

st.divider()
st.caption(
    f"Dashboard Data Science · Capstone Asah 2026 · NLP v{model_version} · "
    "Ridge · ExtraTrees · MobileNetV3-Small ONNX"
)
