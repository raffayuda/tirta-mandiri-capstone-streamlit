"""Dashboard Data Science — klasifikasi intent pesan pelanggan depot air.

Dashboard ini membaca artefak model yang dibekukan di folder ``artifacts/``
sehingga dapat di-deploy mandiri tanpa backend Express atau database.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from lib.artifacts import (
    ArtifactError,
    artifact_path,
    load_dataset,
    load_json,
    load_text,
    missing_artifacts,
)
from lib.charts import (
    alternatives_chart,
    clarification_bars,
    class_distribution,
    confusion_matrix_figure,
    model_comparison,
    per_class_metrics,
    threshold_curve,
    word_count_box,
    word_count_histogram,
)
from lib.constants import LABELS, LABEL_ID, MODEL_NAMES
from lib.model import IntentModel, ModelNotAvailable

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

st.set_page_config(
    page_title="Dashboard Data Science — Intent Depot Air",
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
        font-size: 2.15rem;
        line-height: 1.12;
        margin: .55rem 0 .55rem;
        color: #FFFFFF;
        font-weight: 750;
        letter-spacing: -.025em;
      }
      .hero p {
        margin: 0;
        max-width: 820px;
        color: #CCFBF1;
        font-size: .98rem;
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
      .muted { color: #64748B; font-size: .84rem; }
      @media (max-width: 700px) {
        .hero { padding: 22px 20px; border-radius: 18px; }
        .hero h1 { font-size: 1.62rem; }
      }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return load_dataset()


@st.cache_data(show_spinner=False)
def get_json(name: str) -> dict:
    return load_json(name)


@st.cache_data(show_spinner=False)
def get_text(name: str) -> str:
    return load_text(name)


@st.cache_resource(show_spinner=False)
def get_model() -> IntentModel:
    return IntentModel.load(
        artifact_path("classifier.joblib"),
        artifact_path("model_metadata.json"),
    )


def pct(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def delta_pp(value: float | None, baseline: float | None) -> str | None:
    if value is None or baseline is None:
        return None
    return f"{(value - baseline) * 100:+.1f} pp"


missing = missing_artifacts()
if missing:
    st.error(
        "Artefak dashboard belum lengkap. File yang hilang: "
        + ", ".join(missing)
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
suggested_threshold = float(
    threshold_data.get("suggested_threshold", active_threshold)
)
active_row = None
if not threshold_df.empty:
    matches = threshold_df[
        threshold_df["threshold"].round(2) == round(active_threshold, 2)
    ]
    if not matches.empty:
        active_row = matches.iloc[0]

st.markdown(
    f"""
    <div class="hero">
      <div class="kicker">Data Science · Capstone Asah 2026</div>
      <h1>Klasifikasi Intent Pesan Pelanggan</h1>
      <p>
        Dashboard evaluasi model untuk memahami maksud pesan pelanggan Depot Air Minum
        Tirta Mandiri. Model memilah enam intent sebelum pesan diteruskan ke tahap
        generatif atau dikembalikan sebagai pertanyaan klarifikasi.
      </p>
      <div class="meta">
        <span class="chip">Model {model_version}</span>
        <span class="chip">{len(dataset)} baris dataset</span>
        <span class="chip">Macro F1 test {pct(test_f1)}</span>
        <span class="chip">Akurasi holdout {pct(holdout_acc)}</span>
      </div>
    </div>
    """,
    unsafe_allow_html=True,
)

overview_tab, dataset_tab, evaluation_tab, demo_tab, method_tab = st.tabs(
    ["Ringkasan", "Dataset", "Evaluasi Model", "Coba Model", "Metodologi"]
)


# ---------------------------------------------------------------------------
# Ringkasan
# ---------------------------------------------------------------------------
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
    h3.metric(
        "Ambang aktif",
        f"{active_threshold:.2f}",
        help="Confidence minimum agar pesan boleh lanjut otomatis.",
    )
    h4.metric(
        "Cakupan ambang",
        pct(float(active_row["coverage"]) if active_row is not None else None),
        help="Proporsi pesan yang otomatis lanjut pada ambang aktif.",
    )

    st.info(
        "Macro F1 turun dari "
        f"{pct(test_f1)} pada test ke {pct(holdout_f1)} pada holdout. "
        "Holdout berisi variasi kalimat baru, jadi angka holdout lebih realistis "
        "untuk pesan pelanggan nyata. Model memilih intent; harga, stok, dan jadwal "
        "tetap diambil dari database depot, bukan dari model ini."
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

    st.subheader("Alur pemakaian model")
    steps = [
        (
            "1",
            "Pesan masuk",
            "Pesan dari WhatsApp atau chatbot web diterima backend Express.",
        ),
        (
            "2",
            "Normalisasi teks",
            "Casefold, buang URL, seragamkan singkatan, dan ganti angka dengan token.",
        ),
        (
            "3",
            "Klasifikasi intent",
            "TF-IDF word 1–2 + Logistic Regression menghasilkan label dan confidence.",
        ),
        (
            "4",
            "Routing",
            "Confidence ≥ ambang lanjut ke AI generatif; di bawah ambang minta klarifikasi.",
        ),
    ]
    for column, (number, title, description) in zip(
        st.columns(4, gap="medium"), steps
    ):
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


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------
with dataset_tab:
    st.subheader("Ringkasan dataset")
    word_counts = data_view["word_count"]
    imbalance = (
        float(counts.max()) / float(counts.min()) if int(counts.min()) > 0 else None
    )
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Total pesan", f"{len(dataset):,}".replace(",", "."))
    d2.metric("Teks duplikat", str(int(dataset["text"].duplicated().sum())))
    d3.metric("Rata-rata kata", f"{word_counts.mean():.1f}")
    d4.metric(
        "Rasio kelas",
        f"{imbalance:.2f}×" if imbalance is not None else "—",
        help="Kelas terbesar dibagi kelas terkecil. Mendekati 1 berarti seimbang.",
    )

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
    drift_rows = []
    for label in LABELS:
        current = int(counts.get(label, 0))
        trained = int(snapshot_per_class.get(label, 0))
        drift_rows.append(
            {
                "Kelas": LABEL_ID.get(label, label),
                "Snapshot training": trained,
                "Dataset saat ini": current,
                "Selisih": current - trained,
            }
        )
    st.dataframe(pd.DataFrame(drift_rows), hide_index=True, width="stretch")
    if snapshot_total and row_diff:
        st.caption(
            f"Model {model_version} dilatih pada snapshot {snapshot_total} baris. "
            f"Dataset saat ini {len(dataset)} baris ({row_diff:+d}); metrik evaluasi "
            "di tab berikut mengacu pada snapshot training."
        )
    elif snapshot_total:
        st.caption(
            f"Dataset saat ini sama dengan snapshot training ({snapshot_total} baris)."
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
            filtered["text"].str.contains(
                query.strip(), case=False, regex=False, na=False
            )
        ]

    st.dataframe(
        filtered[["text", "label_id", "word_count"]].rename(
            columns={"text": "Teks", "label_id": "Kelas", "word_count": "Kata"}
        ),
        hide_index=True,
        width="stretch",
        height=360,
    )
    st.download_button(
        "Unduh hasil filter (CSV)",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="intent_dataset_filtered.csv",
        mime="text/csv",
        disabled=filtered.empty,
        width="stretch",
    )

    st.subheader("Contoh pesan per kelas")
    sample_label = st.selectbox(
        "Pilih kelas",
        LABELS,
        format_func=lambda label: LABEL_ID.get(label, label),
    )
    samples = data_view[data_view["label"] == sample_label][
        ["text", "word_count"]
    ].head(6)
    st.dataframe(
        samples.rename(
            columns={"text": "Contoh pesan", "word_count": "Jumlah kata"}
        ),
        hide_index=True,
        width="stretch",
    )


# ---------------------------------------------------------------------------
# Evaluasi model
# ---------------------------------------------------------------------------
with evaluation_tab:
    st.subheader("Perbandingan kandidat model")
    st.caption(
        "Semua kandidat memakai TF-IDF dan dievaluasi pada split test yang sama "
        "(stratified 80:20, seed 42). Model terpilih memiliki Macro F1 tertinggi."
    )
    if comparison_df.empty:
        st.warning("Data perbandingan model tidak tersedia.")
    else:
        comparison_table = comparison_df.sort_values(
            "Macro F1", ascending=False
        ).copy()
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
        st.caption(
            "Brier dipakai hanya untuk membandingkan kualitas kalibrasi antar "
            "kandidat (makin kecil makin baik), bukan sebagai persentase akurasi."
        )
        st.plotly_chart(
            model_comparison(comparison_df),
            width="stretch",
            config=PLOTLY_CONFIG,
            key="evaluation_model_comparison",
        )

    st.divider()
    st.subheader("Test vs holdout")
    e1, e2, e3, e4 = st.columns(4)
    e1.metric(
        "Akurasi test",
        pct(test_acc),
        help=f"{split.get('test_rows', '—')} baris test dari snapshot training.",
    )
    e2.metric("Macro F1 test", pct(test_f1))
    e3.metric(
        "Akurasi holdout",
        pct(holdout_acc),
        delta=delta_pp(holdout_acc, test_acc),
        help="50 pesan variasi baru yang tidak dipakai training.",
    )
    e4.metric(
        "Macro F1 holdout",
        pct(holdout_f1),
        delta=delta_pp(holdout_f1, test_f1),
    )
    st.caption(
        "Holdout mengukur generalisasi ke variasi kalimat baru. Selisih test–holdout "
        "adalah risiko utama saat model dipakai pada pesan pelanggan nyata."
    )

    st.divider()
    st.subheader("Metrik per kelas")
    per_class_rows = []
    for label in LABELS:
        values = per_class.get(label, {})
        per_class_rows.append(
            {
                "Kelas": LABEL_ID.get(label, label),
                "Precision": float(values.get("precision", 0)),
                "Recall": float(values.get("recall", 0)),
                "F1": float(values.get("f1_score", 0)),
                "Support": int(values.get("support", 0)),
            }
        )
    per_class_df = pd.DataFrame(per_class_rows)
    per_class_table = per_class_df.copy()
    for column in ("Precision", "Recall", "F1"):
        per_class_table[column] = per_class_table[column].map(
            lambda value: f"{value:.2%}"
        )
    st.dataframe(per_class_table, hide_index=True, width="stretch")
    st.plotly_chart(
        per_class_metrics(per_class_df),
        width="stretch",
        config=PLOTLY_CONFIG,
        key="evaluation_per_class_metrics",
    )

    st.divider()
    st.subheader("Confusion matrix")
    st.caption(
        "Baris = label aktual, kolom = prediksi model pada test set. Angka diagonal "
        "adalah prediksi yang benar."
    )
    confusion = test_metrics.get("confusion_matrix", [])
    confusion_labels = [
        LABEL_ID.get(label, label) for label in metadata.get("labels", LABELS)
    ]
    if not confusion:
        st.warning("Confusion matrix tidak tersedia.")
    else:
        try:
            st.plotly_chart(
                confusion_matrix_figure(confusion, confusion_labels),
                width="stretch",
                config=PLOTLY_CONFIG,
                key="evaluation_confusion_matrix",
            )
        except ValueError as exc:
            st.warning(str(exc))

    report_columns = st.columns(2)
    try:
        classification_report = get_text("classification_report.txt")
    except ArtifactError:
        classification_report = None
    try:
        holdout_report = get_text("holdout_report.txt")
    except ArtifactError:
        holdout_report = None
    if classification_report:
        with report_columns[0].expander("Classification report (test)"):
            st.code(classification_report, language="text")
    if holdout_report:
        with report_columns[1].expander("Holdout report"):
            st.code(holdout_report, language="text")

    st.divider()
    st.subheader("Ambang keputusan")
    st.caption(
        f"Ambang aktif {active_threshold:.2f}; analisis test menyarankan "
        f"{suggested_threshold:.2f}. Ambang lebih tinggi menaikkan presisi keputusan "
        "tetapi memperbanyak pesan yang perlu klarifikasi."
    )
    if threshold_df.empty:
        st.warning("Analisis ambang tidak tersedia.")
    else:
        t1, t2 = st.columns(2, gap="large")
        with t1:
            st.plotly_chart(
                threshold_curve(
                    threshold_df,
                    active=active_threshold,
                    suggested=suggested_threshold,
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

        threshold_table = pd.DataFrame(
            {
                "Ambang": threshold_df["threshold"].map(lambda value: f"{value:.2f}"),
                "Status": threshold_df["threshold"].map(
                    lambda value: (
                        "Aktif"
                        if abs(float(value) - active_threshold) < 1e-9
                        else (
                            "Saran"
                            if abs(float(value) - suggested_threshold) < 1e-9
                            else ""
                        )
                    )
                ),
                "Cakupan": threshold_df["coverage"].map(lambda value: f"{value:.1%}"),
                "Akurasi tercakup": threshold_df["accuracy_covered"].map(
                    lambda value: f"{value:.1%}"
                ),
                "Akurasi klarifikasi": threshold_df["accuracy_clarified"].map(
                    lambda value: f"{value:.1%}"
                ),
                "Jumlah klarifikasi": threshold_df["clarified_count"].astype(int),
            }
        )
        st.dataframe(threshold_table, hide_index=True, width="stretch")

        if active_row is not None:
            st.info(
                f"Pada ambang {active_threshold:.2f}, "
                f"{pct(float(active_row['coverage']))} pesan dapat lanjut otomatis "
                f"dengan akurasi {pct(float(active_row['accuracy_covered']))}; "
                f"{int(active_row['clarified_count'])} pesan perlu klarifikasi. "
                "Confidence model bukan probabilitas kebenaran yang terkalibrasi."
            )


# ---------------------------------------------------------------------------
# Demo inferensi
# ---------------------------------------------------------------------------
with demo_tab:
    st.subheader("Uji model secara langsung")
    st.caption(
        "Masukkan pesan pelanggan. Model akan menampilkan intent, confidence, dan "
        "keputusan routing. Hasil diperbarui otomatis saat teks berubah."
    )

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
            "Contoh pesan",
            examples,
            index=None,
            placeholder="Pilih contoh untuk diisi…",
            key="demo_example",
        )

        def fill_example() -> None:
            value = st.session_state.get("demo_example")
            if value:
                st.session_state["demo_text"] = value

        def clear_text() -> None:
            st.session_state["demo_text"] = ""

        st.button(
            "Gunakan contoh",
            on_click=fill_example,
            disabled=example is None,
            width="stretch",
        )
        st.button("Bersihkan", on_click=clear_text, width="stretch")
        text = st.text_area(
            "Pesan pelanggan",
            key="demo_text",
            height=150,
            max_chars=500,
            placeholder="Contoh: berapa harga galon isi ulang?",
        )
        st.caption(f"{len(text)}/500 karakter")

    with result_column:
        st.markdown("#### Hasil prediksi")
        if model is None:
            st.info("Model belum tersedia, jadi prediksi tidak dapat dijalankan.")
        elif not text.strip():
            st.markdown(
                '<div class="empty">Hasil prediksi akan muncul di sini setelah '
                "pesan diisi.</div>",
                unsafe_allow_html=True,
            )
        else:
            try:
                prediction = model.predict(text)
            except ValueError as exc:
                st.warning(str(exc))
            else:
                render_label = LABEL_ID.get(prediction.label, prediction.label)
                if prediction.needs_clarification:
                    background, foreground = "#FEF3C7", "#B45309"
                else:
                    background, foreground = "#CCFBF1", "#0F766E"

                st.markdown(
                    f'<span class="pill" style="background:{background};'
                    f'color:{foreground}">{render_label}</span>',
                    unsafe_allow_html=True,
                )
                st.metric("Confidence", f"{prediction.confidence:.1%}")
                st.progress(min(max(prediction.confidence, 0.0), 1.0))

                if prediction.needs_clarification:
                    st.warning(
                        f"Confidence {prediction.confidence:.1%} berada di bawah "
                        f"ambang {prediction.threshold:.0%}. Model menyarankan "
                        "klarifikasi sebelum pesan dilanjutkan."
                    )
                else:
                    st.success(
                        f"Confidence {prediction.confidence:.1%} memenuhi ambang "
                        f"{prediction.threshold:.0%}. Pesan dapat diteruskan ke "
                        "tahap generatif."
                    )

                st.markdown("**Tiga label teratas**")
                st.plotly_chart(
                    alternatives_chart(prediction.alternatives),
                    width="stretch",
                    config=PLOTLY_CONFIG,
                    key="demo_alternatives",
                )
                with st.expander("Teks setelah normalisasi"):
                    st.code(prediction.normalized_text or "(kosong)", language="text")
                st.caption(
                    f"Ambang {prediction.threshold:.0%} · model "
                    f"{prediction.model_version} · confidence bukan probabilitas "
                    "kebenaran terkalibrasi."
                )


# ---------------------------------------------------------------------------
# Metodologi
# ---------------------------------------------------------------------------
with method_tab:
    st.subheader("Bagaimana model dibangun")
    pipeline_steps = [
        (
            "01",
            "Data",
            f"{len(dataset)} pesan sintetis berbahasa Indonesia, enam kelas seimbang.",
        ),
        (
            "02",
            "Preprocessing",
            "Casefold, hapus URL dan karakter non-alfanumerik, normalisasi singkatan, "
            "ganti angka dengan token.",
        ),
        (
            "03",
            "Model",
            "TF-IDF word n-gram 1–2 + Logistic Regression; dibandingkan dengan "
            "Naive Bayes, Linear SVC, char n-gram, dan versi calibrated.",
        ),
        (
            "04",
            "Seleksi",
            "Kandidat terbaik dipilih berdasarkan Macro F1 pada test set, lalu diuji "
            "pada holdout berisi variasi baru.",
        ),
    ]
    for column, (number, title, description) in zip(
        st.columns(4, gap="medium"), pipeline_steps
    ):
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

    st.divider()
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Data & evaluasi")
        st.markdown(
            f"""
- Dataset awal berupa **pesan sintetis** yang disusun dari skenario pelanggan
  depot air; bukan percakapan pelanggan nyata.
- Enam kelas: {", ".join(LABEL_ID[label] for label in LABELS)}.
- Split test stratified 80:20 (seed 42) sebanyak {split.get("test_rows", "—")} baris.
- Holdout terpisah berisi 50 pesan variasi baru untuk mengukur generalisasi.
- Metrik utama: **Macro F1**, karena semua kelas penting dan distribusinya
  dibuat seimbang.
"""
        )
    with right:
        st.subheader("Batasan")
        st.markdown(
            """
- Dataset sintetis membatasi generalisasi ke bahasa pelanggan nyata.
- Confidence model belum tentu terkalibrasi; ambang dipakai sebagai aturan
  routing, bukan jaminan kebenaran.
- Model hanya memilih intent. Harga, stok, alamat, dan jam operasional harus
  diambil dari database depot.
- Sepuluh baris dataset terbaru belum masuk snapshot training, sehingga metrik
  evaluasi mengacu pada snapshot 655 baris.
"""
        )

    st.divider()
    st.subheader("Reproduksi")
    st.code(
        """# Dari repository model
cd services/message-classifier
python -m venv .venv
.venv/Scripts/activate        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m src.train
uvicorn app.main:app --port 8000""",
        language="bash",
    )

    st.subheader("Artefak dashboard")
    artifacts = pd.DataFrame(
        [
            {
                "File": "classifier.joblib",
                "Isi": "Pipeline TF-IDF + Logistic Regression (model v0.1.0)",
            },
            {
                "File": "dataset.csv",
                "Isi": f"{len(dataset)} pesan berlabel untuk eksplorasi",
            },
            {
                "File": "model_metadata.json",
                "Isi": "Metadata training, split, metrik test, dan holdout",
            },
            {
                "File": "metrics.json",
                "Isi": "Metrik test, holdout, confusion matrix, ambang",
            },
            {
                "File": "model_comparison.json",
                "Isi": "Perbandingan lima kandidat model",
            },
            {
                "File": "threshold_analysis.json",
                "Isi": "Analisis cakupan dan akurasi per ambang confidence",
            },
        ]
    )
    st.dataframe(artifacts, hide_index=True, width="stretch")
    st.caption(
        "Dashboard membaca artefak beku; tidak memanggil backend Express, database, "
        "atau API generatif. Karena itu dashboard dapat di-deploy mandiri."
    )

st.divider()
st.caption(
    f"Dashboard Data Science · Capstone Asah 2026 · model intent v{model_version} · "
    "dataset sintetis · dibuat untuk deploy Streamlit mandiri."
)
