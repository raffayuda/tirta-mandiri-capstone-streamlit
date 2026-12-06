"""Figure builders untuk dashboard. Semua fungsi mengembalikan Plotly Figure."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from .constants import (
    AMBER,
    GRID,
    LABELS,
    LABEL_COLORS,
    LABEL_ID,
    MUTED,
    SLATE,
    TEAL,
    WATER_TABULAR_LABELS,
)

FONT_FAMILY = "Inter, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif"


def style_figure(
    figure: go.Figure,
    *,
    height: int = 340,
    showlegend: bool = False,
    xgrid: bool = False,
    ygrid: bool = True,
    top_margin: int | None = None,
) -> go.Figure:
    figure.update_layout(
        height=height,
        margin=dict(l=6, r=18, t=top_margin or (62 if showlegend else 18), b=6),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT_FAMILY, size=13, color=SLATE),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            title=None,
            font=dict(size=12),
        ),
        hoverlabel=dict(bgcolor="#0F172A", font_color="#F8FAFC", bordercolor="#0F172A"),
        showlegend=showlegend,
    )
    figure.update_xaxes(
        showgrid=xgrid,
        gridcolor=GRID,
        zeroline=False,
        linecolor=GRID,
        tickfont=dict(color=MUTED),
        title_font=dict(color=MUTED, size=12),
    )
    figure.update_yaxes(
        showgrid=ygrid,
        gridcolor=GRID,
        zeroline=False,
        linecolor=GRID,
        tickfont=dict(color=MUTED),
        title_font=dict(color=MUTED, size=12),
    )
    return figure


def class_distribution(counts: pd.Series, *, height: int = 330) -> go.Figure:
    data = pd.DataFrame(
        {
            "Kelas": [LABEL_ID.get(label, label) for label in LABELS],
            "Jumlah": [int(counts.get(label, 0)) for label in LABELS],
        }
    ).sort_values("Jumlah")

    figure = px.bar(
        data,
        x="Jumlah",
        y="Kelas",
        orientation="h",
        text="Jumlah",
        color="Kelas",
        color_discrete_map=LABEL_COLORS,
    )
    maximum = max(int(data["Jumlah"].max()), 1)
    figure.update_traces(textposition="outside", cliponaxis=False)
    figure.update_layout(
        showlegend=False,
        xaxis_title="Jumlah pesan",
        yaxis_title=None,
        xaxis_range=[0, maximum * 1.18],
    )
    return style_figure(figure, height=height, xgrid=True, ygrid=False)


def word_count_histogram(frame: pd.DataFrame, *, height: int = 330) -> go.Figure:
    figure = px.histogram(
        frame,
        x="word_count",
        color="label_id",
        nbins=10,
        barmode="overlay",
        opacity=0.62,
        color_discrete_map=LABEL_COLORS,
        labels={"word_count": "Jumlah kata", "label_id": "Kelas"},
    )
    figure.update_layout(
        xaxis_title="Jumlah kata per pesan",
        yaxis_title="Jumlah pesan",
        bargap=0.06,
    )
    return style_figure(figure, height=height, showlegend=True, ygrid=True)


def word_count_box(frame: pd.DataFrame, *, height: int = 330) -> go.Figure:
    figure = px.box(
        frame,
        x="label_id",
        y="word_count",
        color="label_id",
        points="outliers",
        color_discrete_map=LABEL_COLORS,
        labels={"label_id": "", "word_count": "Jumlah kata"},
    )
    figure.update_layout(showlegend=False, xaxis_title=None)
    figure.update_xaxes(tickangle=-18)
    return style_figure(figure, height=height, ygrid=True)


def model_comparison(frame: pd.DataFrame, *, height: int = 360) -> go.Figure:
    data = frame.sort_values("Macro F1").copy()
    figure = px.bar(
        data,
        x="Macro F1",
        y="Model",
        orientation="h",
        text="Label",
        color="Status",
        color_discrete_map={"Terpilih": TEAL, "Kandidat": "#CBD5E1"},
    )
    figure.update_traces(textposition="outside", cliponaxis=False)
    figure.update_layout(
        xaxis_title="Macro F1 pada test set",
        yaxis_title=None,
        xaxis_range=[0, 1.08],
        xaxis_tickformat=".0%",
    )
    return style_figure(figure, height=height, showlegend=True, xgrid=True, ygrid=False)


def per_class_metrics(frame: pd.DataFrame, *, height: int = 370) -> go.Figure:
    data = frame.melt(
        id_vars=["Kelas"],
        value_vars=["Precision", "Recall", "F1"],
        var_name="Metrik",
        value_name="Nilai",
    )
    data["Label"] = data["Nilai"].map(lambda value: f"{value:.0%}")

    figure = px.bar(
        data,
        x="Nilai",
        y="Kelas",
        orientation="h",
        color="Metrik",
        barmode="group",
        text="Label",
        color_discrete_map={"Precision": TEAL, "Recall": "#0EA5E9", "F1": AMBER},
        labels={"Nilai": "Skor", "Kelas": ""},
    )
    figure.update_traces(textposition="outside", cliponaxis=False)
    figure.update_layout(
        xaxis_title="Skor per kelas",
        yaxis_title=None,
        xaxis_range=[0, 1.14],
        xaxis_tickformat=".0%",
    )
    return style_figure(figure, height=height, showlegend=True, xgrid=True, ygrid=False)


def confusion_matrix_figure(
    matrix: list[list[int]] | np.ndarray,
    labels: list[str],
    *,
    height: int = 440,
) -> go.Figure:
    values = np.asarray(matrix, dtype=int)
    if values.ndim != 2 or values.shape[0] != values.shape[1]:
        raise ValueError("Confusion matrix harus berupa matriks persegi.")
    if len(labels) != values.shape[0]:
        raise ValueError("Jumlah label tidak sama dengan ukuran confusion matrix.")

    text = values.tolist()
    figure = go.Figure(
        go.Heatmap(
            z=values,
            x=labels,
            y=labels,
            text=text,
            texttemplate="%{text}",
            textfont=dict(size=13, color="#0F172A"),
            colorscale=[
                [0.0, "#F8FAFC"],
                [0.35, "#CCFBF1"],
                [1.0, "#5EEAD4"],
            ],
            showscale=False,
            xgap=3,
            ygap=3,
            hovertemplate=(
                "Aktual: %{y}<br>Prediksi: %{x}<br>Jumlah: %{z}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        xaxis_title="Prediksi",
        yaxis_title="Aktual",
        height=height,
    )
    figure.update_xaxes(tickangle=-20)
    figure.update_yaxes(autorange="reversed")
    return style_figure(figure, height=height, xgrid=False, ygrid=False)


def threshold_curve(
    frame: pd.DataFrame,
    *,
    active: float,
    suggested: float,
    height: int = 350,
) -> go.Figure:
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=frame["threshold"],
            y=frame["coverage"],
            mode="lines+markers",
            name="Cakupan (lanjut otomatis)",
            line=dict(color=TEAL, width=3),
            marker=dict(size=7),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=frame["threshold"],
            y=frame["accuracy_covered"],
            mode="lines+markers",
            name="Akurasi data tercakup",
            line=dict(color="#0EA5E9", width=2.5),
            marker=dict(size=6),
        )
    )
    figure.add_trace(
        go.Scatter(
            x=frame["threshold"],
            y=frame["accuracy_clarified"],
            mode="lines+markers",
            name="Akurasi data diklarifikasi",
            line=dict(color=AMBER, width=2, dash="dot"),
            marker=dict(size=5),
        )
    )
    figure.add_vline(
        x=active,
        line_width=1.5,
        line_dash="dash",
        line_color=TEAL,
        annotation_text=f"Aktif {active:.2f}",
        annotation_position="top left",
        annotation_font_color=TEAL,
    )
    figure.add_vline(
        x=suggested,
        line_width=1.5,
        line_dash="dot",
        line_color=AMBER,
        annotation_text=f"Saran {suggested:.2f}",
        annotation_position="top right",
        annotation_font_color=AMBER,
    )
    figure.update_layout(
        xaxis_title="Ambang confidence",
        yaxis_title="Proporsi",
        yaxis_tickformat=".0%",
        yaxis_range=[0, 1.05],
    )
    return style_figure(figure, height=height, showlegend=True, ygrid=True)


def clarification_bars(
    frame: pd.DataFrame,
    *,
    active: float,
    height: int = 350,
) -> go.Figure:
    colors = [
        TEAL if abs(float(value) - active) < 1e-9 else "#CBD5E1"
        for value in frame["threshold"]
    ]
    figure = go.Figure(
        go.Bar(
            x=frame["threshold"],
            y=frame["clarified_count"],
            marker_color=colors,
            text=frame["clarified_count"],
            textposition="outside",
            hovertemplate="Ambang %{x:.2f}<br>Klarifikasi: %{y}<extra></extra>",
        )
    )
    maximum = max(int(frame["clarified_count"].max()), 1)
    figure.update_layout(
        xaxis_title="Ambang confidence",
        yaxis_title="Pesan perlu klarifikasi",
        yaxis_range=[0, maximum * 1.22],
        showlegend=False,
    )
    return style_figure(figure, height=height, ygrid=True)


def alternatives_chart(
    alternatives: tuple[dict[str, float | str], ...],
    *,
    height: int = 250,
) -> go.Figure:
    ordered = list(reversed(alternatives))
    top_label = alternatives[0]["label"] if alternatives else None
    values = [float(item["confidence"]) for item in ordered]
    labels = [LABEL_ID.get(str(item["label"]), str(item["label"])) for item in ordered]
    colors = [TEAL if item["label"] == top_label else "#CBD5E1" for item in ordered]

    figure = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{value:.1%}" for value in values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    figure.update_layout(
        xaxis_title="Confidence",
        yaxis_title=None,
        xaxis_range=[0, 1.14],
        xaxis_tickformat=".0%",
        showlegend=False,
    )
    return style_figure(figure, height=height, xgrid=True, ygrid=False)


def delivery_scatter_chart(frame: pd.DataFrame, *, height: int = 350) -> go.Figure:
    data = frame.dropna(subset=["Distance_km", "Delivery_Time_min"]).copy()
    data["Weather"] = data["Weather"].fillna("Lainnya")
    figure = px.scatter(
        data,
        x="Distance_km",
        y="Delivery_Time_min",
        color="Weather",
        opacity=0.68,
        labels={
            "Distance_km": "Jarak Pengantaran (km)",
            "Delivery_Time_min": "Waktu Antar (menit)",
            "Weather": "Cuaca",
        },
        color_discrete_sequence=[TEAL, "#0EA5E9", AMBER, "#8B5CF6", "#DC2626", MUTED],
    )
    return style_figure(figure, height=height, showlegend=True, xgrid=True, ygrid=True)


def delivery_traffic_boxplot(frame: pd.DataFrame, *, height: int = 350) -> go.Figure:
    data = frame.dropna(subset=["Traffic_Level", "Delivery_Time_min"]).copy()
    order = [t for t in ("Low", "Medium", "High") if t in set(data["Traffic_Level"])]
    figure = px.box(
        data,
        x="Traffic_Level",
        y="Delivery_Time_min",
        color="Traffic_Level",
        category_orders={"Traffic_Level": order},
        color_discrete_map={"Low": TEAL, "Medium": AMBER, "High": "#DC2626"},
        labels={"Traffic_Level": "Tingkat Kemacetan", "Delivery_Time_min": "Menit"},
    )
    figure.update_layout(showlegend=False)
    return style_figure(figure, height=height, ygrid=True)


def depot_candidate_bar(
    comparison: dict[str, dict[str, float]],
    model_names: dict[str, str],
    *,
    selected_key: str,
    metric_key: str,
    metric_label: str,
    is_pct: bool = True,
    height: int = 320,
) -> go.Figure:
    rows = []
    for key, values in comparison.items():
        val = float(values.get(metric_key, 0.0))
        rows.append(
            {
                "Model": model_names.get(key, key),
                "Nilai": val,
                "Label": f"{val:.1%}" if is_pct else f"{val:.2f}",
                "Status": "Terpilih" if key == selected_key else "Kandidat",
            }
        )
    df = pd.DataFrame(rows).sort_values("Nilai", ascending=not is_pct if metric_key == "mae" else True)
    figure = px.bar(
        df,
        x="Nilai",
        y="Model",
        orientation="h",
        text="Label",
        color="Status",
        color_discrete_map={"Terpilih": TEAL, "Kandidat": "#CBD5E1"},
    )
    maximum = max(float(df["Nilai"].max()), 1.0 if not is_pct else 0.1)
    figure.update_traces(textposition="outside", cliponaxis=False)
    figure.update_layout(
        xaxis_title=metric_label,
        yaxis_title=None,
        xaxis_range=[0, 1.12 if is_pct else maximum * 1.2],
        xaxis_tickformat=".0%" if is_pct else None,
    )
    return style_figure(figure, height=height, showlegend=True, xgrid=True, ygrid=False)


def water_tabular_distribution(frame: pd.DataFrame, column: str, *, height: int = 340) -> go.Figure:
    data = frame.dropna(subset=[column, "Potability"]).copy()
    data["Status"] = data["Potability"].map({0: "Tidak Layak (0)", 1: "Layak Minum (1)"})
    label = WATER_TABULAR_LABELS.get(column, column)
    figure = px.histogram(
        data,
        x=column,
        color="Status",
        barmode="overlay",
        nbins=30,
        opacity=0.62,
        histnorm="probability density",
        color_discrete_map={"Layak Minum (1)": TEAL, "Tidak Layak (0)": "#DC2626"},
        labels={column: label},
    )
    figure.update_layout(yaxis_title="Kepadatan (density)")
    return style_figure(figure, height=height, showlegend=True, ygrid=True)


def water_image_probs_chart(clean_prob: float, dirty_prob: float, *, height: int = 210) -> go.Figure:
    data = pd.DataFrame(
        {
            "Kelas": ["Kotor / Keruh (DIRTY)", "Jernih / Bersih (CLEAN)"],
            "Probabilitas": [dirty_prob, clean_prob],
            "Warna": ["#DC2626" if dirty_prob >= 0.5 else "#CBD5E1", TEAL if clean_prob > 0.5 else "#CBD5E1"],
        }
    )
    figure = go.Figure(
        go.Bar(
            x=data["Probabilitas"],
            y=data["Kelas"],
            orientation="h",
            marker_color=data["Warna"],
            text=[f"{v:.1%}" for v in data["Probabilitas"]],
            textposition="outside",
            cliponaxis=False,
        )
    )
    figure.update_layout(
        xaxis_title="Probabilitas Visual",
        yaxis_title=None,
        xaxis_range=[0, 1.16],
        xaxis_tickformat=".0%",
        showlegend=False,
    )
    return style_figure(figure, height=height, xgrid=True, ygrid=False)


def water_image_stats_chart(stats: dict[str, float], *, height: int = 260) -> go.Figure:
    mapping = {
        "brightness": "Kecerahan",
        "saturation": "Saturasi Warna",
        "yellowness": "Indeks Kuning",
        "blueRatio": "Rasio Biru",
        "sharpness": "Ketajaman Tepi",
    }
    rows = [
        {"Metrik": label, "Skor": float(stats.get(key, 0.0))}
        for key, label in mapping.items()
    ]
    df = pd.DataFrame(rows)
    figure = px.bar(
        df,
        x="Metrik",
        y="Skor",
        text=df["Skor"].map(lambda v: f"{v:.3f}"),
        color_discrete_sequence=["#0EA5E9"],
    )
    figure.update_traces(textposition="outside", cliponaxis=False)
    figure.update_layout(
        xaxis_title=None,
        yaxis_title="Nilai Statistik",
        showlegend=False,
    )
    return style_figure(figure, height=height, ygrid=True)
