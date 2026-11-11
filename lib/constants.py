"""Konstanta bersama untuk dashboard dan chart."""

from __future__ import annotations

LABELS = [
    "harga_produk",
    "pemesanan",
    "jam_operasional",
    "keluhan",
    "informasi_umum",
    "lainnya",
]

LABEL_ID = {
    "harga_produk": "Harga Produk",
    "pemesanan": "Pemesanan",
    "jam_operasional": "Jam Operasional",
    "keluhan": "Keluhan",
    "informasi_umum": "Informasi Umum",
    "lainnya": "Lainnya",
}

LABEL_COLORS = {
    "Harga Produk": "#0F766E",
    "Pemesanan": "#0EA5E9",
    "Jam Operasional": "#F59E0B",
    "Keluhan": "#EF4444",
    "Informasi Umum": "#8B5CF6",
    "Lainnya": "#64748B",
}

MODEL_NAMES = {
    "tfidf_word12_logreg": "TF-IDF word (1–2) + Logistic Regression",
    "tfidf_char35_logreg": "TF-IDF char (3–5) + Logistic Regression",
    "tfidf_word12_nb": "TF-IDF word (1–2) + Naive Bayes",
    "tfidf_word12_logreg_calibrated": "TF-IDF word (1–2) + LogReg (calibrated)",
    "tfidf_word12_svc": "TF-IDF word (1–2) + Linear SVC",
}

TEAL = "#0F766E"
AMBER = "#D97706"
RED = "#DC2626"
SLATE = "#334155"
MUTED = "#64748B"
GRID = "#E2E8F0"
