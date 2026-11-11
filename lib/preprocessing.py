"""Preprocessing teks yang identik dengan pipeline training.

Disalin dari `services/message-classifier/src/preprocessing.py` (model
v0.1.0). Jangan ubah aturan di sini tanpa melatih ulang model: normalisasi
harus sama persis antara training dan serving.
"""

from __future__ import annotations

import re
import unicodedata

SLANG_MAP = {
    "brp": "berapa",
    "brapa": "berapa",
    "berapaan": "berapa",
    "hrga": "harga",
    "hrg": "harga",
    "gln": "galon",
    "glon": "galon",
    "duit": "uang",
    "rupiah": "rupiah",
    "tdk": "tidak",
    "ga": "tidak",
    "gak": "tidak",
    "gk": "tidak",
    "tdi": "tadi",
    "dr": "dari",
    "dgn": "dengan",
    "yg": "yang",
    "utk": "untuk",
    "buat": "untuk",
    "kalo": "kalau",
    "kl": "kalau",
    "mo": "mau",
    "mau": "mau",
    "pesen": "pesan",
    "pesanku": "pesan saya",
    "pesenanku": "pesanan saya",
    "jgn": "jangan",
    "bgt": "banget",
    "banget": "sekali",
    "bener": "benar",
    "bs": "bisa",
    "bsa": "bisa",
    "sy": "saya",
    "aq": "aku",
    "trims": "terima kasih",
    "makasih": "terima kasih",
    "mksh": "terima kasih",
    "thx": "terima kasih",
    "thanks": "terima kasih",
    "hp": "telepon",
    "no": "nomor",
    "tlg": "tolong",
    "tlng": "tolong",
    "wa": "whatsapp",
    "jm": "jam",
}

_URL_RE = re.compile(r"https?://\S+|www\.\S+")
_MENTION_RE = re.compile(r"[@#]\w+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_WHITESPACE_RE = re.compile(r"\s+")
_NUMBER_RE = re.compile(r"\b\d+\b")


def normalize_text(text: str) -> str:
    """Casefold, buang URL/non-alfanumerik, dan seragamkan singkatan.

    Angka yang berdiri sendiri diganti token ``<angka>`` agar model tidak
    menghafal kuantitas spesifik (misal "2 galon" vs "20 galon").
    """

    if text is None:
        return ""

    value = unicodedata.normalize("NFKD", str(text))
    value = value.encode("ascii", "ignore").decode("ascii")

    value = value.lower()
    value = _URL_RE.sub(" ", value)
    value = _MENTION_RE.sub(" ", value)
    value = _NON_ALNUM_RE.sub(" ", value)
    value = _WHITESPACE_RE.sub(" ", value).strip()

    tokens = []
    for token in value.split(" "):
        if not token:
            continue
        if _NUMBER_RE.fullmatch(token):
            tokens.append("<angka>")
            continue
        tokens.append(SLANG_MAP.get(token, token))

    normalized = " ".join(tokens)
    return _WHITESPACE_RE.sub(" ", normalized).strip()
