"""Text normalization shared by ingestion and search.

Why: Arabic is written with optional diacritics and several spellings of the same letter
(أ/إ/ا, ى/ي, ة/ه). A keyword search (BM25) only matches identical tokens, so documents and
queries must go through the same normalization. The original text is always kept for display.
"""
from __future__ import annotations

import re
import unicodedata

DIACRITICS_RE = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TOKEN_RE = re.compile(r"[\w؀-ۿ]+", re.UNICODE)
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
                          "ؤ": "و", "ئ": "ي", "ـ": ""})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")


def clean(text: str) -> str:
    """Display-safe cleanup: fold PDF ligatures/presentation forms (NFKC), join hyphenated
    line breaks, collapse whitespace."""
    text = unicodedata.normalize("NFKC", text or "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    return re.sub(r"\s+", " ", text).strip()


def normalize(text: str) -> str:
    """Search form: no diacritics, one spelling per Arabic letter, Western digits, lowercase."""
    text = DIACRITICS_RE.sub("", clean(text)).translate(_LETTERS).translate(_DIGITS)
    return text.lower()


def tokenize(text: str) -> list[str]:
    """Words of the normalized text (used by BM25)."""
    return TOKEN_RE.findall(normalize(text))
