"""Arabic / Derja normalization for search (BM25 + embeddings). Never used for display.

normalize_arabic():
- NFKC folds Arabic presentation forms (common in PDF extraction) back to base letters,
  and Arabic-Indic digits become 0-9 (so "الفصل ١٤" matches "الفصل 14").
- Diacritics (tashkeel) and tatweel are removed.
- Alef variants أ إ آ ٱ → ا ; ى → ي ; ة → ه ; ؤ → و ; ئ → ي.
- Latin text is kept, lowercased.

The original text is always kept for display; documents and queries go through the
same function so they match.

Arabizi (Latin-script Derja, e.g. "9anoun", "5edma") is transliterated so it can match
Arabic-script text; this is a best-effort heuristic, not a full transliterator.
"""
from __future__ import annotations

import re
import unicodedata

# U+0610-U+061A (Quranic marks), U+064B-U+065F (harakat, shadda, sukun...), U+0670 (dagger alef),
# U+06D6-U+06ED (Quranic annotation signs).
DIACRITICS_RE = re.compile(r"[ؐ-ًؚ-ٰٟۖ-ۭ]")
TATWEEL = "ـ"
ARABIC_CHAR_RE = re.compile(r"[؀-ۿ]")
TOKEN_RE = re.compile(r"[\w؀-ۿ]+", re.UNICODE)

_ARABIC_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
_LETTER_MAP = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ٱ": "ا", "ى": "ي", "ة": "ه",
                             "ؤ": "و", "ئ": "ي"})

# Arabizi: digits standing for Arabic letters, then multi-letter, then single letters.
_ARABIZI_DIGITS = {"3": "ع", "5": "خ", "7": "ح", "9": "ق", "2": "ء", "8": "غ"}
_ARABIZI_MULTI = [("ch", "ش"), ("sh", "ش"), ("gh", "غ"), ("kh", "خ"), ("th", "ث"),
                  ("dh", "ذ"), ("ou", "و"), ("oo", "و"), ("ee", "ي")]
_ARABIZI_SINGLE = {"a": "ا", "b": "ب", "t": "ت", "j": "ج", "d": "د", "r": "ر", "z": "ز",
                   "s": "س", "f": "ف", "k": "ك", "l": "ل", "m": "م", "n": "ن", "h": "ه",
                   "w": "و", "y": "ي", "i": "ي", "u": "و", "o": "و", "e": "", "g": "ق",
                   "q": "ق", "v": "ف", "p": "ب", "c": "ك", "x": "كس"}


def normalize_arabic(text: str) -> str:
    """Search form of a text: see module docstring. Latin text is lowercased, not transliterated."""
    text = unicodedata.normalize("NFKC", text or "").translate(_ARABIC_DIGITS)
    text = DIACRITICS_RE.sub("", text).replace(TATWEEL, "")
    return text.translate(_LETTER_MAP).lower()


def normalize_for_search(text: str, lang: str) -> str:
    """Text fed to BM25 and to the embedder for a document in `lang` ("ar" or "fr").

    Arabic is normalized; French is only NFKC-folded (ligatures like "ﬁ") because the
    embedding model handles accents and case itself.
    """
    if lang == "ar":
        return normalize_arabic(text)
    return unicodedata.normalize("NFKC", text or "")


def looks_like_arabizi(word: str) -> bool:
    """A Latin token containing an Arabizi digit-letter (3, 5, 7, 9) mixed with letters."""
    return bool(re.search(r"[a-z]", word, re.I) and re.search(r"[3579]", word))


def arabizi_to_arabic(word: str) -> str:
    """Rough transliteration of one Arabizi word into Arabic script."""
    w = word.lower()
    for k, v in _ARABIZI_MULTI:
        w = w.replace(k, v)
    out = []
    for ch in w:
        if ch in _ARABIZI_DIGITS:
            out.append(_ARABIZI_DIGITS[ch])
        elif ch in _ARABIZI_SINGLE:
            out.append(_ARABIZI_SINGLE[ch])
        else:
            out.append(ch)
    return "".join(out)


def tokenize(text: str) -> list[str]:
    """Normalized tokens for BM25 (both languages); Arabizi words are also emitted in Arabic script."""
    tokens = []
    for tok in TOKEN_RE.findall(normalize_arabic(text)):
        tokens.append(tok)
        if looks_like_arabizi(tok):
            tokens.append(normalize_arabic(arabizi_to_arabic(tok)))
    # Strip the Arabic definite article so "الشغل" matches "شغل".
    return [t[2:] if t.startswith("ال") and len(t) > 4 else t for t in tokens]


def is_mostly_arabic(text: str) -> bool:
    """True when Arabic letters outnumber Latin letters."""
    ar = len(ARABIC_CHAR_RE.findall(text))
    lat = len(re.findall(r"[a-zA-Z]", text))
    return ar > lat
