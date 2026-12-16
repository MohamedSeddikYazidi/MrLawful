"""PDF → text with PyMuPDF: page-level text-layer check (OCR detection) and reversed-Arabic fix.

Expected layout: data/raw/<code>/<lang>.pdf with lang in {"ar", "fr"}.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from src import config

ARTICLE_AR = "الفصل"
ARTICLE_AR_REVERSED = ARTICLE_AR[::-1]
MIN_CHARS_PER_PAGE = 20  # below this (non-space chars), a page has no usable text layer


@dataclass
class PageText:
    number: int              # 1-based page number
    text: str
    has_text_layer: bool
    n_images: int = 0


@dataclass
class ParsedPDF:
    code: str
    lang: str
    path: Path
    pages: list[PageText] = field(default_factory=list)

    @property
    def ocr_pages(self) -> list[int]:
        """Pages with no text layer (scanned): their content is missing until OCR is done."""
        return [p.number for p in self.pages if not p.has_text_layer]

    @property
    def text(self) -> str:
        """Cleaned text of all pages that have a text layer, with reversed Arabic fixed."""
        raw = "\n".join(p.text for p in self.pages if p.has_text_layer)
        return clean_text(fix_lam_alef(fix_reversed_arabic(raw)))


SOURCE_SUFFIXES = (".pdf", ".txt")  # .txt: text taken from an HTML source (see scripts/fetch_sources.py)


def source_path(raw_dir: Path, code: str, lang: str) -> Path | None:
    """data/raw/<code>/<lang>.pdf, else <lang>.txt, else None."""
    for suffix in SOURCE_SUFFIXES:
        p = Path(raw_dir) / code / f"{lang}{suffix}"
        if p.is_file():
            return p
    return None


def discover_sources(raw_dir: Path = config.RAW_DIR) -> dict[str, dict[str, Path]]:
    """{code: {lang: path}} for every data/raw/<code>/<lang>.pdf (or .txt) found."""
    found: dict[str, dict[str, Path]] = {}
    for code_dir in sorted(p for p in Path(raw_dir).glob("*") if p.is_dir()):
        for lang in config.LANGS:
            if (p := source_path(Path(raw_dir), code_dir.name, lang)) is not None:
                found.setdefault(code_dir.name, {})[lang] = p
    return found


def parse_pdf(path: Path, code: str = "", lang: str = "",
              min_chars: int = MIN_CHARS_PER_PAGE) -> ParsedPDF:
    """Extract every page; flag pages whose text layer is empty or nearly empty."""
    import pymupdf  # PyMuPDF

    path = Path(path)
    out = ParsedPDF(code or path.parent.name, lang or path.stem.lower(), path)
    if path.suffix.lower() == ".txt":   # plain-text source: one "page", always has text
        text = unicodedata.normalize("NFKC", path.read_text(encoding="utf-8"))
        out.pages.append(PageText(1, text, bool(text.strip()), 0))
        return out
    with pymupdf.open(path) as doc:
        for i, page in enumerate(doc, start=1):
            text = unicodedata.normalize("NFKC", page.get_text("text"))
            has_layer = len(re.sub(r"\s+", "", text)) >= min_chars
            out.pages.append(PageText(i, text, has_layer, len(page.get_images())))
    return out


def extract_text(pdf_path: Path) -> str:
    """Full cleaned text of a PDF (pages without a text layer are skipped)."""
    return parse_pdf(pdf_path).text


def fix_reversed_arabic(text: str) -> str:
    """Some Arabic PDFs extract in visual (reversed) order: detect it and reverse each line.

    The heuristic counts "الفصل" vs its mirror image; legal texts use the word on every article.
    """
    if text.count(ARTICLE_AR_REVERSED) > text.count(ARTICLE_AR):
        return "\n".join(_reverse_line(line) for line in text.splitlines())
    return text


_SWAPPED_LAM_RE = re.compile(r"ا([أإآ])ل")


def fix_lam_alef(text: str, min_hits: int = 5) -> str:
    """Repair PDFs whose lam-alef ligature extracts with the letters swapped.

    Seen in legislation-securite.tn PDFs: "األمن" for "الأمن", standalone "ال" for "لا",
    "إال" for "إلا". Applied only when the glitch is frequent ("األ" never occurs in correct
    Arabic). Mid-word cases ("سالم" for "سلام") are ambiguous and left as is.
    """
    if len(_SWAPPED_LAM_RE.findall(text)) < min_hits:
        return text
    text = _SWAPPED_LAM_RE.sub(r"ال\1", text)
    # lam-meem ligature, word-initial only ("املعطيات" -> "المعطيات"; "عامل" is left alone)
    text = re.sub(r"(?<![\w؀-ۿ])([وبف]?)امل", r"\1الم", text)   # not ك/ل: "كامل" is a word
    text = re.sub(r"(?<![\w؀-ۿ])([إأ]?)ال(?![\w؀-ۿ])", r"\1لا", text)  # "ال" / "إال" / "أال"
    return text


def _reverse_line(line: str) -> str:
    """Reverse an Arabic line but keep runs of digits / Latin in reading order."""
    rev = line[::-1]
    return re.sub(r"[0-9A-Za-z][0-9A-Za-z.,/\-]*", lambda m: m.group(0)[::-1], rev)


def clean_text(text: str) -> str:
    """Drop page numbers and empty lines, collapse inner whitespace."""
    lines = []
    for line in text.splitlines():
        s = line.strip()
        if not s:
            continue
        if re.fullmatch(r"(page\s*)?[-–]?\s*\d{1,4}(\s*/\s*\d{1,4})?\s*[-–]?", s, re.I):
            # a number right after a bare "الفصل" / "Article" is the article number, not a page number
            if lines and re.fullmatch(r"\d{1,4}", s) and lines[-1] in (ARTICLE_AR, "Article", "ARTICLE"):
                lines[-1] = f"{lines[-1]} {s}"
            continue
        lines.append(re.sub(r"[ \t]+", " ", s))
    return "\n".join(lines)
