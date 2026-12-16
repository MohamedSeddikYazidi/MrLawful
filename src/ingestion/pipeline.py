"""Ingest one code (both languages): PDF → pages (+OCR check) → articles → AR/FR alignment → index.

Re-running replaces the code's previous chunks in each language that has a PDF.
"""
from __future__ import annotations

import logging
from pathlib import Path

from src import config
from src.ingestion.aligner import align
from src.ingestion.indexer import LawIndex, save_processed
from src.ingestion.parser import parse_pdf, source_path
from src.ingestion.splitter import split_articles

logger = logging.getLogger(__name__)


def _per_lang(value, lang: str) -> str:
    """laws.json fields may be a string or {"ar": ..., "fr": ...}."""
    if isinstance(value, dict):
        return str(value.get(lang) or "")
    return str(value or "")


def ingest_code(code: str, index: LawIndex, raw_dir: Path = config.RAW_DIR,
                law_info: dict | None = None, rebuild_bm25: bool = True,
                processed_dir: Path = config.PROCESSED_DIR) -> dict:
    """Ingest data/raw/<code>/{ar,fr}.pdf and return a report for the summary."""
    law_info = law_info if law_info is not None else config.load_laws().get(code, {})
    report: dict = {"code": code, "langs": {}}
    articles: dict[str, list] = {}
    for lang in config.LANGS:
        pdf = source_path(Path(raw_dir), code, lang)
        if pdf is None:
            report["langs"][lang] = {"status": "missing_pdf"}
            continue
        parsed = parse_pdf(pdf, code, lang)
        split = split_articles(parsed.text, code, lang)
        articles[lang] = split.articles
        report["langs"][lang] = {
            "status": "ok" if split.articles else "no_articles", "pages": len(parsed.pages),
            "ocr_pages": parsed.ocr_pages, "articles": len(split.articles),
            "first": split.articles[0].article_no if split.articles else None,
            "last": split.articles[-1].article_no if split.articles else None,
            "duplicates": split.duplicates, "inferred": split.inferred}
        if parsed.ocr_pages:
            logger.warning("%s/%s: %d page(s) without text layer (OCR needed): %s", code, lang,
                           len(parsed.ocr_pages), parsed.ocr_pages)

    alignment = align(code, articles.get("ar", []), articles.get("fr", []))
    report["alignment"] = alignment.as_dict()

    for lang, arts in articles.items():
        if not arts:
            continue  # keep whatever was indexed before rather than wiping it with nothing
        save_processed(arts, code, lang, processed_dir)
        res = index.replace_code(code, lang, arts,
                                 version_date=_per_lang(law_info.get("version_date"), lang),
                                 source_url=_per_lang(law_info.get("source_url"), lang))
        report["langs"][lang].update(res)
        if rebuild_bm25:
            index.rebuild_bm25(lang)
    return report
