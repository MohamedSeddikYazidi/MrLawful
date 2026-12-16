"""Ingest every code found in data/raw/<code>/<lang>.pdf and print a summary.

Summary: articles per code and language, AR/FR alignment rate (with missing articles),
pages needing OCR. The full report is also written to data/processed/ingest_summary.json.

Usage:  python scripts/ingest_all.py [--code code_travail] [--show-missing 20]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config  # noqa: E402
from src.ingestion.indexer import LawIndex  # noqa: E402
from src.ingestion.parser import discover_sources  # noqa: E402
from src.ingestion.pipeline import ingest_code  # noqa: E402


def _pages(pages: list[int]) -> str:
    """Compact page list: [1,2,3,7] -> "1-3,7"."""
    out, start = [], None
    for i, p in enumerate(pages):
        if start is None:
            start = p
        if i + 1 == len(pages) or pages[i + 1] != p + 1:
            out.append(str(start) if start == p else f"{start}-{p}")
            start = None
    return ",".join(out)


def print_summary(reports: list[dict], show_missing: int) -> None:
    print("\n===== INGESTION SUMMARY =====")
    print(f"{'code':<24}{'lang':<6}{'pages':>6}{'articles':>10}{'first':>8}{'last':>10}"
          f"{'dupl.':>7}  OCR pages")
    for r in reports:
        for lang in config.LANGS:
            s = r["langs"].get(lang, {})
            if s.get("status") == "missing_pdf":
                print(f"{r['code']:<24}{lang:<6}{'-- no PDF --':>24}")
                continue
            ocr = s.get("ocr_pages", [])
            print(f"{r['code']:<24}{lang:<6}{s.get('pages', 0):>6}{s.get('articles', 0):>10}"
                  f"{str(s.get('first')):>8}{str(s.get('last')):>10}{len(s.get('duplicates', [])):>7}"
                  f"  {_pages(ocr) if ocr else '-'}")

    print("\n----- AR/FR alignment -----")
    total_matched = total_all = 0
    for r in reports:
        a = r["alignment"]
        n_all = a["matched"] + len(a["missing_in_ar"]) + len(a["missing_in_fr"])
        total_matched, total_all = total_matched + a["matched"], total_all + n_all
        print(f"{r['code']:<24} {a['rate']:6.1%}  matched {a['matched']}/{n_all}")
        for side in ("missing_in_ar", "missing_in_fr"):
            if a[side]:
                more = f" (+{len(a[side]) - show_missing} more)" if len(a[side]) > show_missing else ""
                print(f"{'':<26}{side}: {', '.join(a[side][:show_missing])}{more}")
    if total_all:
        print(f"{'ALL':<24} {total_matched / total_all:6.1%}  matched {total_matched}/{total_all}")

    ocr_files = [(r["code"], lang, s["ocr_pages"]) for r in reports
                 for lang, s in r["langs"].items() if s.get("ocr_pages")]
    print("\n----- Pages needing OCR -----")
    if not ocr_files:
        print("none")
    for code, lang, pages in ocr_files:
        print(f"{code}/{lang}.pdf: {len(pages)} page(s): {_pages(pages)}")
    missing_meta = [r["code"] for r in reports if not r.get("has_source_meta")]
    if missing_meta:
        print(f"\nNote: version_date/source_url not set in data/laws.json for: {', '.join(missing_meta)}")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--code", action="append", help="only this code (repeatable)")
    p.add_argument("--raw-dir", type=Path, default=config.RAW_DIR)
    p.add_argument("--show-missing", type=int, default=20, help="missing article numbers to list")
    args = p.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")

    sources = discover_sources(args.raw_dir)
    codes = args.code or sorted(sources)
    if not codes:
        sys.exit(f"No PDFs found under {args.raw_dir}/<code>/<ar|fr>.pdf")
    laws = config.load_laws()
    index = LawIndex()
    reports = []
    for code in codes:
        if code not in sources:
            print(f"{code}: no PDF under {args.raw_dir / code}")
            continue
        info = laws.get(code, {})
        report = ingest_code(code, index, args.raw_dir, law_info=info, rebuild_bm25=False)
        report["has_source_meta"] = bool(info.get("version_date") and info.get("source_url"))
        reports.append(report)
        print(f"{code}: " + ", ".join(f"{lang}={s.get('articles', s['status'])}"
                                     for lang, s in report["langs"].items()))
    for lang in config.LANGS:
        index.rebuild_bm25(lang)

    print_summary(reports, args.show_missing)
    print("\nchunks in index: " + ", ".join(f"{lang}={index.count(lang)}" for lang in config.LANGS))
    out = config.PROCESSED_DIR / "ingest_summary.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(reports, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"report: {out}")


if __name__ == "__main__":
    main()
