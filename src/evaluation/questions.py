"""Evaluation question set: schema, article catalog, validation, load/save.

data/evaluation/questions.json = {"_schema": ..., "questions": [item, ...]} where each item is
    {"id": "q001", "question": "...", "language": "fr" | "ar" | "derja",
     "type": "simple" | "cross_lingual" | "version_change" | "multi_article" | "not_in_corpus",
     "relevant_articles": ["code_travail:14", ...], "verified": true}

"verified" is extra to the five core fields: run_eval only scores verified items, and questions
written by hand in scripts/question_editor.py are saved as verified. Article ids must exist in
data/processed/<law>.<lang>.json (i.e. the law must be ingested).

python -m src.evaluation.questions validate      # check the whole file, exit 1 on errors
"""
from __future__ import annotations

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path

from src import config

LANGUAGES = ("fr", "ar", "derja")
TYPES = {
    "simple": "one article answers it, question in the article's own language (or Derja)",
    "cross_lingual": "question in one language, answer read from the other version (e.g. FR question, AR text)",
    "version_change": "touches a text that changed (e.g. constitution 2014 vs 2022): cite both versions",
    "multi_article": "the answer needs two or more articles",
    "not_in_corpus": "no article answers it; the system should say so (relevant_articles = [])",
}
SCHEMA_NOTE = ("id, question, language (fr | ar | derja), type (simple | cross_lingual | version_change | "
               "multi_article | not_in_corpus), relevant_articles: [\"law_id:article_no\"], verified. "
               "Only verified=true items are scored. Write with: streamlit run scripts/question_editor.py")


def article_catalog(processed_dir: Path = config.PROCESSED_DIR) -> dict[str, dict]:
    """{article_id: {"law", "article_no", "chapter", "ar", "fr"}} from every ingested code/lang file."""
    cat: dict[str, dict] = {}
    for path in sorted(Path(processed_dir).glob("*.json")):
        m = re.fullmatch(r"(.+)\.(ar|fr)", path.stem)
        if not m:
            continue
        law, lang = m.groups()
        for a in json.loads(path.read_text(encoding="utf-8")):
            entry = cat.setdefault(a["article_id"], {"law": law, "article_no": a["article_no"],
                                                     "chapter": a.get("chapter", ""), "ar": "", "fr": ""})
            entry[lang] = a["text"]
    return cat


def law_of(article_id: str) -> str:
    return article_id.split(":", 1)[0]


def load(path: Path = config.QUESTIONS_PATH) -> list[dict]:
    if not Path(path).is_file():
        return []
    return json.loads(Path(path).read_text(encoding="utf-8")).get("questions", [])


def save(questions: list[dict], path: Path = config.QUESTIONS_PATH) -> None:
    """Write atomically (temp file + replace) so a crash never leaves a half-written file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = "{\n \"_schema\": " + json.dumps(SCHEMA_NOTE, ensure_ascii=False) + ",\n \"questions\": [\n"
    body += ",\n".join("  " + json.dumps(q, ensure_ascii=False) for q in questions)
    body += "\n ]\n}\n"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(body, encoding="utf-8")
    os.replace(tmp, path)


def next_id(questions: list[dict]) -> str:
    nums = [int(m.group(1)) for q in questions if (m := re.fullmatch(r"q(\d+)", q.get("id", "")))]
    return f"q{max(nums, default=0) + 1:03d}"


def validate_question(q: dict, catalog: dict[str, dict], other_ids: set[str] = frozenset()) -> list[str]:
    """Return a list of problems (empty = valid). `other_ids` = ids of the other questions."""
    errs = []
    qid = str(q.get("id", "")).strip()
    if not qid:
        errs.append("id is empty")
    elif qid in other_ids:
        errs.append(f"duplicate id {qid}")
    if not str(q.get("question", "")).strip():
        errs.append("question is empty")
    if q.get("language") not in LANGUAGES:
        errs.append(f"language must be one of {LANGUAGES}, got {q.get('language')!r}")
    qtype = q.get("type")
    if qtype not in TYPES:
        errs.append(f"type must be one of {tuple(TYPES)}, got {qtype!r}")

    arts = q.get("relevant_articles")
    if not isinstance(arts, list) or not all(isinstance(a, str) for a in arts):
        return errs + ["relevant_articles must be a list of strings"]
    if len(set(arts)) != len(arts):
        errs.append("relevant_articles has duplicates")
    ingested = {e["law"] for e in catalog.values()}
    for a in arts:
        if a not in catalog:
            why = "law not ingested yet" if law_of(a) not in ingested else "no such article"
            errs.append(f"unknown article_id {a!r} ({why})")

    if qtype == "not_in_corpus" and arts:
        errs.append("not_in_corpus questions must have no relevant_articles")
    elif qtype in TYPES and qtype != "not_in_corpus" and not arts:
        errs.append(f"{qtype} question needs at least one relevant article")
    if qtype == "multi_article" and len(set(arts)) < 2:
        errs.append("multi_article needs at least 2 relevant articles")
    if qtype == "version_change" and len({law_of(a) for a in arts}) < 2:
        errs.append("version_change needs articles from at least 2 texts (e.g. constitution_2014 and constitution_2022)")
    return errs


def validate_all(questions: list[dict], catalog: dict[str, dict]) -> dict[str, list[str]]:
    """{question id: problems} for every invalid question (duplicate ids reported on each copy)."""
    counts = Counter(q.get("id") for q in questions)
    out = {}
    for i, q in enumerate(questions):
        others = {qid for qid, n in counts.items() if n > 1 or qid != q.get("id")}
        errs = validate_question(q, catalog, others)
        if errs:
            out[q.get("id") or f"#{i}"] = errs
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] != ["validate"]:
        sys.exit("usage: python -m src.evaluation.questions validate")
    qs, cat = load(), article_catalog()
    problems = validate_all(qs, cat)
    for qid, errs in problems.items():
        for e in errs:
            print(f"{qid}: {e}")
    by = Counter((q.get("language"), q.get("type")) for q in qs)
    print(f"\n{len(qs)} questions, {len(problems)} invalid, {sum(bool(q.get('verified')) for q in qs)} verified, "
          f"{len(cat)} articles in catalog")
    for (lang, t), n in sorted(by.items(), key=str):
        print(f"  {lang:<6} {t:<15} {n}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
