"""Evaluation: article-level Recall@1, Recall@5, MRR per mode, plus "not found" abstention.

python -m src.evaluation.run_eval                          # → results/baseline.md + .json
python -m src.evaluation.run_eval --run_name no_expansion --no-expand
python -m src.evaluation.run_eval --no-abstention          # retrieval only, no LLM calls
  fine-tuned model: re-ingest into its own store, then evaluate against it
  set EMBEDDING_MODEL=models/tn-law-e5-finetuned & set CHROMA_DIR=data/chroma_ft
  python scripts/ingest_all.py && python -m src.evaluation.run_eval --run_name finetuned

Retrieval (questions with relevant_articles): every mode in vector / bm25 / hybrid is scored
overall, per language (fr / ar / derja), per question type and per law. A retrieved result counts
as a gold article if any of its merged AR/FR ids is gold (the two versions can be numbered
differently), so "article-level" means one hit per article, whatever its language.

Abstention (not_in_corpus questions): the full RAG answer (hybrid retrieval + LLM) is generated and
counted correct when it says "not found" (answer_question(...)["found"] is False). Needs an LLM key.

Only questions with "verified": true are used (--include-unverified while drafting).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

from src import config
from src.evaluation.metrics import mean, recall_at_k, reciprocal_rank
from src.retrieval.hybrid import MODES, ArticleResult, HybridRetriever

KS = (1, 5)
METRICS = [f"Recall@{k}" for k in KS] + ["MRR"]
GROUPS = ("language", "type", "law")
MODE_ORDER = ("vector", "bm25", "hybrid")


def load_questions(include_unverified: bool = False) -> tuple[list[dict], list[dict]]:
    """(retrieval questions with gold articles, not_in_corpus questions), verified only by default."""
    qs = json.loads(config.QUESTIONS_PATH.read_text(encoding="utf-8"))["questions"]
    qs = [q for q in qs if include_unverified or q.get("verified")]
    scored = [q for q in qs if q.get("type") != "not_in_corpus" and q.get("relevant_articles")]
    nic = [q for q in qs if q.get("type") == "not_in_corpus"]
    return scored, nic


def article_ranking(results: list[ArticleResult], gold: set[str]) -> list[str]:
    """One id per retrieved article: the gold id if the article (AR or FR version) is gold."""
    return [next((a for a in sorted(r.article_ids) if a in gold), r.article_id) for r in results]


def summarize(rows: list[dict]) -> dict:
    s = {m: round(mean(r[m] for r in rows), 3) for m in METRICS}
    s["n"] = len(rows)
    return s


def evaluate(retriever: HybridRetriever, questions: list[dict], mode: str) -> dict:
    """Overall metrics plus breakdowns by language, question type and law, and per-question rows."""
    rows = []
    for q in questions:
        gold = set(q["relevant_articles"])
        ranked = article_ranking(retriever.search(q["question"], top_k=max(KS), mode=mode), gold)
        row = {"id": q["id"], "language": q.get("language", "?"), "type": q.get("type", "?"),
               "law": sorted(gold)[0].split(":")[0], "top5": ranked[:5]}
        row.update({f"Recall@{k}": recall_at_k(ranked, gold, k) for k in KS})
        row["MRR"] = reciprocal_rank(ranked, gold)
        rows.append(row)
    by: dict[str, dict[str, list]] = {g: defaultdict(list) for g in GROUPS}
    for r in rows:
        for g in GROUPS:
            by[g][r[g]].append(r)
    out = {"overall": summarize(rows)}
    out.update({f"by_{g}": {k: summarize(v) for k, v in sorted(by[g].items())} for g in GROUPS})
    out["rows"] = rows
    return out


def evaluate_abstention(retriever: HybridRetriever, questions: list[dict]) -> dict:
    """How often the RAG answer correctly says "not found" on not_in_corpus questions."""
    from src.rag.answer import answer_question

    rows = []
    for q in questions:
        row = {"id": q["id"], "language": q.get("language", "?"), "question": q["question"]}
        try:
            res = answer_question(q["question"], retriever)
            row.update(correct=not res["found"], citations=res["citations"],
                       answer=res["answer"][:300])
        except Exception as exc:  # noqa: BLE001 - missing key, network, rate limit: report, don't crash
            row.update(correct=None, error=f"{type(exc).__name__}: {exc}"[:300])
        rows.append(row)

    def rate(rs: list[dict]) -> dict:
        done = [r for r in rs if r["correct"] is not None]
        return {"not_found_rate": round(mean(float(r["correct"]) for r in done), 3) if done else None,
                "n": len(done), "errors": len(rs) - len(done)}

    by_lang: dict[str, list] = defaultdict(list)
    for r in rows:
        by_lang[r["language"]].append(r)
    return {"overall": rate(rows), "by_language": {k: rate(v) for k, v in sorted(by_lang.items())},
            "rows": rows}


def _table(header: str, items: list[tuple[str, dict]], cols: list[str]) -> list[str]:
    lines = [f"| {header} | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, s in items:
        lines.append(f"| {name} | " + " | ".join("–" if s.get(c) is None else str(s[c]) for c in cols) + " |")
    return lines


def to_markdown(run_name: str, results: dict[str, dict], abstention: dict | None,
                n_questions: int, expand: bool, translit: bool = True) -> str:
    cols = METRICS + ["n"]
    modes = [m for m in MODE_ORDER if m in results]
    lines = [f"# Evaluation: {run_name}", "",
             f"- Embedding model: `{config.EMBEDDING_MODEL}`, store `{config.CHROMA_DIR.name}`",
             f"- Derja query expansion: {'on' if expand else 'off'}; Arabizi transliteration: "
             f"{'on' if translit else 'off'}",
             f"- {n_questions} retrieval questions; article-level metrics (AR and FR versions of an "
             "article count as one article)", "",
             "## Retrieval, overall", ""]
    lines += _table("Mode", [(m, results[m]["overall"]) for m in modes], cols)
    for group, title in (("by_language", "language"), ("by_type", "question type"), ("by_law", "law")):
        lines += ["", f"## Retrieval by {title}", ""]
        keys = sorted({k for m in modes for k in results[m][group]})
        head = "| Group | " + " | ".join(f"{m} {c}" for m in modes for c in METRICS) + " | n |"
        lines += [head, "|---|" + "---:|" * (len(modes) * len(METRICS) + 1)]
        for k in keys:
            cells = [str(results[m][group].get(k, {}).get(c, "–")) for m in modes for c in METRICS]
            n = next((results[m][group][k]["n"] for m in modes if k in results[m][group]), 0)
            lines.append(f"| {k} | " + " | ".join(cells) + f" | {n} |")

    lines += ["", "## not_in_corpus: RAG answer says \"not found\"", ""]
    if abstention is None:
        lines.append("Skipped (--no-abstention).")
    elif not abstention["rows"]:
        lines.append("No verified not_in_corpus questions.")
    else:
        lines.append("Full pipeline (hybrid retrieval + LLM). Correct = the answer is the localized "
                     "\"not found\" message.")
        lines.append("")
        acols = ["not_found_rate", "n", "errors"]
        lines += _table("Group", [("overall", abstention["overall"])]
                        + list(abstention["by_language"].items()), acols)
        bad = [r for r in abstention["rows"] if r["correct"] is not True]
        if bad:
            lines += ["", "Failures:", ""]
            for r in bad:
                what = r.get("error") or f"answered, citing {', '.join(r['citations']) or 'nothing'}"
                lines.append(f"- `{r['id']}` ({r['language']}) {r['question']}: {what}")
    return "\n".join(lines) + "\n"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser()
    p.add_argument("--run_name", default="baseline")
    p.add_argument("--modes", nargs="+", default=list(MODE_ORDER), choices=MODES)
    p.add_argument("--no-expand", action="store_true", help="disable Derja query expansion")
    p.add_argument("--no-translit", action="store_true", help="disable Arabizi -> Arabic transliteration")
    p.add_argument("--no-abstention", action="store_true", help="skip the not_in_corpus LLM run")
    p.add_argument("--include-unverified", action="store_true")
    args = p.parse_args()

    scored, nic = load_questions(args.include_unverified)
    if not scored and not nic:
        sys.exit("No verified questions: review data/evaluation/questions.json first "
                 "(or pass --include-unverified).")
    from src.ingestion.indexer import LawIndex

    index = LawIndex()
    if not any(index.collections[lg].count() for lg in config.LANGS):
        sys.exit(f"The index in {config.CHROMA_DIR} is empty: run scripts/ingest_all.py first.")
    print(f"embedding model: {config.EMBEDDING_MODEL}  store: {config.CHROMA_DIR}")
    retriever = HybridRetriever(index, expand=not args.no_expand, transliterate=not args.no_translit)
    results = {m: evaluate(retriever, scored, m) for m in args.modes} if scored else {}
    abstention = None if args.no_abstention else evaluate_abstention(retriever, nic)

    config.RESULTS_DIR.mkdir(exist_ok=True)
    md = to_markdown(args.run_name, results, abstention, len(scored), not args.no_expand,
                     not args.no_translit)
    (config.RESULTS_DIR / f"{args.run_name}.md").write_text(md, encoding="utf-8")
    (config.RESULTS_DIR / f"{args.run_name}.json").write_text(
        json.dumps({"retrieval": results, "abstention": abstention}, ensure_ascii=False, indent=1),
        encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
