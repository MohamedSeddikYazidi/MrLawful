"""Retrieval evaluation on the gold set: Hit@k, Recall@k and MRR for each retrieval setup.

    python -m src.eval_retrieval           # needs data/index/base and data/index/finetuned

Runs on Kaggle together with training (GPU). Writes results/retrieval.json and results/retrieval.md.
Metrics are computed on ARTICLES (the AR and FR versions of an article count as the same hit):
- Hit@k:    1 if at least one gold article is in the top k
- Recall@k: share of the gold articles found in the top k (some questions need 2 articles)
- MRR:      1 / rank of the first gold article (0 if not in the top 10)
"""
from __future__ import annotations

import argparse
import json
import logging
from statistics import mean

from src import config
from src.generate import rewrite_query
from src.retrieval import Retriever, rerank, unique_articles

KS = (1, 3, 5, 10)
SETUPS = [  # (name, index, mode, rerank, query rewrite)
    ("BM25 only", "base", "bm25", False, False),
    ("dense (base e5)", "base", "dense", False, False),
    ("dense (fine-tuned e5)", "finetuned", "dense", False, False),
    ("hybrid (base)", "base", "hybrid", False, False),
    ("hybrid + rerank (base)", "base", "hybrid", True, False),
    ("hybrid + fine-tuned + rerank", "finetuned", "hybrid", True, False),
    ("full pipeline: + query rewrite", "finetuned", "hybrid", True, True),
]


def load_gold() -> list[dict]:
    """The gold questions (test split only), see src/build_gold.py."""
    return json.loads(config.path("gold").read_text(encoding="utf-8"))


def hit_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    return float(any(a in gold for a in ranked[:k]))


def recall_at_k(ranked: list[str], gold: list[str], k: int) -> float:
    return len(set(ranked[:k]) & set(gold)) / len(gold)


def mrr(ranked: list[str], gold: list[str], k: int = 10) -> float:
    return next((1 / r for r, a in enumerate(ranked[:k], start=1) if a in gold), 0.0)


def scores(ranked: list[str], gold: list[str]) -> dict[str, float]:
    """All metrics for one question."""
    out = {f"hit@{k}": hit_at_k(ranked, gold, k) for k in KS}
    out |= {f"recall@{k}": recall_at_k(ranked, gold, k) for k in (5, 10)}
    return out | {"mrr": mrr(ranked, gold)}


def ranked_articles(retriever: Retriever, query: str, mode: str, use_rerank: bool) -> tuple[list[str], float]:
    """Article ids, best first, and the top cross-encoder score (nan without reranking)."""
    chunks = retriever.search(query, mode, n=40)
    if use_rerank:
        chunks = rerank(query, chunks)
    top = chunks[0].get("rerank_score", float("nan")) if chunks else float("nan")
    return [c["article_id"] for c in unique_articles(chunks)], top


def can_rewrite(questions: list[dict]) -> bool:
    """Query rewrite needs an API key, or every rewrite already in the LLM cache (e.g. on Kaggle)."""
    try:
        for q in questions:
            rewrite_query(q["question"], [])
        return True
    except RuntimeError:
        return False


def evaluate(gold: list[dict]) -> dict:
    """Run every setup whose index exists; return {setup: {overall, by_language}}."""
    index_dir = config.path("index_dir")
    retrievers = {w: Retriever(index_dir / w) for w in ("base", "finetuned") if (index_dir / w).exists()}
    in_corpus = [q for q in gold if q["gold_articles"]]
    results = {}
    for name, which, mode, use_rerank, use_rewrite in SETUPS:
        if which not in retrievers or (use_rewrite and not can_rewrite(in_corpus)):
            logging.warning("skipping %s (index or LLM rewrite unavailable)", name)
            continue
        per_q, top_scores = [], []
        for q in gold:
            query = q["question"]
            if use_rewrite:
                query = f"{query}\n{rewrite_query(query, [])}"
            ranked, top = ranked_articles(retrievers[which], query, mode, use_rerank)
            top_scores.append({"id": q["id"], "in_corpus": bool(q["gold_articles"]), "top_rerank": top})
            if q["gold_articles"]:
                per_q.append({"language": q["language"], **scores(ranked, q["gold_articles"])})
        results[name] = {"overall": _average(per_q),
                         "by_language": {lg: _average([r for r in per_q if r["language"] == lg])
                                         for lg in sorted({r["language"] for r in per_q})},
                         "top_rerank_scores": top_scores if use_rerank else []}
        print(f"{name:34s} " + "  ".join(f"{k}={v:.3f}" for k, v in results[name]["overall"].items()))
    return results


def _average(rows: list[dict]) -> dict[str, float]:
    keys = [k for k in rows[0] if k != "language"] if rows else []
    return {k: round(mean(r[k] for r in rows), 3) for k in keys} | {"n": len(rows)}


def to_markdown(results: dict) -> str:
    cols = ["hit@1", "hit@5", "recall@5", "recall@10", "mrr"]
    lines = ["| setup | " + " | ".join(cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, r in results.items():
        lines.append(f"| {name} | " + " | ".join(f"{r['overall'][c]:.3f}" for c in cols) + " |")
    return "\n".join(lines) + f"\n\nn = {next(iter(results.values()))['overall']['n']} questions\n"


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.WARNING)
    results = evaluate(load_gold())
    out = config.path("results")
    config.write_json(out / "retrieval.json", results)
    (out / "retrieval.md").write_text(to_markdown(results), encoding="utf-8")


if __name__ == "__main__":
    main()
