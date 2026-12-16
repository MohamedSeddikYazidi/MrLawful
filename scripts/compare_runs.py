"""Compare evaluation runs (results/<run>.json from run_eval) in one table: results/comparison.md.

python scripts/compare_runs.py baseline baseline_no_translit baseline_no_expand finetuned_v2

Adds a breakdown of Derja questions by script (Arabic letters vs Arabizi), detected on the
question text with src/rag/language.py, because the two behave very differently.
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402
from src.evaluation.questions import load  # noqa: E402
from src.rag.language import detect_language  # noqa: E402

METRICS = ("Recall@1", "Recall@5", "MRR")


def style(q: dict) -> str:
    if q["language"] != "derja":
        return q["language"]
    return "derja (arabizi)" if detect_language(q["question"]) == "derja_latn" else "derja (Arabic script)"


def mean(xs):
    xs = list(xs)
    return round(sum(xs) / len(xs), 3) if xs else None


def main(runs: list[str]) -> None:
    qs = {q["id"]: q for q in load()}
    data = {r: json.loads((config.RESULTS_DIR / f"{r}.json").read_text(encoding="utf-8")) for r in runs}
    L = ["# Retrieval comparison", "", "Article-level metrics on the verified questions "
         f"({sum(1 for q in qs.values() if q.get('verified') and q['relevant_articles'])} with gold articles). "
         "MRR = mean reciprocal rank of the first correct article (top 5).", ""]
    for mode in ("hybrid", "vector", "bm25"):
        L += [f"## {mode}", "", "| Run | " + " | ".join(METRICS) + " |", "|---|" + "---:|" * len(METRICS)]
        for r in runs:
            o = data[r]["results"][mode]["overall"]
            L.append(f"| {r} | " + " | ".join(str(o[m]) for m in METRICS) + " |")
        L.append("")
    for mode in ("hybrid", "vector"):
        groups = defaultdict(lambda: defaultdict(list))
        for r in runs:
            for row in data[r]["results"][mode]["rows"]:
                groups[style(qs[row["id"]])][r].append(row["MRR"])
        L += [f"## MRR by question style ({mode})", "", "| Style | n | " + " | ".join(runs) + " |",
              "|---|---:|" + "---:|" * len(runs)]
        for s in sorted(groups):
            n = len(groups[s][runs[0]])
            L.append(f"| {s} | {n} | " + " | ".join(str(mean(groups[s][r])) for r in runs) + " |")
        L.append("")
    for mode in ("hybrid",):
        L += [f"## MRR by question type and law ({mode})", ""]
        for g in ("by_type", "by_law"):
            keys = sorted({k for r in runs for k in data[r]["results"][mode][g]})
            L += ["| " + g[3:] + " | n | " + " | ".join(runs) + " |", "|---|---:|" + "---:|" * len(runs)]
            for k in keys:
                n = data[runs[0]]["results"][mode][g].get(k, {}).get("n", "")
                L.append(f"| {k} | {n} | " + " | ".join(str(data[r]["results"][mode][g].get(k, {}).get("MRR", "–")) for r in runs) + " |")
            L.append("")
    out = config.RESULTS_DIR / "comparison.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main(sys.argv[1:] or ["baseline", "baseline_no_translit", "baseline_no_expand"])
