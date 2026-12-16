"""Paired bootstrap 95% CI of the MRR difference between two evaluation runs (same questions).

python scripts/bootstrap_ci.py baseline finetuned_v2 [--mode hybrid] [--n 10000]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config  # noqa: E402


def per_question(run: str, mode: str) -> dict[str, float]:
    data = json.loads((config.RESULTS_DIR / f"{run}.json").read_text(encoding="utf-8"))
    return {r["id"]: r["MRR"] for r in data["results"][mode]["rows"]}


def ci(a: str, b: str, mode: str, n: int = 10000, seed: int = 0) -> dict:
    A, B = per_question(a, mode), per_question(b, mode)
    ids = sorted(A)
    d = [B[i] - A[i] for i in ids]
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(d) for _ in d) / len(d) for _ in range(n))
    return {"mode": mode, "a": a, "b": b, "n_questions": len(d), "mean_diff": round(sum(d) / len(d), 3),
            "ci95": [round(means[int(0.025 * n)], 3), round(means[int(0.975 * n)], 3)],
            "better": sum(x > 0 for x in d), "worse": sum(x < 0 for x in d), "same": sum(x == 0 for x in d)}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("a"); p.add_argument("b")
    p.add_argument("--mode", default="hybrid"); p.add_argument("--n", type=int, default=10000)
    args = p.parse_args()
    print(json.dumps(ci(args.a, args.b, args.mode, args.n), indent=1))
