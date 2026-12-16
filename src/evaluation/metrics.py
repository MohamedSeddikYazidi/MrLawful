"""Article-level retrieval metrics.

All functions take a ranked list of article ids (best first) and the set of relevant
article ids. Duplicate ids in the ranking are ignored after their first occurrence, so
a chunk-level ranking can be passed directly.
"""
from __future__ import annotations

from collections.abc import Iterable, Sequence


def dedupe(ranked: Iterable[str]) -> list[str]:
    """Keep the first occurrence of each id, preserving order."""
    seen: set[str] = set()
    out = []
    for item in ranked:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    """Hits in the top k / min(k, len(relevant)).

    The denominator is capped at k so a question with more relevant articles than k
    can still reach 1.0 when the top k are all relevant.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    rel = set(relevant)
    if not rel:
        raise ValueError("relevant must not be empty")
    hits = sum(1 for c in dedupe(ranked)[:k] if c in rel)
    return hits / min(k, len(rel))


def reciprocal_rank(ranked: Sequence[str], relevant: Iterable[str]) -> float:
    """1 / rank of the first relevant article (1-based), or 0.0 if none is retrieved."""
    rel = set(relevant)
    if not rel:
        raise ValueError("relevant must not be empty")
    for rank, c in enumerate(dedupe(ranked), start=1):
        if c in rel:
            return 1.0 / rank
    return 0.0


def mean(values: Iterable[float]) -> float:
    """Arithmetic mean; 0.0 for an empty input."""
    vals = list(values)
    return sum(vals) / len(vals) if vals else 0.0
