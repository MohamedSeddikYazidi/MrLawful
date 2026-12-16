"""Link the Arabic and French versions of the same article (same code + article number).

Both versions share article_id ("code_travail:14"); each gets `aligned_id` = the chunk id of
the other version ("code_travail:14:fr" on the Arabic article, and vice versa), or "" when
the other language has no such article.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from src.ingestion.splitter import Article


def _sort_key(article_no: str) -> tuple[int, str]:
    head, _, suffix = article_no.partition(" ")
    return (int(head), suffix) if head.isdigit() else (10**9, article_no)


@dataclass
class AlignmentReport:
    code: str
    matched: list[str] = field(default_factory=list)        # article numbers present in both
    missing_in_ar: list[str] = field(default_factory=list)  # in FR only
    missing_in_fr: list[str] = field(default_factory=list)  # in AR only

    @property
    def total(self) -> int:
        return len(self.matched) + len(self.missing_in_ar) + len(self.missing_in_fr)

    @property
    def rate(self) -> float:
        """Matched articles / all distinct article numbers seen in either language."""
        return len(self.matched) / self.total if self.total else 0.0

    def as_dict(self) -> dict:
        return {"code": self.code, "matched": len(self.matched), "rate": round(self.rate, 3),
                "missing_in_ar": self.missing_in_ar, "missing_in_fr": self.missing_in_fr}


def align(code: str, ar: list[Article], fr: list[Article]) -> AlignmentReport:
    """Set aligned_id on both lists (in place) and report the articles missing on each side."""
    by_ar = {a.article_no: a for a in ar}
    by_fr = {a.article_no: a for a in fr}
    for a in ar + fr:
        a.aligned_id = ""
    report = AlignmentReport(code)
    for no in sorted(set(by_ar) | set(by_fr), key=_sort_key):
        a, f = by_ar.get(no), by_fr.get(no)
        if a and f:
            a.aligned_id, f.aligned_id = f.chunk_id, a.chunk_id
            report.matched.append(no)
        elif f:
            report.missing_in_ar.append(no)
        else:
            report.missing_in_fr.append(no)
    return report
