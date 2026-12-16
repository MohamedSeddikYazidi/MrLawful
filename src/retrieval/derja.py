"""Derja query expansion: append legal MSA / French equivalents of colloquial Tunisian words.

Citizens ask "nejem ya5ouli patron el conge mte3i?" while the law says "المؤجر" / "العطلة".
Expansion bridges that lexical gap for BM25 and gives the embedder extra anchors.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from src import config
from src.ingestion.arabic_normalize import TOKEN_RE, normalize_arabic


@lru_cache(maxsize=4)
def load_lexicon(path: Path = config.LEXICON_PATH) -> dict[str, list[str]]:
    """Load the lexicon with normalized keys (comment keys starting with '_' are skipped)."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {normalize_arabic(k): v for k, v in raw.items() if not k.startswith("_")}


def expand_query(query: str, lexicon: dict[str, list[str]] | None = None) -> str:
    """Return the query followed by the expansion terms of every lexicon word it contains."""
    lex = load_lexicon() if lexicon is None else lexicon
    extra: list[str] = []
    for tok in TOKEN_RE.findall(normalize_arabic(query)):
        for cand in (tok, tok[2:] if tok.startswith("ال") else None):
            if cand and cand in lex:
                extra.extend(t for t in lex[cand] if t not in extra)
    return f"{query} {' '.join(extra)}".strip() if extra else query
