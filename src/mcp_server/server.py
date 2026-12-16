"""MCP server exposing the Tunisian-law Derja assistant (FastMCP, stdio).

Run:  python -m src.mcp_server.server
Tools: search_law, get_article, compare_constitutions, ask_in_derja, list_laws.
"""
from __future__ import annotations

import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mcp.server.fastmcp import FastMCP  # noqa: E402

from src import config  # noqa: E402
from src.ingestion.splitter import normalize_number  # noqa: E402
from src.ingestion.indexer import load_processed  # noqa: E402
from src.rag.answer import answer_question  # noqa: E402
from src.retrieval.hybrid import ArticleResult, HybridRetriever  # noqa: E402

logging.basicConfig(stream=sys.stderr, level=logging.WARNING)  # stdout is the MCP channel

mcp = FastMCP("tn-law-derja")
MAX_TOP_K = 15
MAX_CHARS = 800
_retriever: HybridRetriever | None = None
_lock = threading.Lock()


def get_retriever() -> HybridRetriever:
    global _retriever
    with _lock:
        if _retriever is None:
            _retriever = HybridRetriever()
        return _retriever


def _check_law(law_id: str | None) -> str | None:
    """Return an error message if law_id is set but unknown."""
    if law_id and law_id not in config.load_laws():
        return f"unknown law_id '{law_id}'; valid: {sorted(config.load_laws())}"
    return None


def _serialize(results: list[ArticleResult]) -> list[dict[str, Any]]:
    return [{"rank": i, "article_id": r.article_id, "law_id": r.law_id, "article": r.article,
             "score": round(float(r.score), 5),
             "evidence": [{"lang": h.lang, "heading": h.heading, "text": h.text[:MAX_CHARS]}
                          for h in r.evidence]}
            for i, r in enumerate(results, start=1)]


@mcp.tool()
def list_laws() -> dict[str, Any]:
    """List the indexed legal texts with their law_id, Arabic/French titles and whether in force."""
    return {"laws": [{k: law.get(k) for k in ("law_id", "title_ar", "title_fr", "year", "in_force")}
                     for law in config.load_laws().values()]}


@mcp.tool()
def search_law(query: str, law_id: str | None = None, top_k: int = 5) -> dict[str, Any]:
    """Hybrid search (BM25 + embeddings, Derja query expansion) over Tunisian law articles.

    Args:
        query: Question in Derja (Arabic script or Arabizi), MSA or French,
            e.g. "nejem nekhdem bla contrat?" or "قداش عمر الزواج؟".
        law_id: Optional filter (see list_laws), e.g. "code_travail".
        top_k: Number of articles to return (1-15).

    Returns:
        {"query", "results": [{rank, article_id, law_id, article, score,
        evidence: [{lang, heading, text}]}]}.
    """
    if err := _check_law(law_id):
        return {"error": err}
    k = max(1, min(int(top_k), MAX_TOP_K))
    res = get_retriever().search(query, [law_id] if law_id else None, top_k=k)
    return {"query": query, "results": _serialize(res)}


@mcp.tool()
def get_article(law_id: str, article: str) -> dict[str, Any]:
    """Return the full Arabic and French text of one article.

    Args:
        law_id: e.g. "code_statut_personnel".
        article: Article number, e.g. "18", "14 bis".
    """
    if err := _check_law(law_id):
        return {"error": err}
    num = normalize_number(str(article))
    out: dict[str, Any] = {"law_id": law_id, "article": num}
    for lang in config.LANGS:
        match = next((a for a in load_processed(law_id, lang) if a["article_no"] == num), None)
        out[lang] = {"heading": match["chapter"], "text": match["text"]} if match else None
    if out["ar"] is None and out["fr"] is None:
        out["error"] = "article not found (law not ingested or wrong number)"
    return out


@mcp.tool()
def compare_constitutions(topic: str, top_k: int = 3) -> dict[str, Any]:
    """Find the articles on a topic in the 2014 and the 2022 constitutions, side by side.

    Args:
        topic: e.g. "حرية التعبير", "liberté de la presse", "el 7a9 fel khedma".
        top_k: Articles per constitution (1-10).
    """
    k = max(1, min(int(top_k), 10))
    r = get_retriever()
    return {"topic": topic,
            "constitution_2014": _serialize(r.search(topic, ["constitution_2014"], top_k=k)),
            "constitution_2022": _serialize(r.search(topic, ["constitution_2022"], top_k=k)),
            "note": "The 2014 constitution is no longer in force since 2022."}


@mcp.tool()
def ask_in_derja(question: str, law_id: str | None = None) -> dict[str, Any]:
    """Answer a citizen's question grounded in the law, with [code, art. N] citations.

    Args:
        question: French, Arabic, or Tunisian Derja (Arabic or Latin script); the answer uses
            the same language, in simple words.
        law_id: Optional filter.

    Returns:
        {"language", "found", "answer", "text" (answer + Arabic/French sources + disclaimer),
        "citations": ["law_id:N"], "retrieved": [...], "unsupported_citations": [...]}.
        General legal information only, not legal advice.
    """
    if err := _check_law(law_id):
        return {"error": err}
    res = answer_question(question, get_retriever(), [law_id] if law_id else None)
    return {"question": question, "language": res["language"], "found": res["found"],
            "answer": res["answer"], "text": res["text"], "citations": res["citations"],
            "retrieved": [r.article_id for r in res["results"]],
            "unsupported_citations": res["unsupported_citations"]}


def main() -> None:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", os.environ["HF_HUB_OFFLINE"])
    try:  # warm up in the main thread (Windows DLL import deadlock otherwise, see HR project)
        r = get_retriever()
        r.index._embedder().embed_query("warm up")
        r._bm25()
    except Exception:
        logging.getLogger(__name__).exception("warm-up failed")
    mcp.run()


if __name__ == "__main__":
    main()
