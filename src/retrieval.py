"""Hybrid retrieval (BM25 + dense, fused with RRF) and cross-encoder reranking.

Why each piece:
- BM25 (keywords) finds exact legal terms and article numbers that embeddings blur.
- Dense embeddings find paraphrases and cross-language matches (French question -> Arabic article).
- Reciprocal Rank Fusion merges the two rankings using only ranks, so their very different
  score scales do not matter: score(doc) = sum over rankings of 1 / (rrf_k + rank).
- The cross-encoder reads (question, chunk) together, which is slower but more accurate,
  so it only re-orders the top fused candidates.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi

from src import config
from src.text import tokenize

E5_PREFIX = {"query": "query: ", "passage": "passage: "}  # e5 models expect these prefixes


@lru_cache(maxsize=4)
def load_embedder(model: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model)


@lru_cache(maxsize=1)
def load_reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(config.load()["reranker"]["model"])


def embed(model: str, texts: list[str], kind: str) -> np.ndarray:
    """Unit-length embeddings; kind is 'query' or 'passage' (e5 prefix)."""
    texts = [E5_PREFIX[kind] + t for t in texts]
    return load_embedder(model).encode(texts, batch_size=64, normalize_embeddings=True,
                                       show_progress_bar=len(texts) > 500)


def rrf_fuse(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal Rank Fusion of several rankings of chunk indices -> [(index, score)] best first."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda x: x[1], reverse=True)


def unique_articles(chunks: list[dict], k: int | None = None) -> list[dict]:
    """Keep the best chunk of each article (AR and FR versions share an article_id)."""
    seen, out = set(), []
    for c in chunks:
        if c["article_id"] not in seen:
            seen.add(c["article_id"])
            out.append(c)
    return out[:k] if k else out


class Retriever:
    """Search one index folder (data/index/base or data/index/finetuned)."""

    def __init__(self, index_dir: Path) -> None:
        self.chunks = config.read_jsonl(index_dir / "chunks.jsonl")
        self.vectors = faiss.read_index(str(index_dir / "vectors.faiss"))
        self.model = (index_dir / "model.txt").read_text(encoding="utf-8").strip()
        local = config.ROOT / config.load()["finetune"]["output_dir"]  # same model, already on disk
        if self.model == config.load()["embedding"]["finetuned_model"] and local.exists():
            self.model = str(local)
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.cfg = config.load()["retrieval"]

    def bm25_search(self, query: str, k: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return [int(i) for i in np.argsort(-scores)[:k] if scores[i] > 0]

    def dense_search(self, query: str, k: int) -> list[int]:
        q = embed(self.model, [query], kind="query").astype("float32")
        return [int(i) for i in self.vectors.search(q, k)[1][0] if i >= 0]

    def search(self, query: str, mode: str = "hybrid", n: int | None = None) -> list[dict]:
        """Top-n chunks for `query`. mode: 'bm25', 'dense' or 'hybrid' (RRF of both)."""
        n = n or self.cfg["rerank_candidates"]
        rankings = []
        if mode in ("bm25", "hybrid"):
            rankings.append(self.bm25_search(query, self.cfg["k_bm25"]))
        if mode in ("dense", "hybrid"):
            rankings.append(self.dense_search(query, self.cfg["k_dense"]))
        fused = rrf_fuse(rankings, self.cfg["rrf_k"])[:n]
        return [{**self.chunks[i], "score": score} for i, score in fused]


def rerank(query: str, chunks: list[dict]) -> list[dict]:
    """Re-order chunks by cross-encoder relevance; the score is stored as 'rerank_score'."""
    if not chunks:
        return []
    scores = load_reranker().predict([(query, c["text"]) for c in chunks])
    ranked = [{**c, "rerank_score": float(s)} for c, s in zip(chunks, scores)]
    return sorted(ranked, key=lambda c: c["rerank_score"], reverse=True)
