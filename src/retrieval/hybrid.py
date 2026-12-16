"""Hybrid retrieval over law articles: BM25 + multilingual-e5-small per language, fused with RRF.

Each language has its own Chroma collection and BM25 index, so a query produces up to four
rankings (vector_ar, vector_fr, bm25_ar, bm25_fr), fused with Reciprocal Rank Fusion.
Cross-lingual by default: a question in any language (French, MSA, Derja in Arabic or Latin
script) searches both the Arabic and the French articles.

Filters (applied inside both retrievers, before fusion):
- codes:   law_ids, matched on the `code` metadata (e.g. ["code_travail"])
- langs:   which article languages to search ("ar", "fr"); default both
- version: exact `version_date` metadata of the text (see data/laws.json)

Merging: the Arabic and French versions of the same article are merged into one ArticleResult
through `aligned_id` (each chunk points to its other-language twin; article_id is used as a
fallback key). With `with_translation=True`, a result found in only one language is completed
with its aligned twin, so the answer can show the authentic Arabic text and the French
translation side by side (the twin is fetched even when `langs` excluded its language).
"""
from __future__ import annotations

import pickle
from dataclasses import dataclass, field
from pathlib import Path

from src import config
from src.ingestion.arabic_normalize import normalize_for_search, tokenize
from src.ingestion.indexer import LawIndex
from src.retrieval.arabizi import arabizi_to_arabic
from src.retrieval.derja import expand_query

RRF_K = 60
MODES = ("hybrid", "vector", "bm25")


@dataclass
class ChunkHit:
    chunk_id: str
    article_id: str
    law_id: str
    article: str
    lang: str
    text: str
    score: float
    heading: str = ""
    aligned_id: str = ""
    version_date: str = ""
    retrieved: bool = True  # False when added only as the translation of a retrieved article


@dataclass
class ArticleResult:
    article_id: str
    law_id: str
    article: str
    score: float
    evidence: list[ChunkHit] = field(default_factory=list)

    def version(self, lang: str) -> ChunkHit | None:
        """The article's chunk in `lang` ("ar" or "fr"), if present."""
        return next((h for h in self.evidence if h.lang == lang), None)

    @property
    def article_ids(self) -> set[str]:
        """All article ids covered by this result (AR and FR ids can differ if numbering differs)."""
        return {h.article_id for h in self.evidence} | {self.article_id}


def rrf_fuse(rankings: list[list[str]], k: int = RRF_K) -> dict[str, float]:
    """score(id) = sum over rankings of 1 / (k + rank)."""
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] = scores.get(item, 0.0) + 1.0 / (k + rank)
    return scores


class _UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}

    def find(self, x: str) -> str:
        self.parent.setdefault(x, x)
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        self.parent[self.find(a)] = self.find(b)


def group_by_article(hits: list[ChunkHit], n_evidence: int = 2) -> list[ArticleResult]:
    """Merge AR/FR chunks of the same article (via aligned_id, else article_id); score = best chunk.

    The result is identified by its Arabic version when present (Arabic is the authentic text).
    """
    uf = _UnionFind()
    for h in hits:
        uf.union(h.chunk_id, f"aid::{h.article_id}")
        if h.aligned_id:
            uf.union(h.chunk_id, h.aligned_id)
    groups: dict[str, list[ChunkHit]] = {}
    for h in hits:
        groups.setdefault(uf.find(h.chunk_id), []).append(h)
    out = []
    for chunks in groups.values():
        chunks.sort(key=lambda h: h.score, reverse=True)
        main = next((h for h in chunks if h.lang == "ar"), chunks[0])
        out.append(ArticleResult(main.article_id, main.law_id, main.article, chunks[0].score,
                                 chunks[:n_evidence]))
    return sorted(out, key=lambda r: r.score, reverse=True)


def lang_of(chunk_id: str) -> str:
    """Chunk ids end with ":<lang>"."""
    return chunk_id.rsplit(":", 1)[-1]


def chroma_where(law_ids: list[str] | None = None, version: str | None = None) -> dict | None:
    """Chroma metadata filter for the code / version filters (None when unfiltered)."""
    conds = []
    if law_ids:
        conds.append({"code": {"$in": list(law_ids)}})
    if version:
        conds.append({"version_date": version})
    if not conds:
        return None
    return conds[0] if len(conds) == 1 else {"$and": conds}


def metadata_matches(meta: dict, law_ids: list[str] | None = None, version: str | None = None) -> bool:
    """Same filter as chroma_where, for BM25 candidates."""
    if law_ids and meta.get("code") not in law_ids:
        return False
    return not version or meta.get("version_date", "") == version


def _hit(cid: str, doc: str, m: dict, score: float, retrieved: bool = True) -> ChunkHit:
    return ChunkHit(cid, m["article_id"], m["code"], m["article_no"], m["language"], doc, score,
                    m.get("chapter", ""), m.get("aligned_id", ""), m.get("version_date", ""),
                    retrieved)


class HybridRetriever:
    """BM25 + dense retriever over both languages, with Derja query expansion and filters."""

    def __init__(self, index: LawIndex | None = None, bm25_dir: Path = config.BM25_DIR,
                 expand: bool = True, transliterate: bool = True) -> None:
        self.index = index or LawIndex()
        self.bm25_dir = Path(bm25_dir)
        self.expand = expand
        self.transliterate = transliterate
        self._bm25_cache: dict[str, tuple[float, dict]] = {}

    def _bm25(self, lang: str) -> dict | None:
        path = self.bm25_dir / f"bm25_{lang}.pkl"
        if not path.is_file():
            return None
        mtime = path.stat().st_mtime
        cached = self._bm25_cache.get(lang)
        if cached is None or cached[0] != mtime:
            with path.open("rb") as f:
                cached = (mtime, pickle.load(f))
            self._bm25_cache[lang] = cached
        return cached[1]

    def _vector_ids(self, query: str, lang: str, k: int, law_ids: list[str] | None,
                    version: str | None) -> list[str]:
        col = self.index.collections[lang]
        if col.count() == 0:
            return []
        emb = self.index._embedder().embed_query(normalize_for_search(query, lang))
        return col.query(query_embeddings=[emb], n_results=min(k, col.count()),
                         where=chroma_where(law_ids, version))["ids"][0]

    def _bm25_ids(self, query: str, lang: str, k: int, law_ids: list[str] | None,
                  version: str | None) -> list[str]:
        data = self._bm25(lang)
        if not data or data["bm25"] is None:
            return []
        scores = data["bm25"].get_scores(tokenize(query))
        order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        ids: list[str] = []
        for i in order:
            if scores[i] <= 0 or len(ids) >= k:
                break
            if metadata_matches(data["metadatas"][i], law_ids, version):
                ids.append(data["ids"][i])
        return ids

    def search_chunks(self, query: str, law_ids: list[str] | None = None, mode: str = "hybrid",
                      k_vector: int = 30, k_bm25: int = 30,
                      langs: tuple[str, ...] | list[str] | None = None,
                      version: str | None = None) -> list[ChunkHit]:
        """RRF-fused chunk hits, best first. mode: hybrid | vector | bm25 (for ablations)."""
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        langs = tuple(langs) if langs else config.LANGS
        bad = [lg for lg in langs if lg not in config.LANGS]
        if bad:
            raise ValueError(f"unknown article language(s) {bad}; use {config.LANGS}")
        q = self.prepare_query(query)
        rankings = []
        for lang in langs:
            if mode in ("hybrid", "vector"):
                rankings.append(self._vector_ids(q, lang, k_vector, law_ids, version))
            if mode in ("hybrid", "bm25"):
                rankings.append(self._bm25_ids(q, lang, k_bm25, law_ids, version))
        fused = rrf_fuse(rankings)
        hits = []
        for lang in langs:
            ids = [cid for cid in fused if lang_of(cid) == lang]
            if not ids:
                continue
            got = self.index.collections[lang].get(ids=ids, include=["documents", "metadatas"])
            hits += [_hit(cid, doc, m, fused[cid])
                     for cid, doc, m in zip(got["ids"], got["documents"], got["metadatas"])]
        return sorted(hits, key=lambda h: h.score, reverse=True)

    def prepare_query(self, query: str) -> str:
        """Arabizi -> Arabic script (only for questions detected as Latin-script Derja), then
        Derja lexicon expansion. Each step can be switched off for ablations."""
        if self.transliterate:
            from src.rag.language import detect_language  # local import: rag imports retrieval
            if detect_language(query) == "derja_latn":
                query = arabizi_to_arabic(query)
        return expand_query(query) if self.expand else query

    def add_translations(self, results: list[ArticleResult]) -> list[ArticleResult]:
        """Give every result both its Arabic and French versions when the aligned twin exists."""
        wanted: dict[str, list[tuple[ArticleResult, str]]] = {}
        for r in results:
            have = {h.lang for h in r.evidence}
            for h in list(r.evidence):
                other = lang_of(h.aligned_id) if h.aligned_id else ""
                if other in config.LANGS and other not in have:
                    wanted.setdefault(other, []).append((r, h.aligned_id))
                    have.add(other)
        for lang, items in wanted.items():
            got = self.index.collections[lang].get(ids=[cid for _, cid in items],
                                                   include=["documents", "metadatas"])
            by_id = {cid: (doc, m) for cid, doc, m in zip(got["ids"], got["documents"], got["metadatas"])}
            for r, cid in items:
                if cid in by_id:
                    doc, m = by_id[cid]
                    r.evidence.append(_hit(cid, doc, m, r.score, retrieved=False))
        for r in results:  # Arabic (authentic) first, then French
            r.evidence.sort(key=lambda h: (h.lang != "ar", -h.score))
            ar = r.version("ar")
            if ar:
                r.article_id, r.law_id, r.article = ar.article_id, ar.law_id, ar.article
        return results

    def search(self, query: str, law_ids: list[str] | None = None, top_k: int = 5,
               mode: str = "hybrid", n_evidence: int = 2,
               langs: tuple[str, ...] | list[str] | None = None, version: str | None = None,
               with_translation: bool = False) -> list[ArticleResult]:
        """Ranked articles (AR and FR versions merged), each with up to n_evidence chunks."""
        hits = self.search_chunks(query, law_ids, mode, langs=langs, version=version)
        results = group_by_article(hits, n_evidence)[:top_k]
        return self.add_translations(results) if with_translation else results
