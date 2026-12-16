"""Chroma (dense) + BM25 (lexical) indexes, one pair per language, one chunk per article.

Collections: tn_law_ar, tn_law_fr. BM25 pickles: <BM25_DIR>/bm25_ar.pkl, bm25_fr.pkl.
Chunk id: "<code>:<article_no>:<lang>" (e.g. "code_travail:14 bis:ar").
Documents hold the ORIGINAL text (for display); embeddings and BM25 tokens are computed from
the normalized text (normalize_for_search), and queries must go through the same function.
Metadata: article_id, code, article_no, language, chapter, version_date, source_url, aligned_id.
Re-ingesting a code deletes all its chunks in that language first (replace semantics).

Note: e5 models read at most 512 tokens, so the end of very long articles does not influence
the embedding (BM25 still sees the whole article).
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

from src import config
from src.ingestion.arabic_normalize import normalize_for_search, tokenize
from src.ingestion.splitter import Article


def article_metadata(a: Article, version_date: str = "", source_url: str = "") -> dict:
    """Chroma metadata for one article (scalar values only, no None)."""
    return {"article_id": a.article_id, "code": a.code, "article_no": a.article_no,
            "language": a.lang, "chapter": a.chapter[:500], "version_date": version_date or "",
            "source_url": source_url or "", "aligned_id": a.aligned_id}


class LawIndex:
    """Per-language Chroma collections + BM25 pickles rebuilt from them."""

    def __init__(self, chroma_dir: Path = config.CHROMA_DIR, bm25_dir: Path = config.BM25_DIR,
                 embedder=None) -> None:
        import chromadb

        self.client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collections = {lang: self.client.get_or_create_collection(
            f"{config.COLLECTION_PREFIX}_{lang}", embedding_function=None,
            metadata={"hnsw:space": "cosine"}) for lang in config.LANGS}
        self.bm25_dir = Path(bm25_dir)
        self.embedder = embedder

    def _embedder(self):
        if self.embedder is None:
            from src.retrieval.embedder import Embedder

            self.embedder = Embedder()
        return self.embedder

    def bm25_path(self, lang: str) -> Path:
        return self.bm25_dir / f"bm25_{lang}.pkl"

    def delete_code(self, code: str, lang: str) -> int:
        """Remove every article of a code in one language; return how many were removed."""
        col = self.collections[lang]
        ids = col.get(where={"code": code})["ids"]
        if ids:
            col.delete(ids=ids)
        return len(ids)

    def replace_code(self, code: str, lang: str, articles: list[Article], version_date: str = "",
                     source_url: str = "", batch_size: int = 64) -> dict:
        """Delete the code's old chunks in `lang`, then add one chunk per article."""
        deleted = self.delete_code(code, lang)
        col = self.collections[lang]
        arts = [a for a in articles if a.text.strip()]  # heading-only articles carry no content
        for i in range(0, len(arts), batch_size):
            batch = arts[i:i + batch_size]
            col.add(ids=[a.chunk_id for a in batch],
                    documents=[a.text for a in batch],
                    embeddings=self._embedder().embed_passages(
                        [normalize_for_search(a.text, lang) for a in batch]),
                    metadatas=[article_metadata(a, version_date, source_url) for a in batch])
        return {"deleted": deleted, "added": len(arts), "empty": len(articles) - len(arts)}

    def count(self, lang: str, code: str | None = None) -> int:
        col = self.collections[lang]
        return col.count() if code is None else len(col.get(where={"code": code})["ids"])

    def rebuild_bm25(self, lang: str) -> int:
        """Rebuild the BM25 index of one language from its Chroma collection and save it."""
        from rank_bm25 import BM25Okapi

        got = self.collections[lang].get(include=["documents", "metadatas"])
        tokens = [tokenize(d) for d in got["documents"]]
        data = {"ids": got["ids"], "metadatas": got["metadatas"],
                "bm25": BM25Okapi(tokens) if tokens else None}
        path = self.bm25_path(lang)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("wb") as f:
            pickle.dump(data, f)
        return len(tokens)


def save_processed(articles: list[Article], code: str, lang: str,
                   out_dir: Path = config.PROCESSED_DIR) -> Path:
    """Write a code/lang's articles to data/processed/<code>.<lang>.json for inspection and lookups."""
    path = out_dir / f"{code}.{lang}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([{"article_id": a.article_id, "article_no": a.article_no,
                                 "chapter": a.chapter, "aligned_id": a.aligned_id, "text": a.text}
                                for a in articles], ensure_ascii=False, indent=1), encoding="utf-8")
    return path


def load_processed(code: str, lang: str, out_dir: Path = config.PROCESSED_DIR) -> list[dict]:
    """Read back the parsed articles of one code/lang ([] if not ingested)."""
    path = out_dir / f"{code}.{lang}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else []
