"""Ingestion: load articles -> clean -> chunk (with overlap) -> embed -> FAISS index.

Run:  python -m src.ingest                       # base embedder, all articles
      python -m src.ingest --which finetuned     # fine-tuned embedder (from the HF Hub)
      python -m src.ingest --limit 100           # quick CPU test on a small sample

Output in data/index/<which>/:  chunks.jsonl (text + metadata) and vectors.faiss.
BM25 is not stored: it is rebuilt from chunks.jsonl in a fraction of a second.
"""
from __future__ import annotations

import argparse
import logging

import faiss
import numpy as np

from src import config
from src.text import clean

log = logging.getLogger(__name__)


def load_articles(limit: int | None = None) -> list[dict]:
    """One dict per article and language: article_id, law_id, article_no, lang, chapter, source_url, text."""
    rows = config.read_jsonl(config.path("articles"))
    return rows[:limit] if limit else rows


def chunk_article(article: dict, chunk_words: int, overlap_words: int) -> list[dict]:
    """Split one article into windows of `chunk_words` words sharing `overlap_words` words.

    Why overlap: a sentence cut at a window border still appears whole in the next window.
    Every chunk keeps the article's metadata, so any hit can be cited as [law_id, art. N].
    """
    words = clean(article["text"]).split()
    step = max(chunk_words - overlap_words, 1)
    starts = range(0, max(len(words) - overlap_words, 1), step)
    chunks = []
    for part, start in enumerate(starts):
        meta = {k: v for k, v in article.items() if k != "text"}
        chunks.append({**meta, "chunk_id": f"{article['article_id']}:{article['lang']}:{part}",
                       "text": " ".join(words[start:start + chunk_words])})
    return chunks


def chunk_all(articles: list[dict]) -> list[dict]:
    """Chunk every article with the sizes from config.yaml."""
    c = config.load()["chunking"]
    return [ch for a in articles for ch in chunk_article(a, c["chunk_words"], c["overlap_words"])]


def model_name(which: str) -> str:
    """'base' or 'finetuned' -> model id from config.yaml (a local folder path also works)."""
    emb = config.load()["embedding"]
    return emb["base_model"] if which == "base" else emb["finetuned_model"]


def build_index(chunks: list[dict], model: str, out_dir) -> None:
    """Embed the chunks and save chunks.jsonl + vectors.faiss (cosine = inner product of unit vectors)."""
    from src.retrieval import embed  # local import: retrieval imports this module too

    vectors = embed(model, [c["text"] for c in chunks], kind="passage")
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(np.asarray(vectors, dtype="float32"))
    out_dir.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_dir / "vectors.faiss"))
    config.write_jsonl(out_dir / "chunks.jsonl", chunks)
    (out_dir / "model.txt").write_text(model, encoding="utf-8")
    log.info("indexed %d chunks with %s -> %s", len(chunks), model, out_dir)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--which", choices=["base", "finetuned"], default="base")
    parser.add_argument("--model", help="override the model id/path from config.yaml")
    parser.add_argument("--limit", type=int, help="only the first N articles (CPU smoke test)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    articles = load_articles(args.limit)
    chunks = chunk_all(articles)
    print(f"{len(articles)} articles -> {len(chunks)} chunks")
    build_index(chunks, args.model or model_name(args.which), config.path("index_dir") / args.which)


if __name__ == "__main__":
    main()
