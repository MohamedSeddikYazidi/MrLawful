"""Sentence-transformers wrapper applying E5 "query: " / "passage: " prefixes."""
from __future__ import annotations

from src import config


class Embedder:
    """Lazy-loading embedding model (default: multilingual-e5-small)."""

    def __init__(self, model_name: str = config.EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model = None

    def _encode(self, texts: list[str]) -> list[list[float]]:
        """Encode texts into normalised vectors."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model.encode(texts, normalize_embeddings=True).tolist()

    def embed_passages(self, texts: list[str]) -> list[list[float]]:
        """Embed documents with the 'passage: ' prefix."""
        return self._encode([f"passage: {t}" for t in texts])

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query with the 'query: ' prefix."""
        return self._encode([f"query: {text}"])[0]
