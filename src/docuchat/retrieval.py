"""Sentence Transformer embeddings backed by an in-memory FAISS index."""

from collections.abc import Sequence
from typing import Protocol

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from docuchat.domain import Passage, SearchHit


class TextEmbedder(Protocol):
    """Small interface that keeps retrieval independently testable."""

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return one float32 vector per input string."""


class SentenceTransformerEmbedder:
    """Lazy wrapper around a compact general-purpose embedding model."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        vectors = self._model.encode(
            list(texts),
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class PassageIndex:
    """A FAISS cosine-similarity index tied to its source passages."""

    def __init__(self, passages: list[Passage], embedder: TextEmbedder) -> None:
        if not passages:
            raise ValueError("At least one passage is required")

        self.passages = passages
        self.embedder = embedder
        vectors = _as_normalized_matrix(embedder.encode([item.text for item in passages]))
        if len(vectors) != len(passages):
            raise ValueError("The embedder returned an unexpected number of vectors")

        self._index = faiss.IndexFlatIP(vectors.shape[1])
        self._index.add(vectors)

    def search(self, question: str, top_k: int = 4) -> list[SearchHit]:
        """Return the nearest passages, best match first."""

        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty")
        if top_k <= 0:
            raise ValueError("top_k must be positive")

        query = _as_normalized_matrix(self.embedder.encode([question]))
        scores, positions = self._index.search(query, min(top_k, len(self.passages)))
        return [
            SearchHit(passage=self.passages[position], score=float(score))
            for score, position in zip(scores[0], positions[0], strict=True)
            if position >= 0
        ]


def _as_normalized_matrix(vectors: np.ndarray) -> np.ndarray:
    """Validate vectors and L2-normalize them for cosine search."""

    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] == 0 or matrix.shape[1] == 0:
        raise ValueError("Embeddings must be a non-empty two-dimensional matrix")
    matrix = np.ascontiguousarray(matrix)
    faiss.normalize_L2(matrix)
    return matrix

