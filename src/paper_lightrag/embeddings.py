from __future__ import annotations

import hashlib
from typing import Any, Protocol

import numpy as np

from .config import Settings


class Embedder(Protocol):
    dimension: int

    def encode(self, texts: list[str]) -> list[list[float]]: ...

    def rerank(self, query: str, texts: list[str]) -> list[float]: ...


class LocalEmbedder:
    dimension = 768

    def __init__(self, settings: Settings):
        self.settings = settings
        self._model: Any = None
        self._reranker: Any = None

    def _device(self) -> str:
        if self.settings.embedding_device != "auto":
            return self.settings.embedding_device
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    def encode(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.settings.embedding_model, device=self._device())
        values = self._model.encode(texts, normalize_embeddings=True, batch_size=16)
        return values.astype(np.float32).tolist()

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        if not texts:
            return []
        if self._reranker is None:
            from sentence_transformers import CrossEncoder

            self._reranker = CrossEncoder(self.settings.reranker_model, device=self._device())
        scores = self._reranker.predict([(query, value) for value in texts], batch_size=8)
        return [float(value) for value in scores]


class HashEmbedder:
    """Stable lightweight embedder for tests; never used for semantic evaluation."""

    dimension = 32

    def encode(self, texts: list[str]) -> list[list[float]]:
        result: list[list[float]] = []
        for text in texts:
            raw = hashlib.sha256(text.encode()).digest()
            vector = np.frombuffer(raw, dtype=np.uint8).astype(np.float32)
            vector = (vector - 127.5) / 127.5
            vector /= np.linalg.norm(vector) or 1
            result.append(vector.tolist())
        return result

    def rerank(self, query: str, texts: list[str]) -> list[float]:
        query_terms = set(query.lower().split())
        return [float(len(query_terms & set(text.lower().split()))) for text in texts]
