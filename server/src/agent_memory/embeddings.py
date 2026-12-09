"""Embedding providers and vector packing utilities."""

from __future__ import annotations

import math
import struct
from typing import Protocol

from .config import MemoryConfig


def l2_normalize(vec: list[float]) -> list[float]:
    """Return an L2-normalized copy of vec (safe on zero vector)."""
    norm = math.sqrt(sum(v * v for v in vec))
    if norm <= 0.0:
        return [0.0 for _ in vec]
    return [v / norm for v in vec]


def pack_vector(vec: list[float]) -> bytes:
    """Serialize float list into compact little-endian float32 bytes."""
    return struct.pack(f"<{len(vec)}f", *vec)


def unpack_vector(blob: bytes) -> list[float]:
    """Deserialize little-endian float32 bytes into a float list."""
    if not blob:
        return []
    count = len(blob) // 4
    return list(struct.unpack(f"<{count}f", blob))


def dot_product(a: list[float], b: list[float]) -> float:
    """Compute dot product (cosine similarity for L2-normalized vectors)."""
    if len(a) != len(b):
        return 0.0
    return sum(x * y for x, y in zip(a, b))


class EmbeddingProvider(Protocol):
    """Interface for document and query embedding providers."""

    model_name: str
    dim: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    def embed_query(self, text: str) -> list[float]:
        ...


class NullEmbeddingProvider:
    """Fallback provider when no embedding API key or package is configured."""

    model_name = "none"
    dim = 0

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return []


class GeminiEmbeddingProvider:
    """Gemini embedding client via google-genai SDK."""

    def __init__(
        self,
        api_key: str,
        model: str = "gemini-embedding-001",
        dim: int = 768,
        batch_size: int = 50,
    ) -> None:
        self.api_key = api_key
        self.model_name = model
        self.dim = dim
        self.batch_size = batch_size
        self._client = None

    def _get_client(self):
        if self._client is None:
            from google import genai  # type: ignore

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def _embed_batch(self, texts: list[str], task_type: str) -> list[list[float]]:
        from google.genai import types  # type: ignore

        client = self._get_client()
        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            resp = client.models.embed_content(
                model=self.model_name,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dim,
                ),
            )
            for emb in resp.embeddings:
                vectors.append(l2_normalize([float(x) for x in emb.values]))
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed_batch(texts, task_type="RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        if not text.strip():
            return []
        result = self._embed_batch([text], task_type="RETRIEVAL_QUERY")
        return result[0] if result else []


def create_embedding_provider(config: MemoryConfig) -> EmbeddingProvider:
    """Construct GeminiEmbeddingProvider if configured and available, else NullEmbeddingProvider."""
    if not config.gemini_api_key:
        return NullEmbeddingProvider()
    try:
        import google.genai  # type: ignore  # noqa: F401
    except ImportError:
        return NullEmbeddingProvider()

    return GeminiEmbeddingProvider(
        api_key=config.gemini_api_key,
        model=config.embedding_model,
        dim=config.embedding_dim,
    )
