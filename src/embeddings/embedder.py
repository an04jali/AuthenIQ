"""Batch encoding of AuthenIQ text chunks into normalized dense vectors."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from src.core.config import load_project_config
from src.core.schemas import TextChunk
from src.embeddings.model_loader import SentenceTransformerLoader


class EmbeddingError(RuntimeError):
    """Raised when chunks cannot be encoded into valid embeddings."""


@dataclass(frozen=True)
class EmbeddingBatch:
    """Embeddings with row-to-chunk alignment preserved explicitly."""

    chunk_ids: tuple[str, ...]
    vectors: np.ndarray

    def __post_init__(self) -> None:
        if self.vectors.ndim != 2:
            raise ValueError("Embedding vectors must be a two-dimensional array.")
        if self.vectors.shape[0] != len(self.chunk_ids):
            raise ValueError("Each embedding row must have exactly one chunk ID.")
        if self.vectors.dtype != np.float32:
            raise ValueError("Embedding vectors must use float32 dtype.")

    @property
    def dimension(self) -> int:
        """Return the vector dimension, or zero for an empty batch."""
        return int(self.vectors.shape[1])

    def as_dict(self) -> dict[str, np.ndarray]:
        """Return a chunk ID to vector mapping without losing row alignment."""
        return {
            chunk_id: self.vectors[row]
            for row, chunk_id in enumerate(self.chunk_ids)
        }


class TextChunkEmbedder:
    """Encode ``TextChunk`` objects using a lazily loaded transformer."""

    def __init__(
        self,
        model_loader: SentenceTransformerLoader | None = None,
        batch_size: int | None = None,
    ) -> None:
        settings = load_project_config()["settings"]["models"]["embeddings"]
        self.model_loader = model_loader or SentenceTransformerLoader()
        self.batch_size = (
            int(settings.get("batch_size", 32))
            if batch_size is None
            else batch_size
        )
        if self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer.")

    def encode(self, chunks: Sequence[TextChunk]) -> EmbeddingBatch:
        """Encode chunks into contiguous, L2-normalized float32 vectors.

        Duplicate IDs are rejected because a mapping or index cannot safely
        distinguish two different passages with the same identifier.
        """
        if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
            raise TypeError("chunks must be a sequence of TextChunk objects.")
        if not chunks:
            return EmbeddingBatch(
                chunk_ids=(), vectors=np.empty((0, 0), dtype=np.float32)
            )

        chunk_ids: list[str] = []
        texts: list[str] = []
        seen_ids: set[str] = set()
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, TextChunk):
                raise TypeError(
                    f"chunks[{index}] must be a TextChunk, got "
                    f"{type(chunk).__name__}."
                )
            chunk_id = chunk.chunk_id.strip()
            if not chunk_id:
                raise ValueError(f"chunks[{index}] has an empty chunk_id.")
            if chunk_id in seen_ids:
                raise ValueError(f"Duplicate chunk_id found: '{chunk_id}'.")
            text = chunk.text.strip()
            if not text:
                raise ValueError(f"Chunk '{chunk_id}' contains no text.")
            seen_ids.add(chunk_id)
            chunk_ids.append(chunk_id)
            texts.append(text)

        try:
            model = self.model_loader.load()
            encoded = model.encode(
                texts,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                normalize_embeddings=False,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Failed to encode text chunks: {exc}") from exc

        try:
            vectors = np.asarray(encoded, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise EmbeddingError("Model returned non-numeric embeddings.") from exc

        if vectors.ndim != 2 or vectors.shape[0] != len(texts):
            raise EmbeddingError(
                "Model returned embeddings with an invalid shape: expected "
                f"({len(texts)}, dimension), got {vectors.shape}."
            )
        if vectors.shape[1] < 1:
            raise EmbeddingError("Model returned embeddings with zero dimensions.")
        if not np.isfinite(vectors).all():
            raise EmbeddingError("Model returned non-finite embedding values.")

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if np.any(norms == 0):
            raise EmbeddingError("Model returned a zero-length embedding vector.")
        vectors = np.ascontiguousarray(vectors / norms, dtype=np.float32)

        return EmbeddingBatch(chunk_ids=tuple(chunk_ids), vectors=vectors)
