"""In-memory FAISS inner-product index for cosine retrieval."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.embeddings.embedder import EmbeddingBatch


class VectorStoreError(RuntimeError):
    """Raised when vector index operations receive invalid data."""


@dataclass(frozen=True)
class VectorSearchResult:
    """A nearest-neighbor result with its stable chunk identifier."""

    chunk_id: str
    score: float
    vector_position: int


class VectorStore:
    """A FAISS ``IndexFlatIP`` whose vector position maps to a chunk ID.

    Input rows are normalized before insertion, so inner product computes
    cosine similarity. Retrieved scores are clipped to [-1, 1] to remove tiny
    floating-point overshoots; negative cosine values remain meaningful.
    """

    def __init__(self, dimension: int | None = None) -> None:
        if dimension is not None and dimension < 1:
            raise ValueError("dimension must be a positive integer.")
        self._dimension = dimension
        self._index = self._new_index(dimension) if dimension is not None else None
        self._chunk_ids: list[str] = []
        self._positions: dict[str, int] = {}
        self._vectors = np.empty((0, dimension or 0), dtype=np.float32)

    @staticmethod
    def _faiss():
        try:
            import faiss
        except ImportError as exc:
            raise VectorStoreError(
                "faiss-cpu is required for vector indexing. Install project "
                "dependencies with 'pip install -r requirements.txt'."
            ) from exc
        return faiss

    @classmethod
    def _new_index(cls, dimension: int):
        return cls._faiss().IndexFlatIP(dimension)

    @classmethod
    def from_index(cls, index, chunk_ids: Sequence[str]) -> "VectorStore":
        """Create a store from a loaded FAISS index and its position map."""
        if index.ntotal != len(chunk_ids):
            raise VectorStoreError(
                "FAISS vector count does not match the persisted chunk ID count."
            )
        if len(set(chunk_ids)) != len(chunk_ids):
            raise VectorStoreError("Persisted index contains duplicate chunk IDs.")

        store = cls(dimension=int(index.d))
        store._index = index
        store._chunk_ids = list(chunk_ids)
        store._positions = {
            chunk_id: position for position, chunk_id in enumerate(chunk_ids)
        }
        if chunk_ids:
            try:
                vectors = np.vstack(
                    [index.reconstruct(position) for position in range(index.ntotal)]
                ).astype(np.float32, copy=False)
            except Exception as exc:
                raise VectorStoreError(
                    f"Unable to reconstruct vectors from FAISS index: {exc}"
                ) from exc
            store._vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        return store

    @property
    def dimension(self) -> int | None:
        return self._dimension

    @property
    def count(self) -> int:
        return len(self._chunk_ids)

    @property
    def chunk_ids(self) -> tuple[str, ...]:
        """Return chunk IDs in FAISS vector-position order."""
        return tuple(self._chunk_ids)

    def vectors(self) -> np.ndarray:
        """Return a defensive copy of the currently indexed vectors."""
        return self._vectors.copy()

    def add(self, embeddings: EmbeddingBatch) -> list[int]:
        """Append an aligned embedding batch and return its vector positions."""
        if not isinstance(embeddings, EmbeddingBatch):
            raise TypeError("embeddings must be an EmbeddingBatch.")
        vectors = np.asarray(embeddings.vectors)
        ids = list(embeddings.chunk_ids)
        if vectors.ndim != 2:
            raise VectorStoreError("Embedding vectors must be two-dimensional.")
        if vectors.shape[0] != len(ids):
            raise VectorStoreError("Embedding rows and chunk IDs are misaligned.")
        if not ids:
            if vectors.shape[0] != 0:
                raise VectorStoreError("Empty chunk IDs cannot accompany vectors.")
            return []
        if vectors.shape[1] < 1:
            raise VectorStoreError("Embedding dimension must be positive.")
        if any(not isinstance(chunk_id, str) or not chunk_id.strip() for chunk_id in ids):
            raise VectorStoreError("Chunk IDs must be non-empty strings.")
        if len(set(ids)) != len(ids):
            raise VectorStoreError("Embedding batch contains duplicate chunk IDs.")
        duplicate_ids = set(ids).intersection(self._positions)
        if duplicate_ids:
            duplicate = sorted(duplicate_ids)[0]
            raise VectorStoreError(f"Chunk ID already exists in index: '{duplicate}'.")
        if self._dimension is not None and vectors.shape[1] != self._dimension:
            raise VectorStoreError(
                f"Embedding dimension mismatch: index={self._dimension}, "
                f"batch={vectors.shape[1]}."
            )
        try:
            vectors = np.asarray(vectors, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise VectorStoreError("Embeddings must contain numeric values.") from exc
        if not np.isfinite(vectors).all():
            raise VectorStoreError("Embeddings contain non-finite values.")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all():
            raise VectorStoreError("Embedding vector norms must be finite.")
        if np.any(norms == 0):
            raise VectorStoreError("Embedding vectors cannot have zero length.")
        normalized = np.ascontiguousarray(vectors / norms, dtype=np.float32)

        dimension = int(normalized.shape[1])
        if self._dimension is None:
            self._dimension = dimension
            self._index = self._new_index(dimension)
            self._vectors = np.empty((0, dimension), dtype=np.float32)
        positions = list(range(self.count, self.count + len(ids)))
        self._index.add(normalized)
        self._chunk_ids.extend(ids)
        self._positions.update(
            {chunk_id: position for chunk_id, position in zip(ids, positions)}
        )
        self._vectors = np.concatenate((self._vectors, normalized), axis=0)
        return positions

    def search(
        self,
        query: np.ndarray | Sequence[float],
        top_k: int = 5,
        *,
        exclude_chunk_id: str | None = None,
    ) -> list[VectorSearchResult]:
        """Return highest cosine scores, optionally excluding a chunk itself."""
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        try:
            vector = np.asarray(query, dtype=np.float32)
        except (TypeError, ValueError) as exc:
            raise ValueError("query must be a numeric one-dimensional vector.") from exc
        if vector.ndim != 1 or vector.size == 0:
            raise ValueError("query must be a non-empty one-dimensional vector.")
        if not np.isfinite(vector).all():
            raise ValueError("query contains non-finite values.")
        norm = float(np.linalg.norm(vector))
        if not np.isfinite(norm):
            raise ValueError("query vector norm must be finite.")
        if norm == 0:
            raise ValueError("query vector cannot have zero length.")
        if self._dimension is not None and vector.shape[0] != self._dimension:
            raise ValueError(
                f"Query dimension mismatch: index={self._dimension}, "
                f"query={vector.shape[0]}."
            )
        if not self.count:
            return []

        query_vector = np.ascontiguousarray((vector / norm).reshape(1, -1))
        requested = min(self.count, top_k + int(exclude_chunk_id is not None))
        scores, positions = self._index.search(query_vector, requested)
        results = []
        for score, position in zip(scores[0], positions[0]):
            if position < 0:
                continue
            chunk_id = self._chunk_ids[int(position)]
            if chunk_id == exclude_chunk_id:
                continue
            results.append(
                VectorSearchResult(
                    chunk_id=chunk_id,
                    score=float(np.clip(score, -1.0, 1.0)),
                    vector_position=int(position),
                )
            )
            if len(results) == top_k:
                break
        return results
