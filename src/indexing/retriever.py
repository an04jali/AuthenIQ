"""Source-aware retrieval and metadata filters over an ``IndexManager``."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from src.core.schemas import FileType, SourceLocation, TextChunk
from src.indexing.index_manager import IndexManager


@dataclass(frozen=True)
class RetrievedChunk:
    """A retrieved passage, its original chunk metadata, and cosine score."""

    chunk: TextChunk
    score: float

    @property
    def chunk_id(self) -> str:
        return self.chunk.chunk_id

    @property
    def document_id(self) -> str:
        return self.chunk.document_id

    @property
    def file_type(self) -> FileType:
        return self.chunk.file_type

    @property
    def text(self) -> str:
        return self.chunk.text

    @property
    def location(self) -> SourceLocation:
        return self.chunk.location


class Retriever:
    """Retrieve nearest chunks and preserve source locations in each result."""

    def __init__(self, index_manager: IndexManager) -> None:
        if not isinstance(index_manager, IndexManager):
            raise TypeError("index_manager must be an IndexManager.")
        self.index_manager = index_manager

    def retrieve(
        self,
        query_embedding: np.ndarray | Sequence[float],
        top_k: int = 5,
        *,
        document_id: str | None = None,
        file_type: FileType | str | None = None,
        exclude_document_id: str | None = None,
        exclude_chunk_id: str | None = None,
        query_document_id: str | None = None,
        exclude_same_document: bool = False,
    ) -> list[RetrievedChunk]:
        """Search by cosine similarity and apply document/type filters.

        ``document_id`` selects only one document. For peer comparisons, pass
        ``query_document_id`` with ``exclude_same_document=True`` or provide
        ``exclude_document_id`` directly.
        """
        if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        if exclude_same_document:
            if not query_document_id:
                raise ValueError(
                    "query_document_id is required when excluding the same document."
                )
            if exclude_document_id and exclude_document_id != query_document_id:
                raise ValueError(
                    "exclude_document_id conflicts with query_document_id."
                )
            exclude_document_id = query_document_id

        normalized_file_type: FileType | None = None
        if file_type is not None:
            try:
                normalized_file_type = FileType(file_type)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Unsupported file_type filter: {file_type}") from exc

        # Ask FAISS for all candidates because applying a filter after a small
        # top-k search could otherwise return fewer than the requested results.
        candidates = self.index_manager.store.search(
            query_embedding,
            top_k=max(1, self.index_manager.count),
            exclude_chunk_id=exclude_chunk_id,
        )
        results: list[RetrievedChunk] = []
        for candidate in candidates:
            chunk = self.index_manager.get_chunk(candidate.chunk_id)
            if chunk is None:
                # A missing record means the persisted alignment is broken.
                raise RuntimeError(
                    f"No metadata found for indexed chunk '{candidate.chunk_id}'."
                )
            if document_id is not None and chunk.document_id != document_id:
                continue
            if (
                exclude_document_id is not None
                and chunk.document_id == exclude_document_id
            ):
                continue
            if normalized_file_type is not None and chunk.file_type != normalized_file_type:
                continue
            results.append(RetrievedChunk(chunk=chunk, score=candidate.score))
            if len(results) == top_k:
                break
        return results
