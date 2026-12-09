"""Thresholded semantic matching using the existing FAISS retriever."""

from __future__ import annotations

import math
from typing import Sequence

from src.core.config import load_project_config
from src.core.schemas import SimilarityMatch, TextChunk
from src.embeddings.embedder import EmbeddingBatch
from src.indexing.retriever import Retriever


def validate_similarity_threshold(threshold: float) -> float:
    """Validate a cosine-similarity threshold in the configured range [0, 1]."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)):
        raise ValueError("similarity threshold must be a number from 0 to 1.")
    value = float(threshold)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("similarity threshold must be finite and in [0, 1].")
    return value


class SemanticMatchDetector:
    """Find semantically similar chunks using cosine scores from FAISS."""

    def __init__(
        self,
        retriever: Retriever,
        threshold: float | None = None,
        top_k: int | None = None,
    ) -> None:
        if not isinstance(retriever, Retriever):
            raise TypeError("retriever must be a Retriever.")
        settings = load_project_config()["thresholds"]["similarity"]
        self.retriever = retriever
        self.threshold = validate_similarity_threshold(
            settings.get("semantic_peer", 0.78) if threshold is None else threshold
        )
        self.top_k = settings.get("candidate_limit", 10) if top_k is None else top_k
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool) or self.top_k < 1:
            raise ValueError("top_k must be a positive integer.")

    def find_matches(
        self,
        chunks: Sequence[TextChunk],
        embeddings: EmbeddingBatch,
        *,
        threshold: float | None = None,
        exclude_same_document: bool = True,
    ) -> list[SimilarityMatch]:
        """Compare query chunks with indexed candidates and return evidence.

        Query metadata order must exactly match ``EmbeddingBatch.chunk_ids``.
        Self chunks are always excluded; same-document passages are excluded
        by default for peer comparison.
        """
        if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
            raise TypeError("chunks must be a sequence of TextChunk objects.")
        if not isinstance(embeddings, EmbeddingBatch):
            raise TypeError("embeddings must be an EmbeddingBatch.")
        chunk_list = list(chunks)
        for index, chunk in enumerate(chunk_list):
            if not isinstance(chunk, TextChunk):
                raise TypeError(f"chunks[{index}] must be a TextChunk.")
        if tuple(chunk.chunk_id for chunk in chunk_list) != embeddings.chunk_ids:
            raise ValueError("Chunk order must match EmbeddingBatch.chunk_ids.")
        if len(set(embeddings.chunk_ids)) != len(embeddings.chunk_ids):
            raise ValueError("Query contains duplicate chunk IDs.")
        active_threshold = validate_similarity_threshold(
            self.threshold if threshold is None else threshold
        )
        if not chunk_list:
            return []

        found: dict[tuple[str, str], SimilarityMatch] = {}
        for row, query_chunk in enumerate(chunk_list):
            retrieved = self.retriever.retrieve(
                embeddings.vectors[row],
                top_k=self.top_k,
                exclude_document_id=(
                    query_chunk.document_id if exclude_same_document else None
                ),
                exclude_chunk_id=query_chunk.chunk_id,
            )
            for candidate in retrieved:
                if candidate.score < active_threshold:
                    continue
                match = SimilarityMatch(
                    query_document_id=query_chunk.document_id,
                    matched_document_id=candidate.document_id,
                    query_chunk_id=query_chunk.chunk_id,
                    matched_chunk_id=candidate.chunk_id,
                    similarity_score=candidate.score,
                    query_passage=query_chunk.text,
                    matched_passage=candidate.text,
                    query_location=query_chunk.location,
                    matched_location=candidate.location,
                    match_type="semantic_peer",
                    explanation=(
                        f"Cosine similarity {candidate.score:.4f} meets "
                        f"the configured threshold {active_threshold:.4f}."
                    ),
                )
                key = tuple(sorted((query_chunk.chunk_id, candidate.chunk_id)))
                existing = found.get(key)
                if existing is None or match.similarity_score > existing.similarity_score:
                    found[key] = match

        return sorted(
            found.values(),
            key=lambda match: (
                match.query_document_id,
                match.matched_document_id,
                match.query_chunk_id,
                match.matched_chunk_id,
            ),
        )
