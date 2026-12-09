"""Semantic evidence between written passages and MP4 transcripts."""

from __future__ import annotations

from typing import Sequence

from src.core.config import load_project_config
from src.core.schemas import FileType, SimilarityMatch, TextChunk
from src.detection.semantic_match import validate_similarity_threshold
from src.embeddings.embedder import EmbeddingBatch
from src.indexing.retriever import Retriever


class CrossModalMatchDetector:
    """Match PDF/DOCX passages to transcript chunks in the shared space.

    Results are evidence candidates, not proof of copying. ASR errors can
    change transcript wording, and chunk-level semantic matching can capture
    only part of a longer spoken or written passage.
    """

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
            settings.get("cross_modal", 0.76) if threshold is None else threshold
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
    ) -> list[SimilarityMatch]:
        """Find PDF/DOCX ↔ MP4 matches and preserve both source locations."""
        if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
            raise TypeError("chunks must be a sequence of TextChunk objects.")
        if not isinstance(embeddings, EmbeddingBatch):
            raise TypeError("embeddings must be an EmbeddingBatch.")
        chunk_list = list(chunks)
        if any(not isinstance(chunk, TextChunk) for chunk in chunk_list):
            raise TypeError("Every item in chunks must be a TextChunk.")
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
            if query_chunk.file_type in {FileType.PDF, FileType.DOCX}:
                targets = [(FileType.MP4, True)]
            elif query_chunk.file_type == FileType.MP4:
                targets = [(FileType.PDF, False), (FileType.DOCX, False)]
            else:
                continue

            for target_type, query_is_written in targets:
                retrieved = self.retriever.retrieve(
                    embeddings.vectors[row],
                    top_k=self.top_k,
                    file_type=target_type,
                    exclude_document_id=query_chunk.document_id,
                    exclude_chunk_id=query_chunk.chunk_id,
                )
                for candidate in retrieved:
                    if candidate.score < active_threshold:
                        continue
                    if query_is_written:
                        written_chunk = query_chunk
                        video_chunk_id = candidate.chunk_id
                        video_doc_id = candidate.document_id
                        video_passage = candidate.text
                        video_location = candidate.location
                    else:
                        written_chunk = candidate.chunk
                        video_chunk_id = query_chunk.chunk_id
                        video_doc_id = query_chunk.document_id
                        video_passage = query_chunk.text
                        video_location = query_chunk.location

                    match = SimilarityMatch(
                        query_document_id=written_chunk.document_id,
                        matched_document_id=video_doc_id,
                        query_chunk_id=written_chunk.chunk_id,
                        matched_chunk_id=video_chunk_id,
                        similarity_score=candidate.score,
                        query_passage=written_chunk.text,
                        matched_passage=video_passage,
                        query_location=written_chunk.location,
                        matched_location=video_location,
                        match_type="cross_modal",
                        explanation=(
                            f"Written {written_chunk.file_type.value.upper()} passage "
                            f"and spoken MP4 transcript have cosine similarity "
                            f"{candidate.score:.4f} (threshold {active_threshold:.4f}). "
                            "Transcript recognition errors and partial passage "
                            "overlap can affect this estimate; review both passages."
                        ),
                    )
                    key = (written_chunk.chunk_id, video_chunk_id)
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
