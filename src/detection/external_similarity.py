"""Exact and semantic search against an explicitly marked local reference index."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from src.core.config import load_project_config
from src.core.schemas import SimilarityMatch, TextChunk
from src.detection.exact_match import ExactMatchDetector
from src.detection.semantic_match import validate_similarity_threshold
from src.embeddings.embedder import EmbeddingBatch
from src.indexing.retriever import Retriever


@dataclass(frozen=True)
class ReferenceSourceMetadata:
    """Provenance supplied by the local reference-corpus manifest."""

    source_name: str
    source_uri: str | None = None
    publisher: str | None = None
    license: str | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExternalSimilarityMatch:
    """A similarity evidence record enriched with reference provenance."""

    evidence: SimilarityMatch
    source_name: str
    source_metadata: ReferenceSourceMetadata

    @property
    def score(self) -> float:
        return self.evidence.similarity_score

    @property
    def match_type(self) -> str:
        return self.evidence.match_type


class ExternalSimilarityDetector:
    """Compare submissions only with document IDs designated as references.

    The supplied ``Retriever`` may point at an index containing both peers and
    reference documents. ``reference_document_ids`` is the allow-list that
    prevents peer submissions from appearing as external sources. Provenance
    is supplied separately because the current ``TextChunk`` schema does not
    contain external-source fields.
    """

    def __init__(
        self,
        retriever: Retriever,
        reference_document_ids: Iterable[str] | None = None,
        reference_sources: Mapping[
            str, ReferenceSourceMetadata | Mapping[str, Any]
        ] | None = None,
        *,
        semantic_threshold: float | None = None,
        top_k: int | None = None,
        exact_detector: ExactMatchDetector | None = None,
    ) -> None:
        if not isinstance(retriever, Retriever):
            raise TypeError("retriever must be a Retriever.")
        settings = load_project_config()["thresholds"]["similarity"]
        self.retriever = retriever
        self.reference_sources = dict(reference_sources or {})
        if reference_document_ids is None:
            reference_document_ids = self.reference_sources.keys()
        self.reference_document_ids = frozenset(reference_document_ids)
        if any(not isinstance(item, str) or not item.strip() for item in self.reference_document_ids):
            raise ValueError("reference_document_ids must contain non-empty strings.")
        self.semantic_threshold = validate_similarity_threshold(
            settings.get("semantic_external", 0.78)
            if semantic_threshold is None
            else semantic_threshold
        )
        self.top_k = settings.get("candidate_limit", 10) if top_k is None else top_k
        if not isinstance(self.top_k, int) or isinstance(self.top_k, bool) or self.top_k < 1:
            raise ValueError("top_k must be a positive integer.")
        self.exact_detector = exact_detector or ExactMatchDetector()

    def _source_metadata(self, document_id: str, file_name: str) -> ReferenceSourceMetadata:
        configured = self.reference_sources.get(document_id)
        if isinstance(configured, ReferenceSourceMetadata):
            return configured
        if configured is None:
            return ReferenceSourceMetadata(source_name=file_name)
        if not isinstance(configured, Mapping):
            raise TypeError(
                f"Reference metadata for '{document_id}' must be a mapping "
                "or ReferenceSourceMetadata."
            )
        additional = configured.get("metadata", {})
        if not isinstance(additional, Mapping):
            raise ValueError(
                f"Reference metadata field 'metadata' for '{document_id}' "
                "must be a mapping."
            )
        return ReferenceSourceMetadata(
            source_name=str(configured.get("source_name") or file_name),
            source_uri=configured.get("source_uri"),
            publisher=configured.get("publisher"),
            license=configured.get("license"),
            metadata=dict(additional),
        )

    @staticmethod
    def _reverse(match: SimilarityMatch) -> SimilarityMatch:
        return match.model_copy(
            update={
                "query_document_id": match.matched_document_id,
                "matched_document_id": match.query_document_id,
                "query_chunk_id": match.matched_chunk_id,
                "matched_chunk_id": match.query_chunk_id,
                "query_passage": match.matched_passage,
                "matched_passage": match.query_passage,
                "query_location": match.matched_location,
                "matched_location": match.query_location,
            }
        )

    def find_matches(
        self,
        submission_chunks: Sequence[TextChunk],
        embeddings: EmbeddingBatch,
        *,
        threshold: float | None = None,
    ) -> list[ExternalSimilarityMatch]:
        """Return exact and thresholded semantic reference evidence.

        Empty submission batches and empty reference allow-lists return no
        matches. Exact matches take precedence over semantic evidence for an
        identical query/reference chunk pair to avoid duplicate counts.
        """
        if isinstance(submission_chunks, (str, bytes)) or not isinstance(
            submission_chunks, Sequence
        ):
            raise TypeError("submission_chunks must be a sequence of TextChunk objects.")
        if not isinstance(embeddings, EmbeddingBatch):
            raise TypeError("embeddings must be an EmbeddingBatch.")
        query_chunks = list(submission_chunks)
        if any(not isinstance(chunk, TextChunk) for chunk in query_chunks):
            raise TypeError("Every item in submission_chunks must be a TextChunk.")
        if tuple(chunk.chunk_id for chunk in query_chunks) != embeddings.chunk_ids:
            raise ValueError("Chunk order must match EmbeddingBatch.chunk_ids.")
        if len(set(embeddings.chunk_ids)) != len(embeddings.chunk_ids):
            raise ValueError("Submission contains duplicate chunk IDs.")
        active_threshold = validate_similarity_threshold(
            self.semantic_threshold if threshold is None else threshold
        )
        if not query_chunks or not self.reference_document_ids:
            return []

        manager = self.retriever.index_manager
        reference_chunks = [
            chunk
            for chunk in manager.chunks_in_index_order()
            if chunk.document_id in self.reference_document_ids
        ]
        if not reference_chunks:
            return []
        query_document_ids = {chunk.document_id for chunk in query_chunks}
        reference_chunks = [
            chunk for chunk in reference_chunks
            if chunk.document_id not in query_document_ids
        ]
        if not reference_chunks:
            return []

        reference_ids = {chunk.chunk_id for chunk in reference_chunks}
        query_ids = {chunk.chunk_id for chunk in query_chunks}
        if reference_ids.intersection(query_ids):
            raise ValueError("Submission and reference chunk IDs must be unique.")

        evidence_by_pair: dict[tuple[str, str], SimilarityMatch] = {}
        exact_corpus = [*query_chunks, *reference_chunks]
        for match in self.exact_detector.find_matches(exact_corpus):
            if match.query_document_id in query_document_ids and match.matched_document_id in self.reference_document_ids:
                oriented = match
            elif match.matched_document_id in query_document_ids and match.query_document_id in self.reference_document_ids:
                oriented = self._reverse(match)
            else:
                continue
            if oriented.matched_chunk_id not in reference_ids:
                continue
            oriented = oriented.model_copy(update={"match_type": "external_exact"})
            evidence_by_pair[(oriented.query_chunk_id, oriented.matched_chunk_id)] = oriented

        # Retrieve the full candidate set before the reference allow-list is
        # applied. Otherwise internal peer hits could crowd reference hits out
        # of a small global top-k window.
        candidate_count = max(1, manager.count)
        for row, query_chunk in enumerate(query_chunks):
            candidates = self.retriever.retrieve(
                embeddings.vectors[row],
                top_k=candidate_count,
                exclude_document_id=query_chunk.document_id,
                exclude_chunk_id=query_chunk.chunk_id,
            )
            accepted = 0
            for candidate in candidates:
                if candidate.document_id not in self.reference_document_ids:
                    continue
                if candidate.document_id in query_document_ids:
                    continue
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
                    match_type="external_semantic",
                    explanation=(
                        f"Reference passage has cosine similarity {candidate.score:.4f}; "
                        f"threshold is {active_threshold:.4f}. Source: "
                        f"{self._source_metadata(candidate.document_id, candidate.chunk.file_name).source_name}."
                    ),
                )
                key = (query_chunk.chunk_id, candidate.chunk_id)
                existing = evidence_by_pair.get(key)
                if existing is None or match.similarity_score > existing.similarity_score:
                    evidence_by_pair[key] = match
                accepted += 1
                if accepted >= self.top_k:
                    break

        output: list[ExternalSimilarityMatch] = []
        reference_by_id = {chunk.chunk_id: chunk for chunk in reference_chunks}
        for match in evidence_by_pair.values():
            reference_chunk = reference_by_id.get(match.matched_chunk_id)
            if reference_chunk is None:
                continue
            output.append(
                ExternalSimilarityMatch(
                    evidence=match,
                    source_name=self._source_metadata(
                        match.matched_document_id, reference_chunk.file_name
                    ).source_name,
                    source_metadata=self._source_metadata(
                        match.matched_document_id, reference_chunk.file_name
                    ),
                )
            )
        return sorted(
            output,
            key=lambda item: (
                item.evidence.query_document_id,
                item.evidence.query_chunk_id,
                item.evidence.matched_document_id,
                item.evidence.matched_chunk_id,
                item.evidence.match_type,
            ),
        )
