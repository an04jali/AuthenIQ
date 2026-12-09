"""Peer-submission similarity aggregation with deduplicated evidence."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from src.core.schemas import FileType, SimilarityMatch, TextChunk
from src.detection.exact_match import ExactMatchDetector
from src.detection.semantic_match import SemanticMatchDetector
from src.embeddings.embedder import EmbeddingBatch
from src.preprocessing.normalizer import TextNormalizer


@dataclass(frozen=True)
class PeerDocumentSimilarity:
    """Evidence and score against one other submission."""

    matched_document_id: str
    similarity_percentage: float
    matches: tuple[SimilarityMatch, ...]


@dataclass(frozen=True)
class PeerSimilarityResult:
    """Weighted peer score and per-submission evidence for one document."""

    document_id: str | None
    similarity_percentage: float
    matched_documents: tuple[PeerDocumentSimilarity, ...]
    matches: tuple[SimilarityMatch, ...]


def _reverse_match(match: SimilarityMatch) -> SimilarityMatch:
    """Orient an undirected match so the requested submission is the query."""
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


class PeerSimilarityAnalyzer:
    """Compare one submission with the indexed peer corpus.

    Document score formula:

    ``100 * sum(weight_i * best_similarity_i) / sum(weight_i)``

    Here ``best_similarity_i`` is the highest accepted exact or semantic
    score for query chunk ``i`` across peer submissions, or zero if unmatched.
    ``weight_i`` is the chunk's token_count, falling back to its normalized
    whitespace word count and then one. Overlapping chunks count as separate
    chunk occurrences, so this is a chunk-weighted estimate rather than a
    character-coverage measure. The same query chunk contributes once to the
    overall score and at most once to each peer-document score.
    """

    def __init__(
        self,
        semantic_detector: SemanticMatchDetector,
        exact_detector: ExactMatchDetector | None = None,
    ) -> None:
        if not isinstance(semantic_detector, SemanticMatchDetector):
            raise TypeError("semantic_detector must be a SemanticMatchDetector.")
        self.semantic_detector = semantic_detector
        self.exact_detector = exact_detector or ExactMatchDetector()

    @staticmethod
    def _weights(chunks: Sequence[TextChunk]) -> dict[str, int]:
        weights: dict[str, int] = {}
        for chunk in chunks:
            word_count = len(TextNormalizer.normalize(chunk.text).split())
            weights[chunk.chunk_id] = max(chunk.token_count, word_count, 1)
        return weights

    @staticmethod
    def _weighted_percentage(
        weights: dict[str, int], matches: Sequence[SimilarityMatch]
    ) -> float:
        if not weights:
            return 0.0
        best_by_chunk: dict[str, float] = {}
        for match in matches:
            best_by_chunk[match.query_chunk_id] = max(
                best_by_chunk.get(match.query_chunk_id, 0.0),
                match.similarity_score,
            )
        numerator = sum(
            weight * best_by_chunk.get(chunk_id, 0.0)
            for chunk_id, weight in weights.items()
        )
        denominator = sum(weights.values())
        return min(100.0, max(0.0, 100.0 * numerator / denominator))

    def analyze(
        self,
        document_chunks: Sequence[TextChunk],
        embeddings: EmbeddingBatch,
    ) -> PeerSimilarityResult:
        """Return overall and per-peer scores with exact/semantic passages."""
        if isinstance(document_chunks, (str, bytes)) or not isinstance(
            document_chunks, Sequence
        ):
            raise TypeError("document_chunks must be a sequence of TextChunk objects.")
        chunks = list(document_chunks)
        if not chunks:
            if not isinstance(embeddings, EmbeddingBatch) or embeddings.chunk_ids:
                raise ValueError("Empty document chunks require an empty EmbeddingBatch.")
            return PeerSimilarityResult(None, 0.0, (), ())
        if any(not isinstance(chunk, TextChunk) for chunk in chunks):
            raise TypeError("Every item in document_chunks must be a TextChunk.")
        document_ids = {chunk.document_id for chunk in chunks}
        if len(document_ids) != 1:
            raise ValueError("document_chunks must all belong to one document.")
        document_id = next(iter(document_ids))

        semantic_matches = self.semantic_detector.find_matches(chunks, embeddings)

        # Merge the query chunks into indexed metadata by ID. This also works
        # before the query document has been committed to the index.
        indexed_chunks = self.semantic_detector.retriever.index_manager.chunks_in_index_order()
        corpus_by_id = {chunk.chunk_id: chunk for chunk in indexed_chunks}
        corpus_by_id.update({chunk.chunk_id: chunk for chunk in chunks})
        exact_matches = self.exact_detector.find_matches(list(corpus_by_id.values()))
        exact_matches = [
            match
            for match in exact_matches
            if document_id in {match.query_document_id, match.matched_document_id}
        ]

        query_ids = {chunk.chunk_id for chunk in chunks}
        oriented: dict[tuple[str, str], SimilarityMatch] = {}
        for raw_match in [*semantic_matches, *exact_matches]:
            if document_id not in {
                raw_match.query_document_id,
                raw_match.matched_document_id,
            }:
                continue
            match = (
                raw_match
                if raw_match.query_document_id == document_id
                else _reverse_match(raw_match)
            )
            if match.query_chunk_id not in query_ids:
                continue
            if match.query_document_id == match.matched_document_id:
                continue
            key = tuple(sorted((match.query_chunk_id, match.matched_chunk_id)))
            current = oriented.get(key)
            if current is None or (
                match.match_type == "exact" and current.match_type != "exact"
            ) or match.similarity_score > current.similarity_score:
                oriented[key] = match

        evidence = list(oriented.values())
        weights = self._weights(chunks)
        grouped: dict[str, list[SimilarityMatch]] = {}
        for match in evidence:
            grouped.setdefault(match.matched_document_id, []).append(match)
        peer_results = [
            PeerDocumentSimilarity(
                matched_document_id=peer_id,
                similarity_percentage=self._weighted_percentage(weights, matches),
                matches=tuple(
                    sorted(matches, key=lambda match: (match.query_chunk_id, match.matched_chunk_id))
                ),
            )
            for peer_id, matches in grouped.items()
        ]
        peer_results.sort(
            key=lambda result: (-result.similarity_percentage, result.matched_document_id)
        )
        return PeerSimilarityResult(
            document_id=document_id,
            similarity_percentage=self._weighted_percentage(weights, evidence),
            matched_documents=tuple(peer_results),
            matches=tuple(
                sorted(
                    evidence,
                    key=lambda match: (
                        match.matched_document_id,
                        match.query_chunk_id,
                        match.matched_chunk_id,
                    ),
                )
            ),
        )
