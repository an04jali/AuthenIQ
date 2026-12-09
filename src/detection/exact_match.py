"""Hash-based exact passage matching with normalized comparison text."""

from __future__ import annotations

import hashlib
from collections import defaultdict
from typing import Sequence

from src.core.config import load_project_config
from src.core.schemas import SimilarityMatch, TextChunk
from src.preprocessing.normalizer import TextNormalizer


class ExactMatchDetector:
    """Find identical normalized chunks across different documents.

    A SHA-256 lookup over minimum-length character windows finds candidate
    shared spans. Candidate windows are verified and extended to their longest
    common contiguous passage. Original chunk text and location are retained
    in the evidence; the explanation includes the normalized matched excerpt.
    Repeated copies of the same normalized passage inside one document pair
    are represented once to avoid inflating evidence counts.
    """

    def __init__(self, min_characters: int | None = None) -> None:
        configured = load_project_config()["thresholds"]["similarity"].get(
            "exact_min_characters", 30
        )
        self.min_characters = configured if min_characters is None else min_characters
        if (
            not isinstance(self.min_characters, int)
            or isinstance(self.min_characters, bool)
            or self.min_characters < 1
        ):
            raise ValueError("min_characters must be a positive integer.")

    @staticmethod
    def _digest(normalized_text: str) -> str:
        return hashlib.sha256(normalized_text.encode("utf-8")).hexdigest()

    @staticmethod
    def _extend_match(
        left_text: str,
        left_position: int,
        right_text: str,
        right_position: int,
        seed_length: int,
    ) -> tuple[int, int, int]:
        """Extend a verified equal seed and return starts plus span length."""
        left_start = left_position
        right_start = right_position
        while (
            left_start > 0
            and right_start > 0
            and left_text[left_start - 1] == right_text[right_start - 1]
        ):
            left_start -= 1
            right_start -= 1

        left_end = left_position + seed_length
        right_end = right_position + seed_length
        while (
            left_end < len(left_text)
            and right_end < len(right_text)
            and left_text[left_end] == right_text[right_end]
        ):
            left_end += 1
            right_end += 1
        return left_start, right_start, left_end - left_start

    def find_matches(self, chunks: Sequence[TextChunk]) -> list[SimilarityMatch]:
        """Return longest exact normalized spans shared across documents."""
        if isinstance(chunks, (str, bytes)) or not isinstance(chunks, Sequence):
            raise TypeError("chunks must be a sequence of TextChunk objects.")
        seen_chunk_ids: set[str] = set()
        # digest -> (source chunk, full normalized text, seed offset)
        lookup: dict[str, list[tuple[TextChunk, str, int]]] = defaultdict(list)
        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, TextChunk):
                raise TypeError(f"chunks[{index}] must be a TextChunk.")
            if chunk.chunk_id in seen_chunk_ids:
                raise ValueError(f"Duplicate chunk_id found: '{chunk.chunk_id}'.")
            seen_chunk_ids.add(chunk.chunk_id)

            normalized = TextNormalizer.normalize(chunk.text)
            if len(normalized) < self.min_characters:
                continue
            for position in range(len(normalized) - self.min_characters + 1):
                seed = normalized[position : position + self.min_characters]
                lookup[self._digest(seed)].append((chunk, normalized, position))

        # Keep the longest span for each ordered chunk pair. The SHA seeds are
        # only a candidate lookup; compare the actual strings before accepting.
        best_spans: dict[
            tuple[str, str], tuple[int, TextChunk, TextChunk, str]
        ] = {}
        for references in lookup.values():
            by_document: dict[str, list[tuple[TextChunk, str, int]]] = defaultdict(list)
            for reference in references:
                by_document[reference[0].document_id].append(reference)
            document_ids = sorted(by_document)
            for doc_index, left_doc_id in enumerate(document_ids):
                for right_doc_id in document_ids[doc_index + 1 :]:
                    for left, left_text, left_position in by_document[left_doc_id]:
                        for right, right_text, right_position in by_document[right_doc_id]:
                            if left.chunk_id == right.chunk_id:
                                continue
                            left_seed = left_text[
                                left_position : left_position + self.min_characters
                            ]
                            right_seed = right_text[
                                right_position : right_position + self.min_characters
                            ]
                            if left_seed != right_seed:
                                continue
                            _, _, span_length = self._extend_match(
                                left_text,
                                left_position,
                                right_text,
                                right_position,
                                self.min_characters,
                            )
                            key = (left.chunk_id, right.chunk_id)
                            current = best_spans.get(key)
                            if current is None or span_length > current[0]:
                                # Recompute the same start positions for excerpt.
                                left_start, _, _ = self._extend_match(
                                    left_text,
                                    left_position,
                                    right_text,
                                    right_position,
                                    self.min_characters,
                                )
                                excerpt = left_text[left_start : left_start + span_length]
                                best_spans[key] = (span_length, left, right, excerpt)

        # If a passage repeats at multiple offsets/chunks in one document pair,
        # retain the strongest unique excerpt once.
        best_by_passage: dict[
            tuple[str, str, str], tuple[int, TextChunk, TextChunk, str]
        ] = {}
        for span in best_spans.values():
            span_length, left, right, excerpt = span
            passage_key = (
                left.document_id,
                right.document_id,
                self._digest(excerpt),
            )
            current = best_by_passage.get(passage_key)
            rank = (left.chunk_index, left.chunk_id, right.chunk_index, right.chunk_id)
            if current is None or span_length > current[0] or (
                span_length == current[0]
                and rank
                < (
                    current[1].chunk_index,
                    current[1].chunk_id,
                    current[2].chunk_index,
                    current[2].chunk_id,
                )
            ):
                best_by_passage[passage_key] = span

        matches = [
            SimilarityMatch(
                query_document_id=left.document_id,
                matched_document_id=right.document_id,
                query_chunk_id=left.chunk_id,
                matched_chunk_id=right.chunk_id,
                similarity_score=1.0,
                query_passage=left.text,
                matched_passage=right.text,
                query_location=left.location,
                matched_location=right.location,
                match_type="exact",
                explanation=(
                    "An exact normalized passage of "
                    f"{span_length} characters was found: {excerpt!r}. "
                    "Original source chunks are retained as the passages."
                ),
            )
            for span_length, left, right, excerpt in best_by_passage.values()
        ]
        return sorted(
            matches,
            key=lambda match: (
                match.query_document_id,
                match.matched_document_id,
                match.query_chunk_id,
                match.matched_chunk_id,
            ),
        )
