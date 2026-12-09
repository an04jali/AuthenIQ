"""Collect, label, enrich, and conservatively deduplicate report evidence."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from src.core.schemas import IntegrityReport, SimilarityMatch
from src.explainability.citation_mapper import CitationMapper
from src.preprocessing.normalizer import TextNormalizer


@dataclass(frozen=True)
class ExplainableEvidence:
    """A report match with resolved names, citations, and source provenance."""

    category: str
    report_group: str
    match: SimilarityMatch
    query_citation: str
    matched_citation: str
    source_metadata: Mapping[str, Any] = field(default_factory=dict)


class EvidenceExtractor:
    """Extract evidence from ``IntegrityReport`` using only known metadata.

    Exact duplicate pairs are collapsed. Nested passages are collapsed only
    when both query and matched passages are contained in the longer evidence
    and both source locations agree; otherwise separate evidence is retained.
    Without character offsets the extractor does not guess at partial overlap.
    """

    def __init__(self, citation_mapper: CitationMapper | None = None) -> None:
        self.citation_mapper = citation_mapper or CitationMapper()

    @staticmethod
    def _category(match: SimilarityMatch, group: str) -> str:
        if group == "external" or match.match_type.startswith("external_"):
            return "external_reference"
        if group == "multimodal" or match.match_type == "cross_modal":
            return "cross_modal"
        if match.match_type == "exact":
            return "exact_match"
        if match.match_type == "semantic_peer":
            return "semantic_candidate"
        return "similarity_candidate"

    @staticmethod
    def _source_metadata(report: IntegrityReport, document_id: str) -> dict[str, Any]:
        source_map = report.metadata.get("external_sources", {})
        if not isinstance(source_map, Mapping):
            return {}
        source = source_map.get(document_id, {})
        return dict(source) if isinstance(source, Mapping) else {}

    @staticmethod
    def _prefer(candidate: ExplainableEvidence, current: ExplainableEvidence) -> bool:
        if candidate.match.match_type.endswith("exact") and not current.match.match_type.endswith("exact"):
            return True
        if current.match.match_type.endswith("exact") and not candidate.match.match_type.endswith("exact"):
            return False
        return candidate.match.similarity_score > current.match.similarity_score

    @staticmethod
    def _same_location(left: SimilarityMatch, right: SimilarityMatch) -> bool:
        return (
            left.query_location == right.query_location
            and left.matched_location == right.matched_location
        )

    @staticmethod
    def _nested_passages(left: SimilarityMatch, right: SimilarityMatch) -> bool:
        left_query = TextNormalizer.normalize(left.query_passage)
        right_query = TextNormalizer.normalize(right.query_passage)
        left_match = TextNormalizer.normalize(left.matched_passage)
        right_match = TextNormalizer.normalize(right.matched_passage)
        return (
            (left_query in right_query or right_query in left_query)
            and (left_match in right_match or right_match in left_match)
        )

    def extract(
        self,
        report: IntegrityReport,
        document_names: Mapping[str, str] | None = None,
    ) -> list[ExplainableEvidence]:
        """Return report evidence with source citations and document labels."""
        if not isinstance(report, IntegrityReport):
            raise TypeError("report must be an IntegrityReport.")
        names = dict(document_names or {})
        metadata_names = report.metadata.get("document_names", {})
        if isinstance(metadata_names, Mapping):
            names = {**metadata_names, **names}

        grouped = (
            ("peer", report.peer_matches),
            ("external", report.external_matches),
            ("multimodal", report.multimodal_matches),
        )
        evidence: list[ExplainableEvidence] = []
        for group, matches in grouped:
            for match in matches:
                query_name = match.query_document_name or names.get(
                    match.query_document_id
                )
                matched_name = match.matched_document_name or names.get(
                    match.matched_document_id
                )
                source_metadata = (
                    self._source_metadata(report, match.matched_document_id)
                    if group == "external" or match.match_type.startswith("external_")
                    else {}
                )
                source_name = match.source_name or source_metadata.get("source_name")
                if source_name and not matched_name and group == "external":
                    matched_name = str(source_name)
                enriched = match.model_copy(
                    update={
                        "query_document_name": query_name,
                        "matched_document_name": matched_name,
                        "source_name": source_name,
                    }
                )
                resolved_query = self.citation_mapper.document_name(
                    enriched.query_document_id,
                    {enriched.query_document_id: query_name or ""},
                )
                resolved_match = self.citation_mapper.document_name(
                    enriched.matched_document_id,
                    {enriched.matched_document_id: matched_name or ""},
                )
                evidence.append(
                    ExplainableEvidence(
                        category=self._category(enriched, group),
                        report_group=group,
                        match=enriched,
                        query_citation=self.citation_mapper.format_location(
                            enriched.query_location, resolved_query
                        ),
                        matched_citation=self.citation_mapper.format_location(
                            enriched.matched_location, resolved_match
                        ),
                        source_metadata=source_metadata,
                    )
                )

        # First collapse repeated detector output for the same pair within a
        # category, preferring exact evidence over semantic evidence.
        by_pair: dict[tuple[str, str, str, str], ExplainableEvidence] = {}
        for item in evidence:
            match = item.match
            key = (
                item.report_group,
                match.query_document_id,
                match.matched_document_id,
                match.query_chunk_id,
                match.matched_chunk_id,
            )
            current = by_pair.get(key)
            if current is None or self._prefer(item, current):
                by_pair[key] = item

        # Then remove only safely nested passage duplicates at the same source
        # locations. Partial overlap without offsets remains separate evidence.
        deduplicated: list[ExplainableEvidence] = []
        for item in sorted(
            by_pair.values(),
            key=lambda value: (
                value.category,
                value.match.query_document_id,
                value.match.matched_document_id,
                -len(value.match.query_passage),
                value.match.query_chunk_id,
            ),
        ):
            redundant = False
            for prior in deduplicated:
                if (
                    prior.report_group == item.report_group
                    and prior.match.query_document_id == item.match.query_document_id
                    and prior.match.matched_document_id == item.match.matched_document_id
                    and self._same_location(prior.match, item.match)
                    and self._nested_passages(prior.match, item.match)
                ):
                    redundant = True
                    break
            if not redundant:
                deduplicated.append(item)

        return deduplicated
