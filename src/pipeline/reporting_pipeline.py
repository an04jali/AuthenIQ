"""Connect detector outputs to explainability and validated report schemas."""

from __future__ import annotations

from dataclasses import asdict, is_dataclass
import math
from typing import Any, Mapping, Sequence

from src.core.config import load_project_config
from src.core.schemas import (
    ExtractedDocument,
    IntegrityReport,
    IntegrityScores,
    RiskLevel,
    SimilarityMatch,
    TextChunk,
)
from src.detection.ai_content_detector import AIContentAssessment
from src.detection.external_similarity import ExternalSimilarityMatch
from src.detection.peer_similarity import PeerSimilarityResult
from src.explainability.evidence_extractor import EvidenceExtractor
from src.explainability.explanation_engine import ExplanationEngine
from src.preprocessing.normalizer import TextNormalizer


class ReportPipelineError(RuntimeError):
    """Raised when detector outputs cannot be assembled into a valid report."""


class DocumentReportPipeline:
    """Assemble one ``IntegrityReport`` from existing detection results.

    Overall risk is based only on plagiarism-related peer/external similarity:
    ``risk_signal = max(peer_percentage, external_percentage)``. The AI-content
    surface indicator is reported separately and does not raise plagiarism risk.
    """

    def __init__(
        self,
        evidence_extractor: EvidenceExtractor | None = None,
        explanation_engine: ExplanationEngine | None = None,
    ) -> None:
        self.evidence_extractor = evidence_extractor or EvidenceExtractor()
        self.explanation_engine = explanation_engine or ExplanationEngine()
        risk = load_project_config()["thresholds"]["integrity_risk"]
        self.low_max = float(risk["low_max"])
        self.medium_max = float(risk["medium_max"])
        if not (
            math.isfinite(self.low_max)
            and math.isfinite(self.medium_max)
            and 0 <= self.low_max < self.medium_max <= 100
        ):
            raise ValueError("Integrity risk thresholds must satisfy 0 <= low < medium <= 100.")

    @staticmethod
    def _external_percentage(
        chunks: Sequence[TextChunk], matches: Sequence[ExternalSimilarityMatch]
    ) -> float:
        if not chunks:
            return 0.0
        weights = {
            chunk.chunk_id: max(
                chunk.token_count,
                len(TextNormalizer.normalize(chunk.text).split()),
                1,
            )
            for chunk in chunks
        }
        query_ids = set(weights)
        best: dict[str, float] = {}
        for item in matches:
            evidence = item.evidence
            if evidence.query_chunk_id not in query_ids:
                continue
            best[evidence.query_chunk_id] = max(
                best.get(evidence.query_chunk_id, 0.0), evidence.similarity_score
            )
        denominator = sum(weights.values())
        numerator = sum(
            weight * best.get(chunk_id, 0.0)
            for chunk_id, weight in weights.items()
        )
        return min(100.0, max(0.0, 100.0 * numerator / denominator))

    @staticmethod
    def _source_payload(source: Any) -> dict[str, Any]:
        if is_dataclass(source):
            payload = asdict(source)
        elif isinstance(source, Mapping):
            payload = dict(source)
        else:
            return {}
        return payload

    def _risk_level(self, peer: float, external: float) -> RiskLevel:
        signal = max(peer, external)
        if signal <= self.low_max:
            return RiskLevel.LOW
        if signal <= self.medium_max:
            return RiskLevel.MEDIUM
        return RiskLevel.HIGH

    def build_report(
        self,
        document: ExtractedDocument,
        chunks: Sequence[TextChunk],
        *,
        peer_result: PeerSimilarityResult | None = None,
        external_matches: Sequence[ExternalSimilarityMatch] = (),
        multimodal_matches: Sequence[SimilarityMatch] = (),
        ai_assessment: AIContentAssessment | None = None,
        document_names: Mapping[str, str] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> IntegrityReport:
        """Build an explainable report without rerunning detectors."""
        if not isinstance(document, ExtractedDocument):
            raise TypeError("document must be an ExtractedDocument.")
        chunk_list = list(chunks)
        if any(not isinstance(chunk, TextChunk) for chunk in chunk_list):
            raise TypeError("chunks must contain only TextChunk objects.")
        if any(chunk.document_id != document.document_id for chunk in chunk_list):
            raise ValueError("All report chunks must belong to the evaluated document.")
        if peer_result is not None and peer_result.document_id not in {
            None,
            document.document_id,
        }:
            raise ValueError("Peer result document_id does not match the report document.")
        if any(not isinstance(item, ExternalSimilarityMatch) for item in external_matches):
            raise TypeError("external_matches must contain ExternalSimilarityMatch items.")
        if any(not isinstance(match, SimilarityMatch) for match in multimodal_matches):
            raise TypeError("multimodal_matches must contain SimilarityMatch items.")
        if ai_assessment is not None and not isinstance(ai_assessment, AIContentAssessment):
            raise TypeError("ai_assessment must be an AIContentAssessment or None.")

        peer_percentage = (
            peer_result.similarity_percentage if peer_result is not None else 0.0
        )
        if not math.isfinite(peer_percentage) or not 0 <= peer_percentage <= 100:
            raise ValueError("Peer similarity percentage must be finite and in [0, 100].")
        external_percentage = self._external_percentage(chunk_list, external_matches)

        names = dict(document_names or {})
        names[document.document_id] = document.file_name
        for chunk in chunk_list:
            names.setdefault(chunk.document_id, chunk.file_name)
        combined_metadata: dict[str, Any] = {
            "document_name": document.file_name,
            "file_type": document.file_type.value,
            "extraction_success": document.extraction_success,
            "document_names": names,
            "risk_calculation": (
                "Risk level uses max(peer similarity percentage, external "
                "similarity percentage); the AI-content indicator is excluded."
            ),
        }
        if metadata:
            combined_metadata.update(dict(metadata))
        per_peer = {
            item.matched_document_id: item.similarity_percentage
            for item in (peer_result.matched_documents if peer_result else ())
        }
        combined_metadata["peer_similarity_by_document"] = per_peer
        source_metadata: dict[str, Any] = {}
        for item in external_matches:
            source_metadata[item.evidence.matched_document_id] = self._source_payload(
                item.source_metadata
            )
        combined_metadata["external_sources"] = source_metadata
        if ai_assessment is None:
            ai_score = None
            ai_status = "not_assessed"
        else:
            ai_score = ai_assessment.indicator_score
            ai_status = ai_assessment.status
            combined_metadata["ai_content_features"] = asdict(ai_assessment.features)

        raw_external_matches = [
            item.evidence.model_copy(
                update={
                    "source_name": item.source_name,
                    "matched_document_name": (
                        item.evidence.matched_document_name or item.source_name
                    ),
                }
            )
            for item in external_matches
        ]
        provisional = IntegrityReport(
            document_id=document.document_id,
            total_integrity_risk=self._risk_level(
                peer_percentage, external_percentage
            ),
            scores=IntegrityScores(
                peer_similarity_percentage=peer_percentage,
                external_similarity_percentage=external_percentage,
                ai_generated_probability=None,
                ai_content_indicator_score=ai_score,
                ai_content_indicator_status=ai_status,
            ),
            peer_matches=list(peer_result.matches if peer_result else ()),
            external_matches=raw_external_matches,
            multimodal_matches=list(multimodal_matches),
            explanations=[],
            metadata=combined_metadata,
        )

        evidence = self.evidence_extractor.extract(provisional, names)
        explanations = self.explanation_engine.explain(evidence)
        if not explanations:
            explanations.append(
                "No exact, semantic, external-reference, or cross-modal matches "
                "were returned by the configured detectors."
            )
        if ai_assessment is not None:
            explanations.append(ai_assessment.explanation)
        explanations.append(
            "AI-content indicators are separate from plagiarism evidence and do "
            "not affect the overall integrity risk level."
        )

        return provisional.model_copy(
            update={
                "peer_matches": [
                    item.match for item in evidence if item.report_group == "peer"
                ],
                "external_matches": [
                    item.match for item in evidence if item.report_group == "external"
                ],
                "multimodal_matches": [
                    item.match
                    for item in evidence
                    if item.report_group == "multimodal"
                ],
                "explanations": explanations,
            }
        )
