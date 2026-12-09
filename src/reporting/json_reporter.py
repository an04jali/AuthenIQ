"""Validated, deterministic JSON report serialization."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Literal, Mapping

from pydantic import BaseModel, ConfigDict

from src.core.schemas import IntegrityReport
from src.core.schemas import RiskLevel, SimilarityMatch, SourceLocation, SourceType
from src.explainability.citation_mapper import CitationMapper
from src.reporting._atomic import atomic_write_text, safe_filename_component


class JsonReportError(RuntimeError):
    """Raised when report validation or serialization fails."""


class FailedDocumentReport(BaseModel):
    """A per-document failure artifact for batch processing."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    document_name: str
    status: str = "failed"
    error_message: str
    generated_at: datetime


class AssessmentLocation(BaseModel):
    """Locations in the Unstop JSON shape, with only observed fields set."""

    model_config = ConfigDict(extra="forbid")

    query_page: int | None = None
    matched_page: int | None = None
    query_paragraph_index: int | None = None
    matched_paragraph_index: int | None = None
    query_timestamp: str | None = None
    matched_timestamp: str | None = None
    query_start_seconds: float | None = None
    query_end_seconds: float | None = None
    matched_start_seconds: float | None = None
    matched_end_seconds: float | None = None
    status: Literal["available", "partial", "unavailable"]


class AssessmentMatch(BaseModel):
    """A detector match serialized in the assessment's passage layout."""

    model_config = ConfigDict(extra="forbid")

    query_document_id: str
    matched_document_id: str
    query_file: str | None = None
    matched_file: str | None = None
    similarity_score: float
    match_type: str
    query_passage: str
    matched_passage: str
    location: AssessmentLocation
    source_name: str | None = None
    explanation: str = ""


class AssessmentScores(BaseModel):
    """Separate plagiarism signals from the uncalibrated AI indicator."""

    model_config = ConfigDict(extra="forbid")

    peer_similarity_percentage: float
    external_similarity_percentage: float
    # Kept to mirror the assessment example. Current heuristic reports null.
    ai_generated_probability: float | None = None
    ai_content_indicator_score: float | None = None
    ai_content_indicator_status: str = "not_assessed"


class AssessmentJSONReport(BaseModel):
    """Validated output report following the attached assessment example."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    document_id: str
    total_integrity_risk: RiskLevel
    scores: AssessmentScores
    peer_matches: list[AssessmentMatch]
    external_matches: list[AssessmentMatch]
    multimodal_matches: list[AssessmentMatch]
    explanations: str
    metadata: dict[str, Any]
    generated_at: datetime


class JsonReporter:
    """Write one IntegrityReport as safely serialized JSON."""

    @staticmethod
    def _validate(report: IntegrityReport | Mapping[str, Any]) -> IntegrityReport:
        try:
            if isinstance(report, IntegrityReport):
                # Re-validate a dump so mutated nested dictionaries are caught.
                return IntegrityReport.model_validate(report.model_dump(mode="python"))
            return IntegrityReport.model_validate(report)
        except Exception as exc:
            raise JsonReportError(f"Integrity report validation failed: {exc}") from exc

    def render(self, report: IntegrityReport | Mapping[str, Any]) -> str:
        """Return deterministic JSON after validating the report schema."""
        validated = self._validate(report)
        try:
            payload = self._to_assessment_report(validated).model_dump(mode="json")
            return json.dumps(
                payload,
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
                allow_nan=False,
            ) + "\n"
        except (TypeError, ValueError) as exc:
            raise JsonReportError(f"Unable to serialize integrity report: {exc}") from exc

    @staticmethod
    def _location(match: SimilarityMatch) -> AssessmentLocation:
        values: dict[str, Any] = {}
        for prefix, location in (
            ("query", match.query_location),
            ("matched", match.matched_location),
        ):
            if location.source_type == SourceType.DOCUMENT_PAGE:
                if location.page_number is not None:
                    values[f"{prefix}_page"] = location.page_number
            elif location.source_type == SourceType.DOCUMENT_PARAGRAPH:
                if location.paragraph_index is not None:
                    values[f"{prefix}_paragraph_index"] = location.paragraph_index
            elif location.source_type == SourceType.VIDEO_TIMESTAMP:
                if (
                    location.start_seconds is not None
                    and location.end_seconds is not None
                ):
                    start = CitationMapper.format_timestamp(location.start_seconds)
                    end = CitationMapper.format_timestamp(location.end_seconds)
                    values[f"{prefix}_timestamp"] = f"{start} - {end}"
                    values[f"{prefix}_start_seconds"] = location.start_seconds
                    values[f"{prefix}_end_seconds"] = location.end_seconds
        available_count = sum(
            any(key.startswith(prefix + "_") for key in values)
            for prefix in ("query", "matched")
        )
        values["status"] = (
            "available" if available_count == 2 else "partial" if available_count == 1 else "unavailable"
        )
        return AssessmentLocation.model_validate(values)

    @classmethod
    def _match(cls, match: SimilarityMatch) -> AssessmentMatch:
        return AssessmentMatch(
            query_document_id=match.query_document_id,
            matched_document_id=match.matched_document_id,
            query_file=match.query_document_name,
            matched_file=match.matched_document_name,
            similarity_score=match.similarity_score,
            match_type=match.match_type,
            query_passage=match.query_passage,
            matched_passage=match.matched_passage,
            location=cls._location(match),
            source_name=match.source_name,
            explanation=match.explanation,
        )

    @classmethod
    def _to_assessment_report(cls, report: IntegrityReport) -> AssessmentJSONReport:
        """Map the internal schema into the required assessment JSON shape."""
        return AssessmentJSONReport(
            document_id=report.document_id,
            total_integrity_risk=report.total_integrity_risk,
            scores=AssessmentScores(
                peer_similarity_percentage=report.scores.peer_similarity_percentage,
                external_similarity_percentage=report.scores.external_similarity_percentage,
                ai_generated_probability=report.scores.ai_generated_probability,
                ai_content_indicator_score=report.scores.ai_content_indicator_score,
                ai_content_indicator_status=report.scores.ai_content_indicator_status,
            ),
            peer_matches=[cls._match(match) for match in report.peer_matches],
            external_matches=[cls._match(match) for match in report.external_matches],
            multimodal_matches=[cls._match(match) for match in report.multimodal_matches],
            explanations="\n".join(report.explanations),
            metadata=report.metadata,
            generated_at=report.generated_at,
        )

    def write(
        self,
        report: IntegrityReport | Mapping[str, Any],
        output_dir: str | Path,
        *,
        filename: str | None = None,
        overwrite: bool = True,
    ) -> Path:
        """Validate and atomically write a document JSON report."""
        validated = self._validate(report)
        stem = safe_filename_component(filename or validated.document_id)
        path = Path(output_dir) / f"{stem}_integrity_report.json"
        return atomic_write_text(path, self.render(validated), overwrite=overwrite)

    def write_failure(
        self,
        document_id: str,
        document_name: str,
        error_message: str,
        output_dir: str | Path,
        *,
        filename: str | None = None,
        overwrite: bool = True,
    ) -> Path:
        """Write a typed failure artifact for a document without a report."""
        failure = FailedDocumentReport(
            document_id=document_id,
            document_name=document_name,
            error_message=error_message,
            generated_at=datetime.now(timezone.utc),
        )
        stem = safe_filename_component(filename or document_id)
        path = Path(output_dir) / f"{stem}_integrity_report.json"
        content = json.dumps(
            failure.model_dump(mode="json"),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        ) + "\n"
        return atomic_write_text(path, content, overwrite=overwrite)
