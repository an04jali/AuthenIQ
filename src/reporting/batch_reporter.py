"""Per-document and aggregate batch report generation."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict

from src.core.schemas import IntegrityReport, RiskLevel
from src.reporting._atomic import atomic_write_text, safe_filename_component
from src.reporting.json_reporter import JsonReporter
from src.reporting.markdown_reporter import MarkdownReporter


@dataclass(frozen=True)
class ProcessedDocumentReport:
    """One processed document, either evaluated or failed before evaluation."""

    document_id: str
    document_name: str
    report: IntegrityReport | None = None
    error_message: str | None = None

    def __post_init__(self) -> None:
        if not self.document_id:
            raise ValueError("document_id must not be empty.")
        if self.report is None and not self.error_message:
            raise ValueError("A failed document must include an error_message.")
        if self.report is not None and self.report.document_id != self.document_id:
            raise ValueError("report document_id must match ProcessedDocumentReport.")


class BatchDocumentSummary(BaseModel):
    """Aggregate status and scores for one batch member."""

    model_config = ConfigDict(extra="forbid")

    document_id: str
    document_name: str
    status: Literal["success", "failed", "report_generation_failed"]
    total_integrity_risk: RiskLevel | None = None
    peer_similarity_percentage: float | None = None
    external_similarity_percentage: float | None = None
    ai_content_indicator_score: float | None = None
    ai_content_indicator_status: str | None = None
    error_message: str | None = None


class BatchSummary(BaseModel):
    """Machine-readable aggregate batch output."""

    model_config = ConfigDict(extra="forbid")

    schema_version: str = "1.0"
    batch_id: str
    generated_at: datetime
    document_count: int
    successful_document_count: int
    failed_document_count: int
    documents: list[BatchDocumentSummary]
    peer_similarity_matrix: dict[str, dict[str, float | None]]
    peer_matrix_metric: str = (
        "weighted per-peer chunk similarity percentage; null means a "
        "per-peer score was not supplied"
    )


@dataclass(frozen=True)
class BatchReportArtifacts:
    """Files written by a batch report generation call."""

    document_json_paths: tuple[Path, ...]
    document_markdown_paths: tuple[Path, ...]
    summary_json_path: Path
    summary_markdown_path: Path
    summary: BatchSummary


class BatchReporter:
    """Write every document result and a batch summary without stopping early."""

    def __init__(
        self,
        json_reporter: JsonReporter | None = None,
        markdown_reporter: MarkdownReporter | None = None,
    ) -> None:
        self.json_reporter = json_reporter or JsonReporter()
        self.markdown_reporter = markdown_reporter or MarkdownReporter()

    @staticmethod
    def _unique_stem(directory: Path, requested: str, reserved: set[str]) -> str:
        base = safe_filename_component(requested)
        candidate = base
        suffix = 1
        while (
            candidate in reserved
            or (directory / f"{candidate}_integrity_report.json").exists()
            or (directory / f"{candidate}_integrity_report.md").exists()
        ):
            candidate = f"{base}_{suffix}"
            suffix += 1
        reserved.add(candidate)
        return candidate

    @staticmethod
    def _peer_matrix(
        documents: list[ProcessedDocumentReport],
    ) -> dict[str, dict[str, float | None]]:
        ids = [item.document_id for item in documents]
        matrix: dict[str, dict[str, float | None]] = {
            document_id: {
                other_id: None for other_id in ids if other_id != document_id
            }
            for document_id in ids
        }
        for item in documents:
            if item.report is None:
                continue
            peer_scores = item.report.metadata.get("peer_similarity_by_document", {})
            if not isinstance(peer_scores, dict):
                continue
            for peer_id, value in peer_scores.items():
                if peer_id not in matrix.get(item.document_id, {}):
                    continue
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    continue
                if 0 <= value <= 100:
                    matrix[item.document_id][peer_id] = float(value)
        return matrix

    @staticmethod
    def _summary_markdown(summary: BatchSummary) -> str:
        lines = [
            f"# AuthenIQ Batch Summary: {summary.batch_id}",
            "",
            f"- **Generated:** {summary.generated_at.isoformat()}",
            f"- **Documents:** {summary.document_count}",
            f"- **Successful:** {summary.successful_document_count}",
            f"- **Failed:** {summary.failed_document_count}",
            "",
            "## Document results",
            "",
            "| Document | Status | Risk | Peer % | External % | AI indicator | Error |",
            "| --- | --- | --- | ---: | ---: | ---: | --- |",
        ]
        for item in summary.documents:
            fields = [
                item.document_name,
                item.status,
                item.total_integrity_risk.value if item.total_integrity_risk else "—",
                f"{item.peer_similarity_percentage:.1f}%" if item.peer_similarity_percentage is not None else "—",
                f"{item.external_similarity_percentage:.1f}%" if item.external_similarity_percentage is not None else "—",
                f"{item.ai_content_indicator_score:.1f}%" if item.ai_content_indicator_score is not None else "—",
                item.error_message or "",
            ]
            lines.append("| " + " | ".join(field.replace("|", "\\|").replace("\n", " ") for field in fields) + " |")
        lines.extend(
            [
                "",
                "## Peer similarity matrix",
                "",
                summary.peer_matrix_metric + ".",
                "",
            ]
        )
        ids = list(summary.peer_similarity_matrix)
        lines.append("| Document | " + " | ".join(ids) + " |")
        lines.append("| --- | " + " | ".join("---:" for _ in ids) + " |")
        for document_id, row in summary.peer_similarity_matrix.items():
            cells = ["—" if row.get(peer_id) is None else f"{row[peer_id]:.1f}%" for peer_id in ids]
            lines.append(f"| {document_id} | " + " | ".join(cells) + " |")
        lines.append("")
        return "\n".join(lines)

    def generate(
        self,
        documents: list[ProcessedDocumentReport],
        output_dir: str | Path,
        *,
        batch_id: str | None = None,
        generated_at: datetime | None = None,
    ) -> BatchReportArtifacts:
        """Generate per-document artifacts and continue after individual errors."""
        if not isinstance(documents, list) or any(
            not isinstance(item, ProcessedDocumentReport) for item in documents
        ):
            raise TypeError("documents must be a list of ProcessedDocumentReport.")
        document_ids = [item.document_id for item in documents]
        if len(set(document_ids)) != len(document_ids):
            raise ValueError("Batch document IDs must be unique.")

        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        reserved: set[str] = set()
        json_paths: list[Path] = []
        markdown_paths: list[Path] = []
        summaries: list[BatchDocumentSummary] = []
        for item in documents:
            stem = self._unique_stem(directory, item.document_id, reserved)
            status: Literal["success", "failed", "report_generation_failed"]
            error_message = item.error_message
            json_path: Path | None = None
            markdown_path: Path | None = None
            if item.report is None:
                status = "failed"
                try:
                    json_path = self.json_reporter.write_failure(
                        item.document_id,
                        item.document_name,
                        item.error_message or "Processing failed.",
                        directory,
                        filename=stem,
                        overwrite=False,
                    )
                    markdown_path = self.markdown_reporter.write_failure(
                        item.document_id,
                        item.document_name,
                        item.error_message or "Processing failed.",
                        directory,
                        filename=stem,
                        overwrite=False,
                    )
                except Exception as exc:
                    status = "report_generation_failed"
                    error_message = f"{error_message or ''} Report writing failed: {exc}".strip()
            else:
                try:
                    json_path = self.json_reporter.write(
                        item.report, directory, filename=stem, overwrite=False
                    )
                    markdown_path = self.markdown_reporter.write(
                        item.report, directory, filename=stem, overwrite=False
                    )
                    status = "success"
                    error_message = None
                except Exception as exc:
                    status = "report_generation_failed"
                    error_message = f"Report writing failed: {exc}"
            if json_path is not None:
                json_paths.append(json_path)
            if markdown_path is not None:
                markdown_paths.append(markdown_path)
            report = item.report
            summaries.append(
                BatchDocumentSummary(
                    document_id=item.document_id,
                    document_name=item.document_name,
                    status=status,
                    total_integrity_risk=(report.total_integrity_risk if report else None),
                    peer_similarity_percentage=(report.scores.peer_similarity_percentage if report else None),
                    external_similarity_percentage=(report.scores.external_similarity_percentage if report else None),
                    ai_content_indicator_score=(report.scores.ai_content_indicator_score if report else None),
                    ai_content_indicator_status=(report.scores.ai_content_indicator_status if report else None),
                    error_message=error_message,
                )
            )

        summary = BatchSummary(
            batch_id=batch_id or uuid4().hex,
            generated_at=generated_at or datetime.now(timezone.utc),
            document_count=len(documents),
            successful_document_count=sum(item.status == "success" for item in summaries),
            failed_document_count=sum(item.status != "success" for item in summaries),
            documents=summaries,
            peer_similarity_matrix=self._peer_matrix(documents),
        )
        batch_stem = self._unique_stem(directory, f"batch_summary_{summary.batch_id}", reserved)
        json_summary_path = directory / f"{batch_stem}.json"
        markdown_summary_path = directory / f"{batch_stem}.md"
        json_content = summary.model_dump_json(indent=2)
        atomic_write_text(json_summary_path, json_content + "\n", overwrite=False)
        atomic_write_text(
            markdown_summary_path,
            self._summary_markdown(summary),
            overwrite=False,
        )
        return BatchReportArtifacts(
            document_json_paths=tuple(json_paths),
            document_markdown_paths=tuple(markdown_paths),
            summary_json_path=json_summary_path,
            summary_markdown_path=markdown_summary_path,
            summary=summary,
        )
