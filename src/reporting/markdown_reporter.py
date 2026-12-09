"""Human-readable Markdown reports for integrity evidence."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from src.core.schemas import IntegrityReport, SimilarityMatch
from src.explainability.citation_mapper import CitationMapper
from src.reporting._atomic import atomic_write_text, safe_filename_component
from src.reporting.json_reporter import JsonReporter


class MarkdownReporter:
    """Render peer, external, and cross-modal evidence side by side."""

    DISCLAIMER = (
        "Similarity scores are evidence for human review and are not automatic "
        "proof of plagiarism. The AI-content surface indicator is separate from "
        "plagiarism signals and is not a calibrated probability or authorship verdict."
    )

    def __init__(self, citation_mapper: CitationMapper | None = None) -> None:
        self.citation_mapper = citation_mapper or CitationMapper()

    @staticmethod
    def _escape(text: str) -> str:
        return text.replace("|", "\\|").replace("\r", " ").replace("\n", " ")

    @staticmethod
    def _document_name(match: SimilarityMatch, query: bool) -> str:
        if query:
            return match.query_document_name or f"Document ID {match.query_document_id}"
        return match.matched_document_name or f"Document ID {match.matched_document_id}"

    def _format_location(self, match: SimilarityMatch, query: bool) -> str:
        name = self._document_name(match, query)
        location = match.query_location if query else match.matched_location
        return self.citation_mapper.format_location(location, name)

    def _match_section(self, title: str, matches: list[SimilarityMatch]) -> list[str]:
        lines = [f"## {title}", ""]
        if not matches:
            lines.extend(["No matches recorded.", ""])
            return lines
        for index, match in enumerate(matches, 1):
            label = match.match_type.replace("_", " ").title()
            lines.extend(
                [
                    f"### {index}. {label} — {match.similarity_score * 100:.1f}%",
                    "",
                    f"**Submission:** {self._escape(self._format_location(match, True))}",
                    f"**Compared with:** {self._escape(self._format_location(match, False))}",
                ]
            )
            if match.source_name:
                lines.append(f"**Reference source:** {self._escape(match.source_name)}")
            lines.extend(
                [
                    "",
                    "| Submission passage | Matched passage |",
                    "| --- | --- |",
                    f"| {self._escape(match.query_passage)} | {self._escape(match.matched_passage)} |",
                    "",
                    f"**Why flagged:** {match.explanation or label + ' evidence candidate.'}",
                    "",
                ]
            )
            if match.match_type == "cross_modal":
                lines.extend(
                    [
                        "> Transcript text can contain speech-recognition errors, and a semantic match may cover only part of either passage.",
                        "",
                    ]
                )
        return lines

    def render(self, report: IntegrityReport) -> str:
        """Return a readable report; Pydantic schema enforces score boundaries."""
        validated = JsonReporter._validate(report)
        document_name = validated.metadata.get(
            "document_name", f"Document ID {validated.document_id}"
        )
        scores = validated.scores
        lines = [
            f"# AuthenIQ Integrity Report: {self._escape(str(document_name))}",
            "",
            f"- **Document ID:** `{self._escape(validated.document_id)}`",
            f"- **Generated:** {validated.generated_at.isoformat()}",
            f"- **Overall risk:** **{validated.total_integrity_risk.value}**",
            "",
            "## Integrity signals",
            "",
            "| Signal | Score | Interpretation |",
            "| --- | ---: | --- |",
            f"| Peer similarity | {scores.peer_similarity_percentage:.1f}% | Similarity evidence among indexed submissions |",
            f"| External reference similarity | {scores.external_similarity_percentage:.1f}% | Similarity evidence against allow-listed local references |",
        ]
        if scores.ai_content_indicator_score is None:
            ai_score = "Not scored"
            ai_status = scores.ai_content_indicator_status.replace("_", " ").title()
        else:
            ai_score = f"{scores.ai_content_indicator_score:.1f}%"
            ai_status = "Uncalibrated surface-pattern indicator; not probability"
        lines.append(f"| AI-content surface indicator | {ai_score} | {ai_status} |")
        if scores.ai_generated_probability is not None:
            lines.append(
                f"| Legacy calibrated AI probability | {scores.ai_generated_probability:.1f}% | Supplied by a legacy caller; separate from the current heuristic |"
            )
        lines.extend(
            [
                "",
                *self._match_section("Peer matches", validated.peer_matches),
                *self._match_section("External reference matches", validated.external_matches),
                *self._match_section("Cross-modal matches", validated.multimodal_matches),
                "## Explanations",
                "",
            ]
        )
        if validated.explanations:
            lines.extend(f"- {explanation}" for explanation in validated.explanations)
        else:
            lines.append("No additional explanations were recorded.")
        lines.extend(["", "## Reviewer note", "", self.DISCLAIMER, ""])
        return "\n".join(lines)

    def write(
        self,
        report: IntegrityReport,
        output_dir: str | Path,
        *,
        filename: str | None = None,
        overwrite: bool = True,
    ) -> Path:
        validated = JsonReporter._validate(report)
        stem = safe_filename_component(filename or validated.document_id)
        path = Path(output_dir) / f"{stem}_integrity_report.md"
        return atomic_write_text(path, self.render(validated), overwrite=overwrite)

    def render_failure(self, document_id: str, document_name: str, error: str) -> str:
        return (
            f"# AuthenIQ Processing Failure: {self._escape(document_name)}\n\n"
            f"- **Document ID:** `{self._escape(document_id)}`\n"
            "- **Status:** Failed\n\n"
            f"**Error:** {self._escape(error)}\n"
        )

    def write_failure(
        self,
        document_id: str,
        document_name: str,
        error: str,
        output_dir: str | Path,
        *,
        filename: str | None = None,
        overwrite: bool = True,
    ) -> Path:
        stem = safe_filename_component(filename or document_id)
        path = Path(output_dir) / f"{stem}_integrity_report.md"
        return atomic_write_text(
            path,
            self.render_failure(document_id, document_name, error),
            overwrite=overwrite,
        )
