from datetime import datetime, timezone
import json

import pytest

from src.core.schemas import (
    ExtractedDocument,
    FileType,
    IntegrityReport,
    IntegrityScores,
    RiskLevel,
    SimilarityMatch,
    SourceLocation,
    SourceType,
    TextChunk,
)
from src.detection.peer_similarity import PeerDocumentSimilarity, PeerSimilarityResult
from src.explainability.evidence_extractor import EvidenceExtractor
from src.explainability.explanation_engine import ExplanationEngine
from src.pipeline.reporting_pipeline import DocumentReportPipeline
from src.reporting.batch_reporter import BatchReporter, ProcessedDocumentReport
from src.reporting.json_reporter import JsonReporter, JsonReportError
from src.reporting.markdown_reporter import MarkdownReporter


def match(
    *,
    kind="exact",
    query_page=2,
    matched_page=1,
    score=0.9,
    query_chunk="q1",
    matched_chunk="m1",
    query_text="A sufficiently long copied passage for report evidence.",
    matched_text="A sufficiently long copied passage for report evidence.",
    matched_doc="peer-1",
    query_location=None,
    matched_location=None,
    **extra,
):
    return SimilarityMatch(
        query_document_id="submission-1",
        matched_document_id=matched_doc,
        query_chunk_id=query_chunk,
        matched_chunk_id=matched_chunk,
        similarity_score=score,
        query_passage=query_text,
        matched_passage=matched_text,
        query_location=query_location or SourceLocation(source_type=SourceType.DOCUMENT_PAGE, page_number=query_page),
        matched_location=matched_location or SourceLocation(source_type=SourceType.DOCUMENT_PAGE, page_number=matched_page),
        match_type=kind,
        explanation="The passages share distinctive content.",
        **extra,
    )


def report(**changes):
    values = dict(
        document_id="submission-1",
        total_integrity_risk=RiskLevel.HIGH,
        scores=IntegrityScores(
            peer_similarity_percentage=78.5,
            external_similarity_percentage=12.0,
            ai_content_indicator_score=82.0,
            ai_content_indicator_status="indicator_available",
        ),
        peer_matches=[match(query_document_name="draft.pdf", matched_document_name="peer.docx")],
        explanations=["Exact overlap found."],
        metadata={"document_name": "draft.pdf"},
        generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )
    values.update(changes)
    return IntegrityReport(**values)


def test_json_report_follows_assessment_shape_and_keeps_known_locations():
    video = match(
        kind="cross_modal",
        matched_doc="pitch-1",
        query_location=SourceLocation(source_type=SourceType.DOCUMENT_PAGE, page_number=3),
        matched_location=SourceLocation(source_type=SourceType.VIDEO_TIMESTAMP, start_seconds=24, end_seconds=36),
        matched_document_name="pitch.mp4",
    )
    payload = json.loads(JsonReporter().render(report(multimodal_matches=[video])))
    assert payload["total_integrity_risk"] == "HIGH"
    assert payload["peer_matches"][0]["location"]["query_page"] == 2
    assert payload["peer_matches"][0]["matched_file"] == "peer.docx"
    assert payload["multimodal_matches"][0]["location"]["matched_timestamp"] == "00:00:24.000 - 00:00:36.000"
    assert payload["scores"]["ai_generated_probability"] is None
    assert payload["scores"]["ai_content_indicator_score"] == 82.0


def test_json_is_deterministic_atomic_and_does_not_overwrite(tmp_path):
    reporter = JsonReporter()
    value = report()
    first_render = reporter.render(value)
    second_render = reporter.render(value)
    assert first_render == second_render
    path = reporter.write(value, tmp_path, overwrite=False)
    original = path.read_text(encoding="utf-8")
    with pytest.raises(FileExistsError):
        reporter.write(value, tmp_path, overwrite=False)
    assert path.read_text(encoding="utf-8") == original
    assert not list(tmp_path.glob("*.tmp"))


def test_json_revalidates_score_boundaries():
    invalid = report().model_dump()
    invalid["scores"]["peer_similarity_percentage"] = 101
    with pytest.raises(JsonReportError, match="validation failed"):
        JsonReporter().render(invalid)


def test_markdown_shows_passages_citations_and_separates_ai_indicator():
    rendered = MarkdownReporter().render(report())
    assert "Overall risk" in rendered
    assert "draft.pdf, page 2" in rendered
    assert "peer.docx, page 1" in rendered
    assert "Submission passage" in rendered
    assert "not a calibrated probability" in rendered
    assert "not automatic proof of plagiarism" in rendered
    assert "AI-content surface indicator" in rendered


def test_evidence_extractor_deduplicates_same_pair_and_keeps_different_locations():
    exact = match()
    semantic = exact.model_copy(update={"match_type": "semantic_peer", "similarity_score": 0.93})
    nested = match(
        query_chunk="q2",
        matched_chunk="m2",
        query_text="copied passage",
        matched_text="copied passage",
    )
    other_page = match(
        query_chunk="q3",
        matched_chunk="m3",
        query_location=SourceLocation(source_type=SourceType.DOCUMENT_PAGE, page_number=4),
    )
    evidence = EvidenceExtractor().extract(report(peer_matches=[semantic, exact, nested, other_page]))
    assert len(evidence) == 2
    assert evidence[0].match.match_type == "exact"
    assert {item.match.query_location.page_number for item in evidence} == {2, 4}


def test_explainability_preserves_timestamps_and_external_source_name():
    cross = match(
        kind="cross_modal",
        matched_doc="video-1",
        matched_location=SourceLocation(source_type=SourceType.VIDEO_TIMESTAMP, start_seconds=24.25, end_seconds=36),
        matched_document_name="pitch.mp4",
    )
    ext = match(kind="external_exact", matched_doc="ref-1", source_name="Open textbook")
    value = report(
        external_matches=[ext],
        multimodal_matches=[cross],
        metadata={"external_sources": {"ref-1": {"source_name": "Open textbook"}}},
    )
    evidence = EvidenceExtractor().extract(value)
    assert any("00:00:24.250" in item.matched_citation for item in evidence)
    assert any(item.category == "external_reference" and item.match.source_name == "Open textbook" for item in evidence)
    explanations = ExplanationEngine().explain(evidence)
    assert any("speech-recognition" in item.lower() for item in explanations)


def test_report_pipeline_uses_plagiarism_signals_and_keeps_ai_separate():
    document = ExtractedDocument(
        document_id="submission-1", file_name="draft.pdf", file_type=FileType.PDF,
        file_path="draft.pdf", extracted_text="Some extracted content.",
    )
    chunk = TextChunk(
        chunk_id="q1", document_id="submission-1", file_name="draft.pdf",
        file_type=FileType.PDF, text="Some extracted content for a small report.", chunk_index=0,
        token_count=8,
    )
    peer_match = match()
    peer = PeerSimilarityResult(
        document_id="submission-1", similarity_percentage=50,
        matched_documents=(PeerDocumentSimilarity("peer-1", 50, (peer_match,)),),
        matches=(peer_match,),
    )
    built = DocumentReportPipeline().build_report(document, [chunk], peer_result=peer)
    assert built.total_integrity_risk == RiskLevel.MEDIUM
    assert built.scores.ai_generated_probability is None
    assert "AI-content indicators" in built.explanations[-1]
    assert built.peer_matches[0].query_document_name == "draft.pdf"


def test_batch_reporter_writes_success_failure_and_peer_matrix(tmp_path):
    first = report(metadata={"document_name": "draft.pdf", "peer_similarity_by_document": {"peer-1": 78.5}})
    docs = [
        ProcessedDocumentReport("submission-1", "draft.pdf", report=first),
        ProcessedDocumentReport("failed-2", "bad.mp4", error_message="Unsupported codec"),
    ]
    artifacts = BatchReporter().generate(
        docs, tmp_path, batch_id="batch-one", generated_at=datetime(2026, 1, 1, tzinfo=timezone.utc)
    )
    assert len(artifacts.document_json_paths) == 2
    assert len(artifacts.document_markdown_paths) == 2
    assert artifacts.summary.successful_document_count == 1
    assert artifacts.summary.failed_document_count == 1
    assert artifacts.summary.peer_similarity_matrix["submission-1"]["failed-2"] is None
    assert artifacts.summary_json_path.exists() and artifacts.summary_markdown_path.exists()
    assert "Unsupported codec" in artifacts.summary_markdown_path.read_text(encoding="utf-8")


def test_batch_reporter_preserves_unrelated_output_and_handles_empty_batch(tmp_path):
    (tmp_path / "same_integrity_report.json").write_text("keep", encoding="utf-8")
    artifacts = BatchReporter().generate(
        [ProcessedDocumentReport("same", "same.pdf", report=report(document_id="same"))],
        tmp_path,
        batch_id="empty-collision",
    )
    assert (tmp_path / "same_integrity_report.json").read_text(encoding="utf-8") == "keep"
    empty = BatchReporter().generate([], tmp_path, batch_id="empty")
    assert empty.summary.document_count == 0
    assert empty.summary.peer_similarity_matrix == {}
