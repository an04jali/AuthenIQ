"""E2E orchestration tests with deterministic, download-free embeddings."""

import hashlib
import json
from pathlib import Path
import re

import numpy as np

from src.embeddings.embedder import EmbeddingBatch
from src.ingestion.video_extractor import VideoExtractor
from src.pipeline.integrity_pipeline import IntegrityPipeline


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "sample_submissions_v5" / "sample_submissions"


class DeterministicEmbedder:
    """Deterministic vectors for manifest-declared copied and spoken content."""

    def __init__(self):
        manifest_path = ROOT / "sample_submissions_v5" / "dataset_manifest.json"
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        passage = manifest["ground_truth"]["cross_modal"][0]["passage"]
        self.cross_modal_terms = {
            token for token in re.findall(r"[a-z0-9]+", passage.casefold())
            if len(token) >= 5
        }

    def encode(self, chunks):
        rows = []
        ids = []
        for chunk in chunks:
            text = chunk.text.casefold()
            vector = np.zeros(64, dtype=np.float32)
            tokens = set(re.findall(r"[a-z0-9]+", text))
            if len(tokens & self.cross_modal_terms) >= 4:
                # Keyed from the manifest passage; real PDF and ASR chunks must
                # independently contain several of its distinctive terms.
                vector[0] = 1.0
            else:
                vector[int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 63 + 1] = 1.0
            vector /= np.linalg.norm(vector)
            rows.append(vector)
            ids.append(chunk.chunk_id)
        return EmbeddingBatch(tuple(ids), np.ascontiguousarray(rows, dtype=np.float32))


def _input_files():
    return [
        DATA / "pdf" / "submission_001_pilot_source.pdf",
        DATA / "pdf" / "submission_002_pilot_paraphrase.pdf",
        DATA / "pdf" / "submission_003_cooling_roofs.pdf",
        DATA / "pdf" / "submission_005_degraded.pdf",
        DATA / "docx" / "submission_001_exact_copy.docx",
        DATA / "docx" / "submission_002_pilot_paraphrase.docx",
        DATA / "mp4" / "pilot_readout.mp4",
    ]


def _load_reports(artifacts):
    return [json.loads(path.read_text(encoding="utf-8")) for path in artifacts.document_json_paths]


def test_mixed_batch_runs_exact_paraphrase_crossmodal_and_failure_paths(tmp_path):
    pipeline = IntegrityPipeline(
        embedder=DeterministicEmbedder(),
        video_extractor=VideoExtractor(),
    )
    result = pipeline.run(_input_files(), tmp_path / "run_a")

    assert result.extracted_document_count == 6
    assert result.failed_document_count == 1
    assert result.artifacts.summary.successful_document_count == 6
    assert result.artifacts.summary.failed_document_count == 1
    assert len(result.artifacts.document_json_paths) == 7
    assert len(result.artifacts.document_markdown_paths) == 7

    reports = _load_reports(result.artifacts)
    peer_pairs = {
        tuple(sorted((match["query_file"], match["matched_file"])))
        for report in reports
        for match in report.get("peer_matches", [])
        if match.get("query_file") and match.get("matched_file")
    }
    assert ("submission_001_exact_copy.docx", "submission_001_pilot_source.pdf") in peer_pairs
    expected_paraphrase_pairs = {
        ("submission_001_pilot_source.pdf", "submission_002_pilot_paraphrase.pdf"),
        ("submission_001_pilot_source.pdf", "submission_002_pilot_paraphrase.docx"),
        ("submission_002_pilot_paraphrase.docx", "submission_002_pilot_paraphrase.pdf"),
    }
    assert expected_paraphrase_pairs <= peer_pairs

    expected_cross_pair = {
        "pilot_readout.mp4",
        "submission_003_cooling_roofs.pdf",
    }
    cross_matches = [
        match
        for report in reports
        for match in report.get("multimodal_matches", [])
        if {match.get("query_file"), match.get("matched_file")} == expected_cross_pair
    ]
    assert cross_matches, "Expected the manifest's PDF-to-video ground-truth pair."
    cross_match = next(
        (
            match
            for match in cross_matches
            if 4 in (
                match["location"].get("query_page"),
                match["location"].get("matched_page"),
            )
        ),
        None,
    )
    assert cross_match is not None, "Expected evidence specifically from PDF page 4."
    assert cross_match["match_type"] == "cross_modal"
    location = cross_match["location"]
    assert location["status"] == "available"
    video_locations = [
        (
            location.get(f"{side}_timestamp"),
            location.get(f"{side}_start_seconds"),
            location.get(f"{side}_end_seconds"),
        )
        for side in ("query", "matched")
        if location.get(f"{side}_start_seconds") is not None
    ]
    assert video_locations, "Expected the actual transcript's source timestamp."

    def format_seconds(value):
        hours, remainder = divmod(value, 3600)
        minutes, seconds = divmod(remainder, 60)
        return f"{int(hours):02}:{int(minutes):02}:{seconds:06.3f}"

    for timestamp, start, end in video_locations:
        assert 0 <= start <= end
        assert timestamp == f"{format_seconds(start)} - {format_seconds(end)}"
    assert all(path.exists() for path in result.artifacts.document_markdown_paths)
    assert result.artifacts.summary_json_path.exists()
    assert result.artifacts.summary_markdown_path.exists()


def test_repeated_batch_run_has_no_stale_index_contamination(tmp_path):
    pipeline = IntegrityPipeline(
        embedder=DeterministicEmbedder(),
        video_extractor=VideoExtractor(),
    )
    first = pipeline.run(_input_files(), tmp_path / "first")
    second = pipeline.run(_input_files(), tmp_path / "second")

    def evidence_signature(artifacts):
        output = {}
        for report in _load_reports(artifacts):
            output[report["document_id"]] = sorted(
                (match["match_type"], match["query_file"], match["matched_file"])
                for field in ("peer_matches", "multimodal_matches")
                for match in report.get(field, [])
            )
        return output

    assert evidence_signature(first.artifacts) == evidence_signature(second.artifacts)
