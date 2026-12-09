"""E2E orchestration tests with deterministic, download-free embeddings."""

import hashlib
import json
from pathlib import Path
import wave

import numpy as np

from src.embeddings.embedder import EmbeddingBatch
from src.ingestion.video_extractor import VideoExtractor
from src.pipeline.integrity_pipeline import IntegrityPipeline


ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "sample_submissions"


class DeterministicEmbedder:
    """Test-only vectors: controlled food paragraphs share a known direction."""

    def encode(self, chunks):
        rows = []
        ids = []
        for chunk in chunks:
            text = chunk.text.casefold()
            vector = np.zeros(64, dtype=np.float32)
            if (
                "during the eight-week pilot" in text
                or "during the eight week pilot" in text
                or "during the eight-week pilot" in text
                or "over the two-month trial" in text
                or "for eight weeks, nearby markets" in text
            ):
                vector[0] = 1.0
                if "over the two-month trial" in text or "for eight weeks, nearby markets" in text:
                    vector[1] = 0.3
            else:
                vector[int(hashlib.sha256(text.encode()).hexdigest()[:8], 16) % 63 + 1] = 1.0
            vector /= np.linalg.norm(vector)
            rows.append(vector)
            ids.append(chunk.chunk_id)
        return EmbeddingBatch(tuple(ids), np.ascontiguousarray(rows, dtype=np.float32))


class ScriptedTranscriber:
    def __init__(self, text):
        self.text = text

    def transcribe(self, audio_path):
        with wave.open(str(audio_path), "rb") as audio:
            end = audio.getnframes() / audio.getframerate()
        return [{"text": self.text, "start": 0.0, "end": end, "language": "en", "confidence": 0.0}]


def _input_files():
    return [
        DATA / "pdf" / "submission_001_pilot_source.pdf",
        DATA / "pdf" / "submission_002_pilot_paraphrase.pdf",
        DATA / "pdf" / "submission_005_degraded.pdf",
        DATA / "docx" / "submission_001_exact_copy.docx",
        DATA / "docx" / "submission_002_pilot_paraphrase.docx",
        DATA / "mp4" / "pilot_readout.mp4",
    ]


def _load_reports(artifacts):
    return [json.loads(path.read_text(encoding="utf-8")) for path in artifacts.document_json_paths]


def test_mixed_batch_runs_exact_paraphrase_crossmodal_and_failure_paths(tmp_path):
    import json as json_module

    manifest = json_module.loads((ROOT / "dataset_manifest.json").read_text(encoding="utf-8"))
    pilot_script = next(item["spoken_text"] for item in manifest["files"] if item["file_name"] == "pilot_readout.mp4")
    pipeline = IntegrityPipeline(
        embedder=DeterministicEmbedder(),
        video_extractor=VideoExtractor(transcriber=ScriptedTranscriber(pilot_script)),
    )
    result = pipeline.run(_input_files(), tmp_path / "run_a")

    assert result.extracted_document_count == 5
    assert result.failed_document_count == 1
    assert result.artifacts.summary.successful_document_count == 5
    assert result.artifacts.summary.failed_document_count == 1
    assert len(result.artifacts.document_json_paths) == 6
    assert len(result.artifacts.document_markdown_paths) == 6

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

    cross_reports = [report for report in reports if report.get("multimodal_matches")]
    assert cross_reports
    cross_match = cross_reports[0]["multimodal_matches"][0]
    assert cross_match["match_type"] == "cross_modal"
    assert cross_match["location"]["status"] == "available"
    timestamps = [
        value for key, value in cross_match["location"].items()
        if key.endswith("timestamp") and value
    ]
    assert timestamps
    assert any(value.startswith("00:00:00.000 - 00:00:22.") for value in timestamps)
    assert all(path.exists() for path in result.artifacts.document_markdown_paths)
    assert result.artifacts.summary_json_path.exists()
    assert result.artifacts.summary_markdown_path.exists()


def test_repeated_batch_run_has_no_stale_index_contamination(tmp_path):
    import json as json_module

    manifest = json_module.loads((ROOT / "dataset_manifest.json").read_text(encoding="utf-8"))
    pilot_script = next(item["spoken_text"] for item in manifest["files"] if item["file_name"] == "pilot_readout.mp4")
    pipeline = IntegrityPipeline(
        embedder=DeterministicEmbedder(),
        video_extractor=VideoExtractor(transcriber=ScriptedTranscriber(pilot_script)),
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
