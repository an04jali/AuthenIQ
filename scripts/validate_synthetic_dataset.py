"""Validate AuthenIQ's synthetic sample files and manifest relationships."""

from __future__ import annotations

import json
from pathlib import Path
import shutil
import sys
from typing import Any
import wave

import av

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.ingestion.docx_extractor import DOCXExtractor
from src.ingestion.pdf_extractor import PDFExtractionError, PDFExtractor
from src.ingestion.video_extractor import VideoExtractionError, VideoExtractor


DATASET = ROOT / "sample_submissions"
MANIFEST = ROOT / "dataset_manifest.json"
FOLDERS = {"pdf": "pdf", "docx": "docx", "mp4": "mp4"}


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def validate_dataset() -> dict[str, Any]:
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest.get("files")
    if not isinstance(entries, list):
        raise ValueError("Manifest 'files' must be a list.")
    by_name: dict[str, dict[str, Any]] = {}
    extracted: dict[str, str] = {}
    issues: list[str] = []
    counts = {"pdf": 0, "docx": 0, "mp4": 0}
    file_results: dict[str, dict[str, Any]] = {}

    for item in entries:
        name, file_type = item.get("file_name"), item.get("file_type")
        if not isinstance(name, str) or file_type not in FOLDERS:
            issues.append(f"Invalid manifest file entry: {item!r}")
            continue
        if name in by_name:
            issues.append(f"Duplicate manifest file name: {name}")
            continue
        by_name[name] = item
        counts[file_type] += 1
        path = DATASET / FOLDERS[file_type] / name
        if path.suffix.lower() != f".{file_type}":
            issues.append(f"Extension/type mismatch: {name}")
        if not path.is_file():
            issues.append(f"Missing sample file: {path.relative_to(ROOT)}")
            continue
        expected_degraded = bool(item.get("is_degraded"))
        try:
            if file_type == "pdf":
                if expected_degraded:
                    try:
                        PDFExtractor().extract(path)
                    except (PDFExtractionError, ValueError):
                        file_results[name] = {"status": "expected_degraded", "bytes": path.stat().st_size}
                        continue
                    issues.append(f"Degraded PDF unexpectedly extracted: {name}")
                    continue
                document = PDFExtractor().extract(path)
                extracted[name] = normalize(document.extracted_text)
                file_results[name] = {
                    "status": "extracted",
                    "pages": document.metadata["page_count"],
                    "segments": len(document.segments),
                }
            elif file_type == "docx":
                document = DOCXExtractor().extract(path)
                extracted[name] = normalize(document.extracted_text)
                file_results[name] = {"status": "extracted", "segments": len(document.segments)}
            else:
                with av.open(str(path)) as container:
                    video_streams = [stream for stream in container.streams if stream.type == "video"]
                    audio_streams = [stream for stream in container.streams if stream.type == "audio"]
                    duration = float(container.duration / av.time_base) if container.duration else 0.0
                    if len(video_streams) != 1 or len(audio_streams) != 1:
                        issues.append(f"MP4 must contain exactly one video and one audio stream: {name}")
                    if not 10 <= duration <= 30:
                        issues.append(f"MP4 duration outside 10–30 seconds: {name} ({duration:.2f}s)")
                    if not item.get("spoken_text"):
                        issues.append(f"MP4 has no recorded speech script: {name}")
                    file_results[name] = {
                        "status": "valid_media_streams",
                        "duration_seconds": round(duration, 3),
                        "video_codec": video_streams[0].codec_context.name if video_streams else None,
                        "audio_codec": audio_streams[0].codec_context.name if audio_streams else None,
                        "video_streams": len(video_streams),
                        "audio_streams": len(audio_streams),
                        "speech_script_recorded": bool(item.get("spoken_text")),
                    }
        except Exception as exc:
            issues.append(f"Extraction/media validation failed for {name}: {exc}")

    expected_counts = {"pdf": 5, "docx": 5, "mp4": 3}
    if counts != expected_counts or len(entries) != 13:
        issues.append(f"Expected 13 files (5 PDF, 5 DOCX, 3 MP4); found {len(entries)} and {counts}.")

    # Verify all declared relationship links point to a real different file.
    relationship_fields = (
        "expected_exact_matches",
        "expected_paraphrase_matches",
        "expected_cross_modal_matches",
    )
    for item in entries:
        for field in relationship_fields:
            for relation in item.get(field, []):
                counterpart = relation.get("file_name")
                if counterpart not in by_name or counterpart == item["file_name"]:
                    issues.append(f"Invalid {field} reference from {item['file_name']}: {counterpart}")

    # Exact relationships are grounded in the actual extracted passages.
    for item in entries:
        for relation in item.get("expected_exact_matches", []):
            peer = by_name[relation["file_name"]]
            passage = normalize(item.get("relationship_passage") or peer.get("relationship_passage") or "")
            if not passage or passage not in extracted.get(item["file_name"], "") or passage not in extracted.get(peer["file_name"], ""):
                issues.append(f"Declared exact passage is absent from one or both documents: {item['file_name']} / {peer['file_name']}")

    # Paraphrase text must appear in each file and differ lexically from its source.
    for item in entries:
        if not item.get("expected_paraphrase_matches"):
            continue
        own_passage = normalize(item.get("relationship_passage") or "")
        if not own_passage or own_passage not in extracted.get(item["file_name"], ""):
            issues.append(f"Paraphrase passage is absent from {item['file_name']}")
        for relation in item["expected_paraphrase_matches"]:
            peer = by_name[relation["file_name"]]
            peer_passage = normalize(peer.get("relationship_passage") or "")
            if not peer_passage or own_passage == peer_passage:
                issues.append(f"Paraphrase is missing or verbatim: {item['file_name']} / {peer['file_name']}")
            if peer_passage and peer_passage not in extracted.get(peer["file_name"], ""):
                issues.append(f"Reference passage is absent from {peer['file_name']}")

    # The transcript script is rendered into actual audio by offline SAPI TTS;
    # this validates script/document identity and audio-track presence, not ASR output.
    cross_modal_count = 0
    for item in entries:
        for relation in item.get("expected_cross_modal_matches", []):
            other = by_name[relation["file_name"]]
            source_item = item if item["file_type"] != "mp4" else other
            video_item = item if item["file_type"] == "mp4" else other
            passage = normalize(source_item.get("relationship_passage") or "")
            speech = normalize(video_item.get("spoken_text") or "")
            if not passage or passage not in extracted.get(source_item["file_name"], ""):
                issues.append(f"Cross-modal source passage absent from document: {source_item['file_name']}")
            if not speech or speech != passage:
                issues.append(f"Cross-modal speech script does not exactly match document passage: {video_item['file_name']}")
            if file_results.get(video_item["file_name"], {}).get("audio_streams", 0) < 1:
                issues.append(f"Cross-modal video has no valid audio stream: {video_item['file_name']}")
            cross_modal_count += 1

    # Common assignment instructions are explicitly boilerplate, not a content
    # copying ground-truth positive. Check their presence in all declared docs.
    boilerplate = normalize(manifest["reproducibility"]["boilerplate_text"])
    for item in entries:
        if item.get("boilerplate_group") and item["file_name"] in extracted:
            if boilerplate not in extracted[item["file_name"]]:
                issues.append(f"Declared shared boilerplate absent from {item['file_name']}")

    # Original independent submissions must not contain the known copied source
    # passage (except the explicitly designated source document itself).
    controlled_passages = {
        normalize(item.get("relationship_passage") or "")
        for item in entries
        if item.get("expected_exact_matches") or item.get("expected_paraphrase_matches")
    }
    original_violations = []
    for item in entries:
        if item.get("is_original"):
            body = extracted.get(item["file_name"], "")
            for passage in controlled_passages:
                if not passage or passage not in body:
                    continue
                if item.get("relationship_passage") and passage == normalize(item["relationship_passage"]):
                    continue
                original_violations.append(item["file_name"])
                break
    if original_violations:
        issues.append(f"Original samples contain the controlled copied passage: {original_violations}")

    # Exercise VideoExtractor's real metadata/audio extraction on every sample,
    # with a manifest-backed stub in place of model inference. This avoids
    # downloading Whisper weights during dataset-format validation.
    class ManifestTranscriber:
        def __init__(self, script: str):
            self.script = script

        def transcribe(self, audio_path: str | Path):
            with wave.open(str(audio_path), "rb") as audio:
                duration = audio.getnframes() / audio.getframerate()
                if duration <= 0:
                    raise ValueError("extracted audio is empty")
            return [{"text": self.script, "start": 0.0, "end": duration, "language": "en", "confidence": 0.0}]

    video_extractor_status = "passed using real PyAV/FFmpeg-backed extraction with manifest-script stub; ASR not run"
    for item in entries:
        if item["file_type"] != "mp4":
            continue
        try:
            extracted_video = VideoExtractor(transcriber=ManifestTranscriber(item["spoken_text"])).extract(DATASET / "mp4" / item["file_name"])
            extracted[item["file_name"]] = normalize(extracted_video.extracted_text)
            file_results[item["file_name"]]["existing_video_extractor"] = "passed; stub transcriber"
            file_results[item["file_name"]]["media_backend"] = extracted_video.metadata["media_backend"]
        except Exception as exc:
            video_extractor_status = "failed"
            file_results[item["file_name"]]["existing_video_extractor"] = f"failed: {exc}"
            issues.append(f"VideoExtractor failed for {item['file_name']}: {exc}")

    if issues:
        raise AssertionError("Synthetic dataset validation failed:\n- " + "\n- ".join(issues))
    return {
        "status": "passed",
        "counts": counts,
        "files": file_results,
        "relationships": {
            "exact_relationships_declared": sum(len(item.get("expected_exact_matches", [])) for item in entries),
            "paraphrase_relationships_declared": sum(len(item.get("expected_paraphrase_matches", [])) for item in entries),
            "cross_modal_relationships_declared": cross_modal_count,
            "shared_boilerplate_group": manifest["reproducibility"]["shared_boilerplate_group"],
            "original_samples_checked": sum(bool(item.get("is_original")) for item in entries),
        },
        "existing_video_extractor": video_extractor_status,
    }


if __name__ == "__main__":
    print(json.dumps(validate_dataset(), indent=2, ensure_ascii=False))
