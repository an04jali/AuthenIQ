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


DATASET = ROOT / "sample_submissions_v5"
MANIFEST = ROOT / "sample_submissions_v5" / "dataset_manifest.json"
FOLDERS = {"pdf": "pdf", "docx": "docx", "mp4": "mp4"}


def normalize(text: str) -> str:
    return " ".join(text.casefold().split())


def validate_dataset() -> dict[str, Any]:
    """Validate the official v5 inventory and its declared ground truth."""
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    entries = manifest.get("files")
    if not isinstance(entries, list) or len(entries) != manifest.get("total_document_count"):
        raise AssertionError("V5 manifest file list/count is inconsistent.")

    issues: list[str] = []
    extracted: dict[str, str] = {}
    file_results: dict[str, dict[str, Any]] = {}
    by_path: dict[str, dict[str, Any]] = {}
    counts = {"PDF": 0, "DOCX": 0, "MP4": 0}
    for item in entries:
        name, relative, fmt = item.get("file_name"), item.get("path"), item.get("format")
        if not isinstance(name, str) or fmt not in counts or not isinstance(relative, str):
            issues.append(f"Invalid V5 file entry: {item!r}")
            continue
        if Path(relative).name != name or Path(relative).parts[0] != "sample_submissions":
            issues.append(f"Invalid V5 relative path for {name}: {relative!r}")
            continue
        if relative in by_path:
            issues.append(f"Duplicate V5 manifest path: {relative}")
            continue
        by_path[relative] = item
        counts[fmt] += 1
        path = DATASET / Path(relative)
        if path.suffix.lower() != f".{fmt.lower()}":
            issues.append(f"Format/extension mismatch: {relative}")
            continue
        if not path.is_file():
            issues.append(f"Missing dataset file: {relative}")
            continue
        try:
            if fmt == "PDF":
                if item.get("is_degraded"):
                    try:
                        PDFExtractor().extract(path)
                    except Exception:
                        if path.stat().st_size != 0:
                            issues.append(f"Declared degraded PDF is not zero-byte: {name}")
                        file_results[name] = {"status": "expected_degraded", "bytes": path.stat().st_size}
                    else:
                        issues.append(f"Degraded PDF unexpectedly extracted: {name}")
                    continue
                doc = PDFExtractor().extract(path)
                extracted[relative] = normalize(doc.extracted_text)
                file_results[name] = {"status": "extracted", "pages": doc.metadata["page_count"]}
            elif fmt == "DOCX":
                doc = DOCXExtractor().extract(path)
                extracted[relative] = normalize(doc.extracted_text)
                file_results[name] = {"status": "extracted", "segments": len(doc.segments)}
            else:
                with av.open(str(path)) as container:
                    videos = [stream for stream in container.streams if stream.type == "video"]
                    audios = [stream for stream in container.streams if stream.type == "audio"]
                    duration = float(container.duration / av.time_base) if container.duration else 0.0
                if len(videos) != 1 or len(audios) != 1 or not 10 <= duration <= 30:
                    issues.append(f"Invalid MP4 streams or duration for {name}")
                if not item.get("spoken_text"):
                    issues.append(f"V5 MP4 manifest lacks spoken_text: {name}")
                file_results[name] = {"status": "valid_media", "duration_seconds": duration,
                                      "video_streams": len(videos), "audio_streams": len(audios)}
        except Exception as exc:
            issues.append(f"Extraction/media validation failed for {relative}: {exc}")

    expected = {"PDF": 5, "DOCX": 5, "MP4": 3}
    if counts != expected:
        issues.append(f"Expected V5 format counts {expected}, got {counts}")
    if set(by_path) != {item.get("path") for item in entries}:
        issues.append("V5 manifest paths are not unique or valid.")

    gt = manifest.get("ground_truth", {})
    relationship_counts = {"exact_copy": 0, "paraphrase": 0, "cross_modal": 0}
    for category in relationship_counts:
        for relationship in gt.get(category, []):
            paths = [f"sample_submissions/{Path(path).as_posix()}" for path in relationship.get("files", [])]
            if len(paths) != 2 or any(path not in by_path for path in paths):
                issues.append(f"Invalid {category} relationship paths: {paths}")
                continue
            relationship_counts[category] += 1
            passage = normalize(relationship.get("passage", ""))
            if category in {"exact_copy", "cross_modal"}:
                if not passage or any(passage not in extracted.get(path, "") for path in paths if path.startswith(("pdf/", "docx/"))):
                    issues.append(f"Declared {category} passage is absent from its written source: {paths}")
            if category == "exact_copy" and passage and any(passage not in extracted.get(path, "") for path in paths):
                issues.append(f"Exact-copy passage is absent from one or both files: {paths}")
            if category == "paraphrase":
                if not relationship.get("page_pairs"):
                    issues.append(f"Paraphrase relationship lacks page-pair evidence: {paths}")
                if any(not extracted.get(path) for path in paths):
                    issues.append(f"Paraphrase file did not extract: {paths}")
    for path in (f"sample_submissions/{Path(path).as_posix()}" for path in gt.get("independent_negative_controls", [])):
        if path not in by_path or by_path[path].get("ground_truth_category", "").startswith("deliberate_"):
            issues.append(f"Invalid independent negative control: {path}")
    degraded = gt.get("degraded_input", {}).get("file")
    degraded = f"sample_submissions/{degraded}" if degraded else None
    if degraded not in by_path or not by_path[degraded].get("is_degraded"):
        issues.append("V5 degraded-input ground truth does not reference its degraded file.")
    ai_sample = gt.get("ai_style_indicator", {}).get("file")
    ai_sample = f"sample_submissions/{ai_sample}" if ai_sample else None
    if ai_sample not in by_path or not by_path[ai_sample].get("ai_style_indicator_sample"):
        issues.append("V5 AI-style ground truth does not reference its designated sample.")

    if issues:
        raise AssertionError("V5 dataset validation failed:\n- " + "\n- ".join(issues))
    return {"status": "passed", "counts": {k.lower(): v for k, v in counts.items()},
            "files": file_results,
            "relationships": {"exact_relationships_declared": relationship_counts["exact_copy"],
                              "paraphrase_relationships_declared": relationship_counts["paraphrase"],
                              "cross_modal_relationships_declared": relationship_counts["cross_modal"],
                              "original_samples_checked": sum(bool(i.get("is_original")) for i in entries)},
            "existing_video_extractor": "MP4 streams validated; transcription is validated separately by integration pipeline tests"}


if __name__ == "__main__":
    print(json.dumps(validate_dataset(), indent=2, ensure_ascii=False))
