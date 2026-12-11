"""Validate Dataset v5 file counts, document content, media, and declared GT."""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
import zipfile
from pathlib import Path
from xml.etree import ElementTree

import av
import pymupdf as fitz
import numpy as np
from docx import Document


ROOT = Path(__file__).resolve().parent
DATA = ROOT / "sample_submissions"
MANIFEST_PATH = ROOT / "dataset_manifest.json"
EXPECTED_PAGES = {
    "submission_001_pilot_source.pdf": 8,
    "submission_002_pilot_paraphrase.pdf": 11,
    "submission_003_cooling_roofs.pdf": 13,
    "submission_004_llm_style.pdf": 15,
}
EXPECTED_VIDEO_DURATIONS = {"pilot_readout.mp4": 15, "rain_garden_brief.mp4": 25, "tool_library_brief.mp4": 30}
NS = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[\w']+", text))


def pdf_blocks(path: Path) -> list[list[str]]:
    doc = fitz.open(path)
    pages = []
    for page in doc:
        blocks = []
        for block in page.get_text("blocks", sort=True):
            txt = block[4].strip()
            if not txt:
                continue
            if float(block[1]) < 65 and txt.strip().isdigit():
                continue
            blocks.append(txt)
        pages.append(blocks)
    doc.close()
    return pages


def docx_paragraphs(path: Path) -> list[str]:
    return [p.text.strip() for p in Document(path).paragraphs if p.text.strip()]


def docx_page_groups(path: Path) -> list[str]:
    groups = [""]
    for paragraph in Document(path).paragraphs:
        if paragraph._p.xpath('.//w:br[@w:type="page"]'):
            groups.append("")
        elif paragraph.text.strip():
            groups[-1] += " " + paragraph.text.strip()
    return groups


def video_info(path: Path) -> dict:
    container = av.open(str(path))
    video_streams = [s for s in container.streams if s.type == "video"]
    audio_streams = [s for s in container.streams if s.type == "audio"]
    duration = container.duration / av.time_base if container.duration else None
    video_frames = 0
    for frame in container.decode(video=0):
        if video_frames == 0 and frame.width < 100:
            raise ValueError("unexpectedly small decoded video frame")
        video_frames += 1
    container.seek(0)
    audio_rms = []
    audio_frames = 0
    for frame in container.decode(audio=0):
        samples = frame.to_ndarray().astype(np.float32)
        audio_rms.append(float(np.sqrt(np.mean(np.square(samples)))))
        audio_frames += 1
    container.close()
    return {
        "duration_seconds": duration,
        "video_codec": video_streams[0].codec_context.name if video_streams else None,
        "audio_codec": audio_streams[0].codec_context.name if audio_streams else None,
        "video_stream_count": len(video_streams),
        "audio_stream_count": len(audio_streams),
        "decoded_video_frames": video_frames,
        "decoded_audio_frames": audio_frames,
        "audio_non_silent": bool(audio_rms and max(audio_rms) > 0.002),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--json-report", type=Path, default=ROOT / "validation_report.json",
        help="JSON validation report path (default: validation_report.json beside this script).",
    )
    parser.add_argument(
        "--markdown-report", type=Path, default=ROOT / "VALIDATION_REPORT.md",
        help="Markdown validation report path (default: VALIDATION_REPORT.md beside this script).",
    )
    parser.add_argument("--with-asr", action="store_true", help="also run Faster-Whisper (requires cached model or network access)")
    parser.add_argument("--with-embeddings", action="store_true", help="calculate descriptive MiniLM page cosines (requires cached model)")
    args = parser.parse_args(argv)
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected = {f"{folder}/{name}" for folder in ("pdf", "docx", "mp4") for name in [
        *(["submission_001_pilot_source.pdf", "submission_002_pilot_paraphrase.pdf", "submission_003_cooling_roofs.pdf", "submission_004_llm_style.pdf", "submission_005_degraded.pdf"] if folder == "pdf" else []),
        *(["submission_001_exact_copy.docx", "submission_002_pilot_paraphrase.docx", "submission_003_rain_gardens.docx", "submission_004_repair_cafe.docx", "submission_005_seed_exchange.docx"] if folder == "docx" else []),
        *(["pilot_readout.mp4", "rain_garden_brief.mp4", "tool_library_brief.mp4"] if folder == "mp4" else []),
    ]}
    actual_paths = {f"{p.parent.name}/{p.name}" for p in DATA.rglob("*") if p.is_file() and p.suffix.lower() in {".pdf", ".docx", ".mp4"}}
    checks: dict[str, dict] = {}

    def record(name: str, passed: bool, details: dict | str) -> None:
        checks[name] = {"status": "passed" if passed else "failed", "details": details}

    record("supported_file_inventory", actual_paths == expected, {"expected_count": 13, "actual_count": len(actual_paths), "missing": sorted(expected - actual_paths), "unexpected": sorted(actual_paths - expected)})
    fmt_counts = {ext: len(list((DATA / ext).glob(f"*.{ext}"))) for ext in ("pdf", "docx", "mp4")}
    record("format_counts", fmt_counts == {"pdf": 5, "docx": 5, "mp4": 3}, fmt_counts)

    pdf_info = {}
    pdf_paras = {}
    for file_name, page_count in EXPECTED_PAGES.items():
        path = DATA / "pdf" / file_name
        if path.exists():
            try:
                pages = pdf_blocks(path)
                words_per_page = [sum(len(b.split()) for b in blocks) for blocks in pages]
                pdf_info[file_name] = {"page_count": len(pages), "words_per_page": words_per_page}
                pdf_paras[file_name] = pages
                record(f"pdf_{file_name}", len(pages) == page_count and all(w >= 75 for w in words_per_page), pdf_info[file_name])
            except Exception as exc:
                record(f"pdf_{file_name}", False, {"error": f"{type(exc).__name__}: {exc}"})
    empty_pdf = DATA / "pdf" / "submission_005_degraded.pdf"
    record("intentional_empty_pdf", empty_pdf.exists() and empty_pdf.stat().st_size == 0, {"bytes": empty_pdf.stat().st_size if empty_pdf.exists() else None})

    docx_text = {}
    docx_pages = {}
    expected_docx_pages = {
        "submission_001_exact_copy.docx": 8,
        "submission_002_pilot_paraphrase.docx": 11,
        "submission_003_rain_gardens.docx": 8,
        "submission_004_repair_cafe.docx": 8,
        "submission_005_seed_exchange.docx": 8,
    }
    for path in sorted((DATA / "docx").glob("*.docx")):
        try:
            paragraphs = docx_paragraphs(path)
            with zipfile.ZipFile(path) as archive:
                root = ElementTree.fromstring(archive.read("word/document.xml"))
                page_breaks = len(root.findall(".//w:br[@w:type='page']", NS))
            words = sum(len(p.split()) for p in paragraphs)
            docx_text[path.name] = paragraphs
            docx_pages[path.name] = page_breaks + 1
            record(f"docx_{path.name}", words >= 700 and len(paragraphs) >= 16 and page_breaks + 1 == expected_docx_pages[path.name], {"paragraph_count": len(paragraphs), "word_count": words, "expected_pages_from_explicit_breaks": page_breaks + 1, "explicit_page_breaks": page_breaks})
        except Exception as exc:
            record(f"docx_{path.name}", False, {"error": f"{type(exc).__name__}: {exc}"})

    source_pdf = pdf_paras.get("submission_001_pilot_source.pdf", [])
    source_docx = docx_text.get("submission_001_exact_copy.docx", [])
    source_pdf_blocks = [b for page in source_pdf for b in page]
    record("exact_copy_pdf_docx", [norm(b) for b in source_pdf_blocks] == [norm(p) for p in source_docx], {"pdf_substantive_blocks": len(source_pdf_blocks), "docx_paragraphs": len(source_docx)})

    paraphrase_pdf_path = DATA / "pdf" / "submission_002_pilot_paraphrase.pdf"
    paraphrase_docx_path = DATA / "docx" / "submission_002_pilot_paraphrase.docx"
    paraphrase_pdf = pdf_paras.get(paraphrase_pdf_path.name, [])
    paraphrase_docx = docx_text.get(paraphrase_docx_path.name, [])
    pdf2_text = " ".join(block for page in paraphrase_pdf for block in page)
    docx2_text = " ".join(paraphrase_docx)
    anchors = ["1,146", "1,002", "69 percent", "91 percent"]
    source_text = " ".join(block for page in pdf_paras.get("submission_001_pilot_source.pdf", []) for block in page)
    anchor_results = {anchor: anchor.casefold() in source_text.casefold() and anchor.casefold() in pdf2_text.casefold() and anchor.casefold() in docx2_text.casefold() for anchor in anchors}
    duplicate_paragraphs = set(map(norm, [p for page in paraphrase_pdf for p in page])) & set(map(norm, paraphrase_docx))
    record("paraphrase_content_and_wording", all(anchor_results.values()) and not duplicate_paragraphs, {"shared_fact_anchors": anchor_results, "exact_shared_blocks": sorted(duplicate_paragraphs)})

    cross_text = " ".join(pdf_paras.get("submission_003_cooling_roofs.pdf", [[], [], [], []])[3])
    gt_cross = manifest["ground_truth"]["cross_modal"][0]
    cross_pass = norm(gt_cross["passage"]) == norm(gt_cross["spoken_text"]) and norm(gt_cross["passage"]) in norm(cross_text)
    record("cross_modal_source_text", cross_pass, {"pdf_location": gt_cross["source_location"], "passage_matches_spoken_script": norm(gt_cross["passage"]) == norm(gt_cross["spoken_text"])})

    if args.with_asr:
        try:
            sys.path.insert(0, str(ROOT.parent))
            from src.ingestion.audio_transcriber import AudioTranscriber

            segments = AudioTranscriber(model_size="base", device="cpu", compute_type="int8").transcribe(DATA / "mp4" / "pilot_readout.mp4")
            transcript = " ".join(segment["text"] for segment in segments)
            canonical_transcript = re.sub(r"\b12\b", "twelve", transcript.casefold())
            canonical_transcript = re.sub(r"\b9\b", "nine", canonical_transcript)
            asr_pass = norm(canonical_transcript) == norm(gt_cross["passage"])
            record("faster_whisper_asr", asr_pass, {"model": "base, cpu, int8", "transcript": transcript, "segments": [{"start": s["start"], "end": s["end"]} for s in segments], "numeric_word_normalization": {"12": "twelve", "9": "nine"}})
        except Exception as exc:
            record("faster_whisper_asr", False, {"error": f"{type(exc).__name__}: {exc}"})

    if args.with_embeddings:
        try:
            import os

            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            from sentence_transformers import SentenceTransformer

            hub_cache = Path(os.environ.get("HF_HUB_CACHE", Path.home() / ".cache" / "huggingface" / "hub"))
            snapshots = hub_cache / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots"
            local_models = sorted((p for p in snapshots.iterdir() if (p / "modules.json").is_file()), key=lambda p: p.stat().st_mtime, reverse=True) if snapshots.is_dir() else []
            if not local_models:
                raise FileNotFoundError("Cached sentence-transformers/all-MiniLM-L6-v2 files are unavailable; populate HF_HUB_CACHE before using --with-embeddings")
            model = SentenceTransformer(str(local_models[0]), device="cpu")
            source_pages = [" ".join(p) for p in pdf_paras["submission_001_pilot_source.pdf"]]
            paraphrase_pages = [" ".join(p) for p in pdf_paras["submission_002_pilot_paraphrase.pdf"]]
            paraphrase_docx_pages = docx_page_groups(DATA / "docx" / "submission_002_pilot_paraphrase.docx")

            def paired_scores(left: list[str], right: list[str], count: int) -> list[float]:
                left_vec = model.encode(left[:count], normalize_embeddings=True, convert_to_numpy=True)
                right_vec = model.encode(right[:count], normalize_embeddings=True, convert_to_numpy=True)
                return [round(float(score), 4) for score in np.sum(left_vec * right_vec, axis=1)]

            source_to_pdf = paired_scores(source_pages, paraphrase_pages, 8)
            pdf_to_docx = paired_scores(paraphrase_pages, paraphrase_docx_pages, 11)
            record("minilm_paraphrase_page_scores", True, {
                "model": "sentence-transformers/all-MiniLM-L6-v2 (local cached snapshot)",
                "method": "cosine similarity of L2-normalized page embeddings; scores are descriptive, with no threshold applied",
                "source_pdf_vs_paraphrase_pdf": source_to_pdf,
                "mean_source_pdf_vs_paraphrase_pdf": round(float(np.mean(source_to_pdf)), 4),
                "paraphrase_pdf_vs_paraphrase_docx": pdf_to_docx,
                "mean_paraphrase_pdf_vs_paraphrase_docx": round(float(np.mean(pdf_to_docx)), 4),
            })
        except Exception as exc:
            record("minilm_paraphrase_page_scores", False, {"error": f"{type(exc).__name__}: {exc}"})

    video_details = {}
    all_video_ok = True
    for file_name, target_duration in EXPECTED_VIDEO_DURATIONS.items():
        path = DATA / "mp4" / file_name
        try:
            info = video_info(path)
            video_details[file_name] = info
            ok = (info["video_codec"] == "h264" and info["audio_codec"] == "aac" and
                  info["video_stream_count"] == 1 and info["audio_stream_count"] == 1 and
                  abs(info["duration_seconds"] - target_duration) <= 0.1 and info["audio_non_silent"])
            record(f"mp4_{file_name}", ok, info)
            all_video_ok = all_video_ok and ok
        except Exception as exc:
            record(f"mp4_{file_name}", False, {"error": f"{type(exc).__name__}: {exc}"})
            all_video_ok = False

    manifest_paths = {item["path"] for item in manifest.get("files", [])}
    expected_manifest_paths = {f"sample_submissions/{path}" for path in expected}
    record("manifest_inventory_matches", manifest_paths == expected_manifest_paths and manifest.get("total_document_count") == 13, {"manifest_count": len(manifest_paths), "missing": sorted(expected_manifest_paths - manifest_paths), "unexpected": sorted(manifest_paths - expected_manifest_paths)})
    audio_source = (ROOT / "generate_audio.ps1").read_text(encoding="utf-8")
    speech_scripts = {item["file_name"]: item.get("spoken_text") for item in manifest.get("files", []) if item.get("format") == "MP4"}
    audio_scripts_match = all(text and text in audio_source for text in speech_scripts.values())
    record("offline_tts_scripts_match_manifest", audio_scripts_match, {name: bool(text and text in audio_source) for name, text in speech_scripts.items()})
    manifest_file_checks = {}
    for item in manifest.get("files", []):
        path = ROOT / item["path"]
        manifest_file_checks[item["path"]] = path.exists() and item["bytes"] == path.stat().st_size
        if path.suffix.lower() == ".pdf" and path.stat().st_size:
            d = fitz.open(path)
            manifest_file_checks[item["path"]] &= item.get("page_count") == len(d)
            d.close()
        if path.suffix.lower() == ".docx":
            manifest_file_checks[item["path"]] &= item.get("page_count") == docx_pages.get(path.name)
        if path.suffix.lower() == ".mp4":
            manifest_file_checks[item["path"]] &= abs(item["duration_seconds"] - video_details.get(path.name, {}).get("duration_seconds", -999)) <= 0.1
    record("manifest_metadata_matches_files", all(manifest_file_checks.values()), manifest_file_checks)

    # Search for exact substantive paragraphs across unrelated submissions.
    corpus: dict[str, set[str]] = {}
    for file_name, pages in pdf_paras.items():
        corpus[f"pdf/{file_name}"] = {norm(b) for page in pages for b in page if len(norm(b).split()) >= 8}
    for file_name, paragraphs in docx_text.items():
        corpus[f"docx/{file_name}"] = {norm(p) for p in paragraphs if len(norm(p).split()) >= 8}
    for item in manifest.get("files", []):
        if item.get("format") == "MP4" and item.get("spoken_text"):
            corpus[item["path"].removeprefix("sample_submissions/")] = {norm(item["spoken_text"])}
    allowed_pairs = {
        frozenset(("pdf/submission_001_pilot_source.pdf", "docx/submission_001_exact_copy.docx")),
        frozenset(("pdf/submission_003_cooling_roofs.pdf", "mp4/pilot_readout.mp4")),
    }
    overlaps = []
    keys = sorted(corpus)
    for i, left in enumerate(keys):
        for right in keys[i + 1:]:
            if frozenset((left, right)) in allowed_pairs:
                continue
            shared = corpus[left] & corpus[right]
            if shared:
                overlaps.append({"left": left, "right": right, "shared_blocks": sorted(shared)})
    record("no_accidental_exact_passages", not overlaps, overlaps)

    failed = [name for name, result in checks.items() if result["status"] != "passed"]
    report = {"dataset": "AuthenIQ Synthetic Multimodal Benchmark v5", "status": "passed" if not failed else "failed", "checks_passed": len(checks) - len(failed), "checks_failed": len(failed), "failed_checks": failed, "checks": checks}
    args.json_report.parent.mkdir(parents=True, exist_ok=True)
    args.markdown_report.parent.mkdir(parents=True, exist_ok=True)
    (args.json_report).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    lines = ["# Dataset v5 Validation Report", "", f"**Status:** {report['status'].upper()}", f"**Checks:** {report['checks_passed']} passed, {report['checks_failed']} failed", "", "## File checks", ""]
    for name, result in checks.items():
        lines.append(f"- {'PASS' if result['status'] == 'passed' else 'FAIL'} `{name}`")
    lines += ["", "## Measured files", ""]
    for file_name, details in pdf_info.items():
        lines.append(f"- `{file_name}`: {details['page_count']} pages; {min(details['words_per_page'])}–{max(details['words_per_page'])} extracted words per page.")
    for file_name, details in [(name, checks[f"docx_{name}"]["details"]) for name in expected_docx_pages if f"docx_{name}" in checks]:
        lines.append(f"- `{file_name}`: {details.get('expected_pages_from_explicit_breaks')} authored page sections; {details.get('word_count')} words; {details.get('explicit_page_breaks')} explicit breaks.")
    for file_name, details in video_details.items():
        lines.append(f"- `{file_name}`: {details['duration_seconds']:.3f}s; {details['video_codec']} video, {details['audio_codec']} audio; {details['decoded_video_frames']} video frames; non-silent audio decoded.")
    if "minilm_paraphrase_page_scores" in checks:
        details = checks["minilm_paraphrase_page_scores"]["details"]
        lines += ["", "## Paraphrase embedding observations", "", f"- Source PDF to paraphrase PDF mean cosine: {details.get('mean_source_pdf_vs_paraphrase_pdf')}; page scores: {details.get('source_pdf_vs_paraphrase_pdf')}.", f"- Paraphrase PDF to paraphrase DOCX mean cosine: {details.get('mean_paraphrase_pdf_vs_paraphrase_docx')}; page scores: {details.get('paraphrase_pdf_vs_paraphrase_docx')}.", "- These are descriptive normalized-embedding cosines; validation applies no detection threshold."]
    if "faster_whisper_asr" in checks:
        details = checks["faster_whisper_asr"]["details"]
        lines += ["", "## Pilot speech verification", "", f"Faster-Whisper `{details.get('model', 'base')}` transcript: {details.get('transcript', details.get('error', 'unavailable'))}", f"Segments: {details.get('segments', [])}"]
    lines += ["", "Cross-modal source validation compares the recorded offline TTS script with PDF 003 page 4 and checks that the resulting MP4 contains decodable, non-silent AAC audio." + (" Faster-Whisper ASR was also run because --with-asr was supplied." if args.with_asr else " Independent ASR was not requested; pass --with-asr when the base model is available."), "", "DOCX page counts in this report are based on explicit page-break sections and OOXML checks; the current environment did not provide the bundled LibreOffice renderer for a visual DOCX pagination review.", ""]
    if args.with_embeddings and "minilm_paraphrase_page_scores" in checks:
        lines += ["MiniLM paraphrase page-pair scores were measured with the cached CPU model; these descriptive values are not used as validation thresholds.", ""]
    (args.markdown_report).write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
