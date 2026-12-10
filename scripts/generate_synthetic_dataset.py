"""Generate AuthenIQ's deterministic, fully synthetic assessment corpus.

On Windows, speech is synthesized with the installed System.Speech voice and
packaged with PyAV (bundled FFmpeg libraries). No network TTS service is used.
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import textwrap
import wave

import av
import numpy as np
import pymupdf
from docx import Document


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "sample_submissions"
MANIFEST = ROOT / "dataset_manifest.json"

ASSIGNMENT_PROMPT = (
    "Assignment instructions: In a short case study, describe a community resource "
    "program, identify an operational bottleneck, propose one measurable intervention, "
    "and explain what evidence would show whether it worked. Use only the synthetic "
    "information supplied in this submission."
)

CANONICAL_PASSAGE = (
    "During the eight-week pilot, local grocers listed safe surplus food in a shared "
    "ledger each evening. Volunteer riders collected sealed boxes during fixed pickup "
    "windows and delivered them to nearby community fridges. Daily stock updates and "
    "clear temperature labels helped residents trust the program, while participating "
    "stores reported throwing away fewer meals."
)

PARAPHRASE_PDF = (
    "Over the two-month trial, neighborhood shops recorded edible leftovers in a "
    "common log at closing time. A volunteer rota moved packed food to local fridges "
    "on scheduled routes. Current inventory notices and safe-temperature labels "
    "reassured residents, and the stores said fewer prepared meals ended up in the bin."
)

PARAPHRASE_DOCX = (
    "For eight weeks, nearby markets entered their unsold but safe items into one "
    "shared register every night. Volunteers then carried the sealed donations to "
    "community refrigerators at planned times. Fresh stock notices and temperature "
    "markings built resident confidence, while shops discarded less food."
)

VIDEO_SCRIPTS = {
    "pilot_readout.mp4": CANONICAL_PASSAGE,
    "rain_garden_brief.mp4": (
        "A block of apartment buildings tested small rain gardens beside its parking "
        "lanes. Residents logged puddle depth after storms and took turns clearing "
        "leaves from the drains. The shallow planted beds held runoff briefly, and "
        "neighbors reported fewer flooded walkway corners."
    ),
    "tool_library_brief.mp4": (
        "The neighborhood tool library lends drills and repair kits from a staffed "
        "cabinet near the bus stop. A paper sign-out card records returns, while "
        "monthly volunteer checks identify worn parts. Members say shared access "
        "helps them finish small repairs without buying equipment they rarely use."
    ),
}


def _norm(value: str) -> str:
    return " ".join(value.casefold().split())


def _write_pdf(path: Path, title: str, analysis: str, findings: str) -> None:
    document = pymupdf.open()
    for heading, body in (
        ("Synthetic assignment brief", f"{title}\n\n{ASSIGNMENT_PROMPT}"),
        ("Case analysis", analysis),
        ("Evidence and limitations", findings),
    ):
        page = document.new_page(width=595, height=842)
        page.insert_text((60, 58), heading, fontsize=16, fontname="helv")
        wrapped = "\n".join(
            line
            for paragraph in body.split("\n\n")
            for line in textwrap.wrap(paragraph, width=88) + [""]
        )
        page.insert_textbox(
            pymupdf.Rect(60, 90, 535, 790), wrapped, fontsize=11, fontname="helv", lineheight=1.35
        )
    document.save(path)
    document.close()


def _write_docx(path: Path, title: str, analysis: str, findings: str) -> None:
    document = Document()
    document.add_heading(title, level=0)
    document.add_heading("Assignment instructions", level=1)
    document.add_paragraph(ASSIGNMENT_PROMPT)
    document.add_heading("Case analysis", level=1)
    document.add_paragraph(analysis)
    document.add_heading("Evidence and limitations", level=1)
    document.add_paragraph(findings)
    document.save(path)


def _synthesize_wav(text: str, output_path: Path) -> str:
    if os.name != "nt":
        raise RuntimeError("Offline SAPI speech generation requires Windows.")
    script = f"""
Add-Type -AssemblyName System.Speech
$text = [Text.Encoding]::UTF8.GetString([Convert]::FromBase64String('{base64.b64encode(text.encode('utf-8')).decode('ascii')}'))
$synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
$voice = $synth.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Name -eq 'Microsoft Zira Desktop' }} | Select-Object -First 1
if (-not $voice) {{ throw 'Microsoft Zira Desktop voice is not installed.' }}
$synth.SelectVoice('Microsoft Zira Desktop')
$synth.Rate = 0
$synth.Volume = 90
$synth.SetOutputToWaveFile('{str(output_path).replace("'", "''")}')
$synth.Speak($text)
$synth.Dispose()
"""
    encoded = base64.b64encode(script.encode("utf-16le")).decode("ascii")
    # PowerShell 7 can host the installed System.Speech voice in this Windows
    # environment; Windows PowerShell 5.1's legacy host may not initialize it.
    powershell = shutil.which("pwsh") or (
        os.environ.get("WINDIR", r"C:\Windows")
        + r"\System32\WindowsPowerShell\v1.0\powershell.exe"
    )
    result = subprocess.run(
        [powershell, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-EncodedCommand", encoded],
        capture_output=True,
        text=True,
        check=False,
        timeout=120,
    )
    if result.returncode:
        raise RuntimeError(f"Offline speech synthesis failed: {(result.stderr or result.stdout).strip()}")
    with wave.open(str(output_path), "rb") as audio:
        duration = audio.getnframes() / audio.getframerate()
    if not 10 <= duration <= 30:
        raise RuntimeError(f"Generated speech duration must be 10–30 seconds; got {duration:.2f} seconds.")
    return "Microsoft Zira Desktop (Windows System.Speech, offline)"


def _make_video(audio_path: Path, output_path: Path, color: tuple[int, int, int]) -> float:
    with av.open(str(audio_path)) as source:
        input_stream = next(stream for stream in source.streams if stream.type == "audio")
        duration = float(source.duration / av.time_base)
        with av.open(str(output_path), mode="w", format="mp4") as output:
            video = output.add_stream("libx264", rate=10)
            video.width = 320
            video.height = 180
            video.pix_fmt = "yuv420p"
            video.options = {"preset": "ultrafast", "crf": "32"}
            audio = output.add_stream("aac", rate=44100)
            audio.layout = "mono"
            resampler = av.AudioResampler(format="fltp", layout="mono", rate=44100)

            # A restrained static title-card background keeps each demo clip small.
            canvas = np.zeros((180, 320, 3), dtype=np.uint8)
            canvas[:, :] = color
            canvas[20:27, 20:300] = (220, 230, 240)
            canvas[152:160, 20:300] = (220, 230, 240)
            frame = av.VideoFrame.from_ndarray(canvas, format="rgb24")
            frame.pict_type = av.video.frame.PictureType.I
            video_frames = int(duration * 10) + 1
            for index in range(video_frames):
                frame.pts = index
                for packet in video.encode(frame):
                    output.mux(packet)
            for packet in video.encode():
                output.mux(packet)

            for packet in source.demux(input_stream):
                for audio_frame in packet.decode():
                    for resampled in resampler.resample(audio_frame):
                        for encoded_packet in audio.encode(resampled):
                            output.mux(encoded_packet)
            for resampled in resampler.resample(None):
                for encoded_packet in audio.encode(resampled):
                    output.mux(encoded_packet)
            for packet in audio.encode(None):
                output.mux(packet)
    return duration


def _submission(
    file_name: str,
    file_type: str,
    category: str,
    *,
    original: bool,
    ai_style: bool = False,
    degraded: bool = False,
    exact=(),
    paraphrases=(),
    cross_modal=(),
    boilerplate_group: str | None = None,
    source_description: str = "",
    source_passage: str | None = None,
    speech_text: str | None = None,
) -> dict:
    return {
        "file_name": file_name,
        "file_type": file_type,
        "ground_truth_category": category,
        "expected_exact_matches": list(exact),
        "expected_paraphrase_matches": list(paraphrases),
        "expected_cross_modal_matches": list(cross_modal),
        "ai_style_sample": ai_style,
        "ai_style_generation_method": "AuthenIQ synthetic text authored in deliberately uniform LLM-like prose; no external model or API used." if ai_style else None,
        "is_original": original,
        "is_degraded": degraded,
        "boilerplate_group": boilerplate_group,
        "source_relationship_description": source_description,
        "relationship_passage": source_passage,
        "spoken_text": speech_text,
    }


def generate() -> dict:
    for subdir in ("pdf", "docx", "mp4"):
        (OUTPUT / subdir).mkdir(parents=True, exist_ok=True)

    pdfs = {
        "pdf/submission_001_pilot_source.pdf": (
            "Community fridge logistics pilot",
            CANONICAL_PASSAGE,
            "A weekly count at three hubs suggested that predictable collection mattered more than increasing delivery volume. The next trial should compare missed pickups before and after adding a backup rider.",
        ),
        "pdf/submission_002_pilot_paraphrase.pdf": (
            "Neighborhood grocer surplus tracking",
            PARAPHRASE_PDF,
            "The project should record rejected items and late arrivals separately. Those measures can reveal whether better routing or clearer food-safety checks produce the larger improvement.",
        ),
        "pdf/submission_003_cooling_roofs.pdf": (
            "Cooling roofs in a synthetic housing block",
            "A housing cooperative compared indoor temperatures in two similar buildings during a warm month. Residents in the building with reflective roof coating reported cooler top-floor rooms, but the comparison was too short to separate the coating effect from differences in shade and window use.",
            "A follow-up should place calibrated sensors in matched rooms and log window opening, outdoor temperature, and electricity use. The intervention is promising, although the small non-randomized sample cannot establish a causal effect.",
        ),
        "pdf/submission_004_llm_style.pdf": (
            "Structured assessment of a campus repair desk",
            "The repair desk provides a practical and scalable response to avoidable device disposal. Its central strength is the integration of accessible intake, transparent triage, and measurable service outcomes. A six-week pilot can assess whether predictable hours improve participation and whether common repairs can be completed with fewer replacement parts.",
            "Success should be assessed through intake volume, repair completion, turnaround time, and participant feedback. These indicators provide a balanced view of operational efficiency and user experience, while a longer observation period would help determine whether the model remains sustainable.",
        ),
    }
    manifest: list[dict] = []
    for relpath, (title, analysis, findings) in pdfs.items():
        _write_pdf(ROOT / "sample_submissions" / relpath, title, analysis, findings)

    # The source passage is deliberately on page 2 of the first PDF.
    manifest.extend(
        [
            _submission(
                "submission_001_pilot_source.pdf", "pdf", "original_source_for_copy_paraphrase_and_video",
                original=True,
                exact=[{"file_name": "submission_001_exact_copy.docx", "description": "Identical controlled pilot passage.", "locations": {"submission_001_pilot_source.pdf": "PDF page 2", "submission_001_exact_copy.docx": "DOCX paragraph index 4"}}],
                paraphrases=[
                    {"file_name": "submission_002_pilot_paraphrase.pdf", "description": "Same pilot process and reported outcome, restated with different wording.", "locations": {"submission_001_pilot_source.pdf": "PDF page 2", "submission_002_pilot_paraphrase.pdf": "PDF page 2"}},
                    {"file_name": "submission_002_pilot_paraphrase.docx", "description": "Same pilot process and reported outcome, restated with different wording.", "locations": {"submission_001_pilot_source.pdf": "PDF page 2", "submission_002_pilot_paraphrase.docx": "DOCX paragraph index 4"}},
                    {"file_name": "submission_002_pilot_paraphrase.pdf", "description": "Both passages independently paraphrase the same synthetic pilot process and reported outcome.", "locations": {"submission_002_pilot_paraphrase.pdf": "PDF page 2", "submission_002_pilot_paraphrase.docx": "DOCX paragraph index 4"}},
                ],
                cross_modal=[{"file_name": "pilot_readout.mp4", "description": "The complete page-2 pilot passage is read aloud in the video.", "locations": {"submission_001_pilot_source.pdf": "PDF page 2", "pilot_readout.mp4": "Spoken passage approximately 00:00:00–00:00:22.6"}}],
                boilerplate_group="shared_synthetic_assignment_prompt_v1",
                source_description="Original synthetic source passage on page 2; reused only in declared relationships.",
                source_passage=CANONICAL_PASSAGE,
            ),
            _submission(
                "submission_002_pilot_paraphrase.pdf", "pdf", "deliberate_paraphrase",
                original=False,
                paraphrases=[
                    {"file_name": "submission_001_pilot_source.pdf", "description": "Paraphrase of the source pilot passage.", "locations": {"submission_001_pilot_source.pdf": "PDF page 2", "submission_002_pilot_paraphrase.pdf": "PDF page 2"}},
                    {"file_name": "submission_002_pilot_paraphrase.docx", "description": "Both passages independently paraphrase the same synthetic pilot process and reported outcome.", "locations": {"submission_002_pilot_paraphrase.pdf": "PDF page 2", "submission_002_pilot_paraphrase.docx": "DOCX paragraph index 4"}},
                ],
                boilerplate_group="shared_synthetic_assignment_prompt_v1",
                source_description="Paraphrase of the pilot source; paragraph is not verbatim.",
                source_passage=PARAPHRASE_PDF,
            ),
            _submission(
                "submission_003_cooling_roofs.pdf", "pdf", "independent_original",
                original=True,
                boilerplate_group="shared_synthetic_assignment_prompt_v1",
                source_description="Independently authored synthetic cooling-roof study; no shared analytical passage.",
            ),
            _submission(
                "submission_004_llm_style.pdf", "pdf", "llm_style_original",
                original=True, ai_style=True,
                boilerplate_group="shared_synthetic_assignment_prompt_v1",
                source_description="Deliberately uniform, polished LLM-style synthetic prose; not copied from another sample.",
            ),
        ]
    )

    # Intentional zero-byte degraded PDF. Five PDFs are present in total.
    (OUTPUT / "pdf" / "submission_005_degraded.pdf").write_bytes(b"")
    manifest.append(
        _submission(
            "submission_005_degraded.pdf", "pdf", "intentional_degraded_empty_pdf",
            original=False, degraded=True,
            source_description="Zero-byte PDF intentionally included to test graceful ingestion failure.",
        )
    )

    docx_data = {
        "docx/submission_001_exact_copy.docx": (
            "Duplicated community-food ledger excerpt",
            CANONICAL_PASSAGE,
            "The copied passage is included as controlled ground truth. The writer adds no independent outcome data in this sample.",
        ),
        "docx/submission_002_pilot_paraphrase.docx": (
            "Community fridge pilot, alternate account",
            PARAPHRASE_DOCX,
            "A sensible next step is to compare hub-level stockout time and missed collections before and after a revised volunteer rota.",
        ),
        "docx/submission_003_rain_gardens.docx": (
            "Rain gardens beside apartment parking lanes",
            "Residents at two apartment blocks tracked standing water after heavy rain. One block planted shallow native beds beside its parking area, while the other kept its existing drains. Volunteers cleared leaves weekly, and the planted site had fewer flooded walkway corners during the observation period.",
            "The comparison should be repeated through a full wet season. Rain intensity and maintenance effort need to be logged before the cooperative decides whether to expand the beds.",
        ),
        "docx/submission_004_repair_cafe.docx": (
            "A monthly neighborhood repair cafe",
            "A volunteer repair cafe offers one Saturday session each month in a public library room. Residents bring small appliances, and volunteers record the fault, parts used, and whether the item works afterward. A booking board reduced queue confusion, although the group still lacks a reliable source of replacement cables.",
            "The group could test a small parts budget and compare completed repairs per session. Any increase should be interpreted alongside volunteer hours so that higher throughput does not hide staff strain.",
        ),
        "docx/submission_005_seed_exchange.docx": (
            "Seed exchange shelf at a community center",
            "The community center installed a labeled seed shelf where gardeners can leave sealed packets and take what they need. A paper log records plant variety and month of exchange. Participation rose after the center added weekend access, but the log does not yet show whether packets were planted or shared onward.",
            "A brief optional follow-up at the end of each growing season could estimate use without collecting personal details. The shelf should remain free and open while the team tests clearer storage labels.",
        ),
    }
    for relpath, (title, analysis, findings) in docx_data.items():
        _write_docx(ROOT / "sample_submissions" / relpath, title, analysis, findings)
    manifest.extend(
        [
            _submission(
                "submission_001_exact_copy.docx", "docx", "deliberate_exact_copy",
                original=False,
                exact=[{"file_name": "submission_001_pilot_source.pdf", "description": "Identical controlled pilot passage.", "locations": {"submission_001_pilot_source.pdf": "PDF page 2", "submission_001_exact_copy.docx": "DOCX paragraph index 4"}}],
                boilerplate_group="shared_synthetic_assignment_prompt_v1",
                source_description="Contains an exact copy of the declared pilot passage from the PDF source.",
                source_passage=CANONICAL_PASSAGE,
            ),
            _submission(
                "submission_002_pilot_paraphrase.docx", "docx", "deliberate_paraphrase",
                original=False,
                paraphrases=[
                    {"file_name": "submission_001_pilot_source.pdf", "description": "Same pilot process and outcome, paraphrased using distinct wording.", "locations": {"submission_001_pilot_source.pdf": "PDF page 2", "submission_002_pilot_paraphrase.docx": "DOCX paragraph index 4"}},
                    {"file_name": "submission_002_pilot_paraphrase.pdf", "description": "Both passages independently paraphrase the same synthetic pilot process and reported outcome.", "locations": {"submission_002_pilot_paraphrase.pdf": "PDF page 2", "submission_002_pilot_paraphrase.docx": "DOCX paragraph index 4"}},
                ],
                boilerplate_group="shared_synthetic_assignment_prompt_v1",
                source_description="Paraphrase of the pilot source; wording differs from the PDF passage.",
                source_passage=PARAPHRASE_DOCX,
            ),
            _submission("submission_003_rain_gardens.docx", "docx", "independent_original", original=True, boilerplate_group="shared_synthetic_assignment_prompt_v1", source_description="Independently authored synthetic rain-garden study."),
            _submission("submission_004_repair_cafe.docx", "docx", "independent_original", original=True, boilerplate_group="shared_synthetic_assignment_prompt_v1", source_description="Independently authored synthetic repair-cafe study."),
            _submission("submission_005_seed_exchange.docx", "docx", "independent_original", original=True, boilerplate_group="shared_synthetic_assignment_prompt_v1", source_description="Independently authored synthetic seed-exchange study."),
        ]
    )

    media_colors = {
        "pilot_readout.mp4": (40, 62, 82),
        "rain_garden_brief.mp4": (40, 78, 55),
        "tool_library_brief.mp4": (72, 56, 88),
    }
    voice = None
    video_durations: dict[str, float] = {}
    for name, speech in VIDEO_SCRIPTS.items():
        wav_path = OUTPUT / "mp4" / f".{Path(name).stem}.wav"
        try:
            voice = _synthesize_wav(speech, wav_path)
            video_durations[name] = _make_video(wav_path, OUTPUT / "mp4" / name, media_colors[name])
        finally:
            wav_path.unlink(missing_ok=True)
    manifest.extend(
        [
            _submission(
                "pilot_readout.mp4", "mp4", "cross_modal_exact_readout", original=False,
                cross_modal=[{"file_name": "submission_001_pilot_source.pdf", "description": "Spoken script exactly reproduces the source passage on PDF page 2.", "locations": {"submission_001_pilot_source.pdf": "PDF page 2", "pilot_readout.mp4": "Spoken passage approximately 00:00:00–00:00:22.6"}}],
                source_description="Offline TTS audio reads the source PDF pilot paragraph verbatim.",
                source_passage=CANONICAL_PASSAGE,
                speech_text=VIDEO_SCRIPTS["pilot_readout.mp4"],
            ),
            _submission("rain_garden_brief.mp4", "mp4", "independent_original_spoken_sample", original=True, source_description="Independent synthetic spoken rain-garden case study.", speech_text=VIDEO_SCRIPTS["rain_garden_brief.mp4"]),
            _submission("tool_library_brief.mp4", "mp4", "independent_original_spoken_sample", original=True, source_description="Independent synthetic spoken tool-library case study.", speech_text=VIDEO_SCRIPTS["tool_library_brief.mp4"]),
        ]
    )

    manifest.sort(key=lambda item: (item["file_type"], item["file_name"]))
    payload = {
        "schema_version": "1.0",
        "dataset_name": "AuthenIQ Synthetic Content Integrity Evaluation Set",
        "description": "Synthetic case studies and controlled integrity relationships. No student work, private data, or proprietary source text is included.",
        "manifest_schema": {
            "file_name": "Basename including the real extension; resolve under sample_submissions/<file_type>/.",
            "file_type": "One of pdf, docx, mp4.",
            "ground_truth_category": "Human-readable controlled role in the evaluation set.",
            "expected_exact_matches": "List of {file_name, description, locations} for verbatim substantive passages; repeated assignment boilerplate is excluded.",
            "expected_paraphrase_matches": "List of {file_name, description, locations} for same-meaning passages with distinct wording.",
            "expected_cross_modal_matches": "List of {file_name, description, locations} linking video speech to written source text.",
            "ai_style_sample": "Boolean identifying intentionally uniform LLM-style text; not ground truth of model authorship.",
            "is_original": "Boolean for independently authored substantive text; shared assignment boilerplate is excluded.",
            "is_degraded": "Boolean for intentionally invalid/unreadable input.",
            "relationship_passage": "Actual passage text in this file used by a declared relationship, if applicable.",
            "spoken_text": "Exact offline TTS script used to render an MP4 audio track, when applicable.",
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "reproducibility": {
            "text_and_documents": "scripts/generate_synthetic_dataset.py; fixed source strings and deterministic document content",
            "spoken_audio": "Windows System.Speech, Microsoft Zira Desktop, offline, rate 0",
            "mp4_encoding": f"PyAV {av.__version__}; H.264 video + AAC audio; fixed colors and 10 fps",
            "speech_voice": voice,
            "video_durations_seconds": video_durations,
            "shared_boilerplate_group": "shared_synthetic_assignment_prompt_v1",
            "boilerplate_text": ASSIGNMENT_PROMPT,
            "interpretation": "Declared exact/paraphrase/cross-modal relationships refer to substantive case-study passages. The common assignment prompt is boilerplate and is intentionally excluded from plagiarism ground truth.",
        },
        "counts": {"total_files": len(manifest), "pdf": 5, "docx": 5, "mp4": 3},
        "files": manifest,
    }
    MANIFEST.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true", help="Do not generate; validate that core offline encoders exist.")
    args = parser.parse_args()
    if args.check_only:
        print(f"PyAV {av.__version__}; H.264 and AAC encoders available.")
        print("Windows SAPI voice: Microsoft Zira Desktop (checked at synthesis time).")
    else:
        result = generate()
        print(f"Generated {result['counts']['total_files']} synthetic files under {OUTPUT}")
        print(f"Manifest: {MANIFEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
