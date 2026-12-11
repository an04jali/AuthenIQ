# AuthenIQ Synthetic Multimodal Benchmark v5

Dataset v5 is a fictional, purpose-built set for checking AuthenIQ's exact, paraphrase, cross-modal, negative-control, style-indicator and malformed-input behavior. It is separate from v4; no v4 files or project detection code are changed by its generator.

All people, programs, locations, observations and measurements are invented. The reports do not use private student work or proprietary text. The documents avoid repeated benchmark disclaimers, generic assignment prompts, copied boilerplate, and shared headers or footers. Their analytical sections use different settings, examples and observations.

## Inventory

| Format | Files | Contents |
|---|---:|---|
| PDF | 5 | Four selectable-text reports of 8, 11, 13 and 15 pages, plus a zero-byte PDF |
| DOCX | 5 | Two controlled food-recovery relationships and three independent 8-section reports |
| MP4 | 3 | Offline English speech with H.264 video and AAC audio; nominal durations 15, 25 and 30 seconds |

PDF and DOCX page sections contain authored case-specific analysis. DOCX page breaks are explicit so section-to-page ground truth stays stable; the DOCX page count in the manifest is derived from those authored page sections. The DOCX files were structurally checked but could not be visually rendered through the configured bundled LibreOffice workflow in this environment. MP4 visual cards are generated with PyMuPDF graphics; audio is synthesized offline with Windows System.Speech and the installed Microsoft Zira Desktop voice.

## Ground-truth scenarios

### Exact copy

`sample_submissions/pdf/submission_001_pilot_source.pdf` and `sample_submissions/docx/submission_001_exact_copy.docx` share the title, page headings and substantive report paragraphs. Text extraction confirms their substantive paragraphs match after whitespace and PDF page-number normalization.

### Paraphrase

`submission_002_pilot_paraphrase.pdf` restates the eight principal findings in the source report while retaining the trial's facts. `submission_002_pilot_paraphrase.docx` independently restates the paraphrase PDF in different wording. The manifest links corresponding pages and records the principal measured values. There are no identical analytical paragraphs in the paraphrase pair.

### Cross-modal match

Page 4 of `submission_003_cooling_roofs.pdf` states that temperature differences are in degrees Celsius, then gives a specific monitored-roof finding. `pilot_readout.mp4` speaks that finding verbatim. The same spoken script appears in the manifest. Validation confirms the script-to-PDF match, decodes the encoded video and non-silent audio streams, and can optionally run independent Faster-Whisper ASR to check the spoken result and timestamps.

### Independent controls

The rain-garden, repair-cafe and seed-exchange DOCX reports and the rain-garden and tool-library videos cover unrelated programs with distinct examples. They are intended as negative controls for substantive copying. Ordinary vocabulary overlap is expected. The validator scans for repeated exact substantive blocks; it permits only the declared exact copy and the spoken cross-modal passage.

### Style indicator and degraded input

The harbor-lighting PDF uses deliberately even, formal prose to exercise a style heuristic. This is a writing-style test only. It does not establish AI authorship, and the fictional text was written for this dataset without an external model or paid service.

The fifth PDF is exactly zero bytes. A batch run should report that document's extraction failure while continuing with other submissions.

## Rebuild and validate

On Windows, from the repository root, use the offline English voice already installed on the machine:

```powershell
. .\sample_submissions_v5\generate_audio.ps1
.venv\Scripts\python.exe sample_submissions_v5\generate_dataset.py --overwrite
.venv\Scripts\python.exe sample_submissions_v5\validate_dataset.py
```

The builder uses PyMuPDF, `python-docx`, PyAV and NumPy from the project's existing environment. The voice script creates temporary WAVs under `.audio_build`; the builder removes that temporary folder after encoding. `--overwrite` only regenerates files inside `sample_submissions_v5`; the v4 dataset and source project are outside its write paths.

The validation scripts write `validation_report.json` and `VALIDATION_REPORT.md`. A successful report means the file counts, formats, expected PDF pages, extractable text, exact-copy equality, fact-preserving paraphrase anchors, page-4 speech-script match, video/audio streams, durations, manifest inventory and repeated-block scan all passed. Add `--with-asr` to run the Faster-Whisper base model on the pilot clip, or `--with-embeddings` to record MiniLM page-pair cosine scores without applying a detection threshold. In the recorded CPU run, paired-page means were 0.6887 for the source PDF versus paraphrase PDF and 0.7757 for the paraphrase PDF versus paraphrase DOCX; those are descriptive scores, not tuned pass criteria. The pilot ASR returned the spoken finding over segments from 0.00 to 14.88 seconds, rendering “twelve” and “nine” as digits. The optional checks require the respective model caches or a first-time download. Dataset validation is not a full AuthenIQ evaluation run.

## Run AuthenIQ

From the repository root, process all v5 submissions as one isolated batch:

```powershell
.venv\Scripts\python.exe run_integrity_check.py `
  --input_dir sample_submissions_v5\sample_submissions `
  --output_dir reports\dataset_v5 `
  --index_dir reports\dataset_v5_index
```

AuthenIQ searches recursively for PDF, DOCX and MP4 inputs. It writes per-document JSON/Markdown reports and a batch summary under `reports\dataset_v5`. The deliberately empty PDF exercises per-document failure handling. To inspect one item, replace `--input_dir` with `--input_file` and provide a file path, for example:

```powershell
.venv\Scripts\python.exe run_integrity_check.py `
  --input_file sample_submissions_v5\sample_submissions\pdf\submission_003_cooling_roofs.pdf `
  --output_dir reports\dataset_v5_single `
  --index_dir reports\dataset_v5_single_index
```

The videos use offline TTS, but AuthenIQ transcription may still require a Faster-Whisper model download the first time unless the configured model is already cached. Review the report's evidence and limitations; similarity scores are review signals, and neither similarity nor an AI-style indicator proves misconduct or authorship.
