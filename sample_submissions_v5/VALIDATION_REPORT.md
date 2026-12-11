# Dataset v5 Validation Report

**Status:** PASSED
**Checks:** 24 passed, 0 failed

## File checks

- PASS `supported_file_inventory`
- PASS `format_counts`
- PASS `pdf_submission_001_pilot_source.pdf`
- PASS `pdf_submission_002_pilot_paraphrase.pdf`
- PASS `pdf_submission_003_cooling_roofs.pdf`
- PASS `pdf_submission_004_llm_style.pdf`
- PASS `intentional_empty_pdf`
- PASS `docx_submission_001_exact_copy.docx`
- PASS `docx_submission_002_pilot_paraphrase.docx`
- PASS `docx_submission_003_rain_gardens.docx`
- PASS `docx_submission_004_repair_cafe.docx`
- PASS `docx_submission_005_seed_exchange.docx`
- PASS `exact_copy_pdf_docx`
- PASS `paraphrase_content_and_wording`
- PASS `cross_modal_source_text`
- PASS `faster_whisper_asr`
- PASS `minilm_paraphrase_page_scores`
- PASS `mp4_pilot_readout.mp4`
- PASS `mp4_rain_garden_brief.mp4`
- PASS `mp4_tool_library_brief.mp4`
- PASS `manifest_inventory_matches`
- PASS `offline_tts_scripts_match_manifest`
- PASS `manifest_metadata_matches_files`
- PASS `no_accidental_exact_passages`

## Measured files

- `submission_001_pilot_source.pdf`: 8 pages; 96–123 extracted words per page.
- `submission_002_pilot_paraphrase.pdf`: 11 pages; 90–110 extracted words per page.
- `submission_003_cooling_roofs.pdf`: 13 pages; 90–185 extracted words per page.
- `submission_004_llm_style.pdf`: 15 pages; 92–171 extracted words per page.
- `submission_001_exact_copy.docx`: 8 authored page sections; 912 words; 7 explicit breaks.
- `submission_002_pilot_paraphrase.docx`: 11 authored page sections; 1067 words; 10 explicit breaks.
- `submission_003_rain_gardens.docx`: 8 authored page sections; 794 words; 7 explicit breaks.
- `submission_004_repair_cafe.docx`: 8 authored page sections; 763 words; 7 explicit breaks.
- `submission_005_seed_exchange.docx`: 8 authored page sections; 700 words; 7 explicit breaks.
- `pilot_readout.mp4`: 15.000s; h264 video, aac audio; 150 video frames; non-silent audio decoded.
- `rain_garden_brief.mp4`: 25.008s; h264 video, aac audio; 250 video frames; non-silent audio decoded.
- `tool_library_brief.mp4`: 30.000s; h264 video, aac audio; 300 video frames; non-silent audio decoded.

## Paraphrase embedding observations

- Source PDF to paraphrase PDF mean cosine: 0.6887; page scores: [0.7476, 0.6069, 0.5774, 0.6688, 0.8214, 0.7418, 0.7704, 0.5756].
- Paraphrase PDF to paraphrase DOCX mean cosine: 0.7757; page scores: [0.7558, 0.604, 0.7315, 0.6888, 0.8075, 0.82, 0.7912, 0.8302, 0.8665, 0.7909, 0.8467].
- These are descriptive normalized-embedding cosines; validation applies no detection threshold.

## Pilot speech verification

Faster-Whisper `base, cpu, int8` transcript: across 12 monitored roofs, white reflective membranes averaged 9 degrees cooler at midday than paired dark roofs, apartments with insulated ceilings also used less cooling energy during the hottest hours.
Segments: [{'start': 0.0, 'end': 5.68}, {'start': 5.68, 'end': 11.04}, {'start': 11.04, 'end': 14.88}]

Cross-modal source validation compares the recorded offline TTS script with PDF 003 page 4 and checks that the resulting MP4 contains decodable, non-silent AAC audio. Faster-Whisper ASR was also run because --with-asr was supplied.

DOCX page counts in this report are based on explicit page-break sections and OOXML checks; the current environment did not provide the bundled LibreOffice renderer for a visual DOCX pagination review.

MiniLM paraphrase page-pair scores were measured with the cached CPU model; these descriptive values are not used as validation thresholds.
