# AuthenIQ evaluation and final quality review

## Current measured run

The synthetic set has 13 files: 5 PDFs, 5 DOCX files and 3 short MP4 clips. It includes an exact copied pair, three paraphrase pairs, two distinct written sources for the same spoken passage, independent samples, one labeled LLM-style sample and one zero-byte PDF. The manifest now declares both the PDF and DOCX copies that are actually present in the pilot audio. See `sample_submissions_v5/dataset_manifest.json` for locations.

The final evaluation used real `sentence-transformers/all-MiniLM-L6-v2` embeddings and Faster-Whisper `base` on all 13 inputs. Nine written submissions and all three videos were processed; the intentional empty PDF failed as expected. The text candidate universe has 36 unordered written-document pairs; the cross-modal universe has 27 written/video pairs. Machine-readable output: `reports/final_quality_review_final/evaluation_metrics.json`.

## Metrics and confusion matrices

Predictions are deduplicated across query direction and chunk evidence. Exact predictions use normalized exact passages; semantic predictions use accepted `semantic_peer` matches; peer union is the union of exact and semantic peer detections. The matrices use rows = actual negative/positive and columns = predicted negative/positive.

| Category | TP | FP | FN | TN | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Exact | 1 | 0 | 0 | 35 | 1.000 | 1.000 | 1.000 |
| Semantic paraphrase | 0 | 0 | 3 | 33 | 0.000* | 0.000 | 0.000 |
| Peer union | 1 | 0 | 3 | 32 | 1.000 | 0.250 | 0.400 |
| Cross-modal | 2 | 1 | 0 | 24 | 0.667 | 1.000 | 0.800 |

```text
Exact:                [[35, 0], [0, 1]]
Semantic paraphrase:  [[33, 0], [3, 0]]
Peer union:           [[32, 0], [3, 1]]
Cross-modal:          [[24, 1], [0, 2]]
```

*Semantic precision is zero under the explicit zero-division convention: the class has three labeled positives, but the detector predicted none. There are no cross-modal false negatives; the one false positive is the rain-garden clip matched to the DOCX title “Rain gardens beside apartment parking lanes” at cosine 0.7800, slightly above the configured 0.76 threshold. This is title/topic-level evidence, not a matching analytical passage, and should be reviewed as a false positive for the declared substantive-passage ground truth.

The prior text-only run had the same exact, semantic and peer TP/FP/FN/TN. It did not evaluate cross-modal relationships because the Whisper model was unavailable. Its semantic precision/F1 appeared as `null` when there were no predicted positives; the final report uses 0.0 for that supported-positive-class case. This metric convention change does not alter detector predictions.

## Semantic miss investigation

All three manifest-labeled paraphrase passages were present and complete in extracted chunks. PDFs produce page-level chunks and DOCX produces paragraph-level chunks; the relevant passages were not truncated. The real MiniLM cosine scores on the pipeline chunks were:

| Pair | Maximum cosine | Target rank in peer search | Configured threshold |
|---|---:|---:|---:|
| `submission_001_pilot_source.pdf` ↔ `submission_002_pilot_paraphrase.pdf` | 0.7410 | 2 | 0.78 |
| `submission_001_pilot_source.pdf` ↔ `submission_002_pilot_paraphrase.docx` | 0.7096 | 3 | 0.78 |
| `submission_002_pilot_paraphrase.pdf` ↔ `submission_002_pilot_paraphrase.docx` | 0.6151 | 3 | 0.78 |

The candidate limit is 10, so these chunks were retrieved. The detector rejected them because every actual score was below 0.78. The root cause is the current model/threshold combination's insufficient sensitivity to these differently worded passages, especially across formats. Investigation found no chunk truncation or retrieval-filtering defect. Thresholds were not lowered without broader calibration evidence.

The integration regression test now asserts all three manifest-declared pairs with deterministic controlled vectors. That protects manifest mapping, cross-format chunking and peer-evidence aggregation; it does not assert that real MiniLM detects the paraphrases. The real evaluation continues to report all three as false negatives.

## Real video transcription and cross-modal results

The pilot clip transcribed successfully with Faster-Whisper `base` on CPU. After normalization, the full transcript exactly matches the known PDF page-2 passage (apart from the PDF section heading, which is not spoken). The four recognized segments were approximately 0.00–6.48s, 6.48–13.44s, 13.44–18.32s and 18.32–22.70s. Whisper initially reported the last segment ending at 25.32s, beyond the 22.70s media duration. The extractor now bounds transcript locations to the media duration and records the number of clamped segments; one pilot segment was bounded. Real cross-modal matching detected the PDF source and its exact-copy DOCX counterpart. The remaining false positive is the rain-garden title/topic match above.

Neither `ffmpeg.exe` nor `ffprobe.exe` was found by `PATH` or configured-path discovery; the tested backend was PyAV/libav. The original transcription attempt uncovered a dependency incompatibility: Faster-Whisper 1.2.1 passes `metadata_errors` to `av.open`, removed in PyAV 19. The project now constrains PyAV to `<19`; PyAV 18.1.1 was installed and real inference then succeeded. The missing Faster-Whisper weights were downloaded after network-enabled execution was authorized. Model weights remain outside the repository.

## Exact, external and AI-style signals

- Exact matching found its sole expected pair: TP=1, FP=0, FN=0, TN=35. One positive pair is too small to establish generalization.
- External similarity has no labeled source corpus, so metrics are unavailable.
- One LLM-style sample cannot support AI-signal classification metrics. The output is an uncalibrated surface indicator, not an authorship probability.
- Pair-level metrics do not measure passage localization or reviewer decision quality.

## Failure analysis and limitations

The main peer-detection failure is semantic recall: three paraphrase pairs remain below the fixed threshold. Calibration requires a larger human-reviewed set with paraphrases and unrelated hard negatives, a development split for threshold choice, and a held-out evaluation. We did not tune the threshold to this small dataset. Cross-modal matching finds the known spoken passage but emits a short title/topic false positive. The corpus is synthetic and small; results do not estimate real-world performance. OCR, transcription robustness under noisy speech, external-reference quality and 10,000-document throughput have not been benchmarked. Boilerplate filtering is corpus-dependent.

## Before/after counts

| Category | Previous run TP/FP/FN/TN | Final run TP/FP/FN/TN | Change |
|---|---|---|---|
| Exact | 1/0/0/35 | 1/0/0/35 | None |
| Semantic paraphrase | 0/0/3/33 | 0/0/3/33 | None |
| Peer union | 1/0/3/32 | 1/0/3/32 | None |
| Cross-modal | Not evaluated | 2/1/0/24 | Real ASR enabled measurement; manifest now includes the spoken exact-copy DOCX pair |

The first real-ASR run, before the manifest audit, scored cross-modal as 1/2/0/24. Inspection of one apparent false positive showed that the exact-copy DOCX really contains the full passage spoken in `pilot_readout.mp4`; the manifest had omitted that relationship. After adding this supported ground-truth pair and extending validation to DOCX sources, the final count is 2/1/0/24. The rain-garden title/topic hit remains a false positive.

## Reproduction

Windows CMD from the repository root:

```cmd
.venv\Scripts\python.exe scripts\validate_synthetic_dataset.py
.venv\Scripts\python.exe scripts\evaluate_dataset.py reports\final_quality_review_final
.venv\Scripts\python.exe -m pytest -q
.venv\Scripts\python.exe -m pip check
```

First-time model use needs network access to cache Sentence Transformers and Faster-Whisper weights. FFmpeg/FFprobe CLIs are recommended; PyAV is the exercised fallback.
