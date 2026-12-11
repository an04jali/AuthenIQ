
# AuthenIQ

AuthenIQ is a local, multimodal content-integrity assessment engine for PDF, DOCX, and MP4 submissions. It extracts source-aware passages, compares submissions with exact and semantic methods, and produces reviewer-facing evidence. Similarity is an investigative signal, not automatic proof of plagiarism. Its AI-content signal is an uncalibrated text-surface indicator, not an authorship probability.

## Implemented features

- PDF page, DOCX paragraph, and timestamped Faster-Whisper transcript extraction.
- Text normalization, corpus-level repeated-boilerplate filtering, and source-aware overlapping chunks.
- Lazy `sentence-transformers/all-MiniLM-L6-v2` embeddings and persistent FAISS `IndexFlatIP` cosine search.
- Exact normalized spans, semantic peer candidates, document-level peer scores, written-to-spoken candidates, and optional local-reference comparison.
- A separate, deterministic, uncalibrated AI-content surface indicator.
- Explainable per-document JSON/Markdown and aggregate batch summaries.
- A synthetic 13-file dataset and manifest-based evaluation script.

The command-line pipeline is integrated. Scaling services described in [SCALING_ARCHITECTURE.md](https://github.com/an04jali/AuthenIQ/blob/main/SCALING_ARCHITECTURE.md) are proposals, not deployed infrastructure.

## Architecture

```text
PDF / DOCX / MP4
       │
       ▼
extractors ──► normalization / repeated boilerplate ──► source-aware chunks
                                                           │
                                   Sentence Transformers ──► FAISS cosine index
                                                           │
                               exact / peer / cross-modal / external detectors
                                                           │
                             evidence explanations ──► JSON / Markdown / summary
```

Each CLI run creates fresh submission and reference indexes. A retained index, when requested, is stored under a unique run directory. Unchanged inputs receive deterministic document and chunk IDs; a later run never reuses an earlier run's vectors.

## Requirements and installation

- Windows 11, Python 3.12, and Git.
- CPU is supported by default; CUDA can be configured for embedding when the local PyTorch build and hardware support it.
- FFmpeg/FFprobe command-line executables are recommended for MP4 processing. AuthenIQ discovers them from explicit paths, environment variables, `PATH`, and common Windows install directories. If they are not present, video metadata and audio extraction use PyAV's bundled libav libraries.
- First use of an uncached embedding or transcription model needs network access to Hugging Face. No API key or paid service is used.

Windows CMD setup from the repository root:

```cmd
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install --upgrade pip
pip install -r requirements.txt
python -m pip check
```

## FFmpeg setup on Windows

Install a trusted Windows FFmpeg build containing both `ffmpeg.exe` and `ffprobe.exe`. Add its `bin` directory to `PATH`, or configure AuthenIQ directly. In CMD:

```cmd
setx AUTHENIQ_FFMPEG_DIR "C:\ffmpeg\bin"
```

For separate executable locations:

```cmd
setx AUTHENIQ_FFMPEG_PATH "C:\ffmpeg\bin\ffmpeg.exe"
setx AUTHENIQ_FFPROBE_PATH "C:\ffmpeg\bin\ffprobe.exe"
```

Open a new terminal and verify `ffmpeg -version` and `ffprobe -version`. `AUTHENIQ_FFMPEG_PATH` and `AUTHENIQ_FFPROBE_PATH` override discovery; otherwise AuthenIQ checks `PATH`, `AUTHENIQ_FFMPEG_DIR`, and common Windows package-manager/install locations. When the CLI tools are absent, PyAV is used instead; this path was exercised on all three synthetic MP4 files. Faster-Whisper still needs its model weights to transcribe speech.

## Models and configuration

The embedding model is `sentence-transformers/all-MiniLM-L6-v2`; the configured default is CPU. The Faster-Whisper default is `base` on CPU with `int8` compute. Both models load lazily. AuthenIQ reuses the standard Hugging Face cache when possible and otherwise follows model-library download behavior on first use. Model weights are not committed to the repository. Settings and thresholds are in `config/settings.yaml` and `config/thresholds.yaml`. Faster-Whisper 1.2.1 is currently paired with PyAV `<19` because PyAV 19 removed an argument that the released transcriber still uses; the requirements file contains this compatibility bound.

Sentence Transformers and Faster-Whisper downloads can require hundreds of megabytes of storage across weights and runtime dependencies. For offline use, download/cache the configured model first; then keep the Hugging Face cache available to the account running AuthenIQ.

## CLI usage

### One file

```cmd
python run_integrity_check.py --input_file "sample_submissions_v5\sample_submissions\pdf\submission_001_pilot_source.pdf" --output_dir "reports\single"
```

### Directory batch

```cmd
python run_integrity_check.py --input_dir "sample_submissions_v5\sample_submissions" --output_dir "reports\synthetic_batch"
```

### Explicit files, local references, and retained run index

```cmd
python run_integrity_check.py --input_file "submission_a.pdf" "submission_b.docx" --output_dir "reports\case_batch" --reference_dir "data\reference_corpus" --index_dir "data\indexes\runs"
```

`--input_dir` recursively selects supported `.pdf`, `.docx`, and `.mp4` files. `--input_file` accepts one or more paths. Each input receives JSON and Markdown output, including a clear failure artifact if extraction fails; the batch continues. The command exits with status 1 when one or more files fail, after writing a summary. Invalid arguments and unsupported paths exit with status 2. A directory containing the intentionally corrupt dataset PDF is therefore expected to exit 1.

Without `--index_dir`, temporary FAISS data is removed after reporting. With it, a unique subdirectory is created for each run to avoid stale-index contamination.

### Reports

For each input, AuthenIQ writes `<stable-document-id>_integrity_report.json` and `.md`; a batch also receives `batch_summary_<run-id>.json` and `.md`. JSON follows the assessment's per-document structure and includes `document_id`, `total_integrity_risk`, separate scores, peer/external/multimodal evidence, explanations, metadata, and generation time. Match evidence carries actual page, paragraph, or timestamp fields when extracted. The batch JSON lists success/failure and the peer-score matrix. The AI-content indicator is separate from plagiarism-related scores and `ai_generated_probability` remains null for the uncalibrated heuristic.

## Synthetic data and evaluation

`sample_submissions_v5/` is AuthenIQ's official evaluation dataset. Its `sample_submissions/` subdirectory contains 5 PDFs (one intentional zero-byte degraded input), 5 DOCX files, and 3 spoken MP4 clips. The [V5 dataset manifest](https://github.com/an04jali/AuthenIQ/blob/main/sample_submissions_v5/dataset_manifest.json) records the files and ground-truth relationships. The MP4s were synthesized offline using Windows System.Speech and encoded with PyAV H.264/AAC. No private or proprietary source text is included.

### Activate the environment

From the repository root in Windows CMD, activate the project environment before running commands below:

```cmd
.venv\Scripts\activate.bat
```

### Validate the official dataset

The normal, non-destructive validation command checks the V5 files and manifest without regenerating the dataset:

```cmd
python sample_submissions_v5\validate_dataset.py
```

The validator writes `sample_submissions_v5\validation_report.json` and `sample_submissions_v5\VALIDATION_REPORT.md` by default. Optional `--json-report` and `--markdown-report` arguments can direct those reports elsewhere.

### Optional dataset regeneration

Dataset generation is optional and is not needed for normal validation or evaluation. On Windows it uses the offline System.Speech voice configured by `generate_audio.ps1`.

Run the audio setup command in **Windows PowerShell**, from the repository root:

```powershell
. .\sample_submissions_v5\generate_audio.ps1
```

Then run the dataset generator from CMD or PowerShell. **Passing `--overwrite` replaces generated V5 dataset files and the manifest**, so use it only when intentionally rebuilding the benchmark:

```cmd
python sample_submissions_v5\generate_dataset.py --overwrite
```

The root-level `dataset_manifest.json` and `scripts/generate_synthetic_dataset.py` are legacy tooling retained for their existing unit tests. They are not the official dataset or its generator; use only the V5 manifest and helpers for evaluation.

Run the real detector evaluation (loads models and transcribes videos):

```cmd
python scripts\evaluate_dataset.py "reports\evaluation"
```

The script writes detector reports and `evaluation_metrics.json`. In the final measured CPU run, exact matching was TP=1/FP=0/FN=0/TN=35; semantic paraphrase matching was TP=0/FP=0/FN=3/TN=33 at cosine threshold 0.78; peer-union F1 was 0.40. Real Faster-Whisper transcription matched the known PDF passage; cross-modal metrics were TP=2/FP=1/FN=0/TN=24 (F1=0.80), including one title-level false positive. The three real MiniLM paraphrase scores were 0.7410, 0.7096 and 0.6151. See [EVALUATION.md](https://github.com/an04jali/AuthenIQ/blob/main/EVALUATION.md) for full metrics, confusion matrices, failure analysis and reproduction commands. The tiny synthetic set cannot establish real-world generalization.

## Tests

Run from the repository root:

```cmd
python -m pytest -q
python -m pytest tests\integration -q
python -m pip check
python sample_submissions_v5\validate_dataset.py
```

The optional real embedding smoke test is separate and requires the model to be cached or downloadable:

```cmd
set AUTHENIQ_RUN_MODEL_SMOKE=1
python -m pytest tests\smoke -v
```

No tests use paid APIs. Most ordinary tests use mocked or deterministic vectors and do not download models.

## Project data and privacy

Runtime input defaults to `sample_submissions_v5/sample_submissions/`; local references default to `data/reference_corpus/`; generated indexes and processed artifacts use `data/indexes/` and `data/processed/`; reports use `reports/`.

Do not put private submissions, credentials, or model artifacts in source control. Similarity scores are review evidence, not automatic proof of plagiarism. Treat all generated reports and extracted content as potentially sensitive.
