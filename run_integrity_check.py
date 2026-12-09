"""Run AuthenIQ integrity analysis for one or more local submissions."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

from src.core.config import PROJECT_ROOT, load_project_config
from src.pipeline.integrity_pipeline import IntegrityPipeline


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".mp4"}
PIPELINE_FAILURE = 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Extract, compare, and report on PDF, DOCX, and MP4 submissions."
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument(
        "--input_dir", "--input-dir", type=Path,
        help="Directory recursively containing submissions.",
    )
    inputs.add_argument(
        "--input_file", "--input-file", type=Path, nargs="+",
        help="One or more submission files (repeat-free space-separated list).",
    )
    parser.add_argument(
        "--output_dir", "--output-dir", required=True, type=Path,
        help="Directory for per-document JSON/Markdown and batch reports.",
    )
    parser.add_argument(
        "--reference_dir", "--reference-dir", type=Path,
        help="Optional local corpus used for external-reference comparisons.",
    )
    parser.add_argument(
        "--index_dir", "--index-dir", type=Path,
        help="Optional parent directory for retaining this run's isolated FAISS index.",
    )
    return parser


def validate_paths(input_dir: Path, output_dir: Path) -> list[Path]:
    """Validate an input directory and return supported files recursively."""
    if not input_dir.exists():
        raise ValueError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise ValueError(f"Input path is not a directory: {input_dir}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"Output path is not a directory: {output_dir}")
    if not output_dir.exists() and not output_dir.parent.is_dir():
        raise ValueError(
            f"Parent directory for output path does not exist: {output_dir.parent}"
        )
    files = sorted(
        path
        for path in input_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS
    )
    if not files:
        raise ValueError(
            f"No supported submission files found in '{input_dir}'. "
            "Supported extensions: .docx, .mp4, .pdf."
        )
    return files


def validate_input_files(files: list[Path], output_dir: Path) -> list[Path]:
    """Validate an explicitly supplied list of supported input files."""
    if not files:
        raise ValueError("At least one --input_file value is required.")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"Output path is not a directory: {output_dir}")
    if not output_dir.exists() and not output_dir.parent.is_dir():
        raise ValueError(
            f"Parent directory for output path does not exist: {output_dir.parent}"
        )
    validated: list[Path] = []
    for path in files:
        path = path.expanduser()
        if not path.exists():
            raise ValueError(f"Input file does not exist: {path}")
        if not path.is_file():
            raise ValueError(f"Input path is not a file: {path}")
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"Unsupported input file '{path}'. Supported extensions: "
                ".docx, .mp4, .pdf."
            )
        validated.append(path.resolve())
    return sorted(set(validated), key=lambda path: str(path).casefold())


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.input_dir is not None:
            files = validate_paths(args.input_dir.expanduser(), args.output_dir.expanduser())
        else:
            files = validate_input_files(args.input_file, args.output_dir.expanduser())
        if args.reference_dir is not None and not args.reference_dir.is_dir():
            raise ValueError(f"Reference path is not a directory: {args.reference_dir}")
    except ValueError as exc:
        parser.error(str(exc))

    print(f"Input validation successful: {len(files)} supported file(s).")
    print("Starting isolated AuthenIQ batch; prior FAISS index data will not be reused.")
    default_reference = PROJECT_ROOT / load_project_config()["settings"]["storage"]["reference_dir"]
    reference_dir = args.reference_dir or default_reference
    pipeline = IntegrityPipeline(progress=lambda message: print(message, flush=True))
    try:
        result = pipeline.run(
            files,
            args.output_dir,
            reference_dir=reference_dir,
            index_dir=args.index_dir,
        )
    except Exception as exc:
        print(f"AuthenIQ run failed: {exc}", file=sys.stderr)
        return PIPELINE_FAILURE

    print(
        f"Batch complete: {result.artifacts.summary.successful_document_count} "
        f"reported, {result.failed_document_count} failed, "
        f"{result.chunk_count} submission chunk(s)."
    )
    print(f"Batch JSON: {result.artifacts.summary_json_path}")
    print(f"Batch Markdown: {result.artifacts.summary_markdown_path}")
    if result.index_directory:
        print(f"Retained isolated index: {result.index_directory}")
    for warning in result.warnings:
        print(f"Warning: {warning}")
    return PIPELINE_FAILURE if result.failed_document_count else 0


if __name__ == "__main__":
    raise SystemExit(main())
