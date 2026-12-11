"""Run the real AuthenIQ pipeline and evaluate its outputs against the manifest."""

from __future__ import annotations

from datetime import datetime, timezone
import argparse
from itertools import combinations, product
import json
from pathlib import Path
import sys
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.core.config import load_project_config
from src.evaluation.metrics import BinaryMetrics, calculate_binary_metrics, canonical_pair
from src.pipeline.integrity_pipeline import IntegrityPipeline


def _declared_pairs(manifest: dict[str, Any], category: str) -> set[tuple[str, str]]:
    """Read pair ground truth from the v5 manifest's grouped structure."""
    pairs: set[tuple[str, str]] = set()
    for relationship in manifest["ground_truth"].get(category, []):
        paths = relationship.get("files", [])
        if len(paths) == 2:
            pairs.add(canonical_pair(Path(paths[0]).name, Path(paths[1]).name))
    return pairs


def _metrics_payload(metrics: BinaryMetrics, truth: set, predictions: set, unavailable: set) -> dict[str, Any]:
    return {
        "status": "measured" if metrics.candidate_count else "not_evaluable",
        "candidate_count": metrics.candidate_count,
        "ground_truth_relationship_count": len(truth),
        "unavailable_ground_truth_relationships": [list(pair) for pair in sorted(unavailable)],
        "detected_relationships": [list(pair) for pair in sorted(predictions)],
        "missed_relationships": [list(pair) for pair in sorted(truth - predictions)],
        "false_positive_relationships": [list(pair) for pair in sorted(predictions - truth)],
        "true_positive": metrics.true_positive,
        "false_positive": metrics.false_positive,
        "false_negative": metrics.false_negative,
        "true_negative": metrics.true_negative,
        "precision": metrics.precision,
        "recall": metrics.recall,
        "f1": metrics.f1,
        "confusion_matrix": [list(row) for row in metrics.confusion_matrix],
        "confusion_matrix_labels": {"rows": ["actual_negative", "actual_positive"], "columns": ["predicted_negative", "predicted_positive"]},
    }


def _resolve_output_directory(output_dir: str | Path) -> Path:
    """Resolve an output path and require it to remain under reports/."""
    reports_root = (ROOT / "reports").resolve()
    destination = Path(output_dir).expanduser().resolve()
    try:
        destination.relative_to(reports_root)
    except ValueError as exc:
        raise ValueError(
            f"output_dir must be inside the repository reports directory: {reports_root}"
        ) from exc
    return destination


def evaluate(output_dir: str | Path, *, include_videos: bool = True) -> dict[str, Any]:
    destination = _resolve_output_directory(output_dir)
    dataset_root = ROOT / "sample_submissions_v5"
    manifest = json.loads((dataset_root / "dataset_manifest.json").read_text(encoding="utf-8"))
    input_files = [
        dataset_root / item["path"]
        for item in manifest["files"]
        if include_videos or item["format"].lower() != "mp4"
    ]
    config = load_project_config()
    settings = config["settings"]
    ref_dir = ROOT / settings["storage"]["reference_dir"]
    pipeline = IntegrityPipeline(progress=print)
    run = pipeline.run(
        input_files,
        destination,
        reference_dir=ref_dir if ref_dir.is_dir() else None,
    )

    reports: list[dict[str, Any]] = []
    successful_files: set[str] = set()
    peer_predictions: set[tuple[str, str]] = set()
    exact_predictions: set[tuple[str, str]] = set()
    semantic_predictions: set[tuple[str, str]] = set()
    cross_predictions: set[tuple[str, str]] = set()
    for report_path in run.artifacts.document_json_paths:
        payload = json.loads(report_path.read_text(encoding="utf-8"))
        if payload.get("status") == "failed":
            reports.append(payload)
            continue
        reports.append(payload)
        successful_files.add(payload.get("metadata", {}).get("document_name", ""))
        for match in payload.get("peer_matches", []):
            first, second = match.get("query_file"), match.get("matched_file")
            if not first or not second:
                continue
            pair = canonical_pair(first, second)
            if match.get("match_type") == "exact":
                exact_predictions.add(pair)
                peer_predictions.add(pair)
            elif match.get("match_type") == "semantic_peer":
                semantic_predictions.add(pair)
                peer_predictions.add(pair)
        for match in payload.get("multimodal_matches", []):
            first, second = match.get("query_file"), match.get("matched_file")
            if first and second:
                cross_predictions.add(canonical_pair(first, second))

    manifest_by_name = {item["file_name"]: item for item in manifest["files"]}
    valid_written = {
        name for name in successful_files
        if manifest_by_name[name]["format"].lower() in {"pdf", "docx"}
    }
    valid_videos = {
        name for name in successful_files
        if manifest_by_name[name]["format"].lower() == "mp4"
    }

    exact_all = _declared_pairs(manifest, "exact_copy")
    paraphrase_all = _declared_pairs(manifest, "paraphrase")
    cross_all = _declared_pairs(manifest, "cross_modal")
    exact_truth = {pair for pair in exact_all if set(pair) <= valid_written}
    paraphrase_truth = {pair for pair in paraphrase_all if set(pair) <= valid_written}
    cross_truth = {pair for pair in cross_all if set(pair) & valid_written and set(pair) & valid_videos and set(pair) <= valid_written | valid_videos}
    exact_unavailable = exact_all - exact_truth
    paraphrase_unavailable = paraphrase_all - paraphrase_truth
    cross_unavailable = cross_all - cross_truth

    written_pairs = {canonical_pair(a, b) for a, b in combinations(sorted(valid_written), 2)}
    cross_pairs = {
        canonical_pair(written, video)
        for written, video in product(sorted(valid_written), sorted(valid_videos))
    }
    exact_predictions &= written_pairs
    semantic_predictions &= written_pairs
    semantic_predictions -= exact_truth
    peer_predictions &= written_pairs
    cross_predictions &= cross_pairs

    exact_metrics = calculate_binary_metrics(exact_truth, exact_predictions, written_pairs)
    paraphrase_metrics = calculate_binary_metrics(paraphrase_truth, semantic_predictions, written_pairs)
    peer_metrics = calculate_binary_metrics(exact_truth | paraphrase_truth, peer_predictions, written_pairs)
    cross_metrics = calculate_binary_metrics(cross_truth, cross_predictions, cross_pairs)

    payload = {
        "schema_version": "1.0",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "dataset_name": manifest["dataset_name"],
        "pipeline_run_id": run.artifacts.summary.batch_id,
        "input_count": manifest["counts"]["total_files"],
        "video_processing": "included" if include_videos else "skipped by command line; cross-modal ground truth is unavailable",
        "successful_files": sorted(successful_files),
        "failed_files": dict(pipeline.last_extraction_errors),
        "warnings": list(run.warnings),
        "thresholds": config["thresholds"]["similarity"],
        "evaluation_universe": {
            "written_files_successfully_extracted": len(valid_written),
            "spoken_files_successfully_transcribed": len(valid_videos),
            "written_document_pairs": len(written_pairs),
            "written_video_pairs": len(cross_pairs),
            "unit": "unordered file pairs; each pair is evaluated once",
        },
        "metrics": {
            "exact": _metrics_payload(exact_metrics, exact_truth, exact_predictions, exact_unavailable),
            "paraphrase_semantic": _metrics_payload(paraphrase_metrics, paraphrase_truth, semantic_predictions, paraphrase_unavailable),
            "peer_union": _metrics_payload(peer_metrics, exact_truth | paraphrase_truth, peer_predictions, exact_unavailable | paraphrase_unavailable),
            "cross_modal": _metrics_payload(cross_metrics, cross_truth, cross_predictions, cross_unavailable),
        },
        "unscored_signals": {
            "external_similarity": "No external reference corpus or external-reference ground truth was supplied.",
            "ai_content_indicator": "One deliberately LLM-style sample is not enough labeled data to calculate classification metrics; scores are indicators, not authorship labels.",
        },
        "limitations": [
            "The corpus is small, synthetic, and intentionally constructed; these metrics do not estimate real-world generalization.",
            "Boilerplate lines are excluded by corpus repetition rules; formatting differences can alter filtering outcomes.",
            "Overlapping chunks are aggregated into unordered document pairs, so these metrics do not measure passage-level localization quality.",
        ],
        "reports": reports,
    }
    (destination / "evaluation_metrics.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", nargs="?", type=Path, default=ROOT / "reports" / "evaluation")
    parser.add_argument("--skip-video", action="store_true", help="Evaluate PDF/DOCX detectors without starting Faster-Whisper.")
    args = parser.parse_args()
    result = evaluate(args.output_dir, include_videos=not args.skip_video)
    print(json.dumps(result["metrics"], indent=2, ensure_ascii=False))
