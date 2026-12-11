"""Path validation and output-routing tests for dataset evaluation."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

import scripts.evaluate_dataset as evaluation


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    root = tmp_path / "project"
    root.mkdir()
    dataset_root = root / "sample_submissions_v5"
    dataset_root.mkdir()
    manifest = {
        "dataset_name": "Path validation test",
        "counts": {"total_files": 0},
        "files": [],
        "ground_truth": {"exact_copy": [], "paraphrase": [], "cross_modal": []},
    }
    (dataset_root / "dataset_manifest.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    monkeypatch.setattr(evaluation, "ROOT", root)
    return root


def test_valid_output_path_is_used_for_pipeline_and_metrics_file(
    project_root, monkeypatch
):
    expected_destination = project_root / "reports" / "test-run"
    received = {}

    class FakePipeline:
        last_extraction_errors = {}

        def __init__(self, *, progress):
            self.progress = progress

        def run(self, files, output_dir, *, reference_dir=None):
            received["output_dir"] = Path(output_dir)
            Path(output_dir).mkdir(parents=True, exist_ok=True)
            return SimpleNamespace(
                artifacts=SimpleNamespace(
                    summary=SimpleNamespace(batch_id="test-batch"),
                    document_json_paths=(),
                ),
                warnings=(),
            )

    monkeypatch.setattr(evaluation, "IntegrityPipeline", FakePipeline)

    evaluation.evaluate(expected_destination)

    assert received["output_dir"] == expected_destination.resolve()
    assert (expected_destination / "evaluation_metrics.json").is_file()


def test_rejects_parent_traversal_before_constructing_pipeline(
    project_root, monkeypatch
):
    escaped_path = project_root / "reports" / ".." / "outside"

    class PipelineMustNotRun:
        def __init__(self, **kwargs):
            pytest.fail("Pipeline must not be constructed for an invalid output path.")

    monkeypatch.setattr(evaluation, "IntegrityPipeline", PipelineMustNotRun)

    with pytest.raises(ValueError, match="inside the repository reports directory"):
        evaluation.evaluate(escaped_path)


def test_rejects_absolute_path_outside_reports_before_pipeline(
    project_root, monkeypatch, tmp_path
):
    outside_path = tmp_path / "untrusted-output"

    class PipelineMustNotRun:
        def __init__(self, **kwargs):
            pytest.fail("Pipeline must not be constructed for an invalid output path.")

    monkeypatch.setattr(evaluation, "IntegrityPipeline", PipelineMustNotRun)

    with pytest.raises(ValueError, match="inside the repository reports directory"):
        evaluation.evaluate(outside_path)
