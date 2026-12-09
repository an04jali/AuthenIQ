import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
CLI = PROJECT_ROOT / "run_integrity_check.py"


def run_cli(*args):
    return subprocess.run(
        [sys.executable, str(CLI), *map(str, args)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )


def test_cli_requires_one_input_source_and_output_directory():
    result = run_cli()

    assert result.returncode == 2
    assert "--input_dir" in result.stderr
    assert "--input_file" in result.stderr
    assert "--output_dir" in result.stderr


def test_cli_rejects_missing_input_directory(tmp_path):
    result = run_cli(
        "--input_dir", tmp_path / "missing",
        "--output_dir", tmp_path / "reports",
    )

    assert result.returncode == 2
    assert "Input directory does not exist" in result.stderr


def test_cli_rejects_directory_without_supported_files(tmp_path):
    input_dir = tmp_path / "submissions"
    input_dir.mkdir()
    (input_dir / "notes.txt").write_text("not supported", encoding="utf-8")

    result = run_cli(
        "--input_dir", input_dir,
        "--output_dir", tmp_path / "reports",
    )

    assert result.returncode == 2
    assert "No supported submission files found" in result.stderr


def test_cli_rejects_output_path_that_is_a_file(tmp_path):
    input_dir = tmp_path / "submissions"
    input_dir.mkdir()
    (input_dir / "submission.pdf").write_bytes(b"placeholder")
    output_file = tmp_path / "reports.txt"
    output_file.write_text("not a directory", encoding="utf-8")

    result = run_cli(
        "--input_dir", input_dir,
        "--output_dir", output_file,
    )

    assert result.returncode == 2
    assert "Output path is not a directory" in result.stderr


@pytest.mark.parametrize("extension", [".PDF", ".docx", ".mp4"])
def test_cli_processes_supported_inputs_and_writes_failure_reports(tmp_path, extension):
    input_dir = tmp_path / "submissions"
    input_dir.mkdir()
    (input_dir / f"submission{extension}").write_bytes(b"placeholder")

    result = run_cli(
        "--input_dir", input_dir,
        "--output_dir", tmp_path / "reports",
    )

    assert result.returncode == 1
    assert "Input validation successful" in result.stdout
    assert "Batch complete" in result.stdout
    assert "failed" in result.stdout
    reports = list((tmp_path / "reports").glob("*_integrity_report.json"))
    assert len(reports) == 1
    assert '"status": "failed"' in reports[0].read_text(encoding="utf-8")


def test_cli_accepts_one_explicit_file(tmp_path):
    path = tmp_path / "single.pdf"
    path.write_bytes(b"not a PDF")
    result = run_cli(
        "--input_file", path,
        "--output_dir", tmp_path / "reports",
    )

    assert result.returncode == 1
    assert "Input validation successful: 1 supported file(s)." in result.stdout
    assert list((tmp_path / "reports").glob("*_integrity_report.json"))
