"""Focused CLI behavior tests for the synthetic dataset generator."""

import sys

import pytest

from scripts import generate_synthetic_dataset as generator


def test_main_check_only_returns_success_without_generating(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["generate_synthetic_dataset.py", "--check-only"])

    def unexpected_generation():
        pytest.fail("--check-only must not generate the dataset.")

    monkeypatch.setattr(generator, "generate", unexpected_generation)

    assert generator.main() == 0
    assert "PyAV" in capsys.readouterr().out


def test_main_generates_dataset_and_returns_success(monkeypatch, capsys):
    monkeypatch.setattr(sys, "argv", ["generate_synthetic_dataset.py"])
    monkeypatch.setattr(
        generator,
        "generate",
        lambda: {"counts": {"total_files": 13}},
    )

    assert generator.main() == 0
    output = capsys.readouterr().out
    assert "Generated 13 synthetic files" in output
    assert str(generator.MANIFEST) in output


def test_main_propagates_generation_errors(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["generate_synthetic_dataset.py"])

    def fail_generation():
        raise RuntimeError("generation failed")

    monkeypatch.setattr(generator, "generate", fail_generation)

    with pytest.raises(RuntimeError, match="generation failed"):
        generator.main()
