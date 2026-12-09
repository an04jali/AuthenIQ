import pytest

from src.core.config import load_project_config, load_yaml_config


def test_load_project_defaults():
    config = load_project_config()

    assert config["settings"]["models"]["embeddings"]["name"] == (
        "sentence-transformers/all-MiniLM-L6-v2"
    )
    assert config["settings"]["chunking"]["overlap_words"] < config[
        "settings"]["chunking"]["max_words"]
    assert 0 < config["thresholds"]["similarity"]["semantic_peer"] <= 1


def test_load_yaml_config_rejects_non_mapping(tmp_path):
    path = tmp_path / "invalid.yaml"
    path.write_text("- item\n", encoding="utf-8")

    with pytest.raises(ValueError, match="root must be a mapping"):
        load_yaml_config(path)


def test_load_yaml_config_reports_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError, match="Configuration file not found"):
        load_yaml_config(tmp_path / "missing.yaml")
