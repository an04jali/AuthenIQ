"""Loading and validating AuthenIQ YAML configuration files."""

from pathlib import Path
from typing import Any

import yaml


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SETTINGS_PATH = PROJECT_ROOT / "config" / "settings.yaml"
DEFAULT_THRESHOLDS_PATH = PROJECT_ROOT / "config" / "thresholds.yaml"


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML mapping from *path*, with clear errors for bad config."""
    config_path = Path(path)
    if not config_path.is_file():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    try:
        with config_path.open("r", encoding="utf-8") as config_file:
            loaded = yaml.safe_load(config_file)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML in '{config_path}': {exc}") from exc

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ValueError(f"Configuration root must be a mapping: {config_path}")
    return loaded


def load_project_config(
    settings_path: str | Path = DEFAULT_SETTINGS_PATH,
    thresholds_path: str | Path = DEFAULT_THRESHOLDS_PATH,
) -> dict[str, dict[str, Any]]:
    """Load settings and thresholds together using the project defaults."""
    return {
        "settings": load_yaml_config(settings_path),
        "thresholds": load_yaml_config(thresholds_path),
    }
