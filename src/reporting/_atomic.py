"""Shared atomic text writing and safe report filename helpers."""

from __future__ import annotations

import os
from pathlib import Path
import re
import tempfile


def safe_filename_component(value: str, fallback: str = "document") -> str:
    """Convert an identifier to a simple filename component."""
    component = re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("._-")
    return component or fallback


def atomic_write_text(path: Path, content: str, *, overwrite: bool = True) -> Path:
    """Write UTF-8 text atomically in the destination directory.

    When overwrite is false, a hard link publishes the complete temporary file
    only if the destination does not already exist. This avoids clobbering an
    unrelated report with a colliding name.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.stem}-", suffix=".tmp", dir=path.parent
    )
    temp_path = Path(temp_name)
    try:
        with os.fdopen(temp_fd, "w", encoding="utf-8", newline="\n") as stream:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        if overwrite:
            os.replace(temp_path, path)
        elif os.name == "nt":
            # Windows os.rename fails atomically when the target already exists.
            os.rename(temp_path, path)
        else:
            os.link(temp_path, path)
            temp_path.unlink()
        return path
    finally:
        if temp_path.exists():
            temp_path.unlink()
