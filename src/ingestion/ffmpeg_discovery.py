"""Discover FFmpeg tools consistently on Windows and POSIX systems."""

from __future__ import annotations

import os
from pathlib import Path
import shutil


def _executable_filename(tool: str) -> str:
    """Return the native executable filename for the current platform."""
    return f"{tool}.exe" if os.name == "nt" else tool


def discover_ffmpeg_tools(
    ffmpeg_path: str | None = None,
    ffprobe_path: str | None = None,
) -> tuple[str | None, str | None]:
    """Resolve explicit paths, environment overrides, PATH, and common Windows installs.

    Explicit arguments are preserved as supplied so callers can inject mocked
    executable names in tests. Missing tools are returned as ``None``; callers
    may use PyAV as an in-process libav fallback.
    """
    if ffmpeg_path:
        resolved_ffmpeg = ffmpeg_path
    else:
        resolved_ffmpeg = (
            os.environ.get("AUTHENIQ_FFMPEG_PATH")
            or shutil.which("ffmpeg")
        )
    if ffprobe_path:
        resolved_ffprobe = ffprobe_path
    else:
        resolved_ffprobe = (
            os.environ.get("AUTHENIQ_FFPROBE_PATH")
            or shutil.which("ffprobe")
        )

    candidate_dirs: list[Path] = []
    configured_dir = os.environ.get("AUTHENIQ_FFMPEG_DIR")
    if configured_dir:
        candidate_dirs.append(Path(configured_dir).expanduser())
    if resolved_ffmpeg and Path(resolved_ffmpeg).parent != Path("."):
        candidate_dirs.append(Path(resolved_ffmpeg).expanduser().parent)
    if os.name == "nt":
        program_files = [os.environ.get("ProgramFiles"), os.environ.get("ProgramFiles(x86)")]
        candidate_dirs.extend(
            Path(base) / "FFmpeg" / "bin"
            for base in program_files
            if base
        )
        candidate_dirs.extend(
            [
                Path(os.environ.get("SystemDrive", "C:")) / "ffmpeg" / "bin",
                Path(os.environ.get("ProgramData", r"C:\ProgramData")) / "chocolatey" / "bin",
            ]
        )
        local_app_data = os.environ.get("LOCALAPPDATA")
        if local_app_data:
            candidate_dirs.append(Path(local_app_data) / "Microsoft" / "WinGet" / "Links")

    for directory in candidate_dirs:
        if resolved_ffmpeg is None:
            candidate = directory / _executable_filename("ffmpeg")
            if candidate.is_file():
                resolved_ffmpeg = str(candidate)
        if resolved_ffprobe is None:
            candidate = directory / _executable_filename("ffprobe")
            if candidate.is_file():
                resolved_ffprobe = str(candidate)
    return resolved_ffmpeg, resolved_ffprobe
