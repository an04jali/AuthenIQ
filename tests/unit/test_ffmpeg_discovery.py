import os
from pathlib import Path

from src.ingestion.ffmpeg_discovery import discover_ffmpeg_tools


def test_explicit_tools_are_preserved_for_injected_or_mocked_executables():
    assert discover_ffmpeg_tools("custom-ffmpeg", "custom-ffprobe") == (
        "custom-ffmpeg",
        "custom-ffprobe",
    )


def test_environment_paths_are_discovered(monkeypatch, tmp_path):
    ffmpeg = tmp_path / "ffmpeg.exe"
    ffprobe = tmp_path / "ffprobe.exe"
    ffmpeg.write_bytes(b"test")
    ffprobe.write_bytes(b"test")
    monkeypatch.setenv("AUTHENIQ_FFMPEG_PATH", str(ffmpeg))
    monkeypatch.setenv("AUTHENIQ_FFPROBE_PATH", str(ffprobe))
    monkeypatch.setattr("src.ingestion.ffmpeg_discovery.shutil.which", lambda _: None)

    assert discover_ffmpeg_tools() == (str(ffmpeg), str(ffprobe))


def test_configured_directory_finds_both_tools(monkeypatch, tmp_path):
    suffix = ".exe" if os.name == "nt" else ""
    ffmpeg = tmp_path / f"ffmpeg{suffix}"
    ffprobe = tmp_path / f"ffprobe{suffix}"
    ffmpeg.touch()
    ffprobe.touch()
    monkeypatch.setenv("AUTHENIQ_FFMPEG_DIR", str(tmp_path))
    monkeypatch.delenv("AUTHENIQ_FFMPEG_PATH", raising=False)
    monkeypatch.delenv("AUTHENIQ_FFPROBE_PATH", raising=False)
    monkeypatch.setattr("src.ingestion.ffmpeg_discovery.shutil.which", lambda _: None)

    found_ffmpeg, found_ffprobe = discover_ffmpeg_tools()
    assert Path(found_ffmpeg) == ffmpeg
    assert Path(found_ffprobe) == ffprobe


def test_absent_cli_tools_are_returned_as_none(monkeypatch):
    monkeypatch.delenv("AUTHENIQ_FFMPEG_DIR", raising=False)
    monkeypatch.delenv("AUTHENIQ_FFMPEG_PATH", raising=False)
    monkeypatch.delenv("AUTHENIQ_FFPROBE_PATH", raising=False)
    monkeypatch.setattr("src.ingestion.ffmpeg_discovery.shutil.which", lambda _: None)

    assert discover_ffmpeg_tools() == (None, None)
