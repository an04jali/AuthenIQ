
import json
import subprocess

import pytest

from src.ingestion.video_extractor import (
    VideoExtractor,
    VideoExtractionError,
)


class FakeTranscriber:
    def transcribe(self, audio_path):
        assert audio_path.exists()

        return [
            {
                "text": "AuthenIQ detects plagiarism.",
                "start": 0.5,
                "end": 2.5,
                "language": "en",
                "confidence": -0.2,
            },
            {
                "text": "It compares document content.",
                "start": 2.6,
                "end": 5.0,
                "language": "en",
                "confidence": -0.3,
            },
        ]


@pytest.fixture
def video_file(tmp_path):
    path = tmp_path / "sample.mp4"
    path.write_bytes(b"fake video content")
    return path


@pytest.fixture
def extractor():
    return VideoExtractor(
        transcriber=FakeTranscriber(),
        ffmpeg_path="ffmpeg",
        ffprobe_path="ffprobe",
    )


def probe_result(has_audio=True):
    streams = [
        {
            "codec_type": "video",
            "codec_name": "h264",
            "width": 1920,
            "height": 1080,
        }
    ]

    if has_audio:
        streams.append({
            "codec_type": "audio",
            "codec_name": "aac",
        })

    return {
        "streams": streams,
        "format": {"duration": "12.5"},
    }


def fake_run(command, **kwargs):
    if command[0] == "ffprobe":
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps(probe_result()),
            stderr="",
        )

    output_path = command[-1]

    with open(output_path, "wb") as audio:
        audio.write(b"fake wav audio")

    return subprocess.CompletedProcess(
        command, 0, stdout="", stderr=""
    )


def test_video_extraction_success(video_file, extractor, monkeypatch):
    monkeypatch.setattr(
        "src.ingestion.video_extractor.subprocess.run",
        fake_run,
    )

    result = extractor.extract(video_file)

    assert result.extraction_success is True
    assert result.file_type.value == "mp4"
    assert len(result.segments) == 2
    assert "AuthenIQ detects plagiarism." in result.extracted_text


def test_video_metadata_preserved(video_file, extractor, monkeypatch):
    monkeypatch.setattr(
        "src.ingestion.video_extractor.subprocess.run",
        fake_run,
    )

    result = extractor.extract(video_file)

    assert result.metadata["duration_seconds"] == 12.5
    assert result.metadata["video_codec"] == "h264"
    assert result.metadata["audio_codec"] == "aac"
    assert result.metadata["width"] == 1920
    assert result.metadata["height"] == 1080


def test_video_timestamps_preserved(video_file, extractor, monkeypatch):
    monkeypatch.setattr(
        "src.ingestion.video_extractor.subprocess.run",
        fake_run,
    )

    result = extractor.extract(video_file)

    first_location = result.segments[0].location

    assert first_location.start_seconds == 0.5
    assert first_location.end_seconds == 2.5


def test_transcript_end_timestamp_is_clamped_to_media_duration(
    video_file, extractor, monkeypatch
):
    monkeypatch.setattr(
        "src.ingestion.video_extractor.subprocess.run",
        fake_run,
    )

    class OutOfBoundsTranscriber:
        def transcribe(self, audio_path):
            return [{
                "text": "Last words.",
                "start": 10.0,
                "end": 20.0,
                "language": "en",
                "confidence": -0.2,
            }]

    extractor.transcriber = OutOfBoundsTranscriber()
    result = extractor.extract(video_file)

    assert result.segments[0].location.start_seconds == 10.0
    assert result.segments[0].location.end_seconds == 12.5
    assert result.metadata["timestamp_clamped_segment_count"] == 1


def test_missing_video_raises_error(tmp_path, extractor):
    with pytest.raises(VideoExtractionError, match="not found"):
        extractor.extract(tmp_path / "missing.mp4")


def test_unsupported_video_type(tmp_path, extractor):
    path = tmp_path / "sample.avi"
    path.write_bytes(b"fake video")

    with pytest.raises(VideoExtractionError, match="Unsupported"):
        extractor.extract(path)


def test_video_without_audio_raises_error(
    video_file, extractor, monkeypatch
):
    def no_audio_probe(command, **kwargs):
        return subprocess.CompletedProcess(
            command,
            0,
            stdout=json.dumps(probe_result(has_audio=False)),
            stderr="",
        )

    monkeypatch.setattr(
        "src.ingestion.video_extractor.subprocess.run",
        no_audio_probe,
    )

    with pytest.raises(VideoExtractionError, match="audio stream"):
        extractor.extract(video_file)


def test_corrupted_video_raises_error(
    video_file, extractor, monkeypatch
):
    def failed_probe(command, **kwargs):
        raise subprocess.CalledProcessError(
            1, command, stderr="Invalid video"
        )

    monkeypatch.setattr(
        "src.ingestion.video_extractor.subprocess.run",
        failed_probe,
    )

    with pytest.raises(VideoExtractionError, match="metadata"):
        extractor.extract(video_file)


def test_empty_transcript_raises_error(
    video_file, extractor, monkeypatch
):
    monkeypatch.setattr(
        "src.ingestion.video_extractor.subprocess.run",
        fake_run,
    )

    class EmptyTranscriber:
        def transcribe(self, audio_path):
            return []

    extractor.transcriber = EmptyTranscriber()

    with pytest.raises(VideoExtractionError, match="No speech"):
        extractor.extract(video_file)
