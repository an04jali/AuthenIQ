
import pytest
from types import SimpleNamespace

from src.ingestion.audio_transcriber import (
    AudioTranscriber,
    TranscriptionError,
)


class FakeWhisperModel:
    def transcribe(self, audio_path, **kwargs):
        segments = [
            SimpleNamespace(
                text=" AuthenIQ detects plagiarism.",
                start=0.5,
                end=2.4,
                avg_logprob=-0.2,
            ),
            SimpleNamespace(
                text=" It compares document content.",
                start=2.5,
                end=4.1,
                avg_logprob=-0.3,
            ),
        ]

        info = SimpleNamespace(language="en")
        return iter(segments), info


def test_successful_transcription(tmp_path):
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"fake audio")

    transcriber = AudioTranscriber(model=FakeWhisperModel())
    result = transcriber.transcribe(audio)

    assert len(result) == 2
    assert result[0]["text"] == "AuthenIQ detects plagiarism."
    assert result[0]["start"] == 0.5
    assert result[0]["end"] == 2.4


def test_timestamp_and_language_preserved(tmp_path):
    audio = tmp_path / "sample.wav"
    audio.write_bytes(b"fake audio")

    transcriber = AudioTranscriber(model=FakeWhisperModel())
    result = transcriber.transcribe(audio)

    assert result[1]["start"] == 2.5
    assert result[1]["end"] == 4.1
    assert result[1]["language"] == "en"


def test_missing_audio_raises_error(tmp_path):
    transcriber = AudioTranscriber(model=FakeWhisperModel())

    with pytest.raises(TranscriptionError, match="Audio file not found"):
        transcriber.transcribe(tmp_path / "missing.wav")


def test_empty_transcription_raises_error(tmp_path):
    audio = tmp_path / "silent.wav"
    audio.write_bytes(b"fake audio")

    class EmptyModel:
        def transcribe(self, audio_path, **kwargs):
            return iter([]), SimpleNamespace(language="en")

    transcriber = AudioTranscriber(model=EmptyModel())

    with pytest.raises(TranscriptionError, match="No speech"):
        transcriber.transcribe(audio)


def test_invalid_timestamps_are_skipped(tmp_path):
    audio = tmp_path / "invalid.wav"
    audio.write_bytes(b"fake audio")

    class InvalidModel:
        def transcribe(self, audio_path, **kwargs):
            segments = [
                SimpleNamespace(
                    text="Invalid segment",
                    start=5.0,
                    end=3.0,
                    avg_logprob=-0.5,
                ),
                SimpleNamespace(
                    text="Valid segment",
                    start=1.0,
                    end=2.0,
                    avg_logprob=-0.2,
                ),
            ]
            return iter(segments), SimpleNamespace(language="en")

    transcriber = AudioTranscriber(model=InvalidModel())
    result = transcriber.transcribe(audio)

    assert len(result) == 1
    assert result[0]["text"] == "Valid segment"
