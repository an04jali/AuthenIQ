
from pathlib import Path
from typing import Any


class TranscriptionError(Exception):
    """Raised when audio transcription fails."""


class AudioTranscriber:
    """
    Transcribe audio using Faster-Whisper.

    The model is loaded lazily so importing this module does not
    immediately download or initialize a speech recognition model.
    """

    def __init__(
        self,
        model_size: str = "base",
        device: str = "cpu",
        compute_type: str = "int8",
        model: Any = None,
    ):
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self._model = model

    def _load_model(self):
        if self._model is None:
            try:
                from faster_whisper import WhisperModel

                self._model = WhisperModel(
                    self.model_size,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            except Exception as exc:
                raise TranscriptionError(
                    f"Unable to load Whisper model: {exc}"
                ) from exc

        return self._model

    def transcribe(self, audio_path: str | Path) -> list[dict]:
        """
        Transcribe an audio file.

        Returns:
            A list of dictionaries containing:
            - text
            - start
            - end
            - language
            - confidence
        """
        path = Path(audio_path)

        if not path.exists():
            raise TranscriptionError(f"Audio file not found: {path}")

        if not path.is_file():
            raise TranscriptionError(f"Audio path is not a file: {path}")

        model = self._load_model()

        try:
            segments, info = model.transcribe(
                str(path),
                beam_size=5,
                vad_filter=True,
            )

            results = []

            for segment in segments:
                text = segment.text.strip()

                if not text:
                    continue

                start = float(segment.start)
                end = float(segment.end)

                if start < 0 or end < start:
                    continue

                results.append(
                    {
                        "text": text,
                        "start": start,
                        "end": end,
                        "language": getattr(info, "language", None),
                        "confidence": float(
                            getattr(segment, "avg_logprob", 0.0)
                        ),
                    }
                )

            if not results:
                raise TranscriptionError(
                    "No speech could be transcribed from the audio."
                )

            return results

        except TranscriptionError:
            raise
        except Exception as exc:
            raise TranscriptionError(
                f"Audio transcription failed: {exc}"
            ) from exc
