
import json
import shutil
import subprocess
import tempfile
import wave

from pathlib import Path
from typing import Any

import av

from src.core.schemas import (
    ExtractedDocument,
    ExtractedSegment,
    FileType,
    SourceLocation,
    SourceType,
)
from src.ingestion.audio_transcriber import (
    AudioTranscriber,
    TranscriptionError,
)
from src.ingestion.ffmpeg_discovery import discover_ffmpeg_tools


class VideoExtractionError(Exception):
    """Raised when video extraction or processing fails."""


class VideoExtractor:
    """
    Extract audio and timestamped speech from MP4 videos.

    FFprobe/FFmpeg executables are preferred when available. PyAV's bundled
    libav libraries provide an in-process fallback when CLI tools are absent.
    Faster-Whisper generates timestamped transcript segments.
    """

    def __init__(
        self,
        transcriber: Any = None,
        ffmpeg_path: str | None = None,
        ffprobe_path: str | None = None,
        timeout: int = 1800,
    ):
        self.ffmpeg_path, self.ffprobe_path = discover_ffmpeg_tools(
            ffmpeg_path, ffprobe_path
        )
        self.transcriber = transcriber or AudioTranscriber()
        self.timeout = timeout

        self.media_backend = (
            "ffmpeg-cli"
            if self.ffmpeg_path and self.ffprobe_path
            else "pyav-libav-fallback"
        )

    def _probe_video(self, path: Path) -> dict:
        """Read video metadata and inspect its streams."""

        if not self.ffprobe_path:
            try:
                with av.open(str(path)) as container:
                    streams = [
                        {
                            "codec_type": stream.type,
                            "codec_name": stream.codec_context.name,
                            "width": stream.width if stream.type == "video" else None,
                            "height": stream.height if stream.type == "video" else None,
                        }
                        for stream in container.streams
                    ]
                    duration = (
                        float(container.duration / av.time_base)
                        if container.duration is not None
                        else 0.0
                    )
            except Exception as exc:
                raise VideoExtractionError(
                    f"Unable to read video metadata with PyAV: {exc}"
                ) from exc
            video_streams = [stream for stream in streams if stream["codec_type"] == "video"]
            audio_streams = [stream for stream in streams if stream["codec_type"] == "audio"]
            if not video_streams:
                raise VideoExtractionError("The file does not contain a valid video stream.")
            if duration <= 0:
                raise VideoExtractionError("Invalid or unavailable video duration.")
            return {
                "duration_seconds": duration,
                "video_stream": video_streams[0],
                "audio_stream": audio_streams[0] if audio_streams else None,
                "has_audio": bool(audio_streams),
            }

        command = [
            self.ffprobe_path,
            "-v", "error",
            "-show_entries",
            "format=duration:stream=codec_type,codec_name,width,height",
            "-of", "json",
            str(path),
        ]

        try:
            result = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=True,
                timeout=60,
            )

            metadata = json.loads(result.stdout)

        except subprocess.TimeoutExpired as exc:
            raise VideoExtractionError(
                "Video metadata extraction timed out."
            ) from exc
        except (subprocess.CalledProcessError, json.JSONDecodeError) as exc:
            raise VideoExtractionError(
                f"Unable to read video metadata: {exc}"
            ) from exc
        except OSError as exc:
            raise VideoExtractionError(
                f"Unable to start FFprobe executable '{self.ffprobe_path}': {exc}"
            ) from exc

        streams = metadata.get("streams", [])

        video_streams = [
            stream for stream in streams
            if stream.get("codec_type") == "video"
        ]

        audio_streams = [
            stream for stream in streams
            if stream.get("codec_type") == "audio"
        ]

        if not video_streams:
            raise VideoExtractionError(
                "The file does not contain a valid video stream."
            )

        duration = float(
            metadata.get("format", {}).get("duration", 0)
        )

        if duration <= 0:
            raise VideoExtractionError(
                "Invalid or unavailable video duration."
            )

        return {
            "duration_seconds": duration,
            "video_stream": video_streams[0],
            "audio_stream": audio_streams[0] if audio_streams else None,
            "has_audio": bool(audio_streams),
        }

    def _extract_audio(self, video_path: Path, audio_path: Path):
        """Extract mono 16 kHz WAV audio from the video."""

        if not self.ffmpeg_path:
            try:
                with av.open(str(video_path)) as container:
                    audio_streams = [
                        stream for stream in container.streams if stream.type == "audio"
                    ]
                    if not audio_streams:
                        raise VideoExtractionError(
                            "The video does not contain an audio stream."
                        )
                    resampler = av.AudioResampler(
                        format="s16", layout="mono", rate=16000
                    )
                    with wave.open(str(audio_path), "wb") as output:
                        output.setnchannels(1)
                        output.setsampwidth(2)
                        output.setframerate(16000)
                        for packet in container.demux(audio_streams[0]):
                            for frame in packet.decode():
                                for sample_frame in resampler.resample(frame):
                                    output.writeframesraw(
                                        sample_frame.to_ndarray().astype("<i2", copy=False).tobytes()
                                    )
                        for sample_frame in resampler.resample(None):
                            output.writeframesraw(
                                sample_frame.to_ndarray().astype("<i2", copy=False).tobytes()
                            )
            except VideoExtractionError:
                raise
            except Exception as exc:
                raise VideoExtractionError(
                    f"PyAV audio extraction failed: {exc}"
                ) from exc
            if not audio_path.exists() or audio_path.stat().st_size == 0:
                raise VideoExtractionError("PyAV did not produce a valid audio file.")
            return

        command = [
            self.ffmpeg_path,
            "-y",
            "-i", str(video_path),
            "-vn",
            "-map", "0:a:0",
            "-ac", "1",
            "-ar", "16000",
            "-c:a", "pcm_s16le",
            str(audio_path),
        ]

        try:
            subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=True,
                timeout=self.timeout,
            )

        except subprocess.TimeoutExpired as exc:
            raise VideoExtractionError(
                "Audio extraction timed out."
            ) from exc
        except subprocess.CalledProcessError as exc:
            error_detail = (exc.stderr or "").strip()

            raise VideoExtractionError(
                f"FFmpeg audio extraction failed: {error_detail}"
            ) from exc
        except OSError as exc:
            raise VideoExtractionError(
                f"Unable to start FFmpeg executable '{self.ffmpeg_path}': {exc}"
            ) from exc

        if not audio_path.exists() or audio_path.stat().st_size == 0:
            raise VideoExtractionError(
                "FFmpeg did not produce a valid audio file."
            )

    def extract(self, file_path: str | Path) -> ExtractedDocument:
        """Extract transcript segments and timestamps from an MP4."""

        path = Path(file_path)

        if not path.exists():
            raise VideoExtractionError(f"Video file not found: {path}")

        if not path.is_file():
            raise VideoExtractionError(f"Path is not a file: {path}")

        if path.suffix.lower() != ".mp4":
            raise VideoExtractionError(
                "Unsupported file type. Expected .mp4"
            )

        video_metadata = self._probe_video(path)

        if not video_metadata["has_audio"]:
            raise VideoExtractionError(
                "The video does not contain an audio stream."
            )

        # Temporary audio is automatically removed after processing.
        try:
            with tempfile.TemporaryDirectory(prefix="autheniq_") as temp_dir:
                audio_path = Path(temp_dir) / "extracted_audio.wav"

                self._extract_audio(path, audio_path)

                transcript = self.transcriber.transcribe(audio_path)

        except TranscriptionError as exc:
            raise VideoExtractionError(
                f"Video transcription failed: {exc}"
            ) from exc

        if not transcript:
            raise VideoExtractionError(
                "No speech could be extracted from the video."
            )

        segments = []
        clamped_segment_count = 0
        duration_seconds = float(video_metadata["duration_seconds"])

        for index, item in enumerate(transcript):
            text = item["text"].strip()

            if not text:
                continue

            start = float(item["start"])
            end = float(item["end"])

            if start < 0 or end < start or start >= duration_seconds:
                continue
            if end > duration_seconds:
                # Whisper can return a final word timestamp beyond the decoded
                # media duration. Keep source evidence inside the actual clip.
                end = duration_seconds
                clamped_segment_count += 1

            segments.append(
                ExtractedSegment(
                    text=text,
                    location=SourceLocation(
                        source_type=SourceType.VIDEO_TIMESTAMP,
                        start_seconds=start,
                        end_seconds=end,
                    ),
                    metadata={
                        "segment_index": index,
                        "language": item.get("language"),
                        "confidence": item.get("confidence"),
                        "content_type": "transcript",
                    },
                )
            )

        if not segments:
            raise VideoExtractionError(
                "No valid timestamped transcript segments were produced."
            )

        extracted_text = "\n".join(
            segment.text for segment in segments
        )

        return ExtractedDocument(
            document_id=path.stem,
            file_name=path.name,
            file_type=FileType.MP4,
            file_path=str(path.resolve()),
            extracted_text=extracted_text,
            segments=segments,
            locations=[segment.location for segment in segments],
            metadata={
                "duration_seconds": duration_seconds,
                "video_codec": video_metadata["video_stream"].get("codec_name"),
                "audio_codec": video_metadata["audio_stream"].get("codec_name"),
                "width": video_metadata["video_stream"].get("width"),
                "height": video_metadata["video_stream"].get("height"),
                "transcription_language": segments[0].metadata.get("language"),
                "transcript_segment_count": len(segments),
                "timestamp_clamped_segment_count": clamped_segment_count,
                "audio_sample_rate": 16000,
                "audio_channels": 1,
                "media_backend": self.media_backend,
            },
            extraction_success=True,
        )
