"""Local Whisper transcription with timestamped segments."""

from __future__ import annotations

from pathlib import Path
from typing import Any, List, Optional

from services.models import TranscriptSegment, TranscriptionResult

DEFAULT_WHISPER_MODEL = "base"


class TranscriptionError(RuntimeError):
    """Raised when speech-to-text fails."""


_whisper_model: Any = None
_loaded_model_name: Optional[str] = None


def load_whisper_model(model_name: str = DEFAULT_WHISPER_MODEL):
    """Load and cache a Whisper model in-process."""
    global _whisper_model, _loaded_model_name

    if _whisper_model is not None and _loaded_model_name == model_name:
        return _whisper_model

    try:
        import whisper
    except ImportError as exc:
        raise TranscriptionError(
            "openai-whisper is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        _whisper_model = whisper.load_model(model_name)
        _loaded_model_name = model_name
    except Exception as exc:  # noqa: BLE001 - surface Whisper/torch load errors clearly
        raise TranscriptionError(f"Failed to load Whisper model '{model_name}': {exc}") from exc

    return _whisper_model


def _segments_from_result(raw_segments: List[dict]) -> List[TranscriptSegment]:
    segments: List[TranscriptSegment] = []
    for item in raw_segments or []:
        text = (item.get("text") or "").strip()
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                start=float(item.get("start") or 0.0),
                end=float(item.get("end") or 0.0),
                text=text,
            )
        )
    return segments


def transcribe_audio(
    audio_path: Path,
    model_name: str = DEFAULT_WHISPER_MODEL,
    language: Optional[str] = None,
) -> TranscriptionResult:
    """Transcribe an audio file and return text plus timed segments."""
    if not audio_path.exists():
        raise TranscriptionError(f"Audio file not found: {audio_path}")

    model = load_whisper_model(model_name)

    options = {"verbose": False, "fp16": False, "task": "transcribe"}
    if language:
        options["language"] = language

    try:
        result = model.transcribe(str(audio_path), **options)
    except Exception as exc:  # noqa: BLE001
        raise TranscriptionError(f"Whisper transcription failed: {exc}") from exc

    text = (result.get("text") or "").strip()
    segments = _segments_from_result(result.get("segments") or [])
    duration = segments[-1].end if segments else 0.0

    if not text and not segments:
        raise TranscriptionError(
            "No speech detected in the audio. Try a clearer recording or a longer clip."
        )

    return TranscriptionResult(
        text=text or " ".join(seg.text for seg in segments),
        language=result.get("language"),
        segments=segments,
        duration=duration,
        transcript_source="whisper",
    )
