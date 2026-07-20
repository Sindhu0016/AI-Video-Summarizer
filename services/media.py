"""Video validation, temporary storage, and FFmpeg audio extraction."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional, Set, Tuple

SUPPORTED_EXTENSIONS: Set[str] = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}


class MediaError(RuntimeError):
    """Raised when media validation or extraction fails."""


def _candidate_ffmpeg_paths() -> List[Path]:
    """Known install locations used when PATH is stale (common after winget install)."""
    local = os.environ.get("LOCALAPPDATA", "")
    candidates: List[Path] = []
    if local:
        packages = Path(local) / "Microsoft" / "WinGet" / "Packages"
        if packages.is_dir():
            for pkg in packages.glob("Gyan.FFmpeg*"):
                candidates.extend(pkg.glob("ffmpeg-*/bin/ffmpeg.exe"))
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    candidates.append(Path(program_files) / "ffmpeg" / "bin" / "ffmpeg.exe")
    candidates.append(Path(r"C:\ffmpeg\bin\ffmpeg.exe"))
    return candidates


def _resolve_ffmpeg_fallback() -> Optional[str]:
    for candidate in _candidate_ffmpeg_paths():
        if candidate.is_file():
            return str(candidate)

    # Last resort: bundled ffmpeg from the optional imageio-ffmpeg package.
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return None


def ensure_ffmpeg() -> str:
    """Return the FFmpeg executable path or raise a clear error."""
    path = shutil.which("ffmpeg")
    if path:
        return path

    fallback = _resolve_ffmpeg_fallback()
    if fallback:
        # Make subsequent which()/child processes more likely to find ffmpeg.
        bin_dir = str(Path(fallback).parent)
        current = os.environ.get("PATH", "")
        if bin_dir.lower() not in current.lower():
            os.environ["PATH"] = bin_dir + os.pathsep + current
        return fallback

    raise MediaError(
        "FFmpeg was not found on PATH. Install FFmpeg and restart your terminal. "
        "On Windows you can use: winget install Gyan.FFmpeg --source winget"
    )


def validate_video_filename(filename: str) -> str:
    """Validate and normalize an uploaded video filename."""
    if not filename or not filename.strip():
        raise MediaError("No video filename provided.")
    name = Path(filename).name
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise MediaError(f"Unsupported video type '{suffix}'. Supported: {supported}")
    return name


@contextmanager
def temporary_workspace() -> Iterator[Path]:
    """Create a unique temporary directory and clean it up afterward."""
    root = Path(tempfile.gettempdir()) / "ai-video-summarizer" / uuid.uuid4().hex
    root.mkdir(parents=True, exist_ok=False)
    try:
        yield root
    finally:
        shutil.rmtree(root, ignore_errors=True)


def save_upload(workspace: Path, filename: str, data: bytes) -> Path:
    """Persist uploaded bytes into the workspace."""
    safe_name = validate_video_filename(filename)
    video_path = workspace / safe_name
    video_path.write_bytes(data)
    if video_path.stat().st_size == 0:
        raise MediaError("Uploaded video file is empty.")
    return video_path


def extract_audio(video_path: Path, workspace: Path) -> Path:
    """Extract mono 16 kHz WAV audio with FFmpeg."""
    ffmpeg = ensure_ffmpeg()
    if not video_path.exists():
        raise MediaError(f"Video file not found: {video_path}")

    audio_path = workspace / f"{video_path.stem}_{uuid.uuid4().hex[:8]}.wav"
    command = [
        ffmpeg,
        "-y",
        "-i",
        str(video_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-c:a",
        "pcm_s16le",
        str(audio_path),
    ]

    try:
        completed = subprocess.run(
            command,
            check=False,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired as exc:
        raise MediaError("Audio extraction timed out after 10 minutes.") from exc
    except OSError as exc:
        raise MediaError(f"Failed to start FFmpeg: {exc}") from exc

    if completed.returncode != 0 or not audio_path.exists():
        detail = (completed.stderr or completed.stdout or "unknown FFmpeg error").strip()
        raise MediaError(f"FFmpeg audio extraction failed: {detail[:500]}")

    return audio_path


def wav_duration_seconds(audio_path: Path) -> float:
    """Compute duration of an extracted WAV file (mono 16 kHz 16-bit PCM)."""
    if not audio_path.exists():
        return 0.0
    payload_bytes = max(0, audio_path.stat().st_size - 44)  # minus standard WAV header
    return payload_bytes / (16000 * 2)


def prepare_audio_from_upload(filename: str, data: bytes) -> Tuple[Path, Path, Path]:
    """
    Convenience helper used by callers that manage cleanup themselves.

    Returns (workspace, video_path, audio_path). Prefer temporary_workspace()
    in application code so cleanup is automatic.
    """
    workspace = Path(tempfile.gettempdir()) / "ai-video-summarizer" / uuid.uuid4().hex
    workspace.mkdir(parents=True, exist_ok=False)
    video_path = save_upload(workspace, filename, data)
    audio_path = extract_audio(video_path, workspace)
    return workspace, video_path, audio_path
