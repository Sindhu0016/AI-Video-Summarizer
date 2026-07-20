"""YouTube URL validation, caption fetching, and audio download helpers."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
from urllib.parse import parse_qs, urlparse

from services.models import TranscriptSegment, TranscriptionResult

YOUTUBE_HOSTS = {
    "youtube.com",
    "www.youtube.com",
    "m.youtube.com",
    "music.youtube.com",
    "youtu.be",
    "www.youtu.be",
}


class YouTubeError(RuntimeError):
    """Raised when YouTube URL handling fails."""


@dataclass
class YouTubeVideoInfo:
    """Metadata for a resolved YouTube video."""

    url: str
    video_id: str
    title: str
    duration: float
    webpage_url: str


def is_youtube_url(value: str) -> bool:
    """Return True when the string looks like a supported YouTube URL."""
    text = (value or "").strip()
    if not text:
        return False
    if not text.startswith(("http://", "https://")):
        text = "https://" + text
    try:
        parsed = urlparse(text)
    except ValueError:
        return False
    host = (parsed.netloc or "").lower().removeprefix("www.")
    allowed = {"youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be"}
    if host not in allowed:
        return False
    if host == "youtu.be":
        return bool(parsed.path.strip("/"))
    path = parsed.path.lower()
    return any(
        marker in path for marker in ("/watch", "/shorts/", "/embed/", "/live/")
    ) or "v=" in (parsed.query or "")


def normalize_youtube_url(value: str) -> str:
    """Validate and normalize a YouTube URL; raise on unsupported input."""
    text = (value or "").strip()
    if not text:
        raise YouTubeError("YouTube URL is empty.")
    if not text.startswith(("http://", "https://")):
        text = "https://" + text
    if not is_youtube_url(text):
        raise YouTubeError(
            f"Unsupported URL (YouTube only): {value!r}. "
            "Use youtube.com or youtu.be links."
        )
    return text


def parse_youtube_urls(text: str) -> List[str]:
    """Split a multiline text area into unique validated YouTube URLs."""
    urls: List[str] = []
    seen_ids = set()
    seen_urls = set()
    for line in (text or "").splitlines():
        candidate = line.strip()
        if not candidate or candidate.startswith("#"):
            continue
        normalized = normalize_youtube_url(candidate)
        video_id = extract_video_id(normalized)
        if video_id:
            if video_id in seen_ids:
                continue
            seen_ids.add(video_id)
        elif normalized in seen_urls:
            continue
        seen_urls.add(normalized)
        urls.append(normalized)
    return urls


def extract_video_id(url: str) -> Optional[str]:
    """Best-effort extract of the 11-character YouTube video id."""
    parsed = urlparse(url)
    host = (parsed.netloc or "").lower().removeprefix("www.")
    if host == "youtu.be":
        return parsed.path.strip("/").split("/")[0] or None
    query = parse_qs(parsed.query or "")
    if "v" in query and query["v"]:
        return query["v"][0]
    for prefix in ("/shorts/", "/embed/", "/live/"):
        if prefix in parsed.path:
            return parsed.path.split(prefix, 1)[1].split("/", 1)[0] or None
    return None


def _map_ytdlp_error(exc: Exception) -> YouTubeError:
    message = str(exc)
    lowered = message.lower()
    if "private video" in lowered:
        return YouTubeError("This YouTube video is private and cannot be summarized.")
    if "sign in" in lowered or "age" in lowered or "confirm your age" in lowered:
        return YouTubeError(
            "This YouTube video is age-restricted or requires sign-in and cannot be summarized."
        )
    if "not available in your country" in lowered or "blocked" in lowered:
        return YouTubeError("This YouTube video is unavailable or blocked in your region.")
    if "video unavailable" in lowered or "does not exist" in lowered:
        return YouTubeError("This YouTube video is unavailable.")
    return YouTubeError(f"YouTube processing failed: {message}")


def _ytdlp_base_opts() -> Dict[str, Any]:
    return {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "skip_download": True,
    }


def fetch_youtube_info(url: str) -> YouTubeVideoInfo:
    """Fetch title/duration metadata without downloading media."""
    normalized = normalize_youtube_url(url)
    try:
        import yt_dlp
    except ImportError as exc:
        raise YouTubeError(
            "yt-dlp is not installed. Run: pip install -r requirements.txt"
        ) from exc

    opts = _ytdlp_base_opts()
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(normalized, download=False)
    except YouTubeError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise _map_ytdlp_error(exc) from exc

    if not info:
        raise YouTubeError("Could not load YouTube video metadata.")

    video_id = info.get("id") or extract_video_id(normalized) or "unknown"
    title = (info.get("title") or f"YouTube {video_id}").strip()
    duration = float(info.get("duration") or 0.0)
    webpage_url = info.get("webpage_url") or normalized
    return YouTubeVideoInfo(
        url=normalized,
        video_id=str(video_id),
        title=title,
        duration=duration,
        webpage_url=webpage_url,
    )


def _caption_language_priority(requested: Optional[str] = None) -> List[str]:
    preferred: List[str] = []
    if requested:
        preferred.append(requested.lower())
    preferred.extend(["en", "en-US", "en-GB", "a.en"])
    # Deduplicate while preserving order.
    seen = set()
    ordered: List[str] = []
    for code in preferred:
        if code not in seen:
            seen.add(code)
            ordered.append(code)
    return ordered


def _pick_caption_track(
    info: Dict[str, Any],
    requested_language: Optional[str] = None,
) -> Optional[Tuple[str, Dict[str, Any], bool]]:
    """
    Choose a caption track.

    Preference: manual English, auto English, then requested language, then any track.
    Returns (language_code, track_dict, is_auto).
    """
    manuals = info.get("subtitles") or {}
    autos = info.get("automatic_captions") or {}

    for code in _caption_language_priority(requested_language):
        # Strip a. prefix for lookup in manuals
        lookup = code[2:] if code.startswith("a.") else code
        if lookup in manuals and manuals[lookup]:
            return lookup, manuals[lookup][0], False
        auto_key = code if code.startswith("a.") else code
        # yt-dlp stores auto captions under language codes like "en"
        if auto_key.startswith("a."):
            auto_key = auto_key[2:]
        if auto_key in autos and autos[auto_key]:
            return auto_key, autos[auto_key][0], True

    # Fall back to any manual caption, then any auto caption.
    for code, tracks in manuals.items():
        if tracks:
            return code, tracks[0], False
    for code, tracks in autos.items():
        if tracks:
            return code, tracks[0], True
    return None


def _vtt_timestamp_to_seconds(value: str) -> float:
    value = value.strip().replace(",", ".")
    parts = value.split(":")
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(hours) * 3600 + int(minutes) * 60 + float(seconds)
    if len(parts) == 2:
        minutes, seconds = parts
        return int(minutes) * 60 + float(seconds)
    return float(parts[0])


def parse_webvtt(content: str) -> List[TranscriptSegment]:
    """Parse WebVTT/SRT-like caption text into timed segments."""
    segments: List[TranscriptSegment] = []
    # Match cue timing lines in VTT or SRT.
    cue_re = re.compile(
        r"(?P<start>\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})"
        r"\s*-->\s*"
        r"(?P<end>\d{1,2}:\d{2}:\d{2}[.,]\d{1,3}|\d{1,2}:\d{2}[.,]\d{1,3})"
    )
    blocks = re.split(r"\n\s*\n", content.replace("\r\n", "\n"))
    for block in blocks:
        lines = [line.strip() for line in block.split("\n") if line.strip()]
        if not lines:
            continue
        timing_idx = None
        for idx, line in enumerate(lines):
            if "-->" in line:
                timing_idx = idx
                break
        if timing_idx is None:
            continue
        match = cue_re.search(lines[timing_idx])
        if not match:
            continue
        text_lines = lines[timing_idx + 1 :]
        # Drop common VTT metadata tags.
        cleaned = []
        for line in text_lines:
            line = re.sub(r"<[^>]+>", "", line)
            line = re.sub(r"&nbsp;", " ", line)
            line = line.strip()
            if line and not line.upper().startswith("NOTE"):
                cleaned.append(line)
        text = " ".join(cleaned).strip()
        if not text:
            continue
        segments.append(
            TranscriptSegment(
                start=_vtt_timestamp_to_seconds(match.group("start")),
                end=_vtt_timestamp_to_seconds(match.group("end")),
                text=text,
            )
        )
    return segments


def _download_caption_text(track: Dict[str, Any]) -> str:
    url = track.get("url")
    if not url:
        raise YouTubeError("Caption track is missing a download URL.")
    try:
        from urllib.request import Request, urlopen
    except ImportError as exc:  # pragma: no cover
        raise YouTubeError("urllib is unavailable.") from exc

    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    try:
        with urlopen(request, timeout=60) as response:
            raw = response.read()
    except Exception as exc:  # noqa: BLE001
        raise YouTubeError(f"Failed to download captions: {exc}") from exc
    for encoding in ("utf-8", "utf-8-sig", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="ignore")


def fetch_youtube_captions(
    url: str,
    requested_language: Optional[str] = None,
) -> Optional[TranscriptionResult]:
    """
    Fetch captions when available.

    Returns None when no usable captions exist (caller should fall back to Whisper).
    """
    normalized = normalize_youtube_url(url)
    try:
        import yt_dlp
    except ImportError as exc:
        raise YouTubeError(
            "yt-dlp is not installed. Run: pip install -r requirements.txt"
        ) from exc

    opts = _ytdlp_base_opts()
    opts["writesubtitles"] = True
    opts["writeautomaticsub"] = True
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(normalized, download=False)
    except Exception as exc:  # noqa: BLE001
        raise _map_ytdlp_error(exc) from exc

    if not info:
        return None

    picked = _pick_caption_track(info, requested_language=requested_language)
    if not picked:
        return None
    language, track, _is_auto = picked

    # Prefer json3 / srv3 / vtt formats when multiple are listed for a language.
    # When yt-dlp returns a single track dict from our picker, download it.
    # If the language has multiple formats, re-pick a preferred extension.
    manuals = info.get("subtitles") or {}
    autos = info.get("automatic_captions") or {}
    candidates: Sequence[Dict[str, Any]] = manuals.get(language) or autos.get(language) or [track]
    preferred_ext = ("vtt", "srt", "ttml", "srv3", "json3")
    selected = track
    for ext in preferred_ext:
        for candidate in candidates:
            if (candidate.get("ext") or "").lower() == ext:
                selected = candidate
                break
        else:
            continue
        break

    content = _download_caption_text(selected)
    ext = (selected.get("ext") or "").lower()
    if ext == "json3":
        segments = _parse_json3_captions(content)
    else:
        segments = parse_webvtt(content)

    if not segments:
        return None

    text = " ".join(seg.text for seg in segments).strip()
    duration = float(info.get("duration") or (segments[-1].end if segments else 0.0))
    return TranscriptionResult(
        text=text,
        language=language,
        segments=segments,
        duration=duration,
        transcript_source="captions",
    )


def _parse_json3_captions(content: str) -> List[TranscriptSegment]:
    import json

    try:
        payload = json.loads(content)
    except json.JSONDecodeError:
        return []
    events = payload.get("events") or []
    segments: List[TranscriptSegment] = []
    for event in events:
        segs = event.get("segs") or []
        text = "".join(part.get("utf8", "") for part in segs).replace("\n", " ").strip()
        if not text or text == "\n":
            continue
        start_ms = float(event.get("tStartMs") or 0.0)
        duration_ms = float(event.get("dDurationMs") or 0.0)
        start = start_ms / 1000.0
        end = (start_ms + duration_ms) / 1000.0 if duration_ms else start + 2.0
        segments.append(TranscriptSegment(start=start, end=end, text=text))
    return segments


def download_youtube_audio(url: str, workspace: Path) -> Tuple[Path, YouTubeVideoInfo]:
    """Download best audio-only stream into workspace; return path and metadata."""
    normalized = normalize_youtube_url(url)
    workspace.mkdir(parents=True, exist_ok=True)
    try:
        import yt_dlp
    except ImportError as exc:
        raise YouTubeError(
            "yt-dlp is not installed. Run: pip install -r requirements.txt"
        ) from exc

    outtmpl = str(workspace / "%(id)s.%(ext)s")
    opts: Dict[str, Any] = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": True,
        "noplaylist": True,
        "format": "bestaudio/best",
        "outtmpl": outtmpl,
    }

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(normalized, download=True)
    except Exception as exc:  # noqa: BLE001
        raise _map_ytdlp_error(exc) from exc

    if not info:
        raise YouTubeError("YouTube audio download returned no metadata.")

    video_id = str(info.get("id") or extract_video_id(normalized) or "youtube")
    title = (info.get("title") or f"YouTube {video_id}").strip()
    duration = float(info.get("duration") or 0.0)
    webpage_url = info.get("webpage_url") or normalized

    # Locate downloaded file (m4a preferred after postprocess).
    candidates = list(workspace.glob(f"{video_id}.*"))
    if not candidates:
        # Fallback: any newly created media file in workspace.
        candidates = [
            path
            for path in workspace.iterdir()
            if path.is_file() and path.suffix.lower() in {".m4a", ".webm", ".mp3", ".opus", ".wav", ".mp4"}
        ]
    if not candidates:
        raise YouTubeError("YouTube audio download finished but no media file was found.")

    # Prefer m4a / wav.
    preferred = sorted(
        candidates,
        key=lambda path: {".m4a": 0, ".wav": 1, ".mp3": 2}.get(path.suffix.lower(), 9),
    )
    audio_path = preferred[0]
    meta = YouTubeVideoInfo(
        url=normalized,
        video_id=video_id,
        title=title,
        duration=duration,
        webpage_url=webpage_url,
    )
    return audio_path, meta
