"""Tests for YouTube helpers using mocked yt-dlp / caption data."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.models import TranscriptSegment
from services import youtube as youtube_module
from services.youtube import (
    YouTubeError,
    fetch_youtube_captions,
    is_youtube_url,
    normalize_youtube_url,
    parse_webvtt,
    parse_youtube_urls,
)


SAMPLE_VTT = """WEBVTT

00:00:00.000 --> 00:00:02.500
Hello from captions

00:00:02.500 --> 00:00:05.000
This is a second cue
"""


def test_is_youtube_url_accepts_common_forms():
    assert is_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert is_youtube_url("https://youtu.be/dQw4w9WgXcQ")
    assert is_youtube_url("https://www.youtube.com/shorts/dQw4w9WgXcQ")
    assert is_youtube_url("youtu.be/dQw4w9WgXcQ")
    assert not is_youtube_url("https://vimeo.com/123")
    assert not is_youtube_url("")


def test_normalize_and_parse_urls():
    urls = parse_youtube_urls(
        """
        https://www.youtube.com/watch?v=aaaaaaaaaaa
        # comment
        https://youtu.be/aaaaaaaaaaa
        https://youtu.be/bbbbbbbbbbb
        """
    )
    assert len(urls) == 2
    assert urls[0].startswith("https://")
    with pytest.raises(YouTubeError):
        normalize_youtube_url("https://example.com/video")


def test_parse_webvtt_timestamps():
    segments = parse_webvtt(SAMPLE_VTT)
    assert len(segments) == 2
    assert segments[0].start == 0.0
    assert segments[0].end == 2.5
    assert segments[0].text == "Hello from captions"
    assert segments[1].start == 2.5
    assert "second cue" in segments[1].text


def test_fetch_captions_when_available(monkeypatch):
    track = {"url": "http://example.test/captions.vtt", "ext": "vtt"}

    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            return {
                "id": "vid123",
                "title": "Demo",
                "duration": 5.0,
                "subtitles": {"en": [track]},
                "automatic_captions": {},
            }

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYDL))
    monkeypatch.setattr(
        youtube_module,
        "_download_caption_text",
        lambda _track: SAMPLE_VTT,
    )

    result = fetch_youtube_captions("https://www.youtube.com/watch?v=dQw4w9WgXcQ")
    assert result is not None
    assert result.transcript_source == "captions"
    assert result.language == "en"
    assert len(result.segments) == 2
    assert "Hello from captions" in result.text


def test_fetch_captions_returns_none_when_missing(monkeypatch):
    class FakeYDL:
        def __init__(self, opts):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def extract_info(self, url, download=False):
            return {
                "id": "vid123",
                "title": "Demo",
                "duration": 5.0,
                "subtitles": {},
                "automatic_captions": {},
            }

    monkeypatch.setitem(sys.modules, "yt_dlp", SimpleNamespace(YoutubeDL=FakeYDL))
    result = fetch_youtube_captions("https://youtu.be/dQw4w9WgXcQ")
    assert result is None


def test_json3_caption_parsing():
    import json

    payload = {
        "events": [
            {
                "tStartMs": 0,
                "dDurationMs": 1500,
                "segs": [{"utf8": "One"}],
            },
            {
                "tStartMs": 1500,
                "dDurationMs": 2000,
                "segs": [{"utf8": "Two"}],
            },
        ]
    }
    segments = youtube_module._parse_json3_captions(json.dumps(payload))
    assert len(segments) == 2
    assert segments[0] == TranscriptSegment(0.0, 1.5, "One")
    assert segments[1].text == "Two"
