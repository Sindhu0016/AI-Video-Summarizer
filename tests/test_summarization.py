"""Tests for summarization helpers that do not load large AI models."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.models import TranscriptSegment, format_timestamp
from services.summarization import (
    chunk_text,
    estimate_tokens,
    extract_key_points,
    group_segments_into_chapters,
)


class DummyTokenizer:
    """Approximate tokenizer: 1 token per whitespace-separated word."""

    def encode(self, text: str, add_special_tokens: bool = False):
        return (text or "").split()


def test_format_timestamp_mmss_and_hhmmss():
    assert format_timestamp(75) == "01:15"
    assert format_timestamp(3661) == "01:01:01"
    assert format_timestamp(-5) == "00:00"


def test_estimate_tokens_with_and_without_tokenizer():
    text = "one two three four"
    assert estimate_tokens(text, DummyTokenizer()) == 4
    assert estimate_tokens("", DummyTokenizer()) == 0
    assert estimate_tokens(text, None) == 4


def test_chunk_text_respects_max_tokens():
    words = [f"word{i}" for i in range(120)]
    text = ". ".join(" ".join(words[i : i + 8]) + "." for i in range(0, 120, 8))
    chunks = chunk_text(text, tokenizer=DummyTokenizer(), max_tokens=25, overlap_tokens=5)
    assert len(chunks) > 1
    for chunk in chunks:
        assert estimate_tokens(chunk, DummyTokenizer()) <= 30


def test_chunk_text_empty_and_short():
    assert chunk_text("", DummyTokenizer()) == []
    short = "Hello world. This is short."
    assert chunk_text(short, DummyTokenizer(), max_tokens=100) == [
        "Hello world. This is short."
    ]


def test_extract_key_points_limits_count():
    summary = (
        "SQL basics were covered in depth. "
        "Power BI dashboards were demonstrated. "
        "Python fundamentals were practiced. "
        "Data visualization patterns were reviewed. "
        "Participants built a final project. "
        "Extra sentence should be ignored."
    )
    points = extract_key_points(summary, count=5)
    assert len(points) == 5
    assert "SQL" in points[0] or "SQL" in points[0].upper() or "sql" in points[0].lower()


def test_extract_key_points_empty():
    assert extract_key_points("") == []


def test_group_segments_into_chapters_without_model(monkeypatch):
    # Force chapter grouping to skip model loading.
    from services import summarization as summarization_module

    def boom(model_name="x"):
        raise summarization_module.SummarizationError("skip model")

    monkeypatch.setattr(summarization_module, "load_summarizer", boom)

    segments = [
        TranscriptSegment(0.0, 10.0, "Welcome to the data analytics workshop introduction."),
        TranscriptSegment(20.0, 40.0, "We will learn SQL basics and joins."),
        TranscriptSegment(200.0, 230.0, "Next we explore Power BI dashboards."),
        TranscriptSegment(250.0, 280.0, "Finally we design visualizations."),
    ]
    chapters = group_segments_into_chapters(segments, window_seconds=180.0)
    assert len(chapters) >= 2
    assert chapters[0].start_ts == "00:00"
    assert chapters[0].title
    assert chapters[0].summary
