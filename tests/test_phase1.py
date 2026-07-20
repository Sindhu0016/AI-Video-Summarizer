"""Unit tests for Phase 1 features (presets, meeting, search, translation)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.meeting import extract_meeting_insights
from services.models import (
    STYLE_DETAILED_NOTES,
    STYLE_EXAM_NOTES,
    STYLE_EXECUTIVE_BRIEF,
    STYLE_SHORT_BULLETS,
    Chapter,
    MeetingInsights,
    SummaryResult,
    TimedInsight,
    TranscriptSegment,
    youtube_jump_url,
)
from services.qa import filter_segments, retrieve_segments, score_segment
from services.summarization import apply_summary_style
from services.translation import translate_notes_bundle, translate_texts


def test_apply_summary_style_short_bullets():
    prose = "Alpha topic was covered. Beta topic was reviewed. Gamma topic was practiced."
    points = ["Alpha topic was covered", "Beta topic was reviewed", "Gamma topic was practiced"]
    styled, keys = apply_summary_style(prose, points, style=STYLE_SHORT_BULLETS)
    assert styled.startswith("- ")
    assert "Alpha" in styled
    assert len(keys) <= 5


def test_apply_summary_style_exam_and_executive():
    prose = "Overview sentence about the lecture. Second sentence with detail. Third sentence wraps up."
    points = ["Overview sentence about the lecture", "Second sentence with detail", "Third sentence wraps up", "Extra point"]
    exam, _ = apply_summary_style(prose, points, style=STYLE_EXAM_NOTES)
    assert "Exam notes" in exam
    assert "1." in exam
    brief, brief_points = apply_summary_style(prose, points, style=STYLE_EXECUTIVE_BRIEF)
    assert "Executive brief" in brief
    assert "Overview:" in brief
    assert len(brief_points) <= 5
    detailed, _ = apply_summary_style(prose, points, style=STYLE_DETAILED_NOTES)
    assert "Key points:" in detailed


def test_extract_meeting_insights_categories():
    segments = [
        TranscriptSegment(0.0, 5.0, "What is the deployment plan?"),
        TranscriptSegment(5.0, 12.0, "We need to assign owners and follow up next week."),
        TranscriptSegment(12.0, 20.0, "We agreed to go with option B and decided on Friday."),
        TranscriptSegment(20.0, 28.0, "The deadline is by Monday and due by EOD."),
    ]
    meeting = extract_meeting_insights(segments)
    assert meeting.questions
    assert any("?" in q.text for q in meeting.questions)
    assert meeting.action_items
    assert meeting.decisions
    assert meeting.deadlines
    assert meeting.has_content
    assert meeting.action_items[0].start_ts


def test_filter_segments_case_insensitive():
    segments = [
        TranscriptSegment(0.0, 2.0, "Welcome to SQL basics"),
        TranscriptSegment(2.0, 4.0, "Power BI dashboards"),
        TranscriptSegment(4.0, 6.0, "More SQL joins"),
    ]
    hits = filter_segments(segments, "sql")
    assert len(hits) == 2
    assert filter_segments(segments, "") == segments
    assert filter_segments(segments, "missing") == []


def test_retrieve_and_score_segments():
    segments = [
        TranscriptSegment(0.0, 2.0, "Cats sleep a lot during the day"),
        TranscriptSegment(2.0, 4.0, "The deployment pipeline uses Kubernetes"),
        TranscriptSegment(4.0, 6.0, "Kubernetes pods scale automatically"),
    ]
    question = "How does Kubernetes scale?"
    assert score_segment(question, segments[2]) > score_segment(question, segments[0])
    retrieved = retrieve_segments(question, segments, top_k=2)
    assert retrieved
    assert any("Kubernetes" in seg.text for seg in retrieved)


def test_youtube_jump_url():
    watch = "https://www.youtube.com/watch?v=abc123&list=xyz"
    jump = youtube_jump_url(watch, 125)
    assert jump is not None
    assert "v=abc123" in jump
    assert "t=125s" in jump
    short = youtube_jump_url("https://youtu.be/abc123", 10)
    assert short is not None
    assert "t=10" in short
    assert youtube_jump_url(None, 5) is None


def test_translate_texts_mocked(monkeypatch):
    class FakeTranslator:
        def __init__(self, source, target):
            self.source = source
            self.target = target

        def translate_batch(self, batch):
            return [f"ES:{text}" for text in batch]

    class FakeModule:
        GoogleTranslator = FakeTranslator

    monkeypatch.setitem(sys.modules, "deep_translator", FakeModule)
    outputs = translate_texts(["Hello", "", "World"], target_language="es")
    assert outputs == ["ES:Hello", "", "ES:World"]


def test_translate_notes_bundle_batches_notes_only(monkeypatch):
    calls = []

    def fake_translate(texts, target_language="en", source_language="auto"):
        calls.append(list(texts))
        return [f"T:{t}" if t else "" for t in texts]

    monkeypatch.setattr("services.translation.translate_texts", fake_translate)

    summary = SummaryResult(
        summary="Main summary text",
        key_points=["Point A", "Point B"],
        chapters=[Chapter(start=0.0, title="Intro", summary="Chapter body")],
        style=STYLE_DETAILED_NOTES,
    )
    meeting = MeetingInsights(
        action_items=[TimedInsight(text="Need to ship", start=3.0, category="action")],
        questions=[TimedInsight(text="What next?", start=5.0, category="question")],
    )
    notes = translate_notes_bundle(summary, meeting, target_language="hi")
    assert notes.target_language == "hi"
    assert notes.summary.startswith("T:")
    assert notes.key_points[0].startswith("T:")
    assert notes.chapters[0].title.startswith("T:")
    assert notes.meeting is not None
    assert notes.meeting.action_items[0].text.startswith("T:")
    # First batch is summary + points + chapter titles/bodies; meeting uses separate calls.
    assert calls
    assert "Main summary text" in calls[0]
    assert all("Need to ship" not in batch or batch == ["Need to ship"] for batch in calls)
