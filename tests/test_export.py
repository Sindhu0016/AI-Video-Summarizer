"""Tests for TXT/PDF export helpers."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.export import build_pdf_report, build_txt_report, export_basename
from services.models import (
    STYLE_DETAILED_NOTES,
    Chapter,
    MeetingInsights,
    PipelineResult,
    SummaryResult,
    TimedInsight,
    TranscriptSegment,
    TranscriptionResult,
    TranslatedNotes,
)


def _sample_result() -> PipelineResult:
    return PipelineResult(
        source_name="workshop.mp4",
        transcription=TranscriptionResult(
            text="Welcome to today's Data Analytics workshop covering SQL and Power BI.",
            language="en",
            segments=[
                TranscriptSegment(0.0, 5.0, "Welcome to today's Data Analytics workshop"),
                TranscriptSegment(5.0, 12.0, "covering SQL and Power BI."),
            ],
            duration=12.0,
        ),
        summary=SummaryResult(
            summary="Workshop covered SQL and Power BI fundamentals.",
            key_points=["SQL basics", "Power BI dashboards", "Data visualization"],
            chapters=[
                Chapter(0.0, "Introduction", "Workshop overview and goals."),
                Chapter(300.0, "Power BI", "Dashboard demonstration."),
            ],
            style=STYLE_DETAILED_NOTES,
        ),
        meeting=MeetingInsights(
            action_items=[TimedInsight(text="Need to practice SQL", start=5.0, category="action")],
            questions=[TimedInsight(text="What is Power BI?", start=0.0, category="question")],
        ),
        translated_notes=TranslatedNotes(
            target_language="es",
            summary="Resumen del taller.",
            key_points=["SQL basico"],
        ),
    )


def test_export_basename():
    assert export_basename("My Video!.mp4") == "My_Video"
    assert export_basename("") == "video"


def test_build_txt_report_contains_sections():
    data = build_txt_report(_sample_result())
    text = data.decode("utf-8")
    assert "AI Video Summarizer Report" in text
    assert "Summary" in text
    assert "Key Points" in text
    assert "Timestamped Chapters" in text
    assert "Meeting Notes" in text
    assert "Need to practice SQL" in text
    assert "Translated Notes (es)" in text
    assert "Summary style: Detailed notes" in text
    assert "Full Transcript" in text
    assert "workshop.mp4" in text
    assert "00:00" in text
    assert "Power BI" in text


def test_build_pdf_report_is_valid_pdf():
    data = build_pdf_report(_sample_result())
    assert data[:4] == b"%PDF"
    assert len(data) > 500


def test_empty_key_points_and_chapters_still_export():
    result = PipelineResult(
        source_name="empty.mp4",
        transcription=TranscriptionResult(text="Hello", language=None, segments=[], duration=0.0),
        summary=SummaryResult(summary="Hello", key_points=[], chapters=[]),
    )
    txt = build_txt_report(result).decode("utf-8")
    assert "(none)" in txt
    pdf = build_pdf_report(result)
    assert pdf[:4] == b"%PDF"
