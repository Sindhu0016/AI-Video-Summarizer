"""In-memory TXT, PDF, and batch ZIP export helpers."""

from __future__ import annotations

from io import BytesIO
from typing import Iterable, List, Optional, Sequence
from zipfile import ZIP_DEFLATED, ZipFile

from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

from services.models import (
    STYLE_LABELS,
    BatchItemResult,
    MeetingInsights,
    PipelineResult,
    TranslatedNotes,
    format_timestamp,
)


def _append_meeting_lines(lines: List[str], meeting: Optional[MeetingInsights], title: str) -> None:
    lines.extend(["", title, "-" * 40])
    if meeting is None or not meeting.has_content:
        lines.append("(none)")
        lines.append("")
        return

    def section(label: str, items) -> None:
        lines.append(label)
        if not items:
            lines.append("  (none)")
        else:
            for item in items:
                lines.append(f"  [{item.start_ts}] {item.text}")
        lines.append("")

    section("Action items", meeting.action_items)
    section("Decisions", meeting.decisions)
    section("Questions", meeting.questions)
    section("Deadlines", meeting.deadlines)


def _append_translated_lines(lines: List[str], notes: Optional[TranslatedNotes]) -> None:
    if notes is None:
        return
    lines.extend(
        [
            "",
            f"Translated Notes ({notes.target_language})",
            "-" * 40,
            notes.summary.strip() or "(empty)",
            "",
            "Translated Key Points",
            "-" * 40,
        ]
    )
    if notes.key_points:
        for idx, point in enumerate(notes.key_points, start=1):
            lines.append(f"{idx}. {point}")
    else:
        lines.append("(none)")
    lines.extend(["", "Translated Chapters", "-" * 40])
    if notes.chapters:
        for chapter in notes.chapters:
            lines.append(f"{chapter.start_ts} — {chapter.title}")
            lines.append(f"  {chapter.summary}")
            lines.append("")
    else:
        lines.append("(none)")
        lines.append("")
    _append_meeting_lines(lines, notes.meeting, "Translated Meeting Notes")


def build_txt_report(result: PipelineResult) -> bytes:
    """Build a UTF-8 plain-text report."""
    style_label = STYLE_LABELS.get(result.summary.style, result.summary.style)
    lines = [
        "AI Video Summarizer Report",
        "=" * 40,
        f"Source: {result.source_name}",
        f"Source type: {result.source_type}",
        f"Source URL: {result.source_url or '(local upload)'}",
        f"Transcript source: {result.transcription.transcript_source}",
        f"Summary style: {style_label}",
        f"Detected language: {result.transcription.language or 'unknown'}",
        f"Duration: {format_timestamp(result.transcription.duration)}",
        "",
        "Summary",
        "-" * 40,
        result.summary.summary.strip() or "(empty)",
        "",
        "Key Points",
        "-" * 40,
    ]

    if result.summary.key_points:
        for idx, point in enumerate(result.summary.key_points, start=1):
            lines.append(f"{idx}. {point}")
    else:
        lines.append("(none)")

    lines.extend(["", "Timestamped Chapters", "-" * 40])
    if result.summary.chapters:
        for chapter in result.summary.chapters:
            lines.append(f"{chapter.start_ts} — {chapter.title}")
            lines.append(f"  {chapter.summary}")
            lines.append("")
    else:
        lines.append("(none)")
        lines.append("")

    _append_meeting_lines(lines, result.meeting, "Meeting Notes")
    _append_translated_lines(lines, result.translated_notes)

    lines.extend(
        [
            "Full Transcript",
            "-" * 40,
            result.transcription.text.strip() or "(empty)",
            "",
        ]
    )

    if result.transcription.segments:
        lines.extend(["Timed Segments", "-" * 40])
        for segment in result.transcription.segments:
            lines.append(f"[{segment.start_ts} → {segment.end_ts}] {segment.text}")
        lines.append("")

    return "\n".join(lines).encode("utf-8")


def _pdf_escape(text: str) -> str:
    return (
        (text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def build_pdf_report(result: PipelineResult) -> bytes:
    """Build a simple multi-section PDF report in memory."""
    buffer = BytesIO()
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title=f"Summary - {result.source_name}",
    )
    styles = getSampleStyleSheet()
    story = []

    def add_heading(text: str, style_name: str = "Heading2") -> None:
        story.append(Paragraph(_pdf_escape(text), styles[style_name]))
        story.append(Spacer(1, 0.12 * inch))

    def add_body(text: str) -> None:
        story.append(Paragraph(_pdf_escape(text).replace("\n", "<br/>"), styles["BodyText"]))
        story.append(Spacer(1, 0.1 * inch))

    style_label = STYLE_LABELS.get(result.summary.style, result.summary.style)
    story.append(Paragraph("AI Video Summarizer Report", styles["Title"]))
    story.append(Spacer(1, 0.2 * inch))
    add_body(f"Source: {result.source_name}")
    add_body(f"Source type: {result.source_type}")
    add_body(f"Source URL: {result.source_url or '(local upload)'}")
    add_body(f"Transcript source: {result.transcription.transcript_source}")
    add_body(f"Summary style: {style_label}")
    add_body(f"Detected language: {result.transcription.language or 'unknown'}")
    add_body(f"Duration: {format_timestamp(result.transcription.duration)}")

    add_heading("Summary")
    add_body(result.summary.summary.strip() or "(empty)")

    add_heading("Key Points")
    if result.summary.key_points:
        for idx, point in enumerate(result.summary.key_points, start=1):
            add_body(f"{idx}. {point}")
    else:
        add_body("(none)")

    add_heading("Timestamped Chapters")
    if result.summary.chapters:
        for chapter in result.summary.chapters:
            add_body(f"{chapter.start_ts} — {chapter.title}")
            add_body(chapter.summary)
    else:
        add_body("(none)")

    add_heading("Meeting Notes")
    if result.meeting and result.meeting.has_content:
        for label, items in (
            ("Action items", result.meeting.action_items),
            ("Decisions", result.meeting.decisions),
            ("Questions", result.meeting.questions),
            ("Deadlines", result.meeting.deadlines),
        ):
            add_body(label)
            if not items:
                add_body("(none)")
            else:
                for item in items:
                    add_body(f"[{item.start_ts}] {item.text}")
    else:
        add_body("(none)")

    if result.translated_notes is not None:
        notes = result.translated_notes
        add_heading(f"Translated Notes ({notes.target_language})")
        add_body(notes.summary.strip() or "(empty)")
        add_heading("Translated Key Points")
        if notes.key_points:
            for idx, point in enumerate(notes.key_points, start=1):
                add_body(f"{idx}. {point}")
        else:
            add_body("(none)")

    add_heading("Full Transcript")
    add_body(result.transcription.text.strip() or "(empty)")

    doc.build(story)
    return buffer.getvalue()


def export_basename(source_name: str) -> str:
    """Create a filesystem-friendly export base name."""
    stem = (source_name or "video").rsplit(".", 1)[0]
    cleaned = "".join(ch if ch.isalnum() or ch in ("-", "_") else "_" for ch in stem)
    return cleaned.strip("_") or "video"


def build_batch_zip(results: Sequence[PipelineResult]) -> bytes:
    """Create a ZIP archive of TXT/PDF reports for successful pipeline results."""
    buffer = BytesIO()
    used_names: set[str] = set()
    with ZipFile(buffer, mode="w", compression=ZIP_DEFLATED) as archive:
        for result in results:
            base = export_basename(result.source_name)
            unique = base
            counter = 2
            while unique in used_names:
                unique = f"{base}_{counter}"
                counter += 1
            used_names.add(unique)
            archive.writestr(f"{unique}_summary.txt", build_txt_report(result))
            archive.writestr(f"{unique}_summary.pdf", build_pdf_report(result))
    return buffer.getvalue()


def successful_pipeline_results(items: Iterable[BatchItemResult]) -> List[PipelineResult]:
    """Return successful PipelineResult objects from a batch run."""
    return [item.result for item in items if item.success and item.result is not None]
