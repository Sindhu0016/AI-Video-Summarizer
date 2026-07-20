"""Shared typed result objects for the video summarization pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional


SOURCE_UPLOAD = "upload"
SOURCE_YOUTUBE = "youtube"

TRANSCRIPT_SOURCE_WHISPER = "whisper"
TRANSCRIPT_SOURCE_CAPTIONS = "captions"

STYLE_SHORT_BULLETS = "short_bullets"
STYLE_DETAILED_NOTES = "detailed_notes"
STYLE_EXAM_NOTES = "exam_notes"
STYLE_EXECUTIVE_BRIEF = "executive_brief"

STYLE_LABELS = {
    STYLE_SHORT_BULLETS: "Short bullets",
    STYLE_DETAILED_NOTES: "Detailed notes",
    STYLE_EXAM_NOTES: "Exam notes",
    STYLE_EXECUTIVE_BRIEF: "Executive brief",
}


@dataclass
class TranscriptSegment:
    """A single timed speech segment."""

    start: float
    end: float
    text: str

    @property
    def start_ts(self) -> str:
        return format_timestamp(self.start)

    @property
    def end_ts(self) -> str:
        return format_timestamp(self.end)


@dataclass
class Chapter:
    """A timestamped chapter derived from grouped transcript segments."""

    start: float
    title: str
    summary: str

    @property
    def start_ts(self) -> str:
        return format_timestamp(self.start)


@dataclass
class TimedInsight:
    """A meeting/lecture insight anchored to a transcript timestamp."""

    text: str
    start: float = 0.0
    category: str = ""

    @property
    def start_ts(self) -> str:
        return format_timestamp(self.start)


@dataclass
class MeetingInsights:
    """Structured meeting/lecture extraction from a transcript."""

    action_items: List[TimedInsight] = field(default_factory=list)
    decisions: List[TimedInsight] = field(default_factory=list)
    questions: List[TimedInsight] = field(default_factory=list)
    deadlines: List[TimedInsight] = field(default_factory=list)

    @property
    def has_content(self) -> bool:
        return bool(self.action_items or self.decisions or self.questions or self.deadlines)


@dataclass
class TranscriptionResult:
    """Transcript plus timing metadata."""

    text: str
    language: Optional[str]
    segments: List[TranscriptSegment] = field(default_factory=list)
    duration: float = 0.0
    transcript_source: str = TRANSCRIPT_SOURCE_WHISPER


@dataclass
class SummaryResult:
    """Summarization outputs for the UI and exporters."""

    summary: str
    key_points: List[str] = field(default_factory=list)
    chapters: List[Chapter] = field(default_factory=list)
    style: str = STYLE_DETAILED_NOTES


@dataclass
class TranslatedNotes:
    """Optional post-summary translation of notes (not the full transcript)."""

    target_language: str
    summary: str = ""
    key_points: List[str] = field(default_factory=list)
    chapters: List[Chapter] = field(default_factory=list)
    meeting: Optional[MeetingInsights] = None


@dataclass
class PipelineResult:
    """Complete processing result for one input item."""

    source_name: str
    transcription: TranscriptionResult
    summary: SummaryResult
    source_type: str = SOURCE_UPLOAD
    source_url: Optional[str] = None
    meeting: Optional[MeetingInsights] = None
    translated_notes: Optional[TranslatedNotes] = None


@dataclass
class BatchItemResult:
    """Outcome for one item in a sequential batch run."""

    source_name: str
    success: bool
    result: Optional[PipelineResult] = None
    error: Optional[str] = None


@dataclass
class JobItem:
    """One work item for sequential batch processing."""

    source_type: str
    display_name: str
    upload_name: Optional[str] = None
    upload_bytes: Optional[bytes] = None
    youtube_url: Optional[str] = None


@dataclass
class QAAnswer:
    """Extractive answer with supporting transcript evidence."""

    question: str
    answer: str
    score: float = 0.0
    evidence: List[TranscriptSegment] = field(default_factory=list)


def format_timestamp(seconds: float) -> str:
    """Format seconds as HH:MM:SS or MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    if hours:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def youtube_jump_url(source_url: Optional[str], seconds: float) -> Optional[str]:
    """Build a YouTube URL that jumps to the given timestamp."""
    if not source_url:
        return None
    base = source_url.split("&")[0].split("?")[0]
    # Preserve watch?v= form when present.
    if "watch?v=" in source_url:
        from urllib.parse import parse_qs, urlparse, urlencode, urlunparse

        parsed = urlparse(source_url)
        query = parse_qs(parsed.query)
        video_id = (query.get("v") or [None])[0]
        if not video_id:
            return f"{source_url}&t={int(seconds)}s"
        new_query = urlencode({"v": video_id, "t": f"{int(seconds)}s"})
        return urlunparse((parsed.scheme, parsed.netloc, parsed.path, "", new_query, ""))
    if "youtu.be/" in source_url:
        return f"{base}?t={int(seconds)}"
    return f"{source_url}&t={int(seconds)}s"
