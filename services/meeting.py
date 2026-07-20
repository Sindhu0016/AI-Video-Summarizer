"""Meeting/lecture insight extraction from timed transcripts."""

from __future__ import annotations

import re
from typing import List, Sequence

from services.models import MeetingInsights, TimedInsight, TranscriptSegment

QUESTION_OPENERS = re.compile(
    r"\b(who|what|when|where|why|how|which|can|could|should|would|is|are|do|does|did)\b",
    re.IGNORECASE,
)
ACTION_CUES = re.compile(
    r"\b(need to|needs to|have to|has to|must|should|will|going to|assign|follow up|"
    r"follow-up|todo|to-do|action item|please|make sure|remember to)\b",
    re.IGNORECASE,
)
DECISION_CUES = re.compile(
    r"\b(decided|decision|agreed|approve|approved|we'll go with|we will go with|"
    r"finalized|conclude|concluded|settled on)\b",
    re.IGNORECASE,
)
DEADLINE_CUES = re.compile(
    r"\b(by\s+(monday|tuesday|wednesday|thursday|friday|saturday|sunday)|"
    r"by\s+\d{1,2}([/-]\d{1,2})?([/-]\d{2,4})?|"
    r"deadline|due\s+date|due\s+by|eod|end of day|next week|this week|"
    r"tomorrow|tonight|by friday|by monday)\b",
    re.IGNORECASE,
)


def _sentences_from_segment(segment: TranscriptSegment) -> List[TimedInsight]:
    text = (segment.text or "").strip()
    if not text:
        return []
    parts = re.split(r"(?<=[.!?])\s+", text)
    insights: List[TimedInsight] = []
    for part in parts:
        cleaned = part.strip()
        if cleaned:
            insights.append(TimedInsight(text=cleaned, start=segment.start))
    return insights if insights else [TimedInsight(text=text, start=segment.start)]


def _dedupe(items: Sequence[TimedInsight], limit: int = 20) -> List[TimedInsight]:
    seen = set()
    unique: List[TimedInsight] = []
    for item in items:
        key = re.sub(r"\s+", " ", item.text).strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unique.append(item)
        if len(unique) >= limit:
            break
    return unique


def extract_meeting_insights(segments: Sequence[TranscriptSegment]) -> MeetingInsights:
    """Extract action items, decisions, questions, and deadlines from segments."""
    questions: List[TimedInsight] = []
    actions: List[TimedInsight] = []
    decisions: List[TimedInsight] = []
    deadlines: List[TimedInsight] = []

    for segment in segments:
        for insight in _sentences_from_segment(segment):
            text = insight.text
            lowered = text.lower()
            if text.endswith("?") or QUESTION_OPENERS.search(text[:40]):
                questions.append(
                    TimedInsight(text=text, start=insight.start, category="question")
                )
            if ACTION_CUES.search(text):
                actions.append(
                    TimedInsight(text=text, start=insight.start, category="action")
                )
            if DECISION_CUES.search(text):
                decisions.append(
                    TimedInsight(text=text, start=insight.start, category="decision")
                )
            if DEADLINE_CUES.search(text) or "deadline" in lowered or "due by" in lowered:
                deadlines.append(
                    TimedInsight(text=text, start=insight.start, category="deadline")
                )

    return MeetingInsights(
        action_items=_dedupe(actions),
        decisions=_dedupe(decisions),
        questions=_dedupe(questions),
        deadlines=_dedupe(deadlines),
    )
