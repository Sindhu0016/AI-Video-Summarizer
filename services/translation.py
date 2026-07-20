"""Free post-summary translation of notes (not the full transcript)."""

from __future__ import annotations

from typing import List, Optional, Sequence

from services.models import (
    Chapter,
    MeetingInsights,
    SummaryResult,
    TimedInsight,
    TranslatedNotes,
)

DEFAULT_TARGET_LANGUAGE = "en"


class TranslationError(RuntimeError):
    """Raised when free online translation fails."""


def translate_texts(
    texts: Sequence[str],
    target_language: str = DEFAULT_TARGET_LANGUAGE,
    source_language: str = "auto",
) -> List[str]:
    """Translate strings with the free Google web translator (no API key)."""
    try:
        from deep_translator import GoogleTranslator
    except ImportError as exc:
        raise TranslationError(
            "deep-translator is not installed. Run: pip install -r requirements.txt"
        ) from exc

    cleaned = [(text or "").strip() for text in texts]
    if not cleaned:
        return []
    outputs = list(cleaned)
    non_empty = [i for i, text in enumerate(cleaned) if text]
    if not non_empty:
        return outputs

    target = (target_language or DEFAULT_TARGET_LANGUAGE).strip().lower() or "en"
    try:
        translator = GoogleTranslator(source=source_language or "auto", target=target)
        batch = [cleaned[i] for i in non_empty]
        translated = translator.translate_batch(batch)
        if len(translated) != len(batch):
            raise TranslationError("Translator returned an unexpected number of results.")
        for index, text in zip(non_empty, translated):
            outputs[index] = (text or "").strip() or cleaned[index]
    except TranslationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise TranslationError(
            "Free online translation failed. Check your internet connection. "
            f"Details: {exc}"
        ) from exc
    return outputs


def _translate_insights(
    items: Sequence[TimedInsight],
    target_language: str,
) -> List[TimedInsight]:
    if not items:
        return []
    texts = translate_texts([item.text for item in items], target_language=target_language)
    return [
        TimedInsight(text=texts[i], start=item.start, category=item.category)
        for i, item in enumerate(items)
    ]


def translate_notes_bundle(
    summary: SummaryResult,
    meeting: Optional[MeetingInsights],
    target_language: str = DEFAULT_TARGET_LANGUAGE,
) -> TranslatedNotes:
    """Translate styled summary/notes only; leave the source transcript untouched."""
    target = (target_language or DEFAULT_TARGET_LANGUAGE).strip().lower() or "en"

    chapter_titles = [chapter.title for chapter in summary.chapters]
    chapter_bodies = [chapter.summary for chapter in summary.chapters]
    base_texts = [summary.summary, *summary.key_points, *chapter_titles, *chapter_bodies]
    translated = translate_texts(base_texts, target_language=target)

    offset = 0
    translated_summary = translated[offset]
    offset += 1
    translated_points = translated[offset : offset + len(summary.key_points)]
    offset += len(summary.key_points)
    translated_titles = translated[offset : offset + len(chapter_titles)]
    offset += len(chapter_titles)
    translated_bodies = translated[offset : offset + len(chapter_bodies)]

    chapters = [
        Chapter(
            start=summary.chapters[i].start,
            title=translated_titles[i] if i < len(translated_titles) else summary.chapters[i].title,
            summary=translated_bodies[i] if i < len(translated_bodies) else summary.chapters[i].summary,
        )
        for i in range(len(summary.chapters))
    ]

    translated_meeting = None
    if meeting is not None:
        translated_meeting = MeetingInsights(
            action_items=_translate_insights(meeting.action_items, target),
            decisions=_translate_insights(meeting.decisions, target),
            questions=_translate_insights(meeting.questions, target),
            deadlines=_translate_insights(meeting.deadlines, target),
        )

    return TranslatedNotes(
        target_language=target,
        summary=translated_summary,
        key_points=translated_points,
        chapters=chapters,
        meeting=translated_meeting,
    )
