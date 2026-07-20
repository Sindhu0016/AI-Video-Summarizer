"""Token-aware hierarchical summarization and chapter generation."""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence, Tuple

from services.models import (
    STYLE_DETAILED_NOTES,
    STYLE_EXAM_NOTES,
    STYLE_EXECUTIVE_BRIEF,
    STYLE_LABELS,
    STYLE_SHORT_BULLETS,
    Chapter,
    SummaryResult,
    TranscriptSegment,
    TranscriptionResult,
)

DEFAULT_SUMMARIZER_MODEL = "sshleifer/distilbart-cnn-12-6"
DEFAULT_MAX_INPUT_TOKENS = 900
DEFAULT_CHUNK_OVERLAP_TOKENS = 40
TARGET_KEY_POINTS = 5
CHAPTER_WINDOW_SECONDS = 180.0
MAX_SUMMARY_CHUNKS = 5
FAST_NUM_BEAMS = 2


class SummarizationError(RuntimeError):
    """Raised when summarization fails."""


_summarizer: Any = None
_tokenizer: Any = None
_loaded_model_name: Optional[str] = None


class _Seq2SeqSummarizer:
    """Pipeline-compatible wrapper around AutoModelForSeq2SeqLM.generate().

    Transformers v5 removed the "summarization" pipeline task, so we call the
    model directly. Keeps the same call signature/return shape the rest of the
    code expects: summarizer(text, ...) -> [{"summary_text": ...}].
    """

    def __init__(self, model: Any, tokenizer: Any) -> None:
        self.model = model
        self.tokenizer = tokenizer

    def __call__(
        self,
        text: str,
        max_length: int = 150,
        min_length: int = 40,
        do_sample: bool = False,
        truncation: bool = True,
    ) -> List[dict]:
        import torch

        limits = [1024]
        tok_max = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(tok_max, int) and 0 < tok_max < 1_000_000:
            limits.append(tok_max)
        pos_max = getattr(self.model.config, "max_position_embeddings", None)
        if isinstance(pos_max, int) and pos_max > 0:
            # Leave room for BOS/EOS offsets used by BART-style position embeddings.
            limits.append(pos_max - 2)
        max_input = max(8, min(limits))
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=truncation,
            max_length=max_input,
        )
        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=max_length,
                min_new_tokens=min(min_length, max_length),
                num_beams=FAST_NUM_BEAMS,
                do_sample=do_sample,
            )
        summary = self.tokenizer.decode(output_ids[0], skip_special_tokens=True).strip()
        return [{"summary_text": summary}]


def load_summarizer(model_name: str = DEFAULT_SUMMARIZER_MODEL):
    """Load and cache a local Hugging Face summarization model."""
    global _summarizer, _tokenizer, _loaded_model_name

    if _summarizer is not None and _loaded_model_name == model_name:
        return _summarizer, _tokenizer

    try:
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    except ImportError as exc:
        raise SummarizationError(
            "transformers is not installed. Run: pip install -r requirements.txt"
        ) from exc

    try:
        _tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        model.eval()
        _summarizer = _Seq2SeqSummarizer(model, _tokenizer)
        _loaded_model_name = model_name
    except Exception as exc:  # noqa: BLE001
        raise SummarizationError(f"Failed to load summarizer '{model_name}': {exc}") from exc

    return _summarizer, _tokenizer


def estimate_tokens(text: str, tokenizer: Any = None) -> int:
    """Estimate token count; fall back to a word heuristic when needed."""
    cleaned = (text or "").strip()
    if not cleaned:
        return 0
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(cleaned, add_special_tokens=False))
        except Exception:  # noqa: BLE001
            pass
    return max(1, len(cleaned.split()))


def chunk_text(
    text: str,
    tokenizer: Any = None,
    max_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    overlap_tokens: int = DEFAULT_CHUNK_OVERLAP_TOKENS,
) -> List[str]:
    """Split long text into overlapping token-aware chunks."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    if not cleaned:
        return []

    if estimate_tokens(cleaned, tokenizer) <= max_tokens:
        return [cleaned]

    sentences = _split_sentences(cleaned)
    if not sentences:
        return [cleaned]

    chunks: List[str] = []
    current: List[str] = []
    current_tokens = 0

    for sentence in sentences:
        sentence_tokens = estimate_tokens(sentence, tokenizer)
        if sentence_tokens > max_tokens:
            if current:
                chunks.append(" ".join(current).strip())
                current, current_tokens = [], 0
            chunks.extend(_hard_split(sentence, tokenizer, max_tokens))
            continue

        if current and current_tokens + sentence_tokens > max_tokens:
            chunks.append(" ".join(current).strip())
            overlap = _tail_by_tokens(current, tokenizer, overlap_tokens)
            current = overlap[:]
            current_tokens = estimate_tokens(" ".join(current), tokenizer) if current else 0

        current.append(sentence)
        current_tokens += sentence_tokens

    if current:
        chunks.append(" ".join(current).strip())

    return [c for c in chunks if c]


def _split_sentences(text: str) -> List[str]:
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p and p.strip()]


def _hard_split(text: str, tokenizer: Any, max_tokens: int) -> List[str]:
    words = text.split()
    if not words:
        return []
    chunks: List[str] = []
    current: List[str] = []
    for word in words:
        candidate = " ".join(current + [word])
        if current and estimate_tokens(candidate, tokenizer) > max_tokens:
            chunks.append(" ".join(current))
            current = [word]
        else:
            current.append(word)
    if current:
        chunks.append(" ".join(current))
    return chunks


def _tail_by_tokens(sentences: Sequence[str], tokenizer: Any, overlap_tokens: int) -> List[str]:
    if overlap_tokens <= 0 or not sentences:
        return []
    selected: List[str] = []
    total = 0
    for sentence in reversed(sentences):
        tokens = estimate_tokens(sentence, tokenizer)
        if selected and total + tokens > overlap_tokens:
            break
        selected.insert(0, sentence)
        total += tokens
    return selected


def _summarize_one(summarizer: Any, text: str, max_length: int = 150, min_length: int = 40) -> str:
    text = (text or "").strip()
    if not text:
        return ""
    word_count = len(text.split())
    if word_count < 40:
        return text

    dynamic_max = min(max_length, max(min_length + 10, word_count // 2))
    dynamic_min = min(min_length, max(10, dynamic_max // 3))

    try:
        outputs = summarizer(
            text,
            max_length=dynamic_max,
            min_length=dynamic_min,
            do_sample=False,
            truncation=True,
        )
    except Exception as exc:  # noqa: BLE001
        raise SummarizationError(f"Summarization model failed: {exc}") from exc

    if not outputs:
        return text
    return (outputs[0].get("summary_text") or text).strip()


def hierarchical_summary(
    text: str,
    model_name: str = DEFAULT_SUMMARIZER_MODEL,
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
) -> str:
    """Summarize long text by chunking, then summarizing the combined chunk summaries."""
    cleaned = (text or "").strip()
    if not cleaned:
        raise SummarizationError("Cannot summarize empty transcript.")

    summarizer, tokenizer = load_summarizer(model_name)
    chunks = chunk_text(cleaned, tokenizer=tokenizer, max_tokens=max_input_tokens)
    if not chunks:
        raise SummarizationError("Cannot summarize empty transcript.")

    # Keep CPU work bounded: merge excess chunks so we never run more than
    # MAX_SUMMARY_CHUNKS model passes for the first stage.
    if len(chunks) > MAX_SUMMARY_CHUNKS:
        chunks = _merge_chunks(chunks, MAX_SUMMARY_CHUNKS)

    if len(chunks) == 1:
        return _summarize_one(summarizer, chunks[0], max_length=140, min_length=35)

    partials = [_summarize_one(summarizer, chunk, max_length=90, min_length=20) for chunk in chunks]
    combined = " ".join(p for p in partials if p).strip()
    if not combined:
        raise SummarizationError("Chunk summarization produced empty output.")

    if estimate_tokens(combined, tokenizer) > max_input_tokens:
        return hierarchical_summary(combined, model_name=model_name, max_input_tokens=max_input_tokens)

    return _summarize_one(summarizer, combined, max_length=140, min_length=35)


def _merge_chunks(chunks: Sequence[str], target_count: int) -> List[str]:
    """Merge adjacent chunks down to roughly target_count groups."""
    items = [c for c in chunks if c]
    if len(items) <= target_count:
        return list(items)
    group_size = max(1, (len(items) + target_count - 1) // target_count)
    merged: List[str] = []
    for i in range(0, len(items), group_size):
        merged.append(" ".join(items[i : i + group_size]))
    return merged[:target_count] if len(merged) > target_count else merged


def extract_key_points(summary: str, count: int = TARGET_KEY_POINTS) -> List[str]:
    """Derive concise bullet points from a summary without an extra LLM call."""
    summary = re.sub(r"\s+", " ", (summary or "").strip())
    if not summary:
        return []

    sentences = _split_sentences(summary)
    if not sentences:
        return [summary]

    if len(sentences) >= count:
        return [s.rstrip(".") for s in sentences[:count]]

    # Pad with clause-like fragments when the summary is very short.
    points = [s.rstrip(".") for s in sentences]
    clauses = [c.strip() for c in re.split(r"[,:;]", summary) if len(c.strip().split()) >= 4]
    for clause in clauses:
        cleaned = clause.rstrip(".")
        if cleaned and cleaned not in points:
            points.append(cleaned)
        if len(points) >= count:
            break

    return points[:count] or [summary]


def group_segments_into_chapters(
    segments: Sequence[TranscriptSegment],
    window_seconds: float = CHAPTER_WINDOW_SECONDS,
    model_name: str = DEFAULT_SUMMARIZER_MODEL,
) -> List[Chapter]:
    """Group timed segments into chapter windows with short titles/summaries.

    Chapter text uses a fast truncate (no extra model calls) so long YouTube
    caption tracks do not trigger dozens of slow CPU generations.
    """
    del model_name  # kept for API compatibility with callers
    if not segments:
        return []

    groups: List[Tuple[float, List[TranscriptSegment]]] = []
    current_start = segments[0].start
    current: List[TranscriptSegment] = []

    for segment in segments:
        if current and (segment.start - current_start) >= window_seconds:
            groups.append((current_start, current))
            current = [segment]
            current_start = segment.start
        else:
            if not current:
                current_start = segment.start
            current.append(segment)

    if current:
        groups.append((current_start, current))

    chapters: List[Chapter] = []
    for start, group in groups:
        text = " ".join(seg.text.strip() for seg in group if seg.text.strip()).strip()
        if not text:
            continue
        title = _chapter_title(text)
        chapter_summary = text if len(text) <= 220 else text[:217] + "..."
        chapters.append(Chapter(start=start, title=title, summary=chapter_summary))

    return chapters


def _chapter_title(text: str, max_words: int = 8) -> str:
    words = re.findall(r"[A-Za-z0-9']+", text)
    if not words:
        return "Section"
    title = " ".join(words[:max_words])
    return title[:1].upper() + title[1:]


def apply_summary_style(
    prose_summary: str,
    key_points: List[str],
    style: str = STYLE_DETAILED_NOTES,
) -> tuple[str, List[str]]:
    """Reshape a DistilBART summary into the selected presentation style."""
    points = [p.strip() for p in key_points if p and p.strip()]
    sentences = _split_sentences(prose_summary)
    if not points:
        points = extract_key_points(prose_summary)

    if style == STYLE_SHORT_BULLETS:
        bullets = points[:5] or sentences[:5]
        formatted = "\n".join(f"- {item.rstrip('.')}" for item in bullets)
        return formatted, bullets

    if style == STYLE_EXAM_NOTES:
        bullets = points[:7] or sentences[:7]
        formatted = "Exam notes\n" + "\n".join(
            f"{idx}. {item.rstrip('.')}" for idx, item in enumerate(bullets, start=1)
        )
        if sentences:
            formatted += "\n\nKey explanation\n" + " ".join(sentences[:3])
        return formatted, bullets

    if style == STYLE_EXECUTIVE_BRIEF:
        headline = sentences[0] if sentences else prose_summary
        decisions = points[:3]
        formatted = (
            "Executive brief\n"
            f"Overview: {headline}\n\n"
            "Key takeaways:\n"
            + "\n".join(f"- {item.rstrip('.')}" for item in decisions)
        )
        if points[3:]:
            formatted += "\n\nNext focus:\n" + "\n".join(
                f"- {item.rstrip('.')}" for item in points[3:5]
            )
        return formatted, points[:5]

    # detailed_notes (default)
    body = prose_summary.strip()
    if points:
        body += "\n\nKey points:\n" + "\n".join(f"- {item.rstrip('.')}" for item in points)
    return body, points


def summarize_transcription(
    transcription: TranscriptionResult,
    model_name: str = DEFAULT_SUMMARIZER_MODEL,
    style: str = STYLE_DETAILED_NOTES,
) -> SummaryResult:
    """Create styled summary, key points, and timestamped chapters."""
    if not transcription or not (transcription.text or "").strip():
        raise SummarizationError("Cannot summarize empty transcript.")

    if style not in STYLE_LABELS:
        style = STYLE_DETAILED_NOTES

    prose = hierarchical_summary(transcription.text, model_name=model_name)
    raw_points = extract_key_points(prose)
    styled_summary, key_points = apply_summary_style(prose, raw_points, style=style)
    chapters = group_segments_into_chapters(transcription.segments, model_name=model_name)
    return SummaryResult(
        summary=styled_summary,
        key_points=key_points,
        chapters=chapters,
        style=style,
    )
