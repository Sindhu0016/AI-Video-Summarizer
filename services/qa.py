"""Local extractive Ask-the-video Q&A over timed transcripts."""

from __future__ import annotations

import re
from typing import Any, List, Optional, Sequence

from services.models import QAAnswer, TranscriptSegment

DEFAULT_QA_MODEL = "distilbert-base-cased-distilled-squad"


class QAError(RuntimeError):
    """Raised when extractive QA fails."""


_qa_pipeline: Any = None
_loaded_qa_model: Optional[str] = None


def load_qa_model(model_name: str = DEFAULT_QA_MODEL):
    """Load and cache a local extractive QA pipeline."""
    global _qa_pipeline, _loaded_qa_model
    if _qa_pipeline is not None and _loaded_qa_model == model_name:
        return _qa_pipeline
    try:
        from transformers import pipeline
    except ImportError as exc:
        raise QAError(
            "transformers is not installed. Run: pip install -r requirements.txt"
        ) from exc
    try:
        _qa_pipeline = pipeline(
            "question-answering",
            model=model_name,
            tokenizer=model_name,
            framework="pt",
        )
        _loaded_qa_model = model_name
    except Exception as exc:  # noqa: BLE001
        raise QAError(f"Failed to load QA model '{model_name}': {exc}") from exc
    return _qa_pipeline


def _tokenize(text: str) -> set[str]:
    return {token for token in re.findall(r"[a-z0-9']+", (text or "").lower()) if len(token) > 2}


def score_segment(question: str, segment: TranscriptSegment) -> float:
    """Simple keyword overlap score for retrieval."""
    q_tokens = _tokenize(question)
    if not q_tokens:
        return 0.0
    s_tokens = _tokenize(segment.text)
    if not s_tokens:
        return 0.0
    overlap = len(q_tokens & s_tokens)
    return overlap / max(1, len(q_tokens))


def retrieve_segments(
    question: str,
    segments: Sequence[TranscriptSegment],
    top_k: int = 5,
    window: int = 1,
) -> List[TranscriptSegment]:
    """Retrieve top overlapping segments and expand with neighbors."""
    if not segments:
        return []
    ranked = sorted(
        enumerate(segments),
        key=lambda item: score_segment(question, item[1]),
        reverse=True,
    )
    chosen_indexes: List[int] = []
    for idx, segment in ranked:
        if score_segment(question, segment) <= 0 and chosen_indexes:
            break
        for neighbor in range(max(0, idx - window), min(len(segments), idx + window + 1)):
            if neighbor not in chosen_indexes:
                chosen_indexes.append(neighbor)
        if len(chosen_indexes) >= top_k * (window * 2 + 1):
            break
    chosen_indexes = sorted(chosen_indexes)[: max(top_k * 2, 5)]
    if not chosen_indexes:
        # Fall back to the first few segments so QA still has context.
        chosen_indexes = list(range(min(len(segments), max(3, top_k))))
    return [segments[i] for i in chosen_indexes]


def build_context(segments: Sequence[TranscriptSegment], max_chars: int = 3500) -> str:
    """Join retrieved segments into a context window for extractive QA."""
    parts: List[str] = []
    total = 0
    for segment in segments:
        text = (segment.text or "").strip()
        if not text:
            continue
        if total + len(text) + 1 > max_chars:
            break
        parts.append(text)
        total += len(text) + 1
    return " ".join(parts)


def answer_question(
    question: str,
    segments: Sequence[TranscriptSegment],
    model_name: str = DEFAULT_QA_MODEL,
) -> QAAnswer:
    """Answer a question from transcript segments using local extractive QA."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise QAError("Please enter a question.")
    if not segments:
        raise QAError("No timed transcript segments are available for Q&A.")

    evidence = retrieve_segments(cleaned_question, segments)
    context = build_context(evidence)
    if not context.strip():
        raise QAError("Could not build context from the transcript.")

    qa = load_qa_model(model_name)
    try:
        result = qa(question=cleaned_question, context=context)
    except Exception as exc:  # noqa: BLE001
        raise QAError(f"Question answering failed: {exc}") from exc

    answer = (result.get("answer") or "").strip()
    score = float(result.get("score") or 0.0)
    if not answer:
        answer = "No clear answer found in the transcript. Try rephrasing the question."
    return QAAnswer(
        question=cleaned_question,
        answer=answer,
        score=score,
        evidence=evidence[:5],
    )


def filter_segments(
    segments: Sequence[TranscriptSegment],
    query: str,
) -> List[TranscriptSegment]:
    """Case-insensitive transcript search used by the UI."""
    needle = (query or "").strip().lower()
    if not needle:
        return list(segments)
    return [seg for seg in segments if needle in (seg.text or "").lower()]
