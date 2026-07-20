"""Streamlit UI for multi-video and YouTube URL summarization (Phase 1 features)."""

from __future__ import annotations

from typing import List, Optional, Sequence

import streamlit as st

from services.export import (
    build_batch_zip,
    build_pdf_report,
    build_txt_report,
    export_basename,
    successful_pipeline_results,
)
from services.media import (
    MediaError,
    ensure_ffmpeg,
    extract_audio,
    save_upload,
    temporary_workspace,
    wav_duration_seconds,
)
from services.meeting import extract_meeting_insights
from services.models import (
    SOURCE_UPLOAD,
    SOURCE_YOUTUBE,
    STYLE_DETAILED_NOTES,
    STYLE_LABELS,
    BatchItemResult,
    JobItem,
    PipelineResult,
    youtube_jump_url,
)
from services.qa import QAError, answer_question, filter_segments, load_qa_model
from services.summarization import (
    DEFAULT_SUMMARIZER_MODEL,
    SummarizationError,
    load_summarizer,
    summarize_transcription,
)
from services.transcription import (
    DEFAULT_WHISPER_MODEL,
    TranscriptionError,
    load_whisper_model,
    transcribe_audio,
)
from services.translation import TranslationError, translate_notes_bundle
from services.youtube import (
    YouTubeError,
    download_youtube_audio,
    fetch_youtube_captions,
    fetch_youtube_info,
    parse_youtube_urls,
)


st.set_page_config(
    page_title="AI Video Summarizer",
    page_icon="🎬",
    layout="wide",
)


@st.cache_resource(show_spinner=False)
def get_whisper_model(model_name: str = DEFAULT_WHISPER_MODEL):
    return load_whisper_model(model_name)


@st.cache_resource(show_spinner=False)
def get_summarizer(model_name: str = DEFAULT_SUMMARIZER_MODEL):
    return load_summarizer(model_name)


@st.cache_resource(show_spinner=False)
def get_qa_model():
    return load_qa_model()


def _finalize_result(
    result: PipelineResult,
    *,
    enable_meeting: bool,
    translate_notes: bool,
    translate_target: str,
    progress_callback=None,
) -> PipelineResult:
    def progress(value: float, message: str) -> None:
        if progress_callback:
            progress_callback(value, message)

    if enable_meeting:
        progress(0.92, "Extracting meeting/lecture insights...")
        result.meeting = extract_meeting_insights(result.transcription.segments)

    if translate_notes:
        progress(0.96, "Translating notes (summary/key points only)...")
        try:
            result.translated_notes = translate_notes_bundle(
                result.summary,
                result.meeting,
                target_language=translate_target or "en",
            )
        except TranslationError as exc:
            # Keep originals; surface warning via caption on the result later.
            result.translated_notes = None
            st.session_state.setdefault("translation_warnings", {})
            st.session_state["translation_warnings"][result.source_name] = str(exc)

    progress(1.0, "Done")
    return result


def run_upload_pipeline(
    filename: str,
    data: bytes,
    whisper_model: str,
    summarizer_model: str,
    language: Optional[str],
    summary_style: str,
    enable_meeting: bool,
    translate_notes: bool,
    translate_target: str,
    progress_callback=None,
) -> PipelineResult:
    def progress(value: float, message: str) -> None:
        if progress_callback:
            progress_callback(value, message)

    progress(0.05, "Checking FFmpeg...")
    ensure_ffmpeg()
    progress(0.1, "Loading Whisper model...")
    get_whisper_model(whisper_model)
    progress(0.2, "Loading summarization model...")
    get_summarizer(summarizer_model)

    with temporary_workspace() as workspace:
        progress(0.3, "Saving uploaded video...")
        video_path = save_upload(workspace, filename, data)

        progress(0.45, "Extracting audio with FFmpeg...")
        audio_path = extract_audio(video_path, workspace)
        media_duration = wav_duration_seconds(audio_path)

        progress(0.6, "Transcribing speech with Whisper...")
        transcription = transcribe_audio(
            audio_path,
            model_name=whisper_model,
            language=language or None,
        )
        transcription.duration = max(transcription.duration, media_duration)

        progress(0.82, "Generating styled summary...")
        summary = summarize_transcription(
            transcription,
            model_name=summarizer_model,
            style=summary_style,
        )
        result = PipelineResult(
            source_name=filename,
            transcription=transcription,
            summary=summary,
            source_type=SOURCE_UPLOAD,
            source_url=None,
        )
        return _finalize_result(
            result,
            enable_meeting=enable_meeting,
            translate_notes=translate_notes,
            translate_target=translate_target,
            progress_callback=progress_callback,
        )


def run_youtube_pipeline(
    url: str,
    whisper_model: str,
    summarizer_model: str,
    language: Optional[str],
    summary_style: str,
    enable_meeting: bool,
    translate_notes: bool,
    translate_target: str,
    progress_callback=None,
) -> PipelineResult:
    def progress(value: float, message: str) -> None:
        if progress_callback:
            progress_callback(value, message)

    progress(0.05, "Checking FFmpeg...")
    ensure_ffmpeg()
    progress(0.12, "Fetching YouTube metadata...")
    info = fetch_youtube_info(url)
    display_name = info.title or info.video_id

    progress(0.25, "Looking for YouTube captions...")
    transcription = fetch_youtube_captions(url, requested_language=language)

    if transcription is not None and (transcription.text or "").strip():
        progress(0.35, "Captions found — skipping Whisper download...")
        transcription.duration = max(transcription.duration, info.duration)
        progress(0.55, "Loading summarization model...")
        get_summarizer(summarizer_model)
        progress(0.75, "Generating styled summary from captions...")
        summary = summarize_transcription(
            transcription,
            model_name=summarizer_model,
            style=summary_style,
        )
        result = PipelineResult(
            source_name=display_name,
            transcription=transcription,
            summary=summary,
            source_type=SOURCE_YOUTUBE,
            source_url=info.webpage_url,
        )
        return _finalize_result(
            result,
            enable_meeting=enable_meeting,
            translate_notes=translate_notes,
            translate_target=translate_target,
            progress_callback=progress_callback,
        )

    progress(0.35, "No usable captions — downloading audio with yt-dlp...")
    progress(0.4, "Loading Whisper model...")
    get_whisper_model(whisper_model)
    progress(0.45, "Loading summarization model...")
    get_summarizer(summarizer_model)

    with temporary_workspace() as workspace:
        progress(0.55, "Downloading YouTube audio...")
        media_path, meta = download_youtube_audio(url, workspace)
        display_name = meta.title or display_name

        progress(0.65, "Normalizing audio with FFmpeg...")
        audio_path = extract_audio(media_path, workspace)
        media_duration = max(meta.duration, wav_duration_seconds(audio_path))

        progress(0.75, "Transcribing with Whisper...")
        transcription = transcribe_audio(
            audio_path,
            model_name=whisper_model,
            language=language or None,
        )
        transcription.duration = max(transcription.duration, media_duration)

        progress(0.85, "Generating styled summary...")
        summary = summarize_transcription(
            transcription,
            model_name=summarizer_model,
            style=summary_style,
        )
        result = PipelineResult(
            source_name=display_name,
            transcription=transcription,
            summary=summary,
            source_type=SOURCE_YOUTUBE,
            source_url=meta.webpage_url,
        )
        return _finalize_result(
            result,
            enable_meeting=enable_meeting,
            translate_notes=translate_notes,
            translate_target=translate_target,
            progress_callback=progress_callback,
        )


def build_jobs(
    uploads: Optional[Sequence],
    youtube_text: str,
) -> List[JobItem]:
    jobs: List[JobItem] = []
    for uploaded in uploads or []:
        name = getattr(uploaded, "name", "upload.mp4")
        jobs.append(
            JobItem(
                source_type=SOURCE_UPLOAD,
                display_name=name,
                upload_name=name,
                upload_bytes=uploaded.getvalue(),
            )
        )
    for url in parse_youtube_urls(youtube_text):
        jobs.append(
            JobItem(
                source_type=SOURCE_YOUTUBE,
                display_name=url,
                youtube_url=url,
            )
        )
    return jobs


def run_batch(
    jobs: Sequence[JobItem],
    whisper_model: str,
    summarizer_model: str,
    language: Optional[str],
    summary_style: str,
    enable_meeting: bool,
    translate_notes: bool,
    translate_target: str,
    overall_progress,
    status,
) -> List[BatchItemResult]:
    """Process uploads and YouTube URLs one-by-one; continue after failures."""
    results: List[BatchItemResult] = []
    total = len(jobs)
    if total == 0:
        return results

    for index, job in enumerate(jobs):
        name = job.display_name
        base = index / total
        span = 1.0 / total

        def on_progress(value: float, message: str, _base=base, _span=span) -> None:
            overall_progress.progress(min(max(_base + value * _span, 0.0), 1.0))
            status.info(f"[{index + 1}/{total}] {name}: {message}")

        status.info(f"[{index + 1}/{total}] Starting {name}...")
        try:
            if job.source_type == SOURCE_UPLOAD:
                result = run_upload_pipeline(
                    filename=job.upload_name or name,
                    data=job.upload_bytes or b"",
                    whisper_model=whisper_model,
                    summarizer_model=summarizer_model,
                    language=language or None,
                    summary_style=summary_style,
                    enable_meeting=enable_meeting,
                    translate_notes=translate_notes,
                    translate_target=translate_target,
                    progress_callback=on_progress,
                )
            else:
                result = run_youtube_pipeline(
                    url=job.youtube_url or name,
                    whisper_model=whisper_model,
                    summarizer_model=summarizer_model,
                    language=language or None,
                    summary_style=summary_style,
                    enable_meeting=enable_meeting,
                    translate_notes=translate_notes,
                    translate_target=translate_target,
                    progress_callback=on_progress,
                )
            results.append(
                BatchItemResult(source_name=result.source_name, success=True, result=result)
            )
        except (MediaError, TranscriptionError, SummarizationError, YouTubeError) as exc:
            results.append(BatchItemResult(source_name=name, success=False, error=str(exc)))
            status.warning(f"[{index + 1}/{total}] {name} failed: {exc}")
        except Exception as exc:  # noqa: BLE001
            results.append(
                BatchItemResult(
                    source_name=name,
                    success=False,
                    error=f"Unexpected error: {exc}",
                )
            )
            status.warning(f"[{index + 1}/{total}] {name} failed: {exc}")

    overall_progress.progress(1.0)
    return results


def _render_meeting_section(meeting) -> None:
    if meeting is None or not meeting.has_content:
        st.info("No meeting/lecture insights detected.")
        return
    for label, items in (
        ("Action items", meeting.action_items),
        ("Decisions", meeting.decisions),
        ("Questions", meeting.questions),
        ("Deadlines", meeting.deadlines),
    ):
        st.subheader(label)
        if not items:
            st.caption("(none)")
        else:
            for item in items:
                st.markdown(f"- `{item.start_ts}` {item.text}")


def render_single_result(result: PipelineResult, key_prefix: str) -> None:
    st.markdown(f"### {result.source_name}")
    if result.source_url:
        st.caption(result.source_url)

    meta_cols = st.columns(4)
    meta_cols[0].metric("Language", result.transcription.language or "unknown")
    meta_cols[1].metric(
        "Duration",
        f"{int(result.transcription.duration)}s" if result.transcription.duration else "0s",
    )
    meta_cols[2].metric("Segments", str(len(result.transcription.segments)))
    meta_cols[3].metric("Style", STYLE_LABELS.get(result.summary.style, result.summary.style))

    warnings = st.session_state.get("translation_warnings", {})
    if result.source_name in warnings:
        st.warning(f"Notes translation skipped: {warnings[result.source_name]}")

    if result.transcription.transcript_source == "captions":
        st.info("Transcript taken from YouTube captions (Whisper was skipped).")

    tab_names = [
        "Summary",
        "Key Points",
        "Chapters",
        "Meeting Notes",
        "Transcript",
        "Ask the video",
        "Export",
    ]
    tabs = st.tabs(tab_names)

    with tabs[0]:
        st.write(result.summary.summary)
        if result.translated_notes is not None:
            with st.expander(f"Translated notes ({result.translated_notes.target_language})"):
                st.write(result.translated_notes.summary)

    with tabs[1]:
        if result.summary.key_points:
            for point in result.summary.key_points:
                st.markdown(f"- {point}")
        else:
            st.info("No key points generated.")
        if result.translated_notes and result.translated_notes.key_points:
            with st.expander("Translated key points"):
                for point in result.translated_notes.key_points:
                    st.markdown(f"- {point}")

    with tabs[2]:
        if result.summary.chapters:
            for idx, chapter in enumerate(result.summary.chapters):
                label = f"{chapter.start_ts} — {chapter.title}"
                if st.button(label, key=f"{key_prefix}_chapter_{idx}"):
                    st.session_state[f"{key_prefix}_transcript_query"] = ""
                    st.session_state[f"{key_prefix}_highlight_start"] = chapter.start
                st.write(chapter.summary)
        else:
            st.info("No chapters available (transcript had no timed segments).")

    with tabs[3]:
        _render_meeting_section(result.meeting)
        if result.translated_notes and result.translated_notes.meeting:
            with st.expander("Translated meeting notes"):
                _render_meeting_section(result.translated_notes.meeting)

    with tabs[4]:
        query = st.text_input(
            "Search transcript",
            value=st.session_state.get(f"{key_prefix}_transcript_query", ""),
            key=f"{key_prefix}_search_box",
            placeholder="Type a keyword to filter timed segments",
        )
        st.session_state[f"{key_prefix}_transcript_query"] = query
        highlight_start = st.session_state.get(f"{key_prefix}_highlight_start")

        st.write(result.transcription.text)
        segments = filter_segments(result.transcription.segments, query)
        if result.transcription.segments:
            st.markdown("**Timed segments**")
            if query and not segments:
                st.caption("No segments matched your search.")
            for segment in segments:
                is_highlight = (
                    highlight_start is not None
                    and abs(segment.start - float(highlight_start)) < 0.51
                )
                jump = youtube_jump_url(result.source_url, segment.start)
                prefix = "**" if is_highlight else ""
                suffix = "**" if is_highlight else ""
                line = f"{prefix}`[{segment.start_ts} → {segment.end_ts}]` {segment.text}{suffix}"
                if jump:
                    st.markdown(f"{line}  \n[Jump to YouTube time]({jump})")
                else:
                    st.markdown(line)
                    if is_highlight:
                        st.caption(f"Jump target for uploads: {segment.start_ts}")

    with tabs[5]:
        st.caption(
            "Ask questions about this video. Answers are extracted locally from the transcript."
        )
        question = st.text_input(
            "Your question",
            key=f"{key_prefix}_qa_question",
            placeholder="What are the main conclusions?",
        )
        if st.button("Ask", key=f"{key_prefix}_qa_ask"):
            try:
                get_qa_model()
                with st.spinner("Finding answer in transcript..."):
                    qa = answer_question(question, result.transcription.segments)
                st.session_state[f"{key_prefix}_qa_result"] = qa
            except QAError as exc:
                st.error(str(exc))

        qa_result = st.session_state.get(f"{key_prefix}_qa_result")
        if qa_result is not None:
            st.markdown(f"**Answer** (confidence {qa_result.score:.2f})")
            st.write(qa_result.answer)
            if qa_result.evidence:
                st.markdown("**Evidence**")
                for segment in qa_result.evidence:
                    jump = youtube_jump_url(result.source_url, segment.start)
                    line = f"`[{segment.start_ts}]` {segment.text}"
                    if jump:
                        st.markdown(f"{line}  \n[Jump to YouTube time]({jump})")
                    else:
                        st.markdown(line)

    with tabs[6]:
        base = export_basename(result.source_name)
        txt_bytes = build_txt_report(result)
        pdf_bytes = build_pdf_report(result)
        col1, col2 = st.columns(2)
        col1.download_button(
            label="Download TXT report",
            data=txt_bytes,
            file_name=f"{base}_summary.txt",
            mime="text/plain",
            key=f"{key_prefix}_txt",
        )
        col2.download_button(
            label="Download PDF report",
            data=pdf_bytes,
            file_name=f"{base}_summary.pdf",
            mime="application/pdf",
            key=f"{key_prefix}_pdf",
        )


def render_batch_results(items: List[BatchItemResult]) -> None:
    successes = [item for item in items if item.success]
    failures = [item for item in items if not item.success]

    st.success(
        f"Batch complete: {len(successes)} succeeded, {len(failures)} failed "
        f"out of {len(items)} item(s)."
    )

    if failures:
        with st.expander("Failed items", expanded=True):
            for item in failures:
                st.error(f"**{item.source_name}**: {item.error}")

    successful = successful_pipeline_results(items)
    if successful:
        zip_bytes = build_batch_zip(successful)
        st.download_button(
            label="Download all successful reports (ZIP)",
            data=zip_bytes,
            file_name="video_summaries_batch.zip",
            mime="application/zip",
            key="batch_zip_download",
        )

    for index, item in enumerate(items):
        if not item.success or item.result is None:
            continue
        with st.container(border=True):
            render_single_result(item.result, key_prefix=f"result_{index}")


def main() -> None:
    st.title("AI Video Summarizer")
    st.caption(
        "Summarize uploaded videos or public YouTube URLs. Includes meeting notes, "
        "Ask-the-video Q&A, searchable transcripts, summary styles, and optional note translation."
    )

    with st.sidebar:
        st.header("Settings")
        whisper_model = st.selectbox(
            "Whisper model",
            options=["tiny", "base", "small"],
            index=1,
            help="Used for uploads and YouTube videos without captions.",
        )
        summarizer_model = st.selectbox(
            "Summarizer model",
            options=[DEFAULT_SUMMARIZER_MODEL, "facebook/bart-large-cnn"],
            index=0,
            help="DistilBART is faster on CPU.",
        )
        style_keys = list(STYLE_LABELS.keys())
        default_style_index = style_keys.index(STYLE_DETAILED_NOTES)
        summary_style = st.selectbox(
            "Summary style",
            options=style_keys,
            format_func=lambda key: STYLE_LABELS[key],
            index=default_style_index,
        )
        language = st.text_input(
            "Language code (optional)",
            value="",
            placeholder="e.g. en — leave blank to auto-detect",
            help="Preferred caption language / Whisper language hint.",
        ).strip()

        st.divider()
        st.subheader("Phase 1 extras")
        enable_meeting = st.checkbox(
            "Meeting / lecture insights",
            value=True,
            help="Extract action items, decisions, questions, and deadlines.",
        )
        translate_notes = st.checkbox(
            "Translate notes after summarization",
            value=False,
            help="Uses a free online translator. Translates summary/notes only, not the transcript.",
        )
        translate_target = st.text_input(
            "Translate notes to language",
            value="en",
            disabled=not translate_notes,
            help="Language code such as en, hi, te, es.",
        ).strip() or "en"

        st.divider()
        st.markdown("**System checks**")
        try:
            ensure_ffmpeg()
            st.success("FFmpeg found")
        except MediaError as exc:
            st.error(str(exc))

        if st.button("Preload models"):
            with st.spinner("Loading models..."):
                get_whisper_model(whisper_model)
                get_summarizer(summarizer_model)
                get_qa_model()
            st.success("Models loaded and cached.")

    input_mode = st.radio(
        "Input method",
        options=["Upload videos", "YouTube URL", "Both"],
        horizontal=True,
    )

    uploads = None
    youtube_text = ""

    if input_mode in {"Upload videos", "Both"}:
        uploads = st.file_uploader(
            "Upload one or more videos",
            type=["mp4", "mov", "mkv", "avi", "webm", "m4v"],
            accept_multiple_files=True,
            help="Local video files processed with FFmpeg + Whisper.",
        )
        if uploads:
            st.write(f"{len(uploads)} upload(s) selected.")
            for uploaded in uploads:
                with st.expander(f"Preview: {uploaded.name}", expanded=False):
                    st.video(uploaded)

    if input_mode in {"YouTube URL", "Both"}:
        youtube_text = st.text_area(
            "YouTube URL(s)",
            height=120,
            placeholder="https://www.youtube.com/watch?v=...\nhttps://youtu.be/...",
            help="One public YouTube URL per line. Captions are preferred when available.",
        )

    try:
        jobs = build_jobs(uploads, youtube_text)
        url_error = None
    except YouTubeError as exc:
        jobs = build_jobs(uploads, "")
        url_error = str(exc)

    if url_error:
        st.error(url_error)

    if jobs:
        st.caption(f"{len(jobs)} item(s) ready to summarize.")

    summarize_clicked = st.button(
        "Summarize all",
        type="primary",
        disabled=not jobs,
    )

    if summarize_clicked:
        if not jobs:
            st.warning("Add at least one upload or valid YouTube URL.")
            return

        st.session_state["translation_warnings"] = {}
        progress_bar = st.progress(0.0)
        status = st.empty()
        batch_items = run_batch(
            jobs=jobs,
            whisper_model=whisper_model,
            summarizer_model=summarizer_model,
            language=language or None,
            summary_style=summary_style,
            enable_meeting=enable_meeting,
            translate_notes=translate_notes,
            translate_target=translate_target,
            overall_progress=progress_bar,
            status=status,
        )
        st.session_state["batch_results"] = batch_items
        status.empty()
        progress_bar.empty()

    if "batch_results" in st.session_state:
        render_batch_results(st.session_state["batch_results"])


if __name__ == "__main__":
    main()
