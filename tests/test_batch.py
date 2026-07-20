"""Tests for mixed upload/YouTube batch job building and failure handling."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import app as app_module
from services.models import (
    SOURCE_UPLOAD,
    SOURCE_YOUTUBE,
    JobItem,
    PipelineResult,
    SummaryResult,
    TranscriptSegment,
    TranscriptionResult,
    Chapter,
)


def _result(name: str, source_type: str = SOURCE_UPLOAD) -> PipelineResult:
    return PipelineResult(
        source_name=name,
        transcription=TranscriptionResult(
            text=f"Transcript for {name}",
            language="en",
            segments=[TranscriptSegment(0.0, 2.0, "Hello")],
            duration=2.0,
            transcript_source="captions" if source_type == SOURCE_YOUTUBE else "whisper",
        ),
        summary=SummaryResult(
            summary=f"Summary of {name}",
            key_points=["A"],
            chapters=[Chapter(0.0, "Intro", "Opening")],
        ),
        source_type=source_type,
        source_url="https://youtu.be/dQw4w9WgXcQ" if source_type == SOURCE_YOUTUBE else None,
    )


def test_build_jobs_mixes_uploads_and_urls():
    class FakeUpload:
        def __init__(self, name: str):
            self.name = name

        def getvalue(self) -> bytes:
            return b"bytes"

    jobs = app_module.build_jobs(
        [FakeUpload("a.mp4")],
        "https://www.youtube.com/watch?v=aaaaaaaaaaa\nhttps://youtu.be/bbbbbbbbbbb",
    )
    assert len(jobs) == 3
    assert jobs[0].source_type == SOURCE_UPLOAD
    assert jobs[1].source_type == SOURCE_YOUTUBE
    assert jobs[2].source_type == SOURCE_YOUTUBE


def test_run_batch_continues_after_mixed_failures(monkeypatch):
    class Progress:
        def __init__(self):
            self.values = []

        def progress(self, value):
            self.values.append(value)

    class Status:
        def info(self, message):
            pass

        def warning(self, message):
            pass

        def empty(self):
            pass

    def fake_upload(**kwargs):
        if kwargs["filename"] == "bad.mp4":
            raise app_module.MediaError("bad upload")
        return _result(kwargs["filename"], SOURCE_UPLOAD)

    def fake_youtube(**kwargs):
        if "fail" in kwargs["url"]:
            raise app_module.YouTubeError("bad url")
        return _result("yt-ok", SOURCE_YOUTUBE)

    monkeypatch.setattr(app_module, "run_upload_pipeline", fake_upload)
    monkeypatch.setattr(app_module, "run_youtube_pipeline", fake_youtube)

    jobs = [
        JobItem(SOURCE_UPLOAD, "good.mp4", upload_name="good.mp4", upload_bytes=b"x"),
        JobItem(SOURCE_UPLOAD, "bad.mp4", upload_name="bad.mp4", upload_bytes=b"x"),
        JobItem(SOURCE_YOUTUBE, "yt", youtube_url="https://youtu.be/okokkookoko"),
        JobItem(SOURCE_YOUTUBE, "yt-fail", youtube_url="https://youtu.be/failfailfa1"),
    ]
    progress = Progress()
    items = app_module.run_batch(
        jobs=jobs,
        whisper_model="base",
        summarizer_model="facebook/bart-large-cnn",
        language=None,
        summary_style="detailed_notes",
        enable_meeting=True,
        translate_notes=False,
        translate_target="en",
        overall_progress=progress,
        status=Status(),
    )
    assert [item.success for item in items] == [True, False, True, False]
    assert items[1].error == "bad upload"
    assert items[3].error == "bad url"
    assert progress.values[-1] == 1.0
