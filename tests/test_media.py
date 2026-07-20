"""Media helper tests that do not require FFmpeg binary for validation paths."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from services.media import MediaError, temporary_workspace, validate_video_filename


def test_validate_video_filename_accepts_supported():
    assert validate_video_filename("demo.MP4") == "demo.MP4"
    assert validate_video_filename(r"C:\\uploads\\talk.mov") == "talk.mov"


def test_validate_video_filename_rejects_bad_types():
    with pytest.raises(MediaError):
        validate_video_filename("notes.pdf")
    with pytest.raises(MediaError):
        validate_video_filename("")


def test_temporary_workspace_creates_and_cleans():
    with temporary_workspace() as workspace:
        assert workspace.exists()
        marker = workspace / "marker.txt"
        marker.write_text("ok", encoding="utf-8")
        assert marker.exists()
        path = workspace
    assert not path.exists()
