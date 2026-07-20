# AI Video Summarizer

Streamlit app that turns uploaded videos and public YouTube URLs into transcripts, styled summaries, meeting notes, searchable jump-to-time transcripts, and optional Ask-the-video Q&A — all local-first.

## What it does

1. Upload **one or more** videos (`mp4`, `mov`, `mkv`, `avi`, `webm`, `m4v`) and/or paste **YouTube URLs**
2. For uploads: extract mono 16 kHz WAV audio with **FFmpeg**, then transcribe with **Whisper**
3. For YouTube: prefer available **captions** when present; otherwise download audio with **yt-dlp** and run Whisper
4. Summarize with local **Hugging Face Transformers** (DistilBART by default)
5. Apply a **summary style preset** (short bullets, detailed notes, exam notes, executive brief)
6. Optionally extract **meeting/lecture insights** (action items, decisions, questions, deadlines)
7. Search the timed transcript and jump to YouTube timestamps (uploads highlight the matching time)
8. Ask questions about a video with local **extractive Q&A**
9. Optionally **translate notes after summarization** (summary / key points / meeting notes only — not the full transcript)
10. Export TXT/PDF reports, plus a ZIP of all successful batch reports

Items are processed **sequentially** so RAM stays bounded.

## Project layout

```text
ai-video-summarizer/
├── app.py
├── requirements.txt
├── README.md
├── services/
│   ├── media.py
│   ├── transcription.py
│   ├── summarization.py
│   ├── meeting.py
│   ├── qa.py
│   ├── translation.py
│   ├── youtube.py
│   ├── export.py
│   └── models.py
└── tests/
```

## Prerequisites

- **Python 3.10+** (3.11–3.12 recommended)
- **FFmpeg** installed / discoverable
- Internet access for YouTube URLs (`yt-dlp`) and optional note translation
- Enough disk/RAM for Whisper + summarizer + (optional) Q&A model downloads

### Install FFmpeg on Windows

```powershell
winget install Gyan.FFmpeg --source winget
```

## Setup

```powershell
cd "C:\Users\User\Desktop\Git Projects\AI Video Summarizer"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Run the app

```powershell
python -m streamlit run app.py
```

Open the local URL (usually `http://localhost:8501`).

After changing files under `services/` or `app.py`, fully restart Streamlit (`Ctrl+C`, then run again) so imports are not stale.

## Phase 1 features

### Summary style presets

Choose a style in the sidebar. DistilBART still produces the core summary; the app reshapes it into short bullets, detailed notes, exam-style numbered notes, or an executive brief — no chat LLM required.

### Meeting / lecture insights

Enable **Meeting / lecture insights** to extract action items, decisions, questions, and deadlines from timed segments. Results appear in the **Meeting Notes** tab and in TXT/PDF exports.

### Ask the video

The **Ask the video** tab runs local extractive Q&A (`distilbert-base-cased-distilled-squad`) over retrieved transcript windows. The first ask downloads the model (one-time). Use **Preload models** in the sidebar to fetch it early.

### Searchable transcript

In the **Transcript** tab, search filters timed segments. YouTube results include jump links (`&t=`). Uploads highlight the matching timestamp (Streamlit cannot reliably seek arbitrary uploaded players).

### Translate notes after summarization

Optional sidebar toggle translates only the final notes bundle (styled summary, key points, chapter titles/summaries, meeting insights) via free `deep-translator` Google web translation. The source transcript is never re-translated.

**Privacy note:** this optional step sends note text to Google’s free web translator over the internet. Disable it to keep everything fully local. If translation fails, originals are kept and a warning is shown.

## YouTube usage

1. Choose **YouTube URL** or **Both** in the input method control
2. Paste one public YouTube URL per line (`youtube.com` / `youtu.be` / Shorts)
3. Click **Summarize all**

### Captions-first behavior

- If usable captions exist (manual English preferred, then auto English, then any available language), the app builds the transcript from captions and **skips Whisper**
- If captions are missing or empty, the app downloads audio with `yt-dlp`, converts it with FFmpeg, and runs Whisper
- Temporary downloads are stored under the system temp folder and deleted after each item finishes

### Limitations

- Private, age-restricted, login-required, DRM-protected, or region-blocked videos may fail
- YouTube may occasionally block or throttle downloads
- Only process videos you have permission to access
- Caption quality varies; auto-captions can contain errors
- Browser/Streamlit memory still limits how many large uploads you can select at once

## Tests

```powershell
pytest -q
```

Unit tests mock YouTube/caption/translator/QA network calls and do not hit live services.

## Troubleshooting

| Problem | Fix |
| --- | --- |
| `FFmpeg was not found` | Install FFmpeg and restart the terminal |
| `yt-dlp is not installed` | `pip install -r requirements.txt` |
| Import errors after code changes | Fully restart Streamlit (`Ctrl+C`, then run again) |
| YouTube private / age-restricted | Use a public video or upload a local file instead |
| No captions + slow run | Expected: Whisper transcription of downloaded audio takes longer |
| Notes translation failed | Check internet; originals are kept |
| First Ask-the-video is slow | Model download; use **Preload models** once |

## Resume-style description

Developed an AI-powered Video Summarization System using Whisper, Transformers, yt-dlp, Python, and Streamlit. Implemented multi-source input (local uploads and YouTube URLs), captions-first transcription with Whisper fallback, summary style presets, meeting/lecture extraction, searchable transcripts, local Ask-the-video Q&A, optional post-summary note translation, sequential batch processing, and automated summary export.
