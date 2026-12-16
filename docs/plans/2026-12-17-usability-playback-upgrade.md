# Maya Usability & Playback Upgrade Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Upgrade Whisper STT for Indian English & Hinglish, add direct YouTube video playback + same-tab `SendInput` navigation, add Spotify user playlist tools + polished `media_control` replies, and ground `brain.py` for follow-ups and phonetic typos.

**Architecture:** `maya/voice/stt.py` switches default to multilingual `"small"` with `WHISPER_LANGUAGE` (default `"en"`) and `WHISPER_INITIAL_PROMPT`. `maya/skills/web.py` adds `_navigate_active_tab` (`manage_window(..., "focus")` + clipboard preserve/paste + `ctypes.windll.user32.SendInput` `Ctrl+L` -> `Ctrl+V` -> `Enter`), `reuse_tab` on `open_url`/`web_search`, and `play_youtube` (`urllib.request` `"videoId"` extraction with search fallback). `maya/skills/media.py` expands Spotify scopes and adds `list_spotify_playlists` and `play_spotify_playlist`. `maya/brain.py` adds the new tools to `SAFE` and updates `SYSTEM`.

**Tech Stack:** Python 3.12, `uv`, `faster-whisper`, `spotipy`, `ctypes.windll.user32.SendInput`, `urllib.request`, `pytest`, `pytest-asyncio`.

---

### Task 1: Indian English & Hinglish STT (`maya/voice/stt.py`, `.env.example`)
- Write failing tests in `tests/test_voice.py` for `WHISPER_MODEL=small` default, `WHISPER_LANGUAGE=en` / `"auto"` -> `None`, and `WHISPER_INITIAL_PROMPT`.
- Verify RED, implement in `maya/voice/stt.py` and `.env.example`, verify GREEN.

### Task 2: Same-Tab Navigation & Direct YouTube Playback (`maya/skills/web.py`)
- Write failing tests in `tests/test_files_web_notes.py` for `_navigate_active_tab` (clipboard restore + `SendInput` + fallback launch when browser not open), `open_url(..., reuse_tab=True)`, `web_search(..., reuse_tab=True)`, and `play_youtube` (`videoId` extraction, timeout/error fallback, `reuse_tab=True`).
- Verify RED, implement in `maya/skills/web.py`, verify GREEN.

### Task 3: Spotify Playlists & Polished `media_control` (`maya/skills/media.py`)
- Write failing tests in `tests/test_skills.py` for expanded Spotify scopes, `list_spotify_playlists`, `play_spotify_playlist` (fuzzy match, `"any"`, `"liked songs"`, non-premium, missing playlist), and natural `media_control` strings.
- Verify RED, implement in `maya/skills/media.py`, verify GREEN.

### Task 4: Brain Context/Phonetic Grounding & Evals (`maya/brain.py`, `tests/test_brain.py`, `tests/eval_dataset.jsonl`)
- Update `tests/test_brain.py` and `tests/eval_dataset.jsonl` (RED), update `maya/brain.py` `SAFE` and `SYSTEM` prompt, run `uv sync && uv run pytest -v` (GREEN).
