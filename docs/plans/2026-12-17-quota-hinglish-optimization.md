# Maya Quota & Hinglish Optimization Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Eliminate unnecessary Gemini API calls via an expanded offline regex router (`maya/fast_router.py`), cap conversation history safely at `MAYA_MAX_HISTORY_TURNS`, stop local Whisper from translating Hindi into English (`small.en`), and attach selective `input_audio` WAV clips to Gemini for media/Hinglish commands without storing audio in history or sending it to Qwen.

**Architecture:** `maya/fast_router.py` routes clear single-intent non-destructive commands locally (0 API calls) while bailing out on compound/browser/destructive/media-search queries. `maya/brain.py` adds `trim_history` on `"role": "user"` boundaries and optional `audio_wav_b64` multimodal user turns on Gemini only. `maya/voice/recorder.py` adds stdlib `encode_wav_base64`, `maya/voice/stt.py` defaults to `small.en` (omitting `language` for `.en` models), `maya/voice/listener.py` returns `(text, audio)`, and `maya/main.py` wires `try_fast_route` + `GEMINI_AUDIO_MODE` gating (`media`/`always`/`off`).

**Tech Stack:** Python 3.12 stdlib (`re`, `io`, `wave`, `base64`), `uv`, `faster-whisper`, `openai`, `fastmcp`, `pytest`, `pytest-asyncio`.

---

### Task 1: Offline Zero-Quota Router (`maya/fast_router.py`)
- Create `tests/test_fast_router.py` covering all offline routes (system, volume, brightness, media, timers, single-app open/close/window ops) AND all bailout guardrails (compound conjunctions, sites/browsers, pronouns `this`/`it`/`that`, destructive actions, `play ...`).
- Verify RED, implement `maya/fast_router.py`, verify GREEN.

### Task 2: Safe History Trimming & Multimodal `input_audio` (`maya/brain.py`)
- Add failing tests in `tests/test_brain.py` for `trim_history` (respecting `MAYA_MAX_HISTORY_TURNS` and never orphaning `"role": "tool"` messages) and `ask(..., audio_wav_b64=...)` (sends `input_audio` to Gemini, keeps plain text in `history`, strips `input_audio` on Qwen fallback).
- Verify RED, implement in `maya/brain.py`, verify GREEN.

### Task 3: Revert Whisper to `small.en`, Add `encode_wav_base64`, Return Audio from Listener
- Update `tests/test_voice.py` and `tests/test_listener.py` (RED) for `small.en` default (no `language` kwarg on `.en` models), `encode_wav_base64` valid 16 kHz mono 16-bit PCM WAV output, and `WakeListener.listen_for_command_with_audio`.
- Implement in `maya/voice/stt.py`, `maya/voice/recorder.py`, `maya/voice/listener.py`, `maya/voice/__init__.py`, verify GREEN.

### Task 4: Wire Router & Selective Audio Gating into `maya/main.py` & `.env.example`
- Add failing tests in `tests/test_voice.py` / `tests/test_brain.py` for `should_attach_audio` (`media`, `always`, `off`), `FAST` routing inside `process_turn` (0 `ask()` calls + history appended), and audio forwarding in voice mode.
- Implement in `maya/main.py` and `.env.example`, run `uv sync && uv run pytest -v`, verify GREEN.
