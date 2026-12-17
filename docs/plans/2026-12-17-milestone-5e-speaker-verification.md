# Milestone 5E (Speaker Verification — Only Your Voice) Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Restrict Maya's hands-free and tray voice pipelines to the enrolled laptop owner using CPU-only `sherpa-onnx` speaker embeddings (`wespeaker_en_voxceleb_resnet34_LM.onnx`), dropping non-owner speech before any router/tool/LLM execution while keeping confirmation gates intact.

**Architecture:** `maya/voice/speaker.py` provides `SpeakerVerifier` with atomic ONNX model caching under `%LOCALAPPDATA%\maya\speaker\models\`, L2-normalized embedding extraction, owner profile enrollment/reset/status in `%LOCALAPPDATA%\maya\speaker\owner_profile.json`, cosine verification (`0.7 * centroid + 0.3 * max_sample`), and interactive `--enroll` / `--verify-test` / `--status` / `--reset` CLI workflows. `WakeListener` gates both wake-word and follow-up clips via `SpeakerVerifier`, `SessionStats` logs and counts rejections (`rejected_speaker_count`), and `maya/main.py` / `maya/ui/tray.py` load the verifier cleanly when `SPEAKER_VERIFY=yes`.

**Tech Stack:** Python 3.12, `sherpa-onnx==2.0.4` (CPU, zero PyTorch), `numpy`, `sounddevice`, `pytest`, `uv`.

---

### Task 1: Dependency & Config (`.env.example`, `maya/voice/__init__.py`)

**Files:**
- Modify: `pyproject.toml` (`sherpa-onnx` installed via `uv add sherpa-onnx`, zero `torch`/`torchaudio`)
- Modify: `.env.example` (add `SPEAKER_VERIFY=no`, `SPEAKER_THRESHOLD=0.60`, `SPEAKER_MODEL_NAME=`, `SPEAKER_REJECT_REPLY=no`)
- Modify: `maya/voice/__init__.py` (export `SpeakerVerifier`)

---

### Task 2: `SpeakerVerifier` & CLI (`maya/voice/speaker.py`)

**Files:**
- Create: `maya/voice/speaker.py`
- Test: `tests/test_speaker.py`

**Step 1: Write failing tests in `tests/test_speaker.py`**
- Test L2 normalization & `extract_embedding` rejects empty or ultra-short (`< 0.4s`) clips cleanly (`None`) and feeds 16 kHz audio through `SpeakerEmbeddingExtractor` (`create_stream` -> `accept_waveform` -> `input_finished` -> `compute`).
- Test `ensure_model` downloads atomically (temp file -> rename) when uncached and reuses existing cached `.onnx` without network calls.
- Test `enroll()` saves `%LOCALAPPDATA%\maya\speaker\owner_profile.json` with `model_name`, `centroid`, `embeddings`, `sample_count`, `mean_intra_cosine`, `created_at`.
- Test `verify()` returns `(True, score)` for owner-aligned vectors (`>= threshold`), `(False, score)` for orthogonal/impostor vectors (`< threshold`), `(False, 0.0)` when no profile exists or `model_name` mismatches, and `(False, 0.0)` on short/empty audio.
- Test `load_active_speaker_verifier()` returns `None` when `SPEAKER_VERIFY=no`, warns cleanly and returns `None` without crashing when `SPEAKER_VERIFY=yes` has no enrolled profile, and returns loaded `SpeakerVerifier` when enrolled.
- Test CLI `--status` and `--reset` on `tmp_path` profile paths.

**Step 2: Run `uv run pytest tests/test_speaker.py -v` to verify failure (RED)**
**Step 3: Implement `maya/voice/speaker.py` and export in `maya/voice/__init__.py`**
**Step 4: Run `uv run pytest tests/test_speaker.py -v` to verify pass (GREEN)**

---

### Task 3: Wire Speaker Gating Into Runtime, WakeListener, Main & Tray

**Files:**
- Modify: `maya/runtime.py` (`SessionStats.rejected_speaker_count`, `record_rejected_speaker`)
- Modify: `maya/voice/listener.py` (`speaker_verifier` + `stats` gating on both initial wake and follow-up turns, silent rejection by default via `SPEAKER_REJECT_REPLY=no`)
- Modify: `maya/main.py` (load active `SpeakerVerifier` in `_run_hands_free_loop`, attach to `WakeListener`, keep `confirm_fn` invariant intact)
- Modify: `.env.example`
- Test: `tests/test_listener.py`, `tests/test_runtime.py`, `tests/test_speaker.py`

**Step 1: Write failing tests**
- `tests/test_runtime.py`: test `SessionStats.record_rejected_speaker` increments `rejected_speaker_count`, logs score/threshold to `maya.log`, and formats `summary()`.
- `tests/test_listener.py`: test `WakeListener` with active `speaker_verifier` accepts owner voice on initial wake + follow-up window, and silently drops impostor voice on **both** initial wake (never beeps / never speaks `"Yes?"`) and follow-up turns while incrementing `stats.rejected_speaker_count`.
- `tests/test_speaker.py` / `tests/test_voice.py`: test verified owner voice still passes through `confirm_fn` for destructive tools outside `SAFE`, and rejected voice incurs 0 `try_fast_route` / `ask()` / MCP calls.

**Step 2: Run affected tests to verify failure (RED)**
**Step 3: Implement changes in `maya/runtime.py`, `maya/voice/listener.py`, `maya/main.py`, `.env.example`**
**Step 4: Run `uv sync` and `uv run pytest -v` across the full suite; confirm `torch` / `torchaudio` are absent**
