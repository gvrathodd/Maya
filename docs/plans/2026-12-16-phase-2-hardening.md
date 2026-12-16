# Maya Phase 2 Hardening Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Add desktop window/app lifecycle management, universal media key controls, relative volume/brightness adjustments, system telemetry, and offline `FAST` shortcuts to Phase 2 without adding heavy dependencies.

**Architecture:** Use `ctypes.windll.user32` and `psutil` inside `maya/skills/apps.py`, `maya/skills/media.py`, and `maya/skills/system.py`. Keep `force_close_app`, `delete_file`, and `overwrite_document` strictly outside `SAFE` in `maya/brain.py`, and enforce a hardcoded protected-process blocklist + self-PID/parent-PID exclusion in both `close_app` and `force_close_app`.

**Tech Stack:** Python 3.12, `ctypes`, `psutil`, `fastmcp>=4.2.9,<5`, `pytest`, `pytest-asyncio`.

---

### Task 1: Harden `maya/skills/apps.py` (Window & Process Lifecycle)

**Files:**
- Modify: `maya/skills/apps.py`
- Modify: `tests/test_skills.py`

**Step 1: Write failing tests in `tests/test_skills.py`**
- Mock `_enumerate_windows` / `EnumWindows`, `PostMessageW`, `ShowWindow`, `SetForegroundWindow`, `IsIconic`, `psutil.process_iter`, `os.getpid`, and `os.getppid`.
- Test `list_open_apps`, `close_app` (matching title + process + aliases including UWP `ApplicationFrameHost.exe` and refusing protected processes / Maya PID), `force_close_app` (terminating matching processes, refusing protected blocklist + Maya PID + parent PID), and `manage_window` (`focus`, `minimize`, `maximize`, `restore`).

**Step 2: Run `uv run pytest tests/test_skills.py -v` to verify RED**

**Step 3: Implement `list_open_apps`, `close_app`, `force_close_app`, `manage_window` in `maya/skills/apps.py`**

**Step 4: Run `uv run pytest tests/test_skills.py -v` to verify GREEN**

---

### Task 2: Extend `maya/skills/media.py` & `maya/skills/system.py`

**Files:**
- Modify: `maya/skills/media.py`
- Modify: `maya/skills/system.py`
- Modify: `tests/test_skills.py`

**Step 1: Write failing tests in `tests/test_skills.py`**
- Mock `ctypes.windll.user32.keybd_event` for `media_control` (`play_pause`, `next`, `previous`).
- Mock `pycaw` / `sbc` / `psutil` for `adjust_volume` (clamping `[0, 100]`), `adjust_brightness` (clamping `[0, 100]`), and `system_stats`.

**Step 2: Run `uv run pytest tests/test_skills.py -v` to verify RED**

**Step 3: Implement `media_control`, `adjust_volume`, `adjust_brightness`, `system_stats`**

**Step 4: Run `uv run pytest tests/test_skills.py -v` to verify GREEN**

---

### Task 3: Update `maya/brain.py`, `maya/main.py`, `tests/test_brain.py`, and `tests/eval_dataset.jsonl`

**Files:**
- Modify: `maya/brain.py`
- Modify: `maya/main.py`
- Modify: `tests/test_brain.py`, `tests/eval_dataset.jsonl`

**Step 1: Write failing tests**
- Assert new non-destructive tools are in `SAFE` and `force_close_app`, `delete_file`, `overwrite_document` are NOT in `SAFE`.
- Test `FAST` commands (`"Hey, Maya, pause music"`, `"system stats"`, `"battery status"`) in `process_turn`.

**Step 2: Run `uv run pytest -v` to verify RED**

**Step 3: Update `maya/brain.py`, `maya/main.py`, and `tests/eval_dataset.jsonl`**

**Step 4: Run `uv run pytest -v` to verify GREEN**
