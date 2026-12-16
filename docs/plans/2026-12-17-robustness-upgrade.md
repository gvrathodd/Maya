# Maya Robustness Upgrade Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Upgrade Maya's app discovery & ranking, browser-aware web opening/searching, app-aware file opening & clipboard access, persistent Windows Task Scheduler + WinRT toast alarms/reminders, and dynamic time-aware prompting.

**Architecture:** `maya/skills/apps.py` builds a unified cached app index (StartApps, Registry `App Paths`, `StartMenuInternet`, Start Menu `.lnk`), ranks matches with modifier penalties (`private`, `incognito`, `uninstall`, etc.), exposes `resolve_app_executable()` for `web.py` and `files.py`, and adds `get_active_window()` + `"this"` window targeting. `maya/skills/notes.py` persists schedules in `%LOCALAPPDATA%\maya\schedules.json` and drives `schtasks` + PowerShell WinRT toast notifications. `maya/brain.py` injects live local date/time into the system prompt per turn and enforces honest multi-step grounding.

**Tech Stack:** Python 3.12, `uv`, `winreg`, `ctypes`, `psutil`, `subprocess`, `fastmcp>=4.2.9,<5`, `pytest`, `pytest-asyncio`.

---

### Task 1: Smart App Discovery, Ranking & Active Window (`maya/skills/apps.py`)

**Files:**
- Modify: `maya/skills/apps.py`
- Modify: `tests/test_skills.py`

**Step 1: Write failing tests in `tests/test_skills.py` (RED)**
- Test unified discovery merging StartApps, Registry `App Paths`, `StartMenuInternet` browsers, and `.lnk` shortcuts.
- Test ranking: `"Zen"` beats `"Zen Private Browsing"` and `"Zen Browser"`, while `"Zen Private Browsing"` selects `"Zen Private Browsing"`.
- Test `resolve_app_executable("zen")` / `resolve_app_executable("vscode")` returns `.exe` paths.
- Test `get_active_window()` and `"close this"` / `"minimize this"` targeting the foreground window.
- Test `close_app("Zen private browsing")` closes only the Private Browsing window without closing normal Zen windows.

**Step 2: Run `uv run pytest tests/test_skills.py -v` to verify RED**
**Step 3: Implement unified discovery, ranking, `resolve_app_executable`, `get_active_window`, and modifier-aware `close_app`/`manage_window`**
**Step 4: Run `uv run pytest tests/test_skills.py -v` to verify GREEN**

---

### Task 2: Browser-Aware Web, App-Aware Files & Clipboard (`web.py`, `files.py`, `system.py`)

**Files:**
- Modify: `maya/skills/web.py`, `maya/skills/files.py`, `maya/skills/system.py`
- Modify: `tests/test_files_web_notes.py`, `tests/test_skills.py`

**Step 1: Write failing tests (RED)**
- `open_url("netflix.com", browser="zen")` auto-prefixes `https://` and launches `[zen_exe, "https://netflix.com"]` via `subprocess.Popen`; unknown browser returns error without opening default browser.
- `web_search("lofi", browser="zen", site="youtube")` opens YouTube search URL in Zen; `DEFAULT_BROWSER` env var used when `browser=None`.
- `open_path("notes.txt", app="vscode")` resolves executable and runs `subprocess.Popen([code_exe, ...])`; refuses silent fallback on unknown app; supports folder shorthands (`downloads`, `desktop`, `documents`, `pictures`, `screenshots`, `docs`).
- `get_clipboard()` and `set_clipboard()` via mocked PowerShell subprocess.

**Step 2: Run tests to verify RED**
**Step 3: Implement `web.py`, `files.py`, `system.py` upgrades**
**Step 4: Run tests to verify GREEN**

---

### Task 3: Persistent Alarms, Timers & WinRT Toasts (`maya/skills/notes.py`)

**Files:**
- Modify: `maya/skills/notes.py`
- Modify: `tests/test_files_web_notes.py`

**Step 1: Write failing tests (RED)**
- `set_alarm`, `list_alarms`, `cancel_alarm` persist to `%LOCALAPPDATA%\maya\schedules.json`, invoke mocked `schtasks /Create` & `/Delete`, generate WinRT alarm toast PowerShell script, and state clearly in the return message that Windows Task Scheduler / Alarm Notifications were used.
- `set_timer`, `list_timers`, `cancel_timer` manage active timers and trigger WinRT toast notifications on completion.
- `set_reminder` persists to `schedules.json` and registers mocked `schtasks` toast task.

**Step 2: Run `uv run pytest tests/test_files_web_notes.py -v` to verify RED**
**Step 3: Implement `notes.py` upgrades**
**Step 4: Run `uv run pytest tests/test_files_web_notes.py -v` to verify GREEN**

---

### Task 4: Time-Aware Brain, `.env.example`, and Eval Dataset

**Files:**
- Modify: `maya/brain.py`, `.env.example`, `tests/test_brain.py`, `tests/eval_dataset.jsonl`

**Step 1: Write failing tests in `tests/test_brain.py` (RED)**
- Verify system prompt dynamically includes current local date, day of week, and time plus browser/multi-step/honesty rules.
- Verify `SAFE` includes all new non-destructive tools and excludes `delete_file`, `overwrite_document`, `force_close_app`.

**Step 2: Run `uv run pytest -v` to verify RED**
**Step 3: Update `maya/brain.py`, `.env.example`, and `tests/eval_dataset.jsonl`**
**Step 4: Run `uv sync && uv run pytest -v` to verify GREEN**
