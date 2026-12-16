# Milestone 5A (Windows System Tray Daemon, Headless Logging & Native Confirmation UI) Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task.

**Goal:** Run Maya continuously as a quiet, single-instance Windows 11 System Tray daemon (`maya-tray` / `pythonw.exe -m maya.ui.tray`) with rotating file logging, headless stdio safety, a native top-most Win32 confirmation dialog (`No` by default), and live tray status/controls without altering existing CLI modes.

**Architecture:** `maya/runtime.py` provides rotating logging (`%LOCALAPPDATA%\maya\logs\maya.log`), headless stdio/excepthook redirection, session `FAST / Gemini` counters + latency recording, and a Win32 `CreateMutexW` `SingleInstanceLock`. `maya/ui/confirm.py` exposes `gui_confirm` (`MessageBoxW` with `MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_TOPMOST | MB_SETFOREGROUND`) and `make_gui_confirm(speaker)`. `maya/ui/tray.py` runs `pystray.Icon` on the main UI thread while a background daemon thread runs Maya's async hands-free voice loop with clean `Pause Mic / Resume Mic`, `Open Log File`, `Quit`, and `--install-startup` / `--remove-startup` support.

**Tech Stack:** Python 3.12, `pystray`, `pillow`, `ctypes.windll`, `logging.handlers.RotatingFileHandler`, `asyncio`, `pytest`, `uv`.

---

### Task 1: Add `pystray` dependency and `maya-tray` entrypoint

**Files:**
- Modify: `pyproject.toml`

**Step 1:** Run `uv add pystray`.
**Step 2:** Add `[project.gui-scripts]` with `maya-tray = "maya.ui.tray:main"` in `pyproject.toml` and run `uv sync`.

---

### Task 2: Rotating Session Logger, `redirect_stdio_to_log`, `SessionStats`, and `SingleInstanceLock` (`maya/runtime.py`)

**Files:**
- Create: `maya/runtime.py`
- Modify: `maya/main.py` (wire `SessionStats` / turn latency & traceback logging into `process_turn`)
- Test: `tests/test_runtime.py`

**Step 1: Write failing tests in `tests/test_runtime.py`**
- Test `get_log_path()` resolves `%LOCALAPPDATA%\maya\logs\maya.log`.
- Test `setup_logging()` configures a `RotatingFileHandler` with `maxBytes=2*1024*1024`, `backupCount=3`, UTF-8 encoding, and timestamps.
- Test `redirect_stdio_to_log()` replaces `sys.stdout` / `sys.stderr` when `None` (simulating `pythonw.exe`) so `print(...)` and uncaught `sys.excepthook` tracebacks write to `maya.log` without raising.
- Test `SessionStats.record_turn(...)` tracks `fast_count`, `gemini_count`, `error_count`, formats status summaries, and logs turn latency + route (`FAST` vs `Gemini`).
- Test `SingleInstanceLock` calls `CreateMutexW` + `GetLastError`: returns `True` when newly acquired (`GetLastError() == 0`), returns `False` and closes handle without releasing ownership when `GetLastError() == 183`, and releases/closes cleanly on `release()` / context exit.

**Step 2: Run tests to verify failure (`uv run pytest tests/test_runtime.py -v`)**
**Step 3: Implement `maya/runtime.py` and wire turn logging in `maya/main.py`**
**Step 4: Run `uv run pytest tests/test_runtime.py tests/test_brain.py -v` to verify pass**

---

### Task 3: Native Top-Most Win32 Confirmation Dialog (`maya/ui/confirm.py`)

**Files:**
- Create: `maya/ui/__init__.py`
- Create: `maya/ui/confirm.py`
- Test: `tests/test_tray.py` (confirmation dialog unit tests)

**Step 1: Write failing tests in `tests/test_tray.py`**
- Test `gui_confirm` calls `ctypes.windll.user32.MessageBoxW` with flags containing `MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_TOPMOST | MB_SETFOREGROUND`, readable summary including `tool_name` and target args, returning `True` only for `IDYES (6)` and `False` for `IDNO (7)` / `IDCANCEL (2)`.
- Test `make_gui_confirm(speaker)` speaks `"Please confirm in the popup dialog"` before calling `gui_confirm`, and returns its boolean result.

**Step 2: Run tests to verify failure (`uv run pytest tests/test_tray.py -v`)**
**Step 3: Implement `maya/ui/__init__.py` and `maya/ui/confirm.py`**
**Step 4: Run `uv run pytest tests/test_tray.py -v` to verify pass**

---

### Task 4: Listener Pause/Stop Hooks, `MayaTrayApp`, and Startup Shortcut CLI (`maya/voice/listener.py`, `maya/main.py`, `maya/ui/tray.py`)

**Files:**
- Modify: `maya/voice/listener.py` (clean `stop_event`, `pause_event`, `on_state_change` support without breaking existing signatures)
- Modify: `maya/main.py` (`_run_hands_free_loop` optional `confirm_fn`, `stop_event`, `pause_event`, `on_state_change`, `stats`)
- Create: `maya/ui/tray.py` (`create_tray_icon_image`, `MayaTrayApp`, `--install-startup`, `--remove-startup`, `main`)
- Test: `tests/test_tray.py`

**Step 1: Write failing tests in `tests/test_tray.py`**
- Test `create_tray_icon_image` renders distinct `64x64` RGBA `PIL.Image.Image` icons for `"idle"`, `"listening"`, `"speaking"`, and `"muted"`.
- Test `MayaTrayApp` menu construction (`status` disabled item showing state & `FAST / Gemini` counts, `Pause Mic` / `Resume Mic`, `Open Log File`, `Quit`), Pause/Resume toggle flips `pause_event` + updates state/icon/menu, `Open Log File` ensures log exists and calls `os.startfile`, and `Quit` sets `stop_event`, cancels background tasks, and calls `icon.stop()`.
- Test `MayaTrayApp.run()` acquires `SingleInstanceLock`, starts background daemon loop wired with `make_gui_confirm`, exits cleanly with code `0` without starting tray/loop if duplicate instance lock fails, and releases the mutex on exit.
- Test `--install-startup` and `--remove-startup` invoke PowerShell `WScript.Shell` / delete `%APPDATA%\Microsoft\Windows\Start Menu\Programs\Startup\Maya.lnk` pointing to `.venv\Scripts\pythonw.exe` `-m maya.ui.tray` without writing real Startup shortcuts.

**Step 2: Run tests to verify failure (`uv run pytest tests/test_tray.py -v`)**
**Step 3: Implement listener/main hooks and `maya/ui/tray.py`**
**Step 4: Run `uv run pytest -v` across the full suite and verify all tests pass**
