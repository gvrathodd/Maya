import asyncio
import json
import os
import winsound
from datetime import datetime, timedelta
from pathlib import Path

from fastmcp import FastMCP

mcp = FastMCP("notes")

_ACTIVE_TASKS: set[asyncio.Task] = set()


def _notes_file() -> Path:
    base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    notes_dir = base / "maya" / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    return notes_dir / "notes.json"


def _beep() -> None:
    try:
        winsound.Beep(880, 350)
    except Exception:
        try:
            winsound.MessageBeep()
        except Exception:
            pass


def cancel_all_tasks() -> None:
    """Cancel all pending timer/reminder tasks (used during shutdown/tests)."""
    for task in list(_ACTIVE_TASKS):
        task.cancel()
    _ACTIVE_TASKS.clear()


def _schedule_notification(delay: float, notification: str) -> None:
    async def _worker():
        try:
            await asyncio.sleep(delay)
            _beep()
            print(f"\n{notification}")
        finally:
            current = asyncio.current_task()
            if current is not None:
                _ACTIVE_TASKS.discard(current)

    task = asyncio.create_task(_worker())
    _ACTIVE_TASKS.add(task)
    task.add_done_callback(_ACTIVE_TASKS.discard)


def _parse_reminder_time(time_str: str, now: datetime) -> datetime | None:
    raw = time_str.strip()
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(raw, fmt)
        except ValueError:
            pass

    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I %p"):
        try:
            parsed = datetime.strptime(raw.upper(), fmt)
            target = now.replace(
                hour=parsed.hour,
                minute=parsed.minute,
                second=parsed.second,
                microsecond=0,
            )
            if target <= now:
                target += timedelta(days=1)
            return target
        except ValueError:
            pass
    return None


@mcp.tool
def save_note(title: str, content: str) -> str:
    """Save a note locally in %LOCALAPPDATA%\\maya\\notes\\notes.json."""
    path = _notes_file()
    notes = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    notes.append(
        {
            "title": title.strip() or "Untitled",
            "content": content,
            "created_at": datetime.now().isoformat(timespec="seconds"),
        }
    )
    path.write_text(json.dumps(notes, indent=2), encoding="utf-8")
    return f"Saved note '{title.strip() or 'Untitled'}'"


@mcp.tool
def list_notes() -> str:
    """List saved notes from local storage."""
    path = _notes_file()
    if not path.exists():
        return "No notes saved yet."
    notes = json.loads(path.read_text(encoding="utf-8"))
    if not notes:
        return "No notes saved yet."
    return "\n".join(
        f"- {n['title']} ({n['created_at']}): {n['content']}" for n in notes
    )


@mcp.tool
async def set_timer(seconds: int, label: str = "Timer") -> str:
    """Set a non-blocking countdown timer in seconds."""
    if seconds <= 0:
        return "Timer duration must be greater than 0 seconds."
    clean_label = label.strip() or "Timer"
    _schedule_notification(seconds, f"[Maya Timer] {clean_label} ({seconds}s) finished!")
    return f"Timer set for {seconds} seconds: {clean_label}"


@mcp.tool
async def set_reminder(time_str: str, message: str) -> str:
    """Set a non-blocking reminder for a time (e.g. '18:00', '6:30 PM', or 'YYYY-MM-DD HH:MM')."""
    now = datetime.now()
    target = _parse_reminder_time(time_str, now)
    if target is None:
        return f"Could not parse time '{time_str}'. Try e.g. '18:00' or '6:30 PM'."
    delay = (target - now).total_seconds()
    if delay <= 0:
        return f"Reminder time '{time_str}' is in the past."
    clean_msg = message.strip() or "Reminder"
    _schedule_notification(
        delay, f"[Maya Reminder] {clean_msg} (scheduled for {target:%H:%M})"
    )
    return f"Reminder set for {target:%Y-%m-%d %H:%M}: {clean_msg}"
