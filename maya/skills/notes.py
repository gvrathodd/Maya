import asyncio
import json
import os
import re
import subprocess
import uuid
import winsound
from datetime import datetime, timedelta
from pathlib import Path

from fastmcp import FastMCP

mcp = FastMCP("notes")

_ACTIVE_TASKS: set[asyncio.Task] = set()
_ACTIVE_TIMERS: dict[str, dict] = {}
_CACHED_SHORT_DATE_FMT: str | None = None

_RELATIVE_RE = re.compile(
    r"^\s*in\s+(\d+)\s*(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)\s*$",
    re.IGNORECASE,
)

_NOTIFY_PS1 = r'''param(
    [string]$Title = "Maya",
    [string]$Message = "",
    [string]$Kind = "reminder",
    [string]$TaskName = ""
)
$ErrorActionPreference = "SilentlyContinue"
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$escTitle = [System.Security.SecurityElement]::Escape($Title)
$escMsg = [System.Security.SecurityElement]::Escape($Message)
if ($Kind -eq "alarm") {
    $xmlStr = '<toast scenario="alarm"><visual><binding template="ToastGeneric"><text>{0}</text><text>{1}</text></binding></visual><audio src="ms-winsoundevent:Notification.Looping.Alarm" loop="true"/></toast>' -f $escTitle, $escMsg
} else {
    $xmlStr = '<toast><visual><binding template="ToastGeneric"><text>{0}</text><text>{1}</text></binding></visual><audio src="ms-winsoundevent:Notification.Default"/></toast>' -f $escTitle, $escMsg
}
$doc = New-Object Windows.Data.Xml.Dom.XmlDocument
$doc.LoadXml($xmlStr)
$toast = [Windows.UI.Notifications.ToastNotification]::new($doc)
$appId = "{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe"
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($appId).Show($toast)
if ($TaskName) {
    schtasks /Delete /TN $TaskName /F | Out-Null
}
'''


def _data_dir() -> Path:
    base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    data_dir = base / "maya"
    data_dir.mkdir(parents=True, exist_ok=True)
    return data_dir


def _notes_file() -> Path:
    notes_dir = _data_dir() / "notes"
    notes_dir.mkdir(parents=True, exist_ok=True)
    return notes_dir / "notes.json"


def _schedules_file() -> Path:
    return _data_dir() / "schedules.json"


def _ensure_notify_script() -> Path:
    script = _data_dir() / "notify.ps1"
    if not script.is_file() or script.read_text(encoding="utf-8") != _NOTIFY_PS1:
        script.write_text(_NOTIFY_PS1, encoding="utf-8")
    return script


def _load_schedules() -> list[dict]:
    path = _schedules_file()
    if not path.exists():
        return []
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else []
    except Exception:
        return []


def _save_schedules(items: list[dict]) -> None:
    _schedules_file().write_text(json.dumps(items, indent=2), encoding="utf-8")


def _short_date_format() -> str:
    global _CACHED_SHORT_DATE_FMT
    if _CACHED_SHORT_DATE_FMT is not None:
        return _CACHED_SHORT_DATE_FMT
    try:
        proc = subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "[System.Globalization.CultureInfo]::CurrentCulture.DateTimeFormat.ShortDatePattern",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        pattern = proc.stdout.strip()
        if pattern.lower().startswith("d"):
            _CACHED_SHORT_DATE_FMT = "%d/%m/%Y"
        elif pattern.lower().startswith("y"):
            _CACHED_SHORT_DATE_FMT = "%Y-%m-%d"
        else:
            _CACHED_SHORT_DATE_FMT = "%m/%d/%Y"
    except Exception:
        _CACHED_SHORT_DATE_FMT = "%m/%d/%Y"
    return _CACHED_SHORT_DATE_FMT


def _show_toast(title: str, message: str, kind: str = "reminder") -> None:
    try:
        script = _ensure_notify_script()
        subprocess.run(
            [
                "powershell",
                "-NoProfile",
                "-WindowStyle",
                "Hidden",
                "-ExecutionPolicy",
                "Bypass",
                "-File",
                str(script),
                "-Title",
                title,
                "-Message",
                message,
                "-Kind",
                kind,
            ],
            capture_output=True,
            text=True,
        )
    except Exception:
        pass


def _beep() -> None:
    try:
        winsound.Beep(880, 350)
    except Exception:
        try:
            winsound.MessageBeep()
        except Exception:
            pass


def cancel_all_tasks() -> None:
    """Cancel all pending in-session timer tasks (used during shutdown/tests)."""
    for task in list(_ACTIVE_TASKS):
        task.cancel()
    _ACTIVE_TASKS.clear()
    _ACTIVE_TIMERS.clear()


def _parse_schedule_time(time_str: str, now: datetime) -> datetime | None:
    raw = time_str.strip()
    rel = _RELATIVE_RE.match(raw)
    if rel:
        qty = int(rel.group(1))
        unit = rel.group(2).lower()
        if unit.startswith("s"):
            return now + timedelta(seconds=qty)
        if unit.startswith("m"):
            return now + timedelta(minutes=qty)
        return now + timedelta(hours=qty)

    tomorrow_prefix = False
    cleaned = raw
    if cleaned.lower().startswith("tomorrow"):
        tomorrow_prefix = True
        cleaned = re.sub(r"^\s*tomorrow(?:\s+at)?\s*", "", cleaned, flags=re.IGNORECASE)

    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S"):
        try:
            return datetime.strptime(cleaned, fmt)
        except ValueError:
            pass

    for fmt in ("%H:%M", "%H:%M:%S", "%I:%M %p", "%I:%M%p", "%I %p", "%I%p"):
        try:
            parsed = datetime.strptime(cleaned.upper(), fmt)
            target = now.replace(
                hour=parsed.hour,
                minute=parsed.minute,
                second=parsed.second,
                microsecond=0,
            )
            if tomorrow_prefix:
                if target <= now + timedelta(days=1):
                    target = (now + timedelta(days=1)).replace(
                        hour=parsed.hour,
                        minute=parsed.minute,
                        second=parsed.second,
                        microsecond=0,
                    )
            elif target <= now:
                target += timedelta(days=1)
            return target
        except ValueError:
            pass
    return None


def _schedule_windows_task(
    kind: str,
    time_str: str,
    label: str,
    title: str,
) -> str:
    now = datetime.now()
    target = _parse_schedule_time(time_str, now)
    if target is None:
        return (
            f"Could not parse time '{time_str}'. "
            "Try e.g. '11:15 PM', '7 AM', 'in 20 minutes', or 'YYYY-MM-DD HH:MM'."
        )
    if target <= now:
        return f"Requested time '{time_str}' is in the past."

    entry_id = uuid.uuid4().hex[:8]
    prefix = "MayaAlarm" if kind == "alarm" else "MayaReminder"
    task_name = f"{prefix}_{entry_id}"
    clean_label = label.strip() or kind.capitalize()
    script = _ensure_notify_script()

    safe_title = title.replace('"', "'")
    safe_msg = clean_label.replace('"', "'")
    tr_cmd = (
        f'powershell.exe -NoProfile -WindowStyle Hidden -ExecutionPolicy Bypass '
        f'-File "{script}" -Title "{safe_title}" -Message "{safe_msg}" '
        f'-Kind {kind} -TaskName "{task_name}"'
    )
    date_str = target.strftime(_short_date_format())
    time_hhmm = target.strftime("%H:%M")

    proc = subprocess.run(
        [
            "schtasks",
            "/Create",
            "/TN",
            task_name,
            "/TR",
            tr_cmd,
            "/SC",
            "ONCE",
            "/ST",
            time_hhmm,
            "/SD",
            date_str,
            "/F",
        ],
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "schtasks failed").strip()
        return f"Failed to schedule {kind} via Windows Task Scheduler: {err}"

    schedules = _load_schedules()
    schedules.append(
        {
            "id": entry_id,
            "kind": kind,
            "label": clean_label,
            "trigger_at": target.isoformat(timespec="minutes"),
            "task_name": task_name,
        }
    )
    _save_schedules(schedules)
    notif_type = "Windows Alarm Notifications" if kind == "alarm" else "Windows Notifications"
    return (
        f"{kind.capitalize()} '{clean_label}' (#{entry_id}) scheduled for "
        f"{target:%Y-%m-%d %H:%M} via Windows Task Scheduler and {notif_type}."
    )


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
def set_alarm(time_str: str, label: str = "Alarm") -> str:
    """Schedule a persistent alarm via Windows Task Scheduler + Windows Alarm Notifications."""
    return _schedule_windows_task("alarm", time_str, label, "Maya Alarm")


@mcp.tool
def set_reminder(time_str: str, message: str) -> str:
    """Schedule a persistent reminder via Windows Task Scheduler + Windows Notifications."""
    return _schedule_windows_task("reminder", time_str, message, "Maya Reminder")


@mcp.tool
def list_alarms() -> str:
    """List scheduled persistent alarms and reminders."""
    now = datetime.now()
    active: list[dict] = []
    for item in _load_schedules():
        try:
            dt = datetime.fromisoformat(item["trigger_at"])
            if dt >= now - timedelta(minutes=1):
                active.append(item)
        except Exception:
            pass
    if not active:
        return "No active alarms or reminders."
    return "\n".join(
        f"- [{item['kind']}] #{item['id']} {item['label']} at {item['trigger_at']}"
        for item in active
    )


@mcp.tool
def cancel_alarm(alarm_id_or_label: str) -> str:
    """Cancel a persistent alarm or reminder by ID or label and remove its scheduled task."""
    needle = alarm_id_or_label.strip().lower()
    if not needle:
        return "Please specify an alarm ID or label."
    schedules = _load_schedules()
    kept: list[dict] = []
    cancelled: list[dict] = []
    for item in schedules:
        if item.get("id", "").lower() == needle or needle in item.get("label", "").lower():
            cancelled.append(item)
            subprocess.run(
                ["schtasks", "/Delete", "/TN", item["task_name"], "/F"],
                capture_output=True,
                text=True,
            )
        else:
            kept.append(item)
    if not cancelled:
        return f"No alarm or reminder found matching '{alarm_id_or_label}'."
    _save_schedules(kept)
    labels = ", ".join(f"{c['label']} (#{c['id']})" for c in cancelled)
    return f"Cancelled {labels}."


@mcp.tool
async def set_timer(seconds: int, label: str = "Timer") -> str:
    """Set a non-blocking countdown timer in seconds with native Windows toast + beep."""
    if seconds <= 0:
        return "Timer duration must be greater than 0 seconds."
    clean_label = label.strip() or "Timer"
    timer_id = uuid.uuid4().hex[:6]
    ends_at = datetime.now() + timedelta(seconds=seconds)

    async def _worker():
        try:
            await asyncio.sleep(seconds)
            _beep()
            _show_toast("Maya Timer", f"{clean_label} ({seconds}s) finished!", kind="reminder")
            print(f"\n[Maya Timer] {clean_label} ({seconds}s) finished!")
        finally:
            current = asyncio.current_task()
            if current is not None:
                _ACTIVE_TASKS.discard(current)
            _ACTIVE_TIMERS.pop(timer_id, None)

    task = asyncio.create_task(_worker())
    _ACTIVE_TASKS.add(task)
    _ACTIVE_TIMERS[timer_id] = {
        "id": timer_id,
        "label": clean_label,
        "ends_at": ends_at,
        "task": task,
    }
    task.add_done_callback(_ACTIVE_TASKS.discard)
    return f"Timer set for {seconds} seconds: {clean_label} (#{timer_id})"


@mcp.tool
def list_timers() -> str:
    """List active in-session countdown timers."""
    if not _ACTIVE_TIMERS:
        return "No active timers."
    now = datetime.now()
    lines = []
    for info in _ACTIVE_TIMERS.values():
        remaining = max(0, int((info["ends_at"] - now).total_seconds()))
        lines.append(f"- #{info['id']} {info['label']} ({remaining}s remaining)")
    return "\n".join(lines)


@mcp.tool
def cancel_timer(timer_id_or_label: str) -> str:
    """Cancel an active countdown timer by ID or label."""
    needle = timer_id_or_label.strip().lower()
    if not needle:
        return "Please specify a timer ID or label."
    matched = [
        tid
        for tid, info in _ACTIVE_TIMERS.items()
        if tid.lower() == needle or needle in info["label"].lower()
    ]
    if not matched:
        return f"No active timer found matching '{timer_id_or_label}'."
    cancelled = []
    for tid in matched:
        info = _ACTIVE_TIMERS.pop(tid)
        info["task"].cancel()
        _ACTIVE_TASKS.discard(info["task"])
        cancelled.append(f"{info['label']} (#{tid})")
    return f"Cancelled timer {', '.join(cancelled)}."
