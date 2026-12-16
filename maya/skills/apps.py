import ctypes
import ctypes.wintypes
import difflib
import json
import os
import subprocess
from typing import Literal

import psutil
from fastmcp import FastMCP

mcp = FastMCP("apps")

ALIASES = {
    "vscode": "visual studio code",
    "vs code": "visual studio code",
    "code": "visual studio code",
    "word": "word",
    "excel": "excel",
    "edge": "microsoft edge",
    "chrome": "google chrome",
    "whatsapp": "whatsapp",
    "terminal": "terminal",
    "wt": "terminal",
    "settings": "settings",
    "calc": "calculator",
    "zen": "zen",
}

PROCESS_ALIASES: dict[str, set[str]] = {
    "zen": {"zen", "zen.exe", "zen browser"},
    "vscode": {"visual studio code", "code.exe"},
    "vs code": {"visual studio code", "code.exe"},
    "code": {"visual studio code", "code.exe"},
    "chrome": {"google chrome", "chrome.exe"},
    "edge": {"microsoft edge", "msedge.exe"},
    "word": {"word", "winword.exe"},
    "excel": {"excel", "excel.exe"},
    "spotify": {"spotify", "spotify.exe"},
    "calc": {"calculator", "calculatorapp.exe", "calc.exe"},
    "calculator": {"calculator", "calculatorapp.exe", "calc.exe"},
    "notepad": {"notepad", "notepad.exe"},
    "terminal": {"terminal", "windows terminal", "windowsterminal.exe"},
    "wt": {"terminal", "windows terminal", "windowsterminal.exe"},
    "whatsapp": {"whatsapp", "whatsapp.exe"},
    "settings": {"settings", "systemsettings.exe"},
}

PROTECTED_PROCESSES = {
    "system",
    "registry",
    "smss.exe",
    "csrss.exe",
    "wininit.exe",
    "winlogon.exe",
    "services.exe",
    "lsass.exe",
    "svchost.exe",
    "dwm.exe",
    "explorer.exe",
}

WM_CLOSE = 0x0010
SW_MAXIMIZE = 3
SW_MINIMIZE = 6
SW_RESTORE = 9

_APPS_CACHE: dict[str, tuple[str, str]] | None = None


def _protected_pids() -> set[int]:
    pids = {os.getpid()}
    ppid = os.getppid()
    if ppid:
        pids.add(ppid)
    return pids


def _is_protected(pid: int, proc_name: str) -> bool:
    return pid in _protected_pids() or proc_name.strip().lower() in PROTECTED_PROCESSES


def _match_terms(name: str) -> set[str]:
    query = name.strip().lower()
    terms = {query}
    if query in ALIASES:
        terms.add(ALIASES[query])
    if query in PROCESS_ALIASES:
        terms.update(PROCESS_ALIASES[query])
    if query.endswith(".exe"):
        terms.add(query[:-4])
    return {t for t in terms if t}


def _matches_window(terms: set[str], title: str, proc_name: str) -> bool:
    title_l = title.lower()
    proc_l = proc_name.lower()
    proc_stem = proc_l[:-4] if proc_l.endswith(".exe") else proc_l
    return any(
        t == proc_l or t == proc_stem or t in title_l or (len(t) >= 3 and t in proc_l)
        for t in terms
    )


def _matches_process(terms: set[str], proc_name: str) -> bool:
    proc_l = proc_name.lower()
    proc_stem = proc_l[:-4] if proc_l.endswith(".exe") else proc_l
    return any(
        t == proc_l or t == proc_stem or (len(t) >= 3 and t in proc_l)
        for t in terms
    )


def _enumerate_windows() -> list[tuple[int, int, str, str]]:
    """Return [(hwnd, pid, title, proc_name), ...] for visible titled windows."""
    user32 = ctypes.windll.user32
    wndenumproc = ctypes.WINFUNCTYPE(
        ctypes.c_bool, ctypes.wintypes.HWND, ctypes.wintypes.LPARAM
    )
    windows: list[tuple[int, int, str, str]] = []

    def _callback(hwnd, _lparam):
        if not user32.IsWindowVisible(hwnd):
            return True
        length = user32.GetWindowTextLengthW(hwnd)
        if length <= 0:
            return True
        buf = ctypes.create_unicode_buffer(length + 1)
        user32.GetWindowTextW(hwnd, buf, length + 1)
        title = buf.value.strip()
        if not title:
            return True
        pid_c = ctypes.wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_c))
        pid = int(pid_c.value)
        try:
            proc_name = psutil.Process(pid).name()
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            proc_name = "unknown"
        windows.append((int(hwnd), pid, title, proc_name))
        return True

    user32.EnumWindows(wndenumproc(_callback), 0)
    return windows


def _load_apps(force: bool = False) -> dict[str, tuple[str, str]]:
    """Load and cache installed Windows StartApps as lowercase_name -> (Name, AppID)."""
    global _APPS_CACHE
    if _APPS_CACHE is not None and not force:
        return _APPS_CACHE

    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-StartApps | ConvertTo-Json"],
        capture_output=True,
        text=True,
        check=True,
    )
    raw = json.loads(proc.stdout or "[]")
    items = [raw] if isinstance(raw, dict) else raw
    index: dict[str, tuple[str, str]] = {}
    for entry in items:
        display = str(entry.get("Name", "")).strip()
        app_id = str(entry.get("AppID", "")).strip()
        if display and app_id:
            index[display.lower()] = (display, app_id)
    _APPS_CACHE = index
    return index


@mcp.tool
def open_app(name: str) -> str:
    """Open any installed Windows application by name or common alias."""
    query = name.strip().lower()
    if not query:
        return "Please provide an app name."
    query = ALIASES.get(query, query)

    apps = _load_apps()
    if query in apps:
        display, app_id = apps[query]
        os.startfile(f"shell:AppsFolder\\{app_id}")
        return f"Opened {display}"

    candidates = list(apps.keys())
    matches = difflib.get_close_matches(query, candidates, n=1, cutoff=0.65)
    if matches:
        display, app_id = apps[matches[0]]
        os.startfile(f"shell:AppsFolder\\{app_id}")
        return f"Opened {display}"

    close = difflib.get_close_matches(query, candidates, n=3, cutoff=0.3)
    if close:
        suggestions = ", ".join(apps[k][0] for k in close)
        return f"App not found: {name}. Close matches: {suggestions}."
    return f"App not found: {name}."


@mcp.tool
def list_open_apps() -> str:
    """List currently visible open application windows and their process names."""
    windows = _enumerate_windows()
    if not windows:
        return "No open application windows found."
    return "\n".join(f"- {title} ({proc})" for _, _, title, proc in windows)


@mcp.tool
def close_app(name: str) -> str:
    """Gracefully close visible windows matching an app name, alias, or window title."""
    terms = _match_terms(name)
    if not terms:
        return "Please provide an app name."

    user32 = ctypes.windll.user32
    closed = 0
    protected_hit = False
    for hwnd, pid, title, proc_name in _enumerate_windows():
        if not _matches_window(terms, title, proc_name):
            continue
        if _is_protected(pid, proc_name):
            protected_hit = True
            continue
        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
        closed += 1

    if closed:
        return f"Sent close signal to {closed} window(s) matching '{name}'."
    if protected_hit:
        return f"Refused: '{name}' is a protected system or Maya process."
    return f"No open window found matching '{name}'."


@mcp.tool
def force_close_app(name: str) -> str:
    """Force-terminate matching processes when an app is frozen. Always asks confirmation."""
    terms = _match_terms(name)
    if not terms:
        return "Please provide an app name."

    if any(t in PROTECTED_PROCESSES or f"{t}.exe" in PROTECTED_PROCESSES for t in terms):
        return f"Refused: '{name}' is a protected system or Maya process."

    terminated = 0
    protected_hit = False
    seen_pids: set[int] = set()

    for proc in psutil.process_iter(["pid", "name"]):
        try:
            pid = int(proc.info["pid"])
            proc_name = str(proc.info.get("name") or "")
        except (KeyError, TypeError, psutil.NoSuchProcess, psutil.AccessDenied):
            continue
        if not _matches_process(terms, proc_name):
            continue
        if _is_protected(pid, proc_name):
            protected_hit = True
            continue
        try:
            proc.terminate()
            seen_pids.add(pid)
            terminated += 1
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            pass

    if not terminated and not protected_hit:
        for _, pid, title, proc_name in _enumerate_windows():
            if pid in seen_pids or proc_name.lower() == "applicationframehost.exe":
                continue
            if not _matches_window(terms, title, proc_name):
                continue
            if _is_protected(pid, proc_name):
                protected_hit = True
                continue
            try:
                psutil.Process(pid).terminate()
                seen_pids.add(pid)
                terminated += 1
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

    if terminated:
        return f"Force closed {terminated} process(es) matching '{name}'."
    if protected_hit:
        return f"Refused: '{name}' is a protected system or Maya process."
    return f"No running process found matching '{name}'."


@mcp.tool
def manage_window(
    name: str,
    action: Literal["focus", "minimize", "maximize", "restore"],
) -> str:
    """Focus, minimize, maximize, or restore a matching visible window."""
    terms = _match_terms(name)
    if not terms:
        return "Please provide a window or app name."

    user32 = ctypes.windll.user32
    for hwnd, _, title, proc_name in _enumerate_windows():
        if not _matches_window(terms, title, proc_name):
            continue
        if action == "minimize":
            user32.ShowWindow(hwnd, SW_MINIMIZE)
            return f"Minimized '{title}' ({proc_name})"
        if action == "maximize":
            user32.ShowWindow(hwnd, SW_MAXIMIZE)
            return f"Maximized '{title}' ({proc_name})"
        if action == "restore":
            user32.ShowWindow(hwnd, SW_RESTORE)
            return f"Restored '{title}' ({proc_name})"
        if user32.IsIconic(hwnd):
            user32.ShowWindow(hwnd, SW_RESTORE)
        user32.SetForegroundWindow(hwnd)
        return f"Focused '{title}' ({proc_name})"

    return f"No open window found matching '{name}'."
