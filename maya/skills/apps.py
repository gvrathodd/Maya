import ctypes
import ctypes.wintypes
import difflib
import json
import os
import re
import subprocess
import winreg
from dataclasses import dataclass
from pathlib import Path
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
    "brave": "brave",
    "firefox": "firefox",
    "whatsapp": "whatsapp",
    "terminal": "terminal",
    "wt": "terminal",
    "settings": "settings",
    "calc": "calculator",
    "vlc": "vlc media player",
    "zen": "zen",
}

PROCESS_ALIASES: dict[str, set[str]] = {
    "zen": {"zen", "zen.exe", "zen browser"},
    "vscode": {"visual studio code", "code.exe"},
    "vs code": {"visual studio code", "code.exe"},
    "code": {"visual studio code", "code.exe"},
    "chrome": {"google chrome", "chrome.exe"},
    "edge": {"microsoft edge", "msedge.exe"},
    "brave": {"brave", "brave.exe"},
    "firefox": {"firefox", "firefox.exe"},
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
    "vlc": {"vlc", "vlc.exe", "vlc media player"},
}

MODIFIER_WORDS = (
    "private",
    "incognito",
    "inprivate",
    "safe mode",
    "uninstall",
    "updater",
    "helper",
    "troubleshoot",
    "crash",
    "documentation",
)

_WINDOW_MODIFIER_STRIP_RE = re.compile(
    r"\b(?:private\s+browsing|private|incognito|inprivate|safe\s+mode)\b",
    re.IGNORECASE,
)

_THIS_ALIASES = {
    "this",
    "this window",
    "this app",
    "current",
    "current window",
    "active",
    "active window",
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


@dataclass
class _AppEntry:
    name: str
    app_id: str | None = None
    exe_path: str | None = None


_APPS_CACHE: list[_AppEntry] | None = None


def _protected_pids() -> set[int]:
    pids = {os.getpid()}
    ppid = os.getppid()
    if ppid:
        pids.add(ppid)
    return pids


def _is_protected(pid: int, proc_name: str) -> bool:
    return pid in _protected_pids() or proc_name.strip().lower() in PROTECTED_PROCESSES


def _extract_exe_path(raw: str) -> str | None:
    text = raw.strip()
    if not text:
        return None
    if text.startswith('"'):
        end = text.find('"', 1)
        candidate = text[1:end] if end != -1 else text.strip('"')
    else:
        lower = text.lower()
        idx = lower.find(".exe")
        candidate = text[: idx + 4] if idx != -1 else text.split()[0]
    p = Path(candidate).expanduser()
    if p.suffix.lower() == ".exe" and p.is_file():
        return str(p)
    return None


def _discover_start_apps() -> list[tuple[str, str]]:
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-StartApps | ConvertTo-Json"],
        capture_output=True,
        text=True,
        check=True,
    )
    raw = json.loads(proc.stdout or "[]")
    items = [raw] if isinstance(raw, dict) else raw
    out: list[tuple[str, str]] = []
    for entry in items:
        display = str(entry.get("Name", "")).strip()
        app_id = str(entry.get("AppID", "")).strip()
        if display and app_id:
            out.append((display, app_id))
    return out


def _discover_registry_app_paths() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    subkey = r"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths"
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(root, subkey) as key:
                idx = 0
                while True:
                    try:
                        name = winreg.EnumKey(key, idx)
                        idx += 1
                    except OSError:
                        break
                    try:
                        with winreg.OpenKey(key, name) as app_key:
                            val, _ = winreg.QueryValueEx(app_key, None)
                            exe = _extract_exe_path(str(val))
                            if exe:
                                stem = Path(exe).stem
                                found.append((stem, exe))
                                found.append((name, exe))
                    except OSError:
                        pass
        except OSError:
            pass
    return found


def _discover_start_menu_browsers() -> list[tuple[str, str]]:
    found: list[tuple[str, str]] = []
    subkey = r"SOFTWARE\Clients\StartMenuInternet"
    for root in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(root, subkey) as key:
                idx = 0
                while True:
                    try:
                        browser_key = winreg.EnumKey(key, idx)
                        idx += 1
                    except OSError:
                        break
                    try:
                        with winreg.OpenKey(key, browser_key) as bk:
                            try:
                                display, _ = winreg.QueryValueEx(bk, None)
                                display = str(display).strip()
                            except OSError:
                                display = browser_key
                        with winreg.OpenKey(key, f"{browser_key}\\shell\\open\\command") as ck:
                            val, _ = winreg.QueryValueEx(ck, None)
                            exe = _extract_exe_path(str(val))
                            if exe:
                                stem = Path(exe).stem
                                if display:
                                    found.append((display, exe))
                                found.append((stem, exe))
                    except OSError:
                        pass
        except OSError:
            pass
    return found


def _discover_lnk_shortcuts() -> list[tuple[str, str]]:
    ps = (
        "$sh = New-Object -ComObject WScript.Shell; "
        "$roots = @($env:ProgramData + '\\Microsoft\\Windows\\Start Menu\\Programs', "
        "$env:APPDATA + '\\Microsoft\\Windows\\Start Menu\\Programs'); "
        "$items = foreach ($r in $roots) { "
        "if (Test-Path $r) { Get-ChildItem -Path $r -Filter *.lnk -Recurse -ErrorAction SilentlyContinue | "
        "ForEach-Object { $sc = $sh.CreateShortcut($_.FullName); "
        "if ($sc.TargetPath -and $sc.TargetPath.ToLower().EndsWith('.exe')) { "
        "[PSCustomObject]@{Name=$_.BaseName; Target=$sc.TargetPath} } } } }; "
        "$items | ConvertTo-Json -Compress"
    )
    try:
        proc = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps],
            capture_output=True,
            text=True,
            check=True,
        )
        raw = json.loads(proc.stdout or "[]")
    except Exception:
        return []
    items = [raw] if isinstance(raw, dict) else raw
    out: list[tuple[str, str]] = []
    for item in items:
        name = str(item.get("Name", "")).strip()
        target = str(item.get("Target", "")).strip()
        if name and target and Path(target).is_file():
            out.append((name, target))
    return out


def _load_apps(force: bool = False) -> list[_AppEntry]:
    """Load and cache the unified Windows app index across StartApps, Registry, and .lnk."""
    global _APPS_CACHE
    if _APPS_CACHE is not None and not force:
        return _APPS_CACHE

    by_name: dict[str, _AppEntry] = {}

    def _upsert(name: str, app_id: str | None = None, exe_path: str | None = None) -> None:
        key = name.strip().lower()
        if not key:
            return
        if key not in by_name:
            by_name[key] = _AppEntry(name=name.strip(), app_id=app_id, exe_path=exe_path)
        else:
            existing = by_name[key]
            if app_id and not existing.app_id:
                existing.app_id = app_id
            if exe_path and not existing.exe_path:
                existing.exe_path = exe_path

    for name, app_id in _discover_start_apps():
        _upsert(name, app_id=app_id)
    for name, exe in _discover_registry_app_paths():
        _upsert(name, exe_path=exe)
    for name, exe in _discover_start_menu_browsers():
        _upsert(name, exe_path=exe)
    for name, exe in _discover_lnk_shortcuts():
        _upsert(name, exe_path=exe)

    _APPS_CACHE = list(by_name.values())
    return _APPS_CACHE


def _rank_entry(
    raw_query: str, alias_query: str, requested_mods: set[str], entry: _AppEntry
) -> tuple[float, float, int, int, int] | None:
    name_l = entry.name.lower()
    raw_l = raw_query.lower()
    alias_l = alias_query.lower()

    ratio = max(
        difflib.SequenceMatcher(None, raw_l, name_l).ratio(),
        difflib.SequenceMatcher(None, alias_l, name_l).ratio(),
    )

    if name_l == raw_l:
        tier = 4.0
    elif alias_l != raw_l and name_l == alias_l:
        tier = 3.5
    elif (
        name_l.startswith(raw_l + " ")
        or name_l.startswith(alias_l + " ")
        or re.search(rf"\b{re.escape(raw_l)}\b", name_l)
        or re.search(rf"\b{re.escape(alias_l)}\b", name_l)
    ):
        tier = 2.5
    elif ratio >= 0.65:
        tier = 1.0
    else:
        return None

    unrequested_mods = sum(
        1 for m in MODIFIER_WORDS if m in name_l and m not in requested_mods
    )
    score = tier - (unrequested_mods * 3.0)
    if requested_mods:
        score += 2.0 if all(m in name_l for m in requested_mods) else -4.0

    return (
        score,
        ratio,
        -len(name_l),
        1 if entry.exe_path else 0,
        1 if entry.app_id else 0,
    )


def _find_best_entries(
    name: str, require_exe: bool = False
) -> tuple[_AppEntry | None, list[_AppEntry]]:
    raw_l = name.strip().lower()
    if not raw_l:
        return None, []
    alias_l = ALIASES.get(raw_l, raw_l)
    requested_mods = {m for m in MODIFIER_WORDS if m in raw_l}

    entries = _load_apps()
    if require_exe:
        entries = [e for e in entries if e.exe_path]

    scored: list[tuple[tuple[float, float, int, int, int], _AppEntry]] = []
    for entry in entries:
        rank = _rank_entry(raw_l, alias_l, requested_mods, entry)
        if rank is not None:
            scored.append((rank, entry))

    if scored:
        scored.sort(key=lambda item: item[0], reverse=True)
        return scored[0][1], [item[1] for item in scored[:3]]

    # Collect close suggestions for helpful error messages.
    name_map = {e.name.lower(): e for e in entries}
    close_keys = difflib.get_close_matches(alias_l, list(name_map.keys()), n=3, cutoff=0.3)
    return None, [name_map[k] for k in close_keys]


def resolve_app_executable(name: str) -> str | None:
    """Resolve an app or browser name (e.g. 'zen', 'vscode') to a local .exe path."""
    best, _ = _find_best_entries(name, require_exe=True)
    return best.exe_path if best else None


def _launch_entry(entry: _AppEntry) -> None:
    if entry.app_id:
        os.startfile(f"shell:AppsFolder\\{entry.app_id}")
    elif entry.exe_path:
        subprocess.Popen([entry.exe_path])


def _match_terms(name: str) -> tuple[set[str], set[str]]:
    raw_l = name.strip().lower()
    requested_mods = {m for m in MODIFIER_WORDS if m in raw_l}
    base = _WINDOW_MODIFIER_STRIP_RE.sub("", raw_l).strip() or raw_l
    terms = {base, raw_l}
    for key in (base, raw_l):
        if key in ALIASES:
            terms.add(ALIASES[key])
        if key in PROCESS_ALIASES:
            terms.update(PROCESS_ALIASES[key])
        if key.endswith(".exe"):
            terms.add(key[:-4])
    return {t for t in terms if t}, requested_mods


def _matches_window(
    terms: set[str], title: str, proc_name: str, requested_mods: set[str] | None = None
) -> bool:
    title_l = title.lower()
    proc_l = proc_name.lower()
    proc_stem = proc_l[:-4] if proc_l.endswith(".exe") else proc_l
    base_hit = any(
        t == proc_l or t == proc_stem or t in title_l or (len(t) >= 3 and t in proc_l)
        for t in terms
    )
    if not base_hit:
        return False
    if requested_mods:
        return all(m in title_l for m in requested_mods)
    return True


def _matches_process(terms: set[str], proc_name: str) -> bool:
    proc_l = proc_name.lower()
    proc_stem = proc_l[:-4] if proc_l.endswith(".exe") else proc_l
    return any(
        t == proc_l or t == proc_stem or (len(t) >= 3 and t in proc_l)
        for t in terms
    )


def _read_window_info(hwnd: int) -> tuple[int, int, str, str] | None:
    user32 = ctypes.windll.user32
    length = user32.GetWindowTextLengthW(hwnd)
    if length <= 0:
        return None
    buf = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buf, length + 1)
    title = buf.value.strip()
    if not title:
        return None
    pid_c = ctypes.wintypes.DWORD()
    user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid_c))
    pid = int(pid_c.value)
    try:
        proc_name = psutil.Process(pid).name()
    except (psutil.NoSuchProcess, psutil.AccessDenied):
        proc_name = "unknown"
    return (int(hwnd), pid, title, proc_name)


def _foreground_window() -> tuple[int, int, str, str] | None:
    user32 = ctypes.windll.user32
    hwnd = user32.GetForegroundWindow()
    if not hwnd:
        return None
    return _read_window_info(int(hwnd))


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
        info = _read_window_info(int(hwnd))
        if info is not None:
            windows.append(info)
        return True

    user32.EnumWindows(wndenumproc(_callback), 0)
    return windows


@mcp.tool
def open_app(name: str) -> str:
    """Open any installed Windows application by name or common alias."""
    if not name.strip():
        return "Please provide an app name."
    best, suggestions = _find_best_entries(name, require_exe=False)
    if best is not None:
        _launch_entry(best)
        return f"Opened {best.name}"
    if suggestions:
        names = ", ".join(s.name for s in suggestions)
        return f"App not found: {name}. Close matches: {names}."
    return f"App not found: {name}."


@mcp.tool
def list_open_apps() -> str:
    """List currently visible open application windows and their process names."""
    windows = _enumerate_windows()
    if not windows:
        return "No open application windows found."
    return "\n".join(f"- {title} ({proc})" for _, _, title, proc in windows)


@mcp.tool
def get_active_window() -> str:
    """Report the currently focused foreground window title and process name."""
    info = _foreground_window()
    if info is None:
        return "No active window found."
    _, _, title, proc_name = info
    return f"{title} ({proc_name})"


@mcp.tool
def close_app(name: str) -> str:
    """Gracefully close visible windows matching an app name, modifier, or 'this'."""
    query = name.strip().lower()
    if not query:
        return "Please provide an app name."

    user32 = ctypes.windll.user32
    if query in _THIS_ALIASES:
        fg = _foreground_window()
        if fg is None:
            return "No active window found."
        hwnd, pid, title, proc_name = fg
        if _is_protected(pid, proc_name):
            return f"Refused: '{title}' ({proc_name}) is a protected system or Maya process."
        user32.PostMessageW(hwnd, WM_CLOSE, 0, 0)
        return f"Sent close signal to 1 window ('{title}')."

    terms, requested_mods = _match_terms(name)
    closed = 0
    protected_hit = False
    for hwnd, pid, title, proc_name in _enumerate_windows():
        if not _matches_window(terms, title, proc_name, requested_mods):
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
    terms, requested_mods = _match_terms(name)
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
            if not _matches_window(terms, title, proc_name, requested_mods):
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


def find_matching_windows(name: str) -> list[tuple[int, int, str, str]]:
    """Return visible windows matching `name` (or the foreground window for 'this')."""
    query = name.strip().lower()
    if not query:
        return []
    if query in _THIS_ALIASES:
        fg = _foreground_window()
        return [fg] if fg is not None else []
    terms, requested_mods = _match_terms(name)
    return [
        (hwnd, pid, title, proc_name)
        for hwnd, pid, title, proc_name in _enumerate_windows()
        if _matches_window(terms, title, proc_name, requested_mods)
    ]


@mcp.tool
def manage_window(
    name: str,
    action: Literal["focus", "minimize", "maximize", "restore"],
) -> str:
    """Focus, minimize, maximize, or restore a matching visible window (or 'this')."""
    query = name.strip().lower()
    if not query:
        return "Please provide a window or app name."

    user32 = ctypes.windll.user32

    def _apply(hwnd: int, title: str, proc_name: str) -> str:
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
        fg_hwnd = user32.GetForegroundWindow()
        fg_tid = user32.GetWindowThreadProcessId(fg_hwnd, None) if fg_hwnd else 0
        cur_tid = ctypes.windll.kernel32.GetCurrentThreadId()
        attached = False
        try:
            if fg_tid and fg_tid != cur_tid:
                attached = bool(user32.AttachThreadInput(cur_tid, fg_tid, True))
            user32.BringWindowToTop(hwnd)
            user32.SetForegroundWindow(hwnd)
        finally:
            if attached:
                user32.AttachThreadInput(cur_tid, fg_tid, False)
        return f"Focused '{title}' ({proc_name})"

    matches = find_matching_windows(name)
    if matches:
        hwnd, _, title, proc_name = matches[0]
        return _apply(hwnd, title, proc_name)

    if query in _THIS_ALIASES:
        return "No active window found."
    return f"No open window found matching '{name}'."
