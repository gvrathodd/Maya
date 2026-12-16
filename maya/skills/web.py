import ctypes
import ctypes.wintypes
import os
import re
import subprocess
import time
import urllib.request
import webbrowser
from urllib.parse import quote_plus, urlparse

from fastmcp import FastMCP

from maya.skills.apps import find_matching_windows, manage_window, resolve_app_executable
from maya.skills.system import get_clipboard, set_clipboard

mcp = FastMCP("web")

SITE_SEARCH_URLS = {
    "youtube": "https://www.youtube.com/results?search_query={q}",
    "github": "https://github.com/search?q={q}",
    "reddit": "https://www.reddit.com/search/?q={q}",
    "wikipedia": "https://en.wikipedia.org/w/index.php?search={q}",
    "amazon": "https://www.amazon.in/s?k={q}",
    "google": "https://www.google.com/search?q={q}",
}

_USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_VIDEO_ID_RE = re.compile(r'"videoId"\s*:\s*"([A-Za-z0-9_-]{11})"')

_INPUT_KEYBOARD = 1
_KEYEVENTF_KEYUP = 0x0002
_VK_CONTROL = 0x11
_VK_RETURN = 0x0D
_VK_L = 0x4C
_VK_V = 0x56


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", ctypes.wintypes.WORD),
        ("wScan", ctypes.wintypes.WORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", ctypes.wintypes.LONG),
        ("dy", ctypes.wintypes.LONG),
        ("mouseData", ctypes.wintypes.DWORD),
        ("dwFlags", ctypes.wintypes.DWORD),
        ("time", ctypes.wintypes.DWORD),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", ctypes.wintypes.DWORD),
        ("wParamL", ctypes.wintypes.WORD),
        ("wParamH", ctypes.wintypes.WORD),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_ = [
        ("ki", _KEYBDINPUT),
        ("mi", _MOUSEINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.wintypes.DWORD),
        ("iu", _INPUT_UNION),
    ]


def _send_keys(*events: tuple[int, int]) -> None:
    arr = (_INPUT * len(events))()
    for idx, (vk, flags) in enumerate(events):
        arr[idx].type = _INPUT_KEYBOARD
        arr[idx].iu.ki = _KEYBDINPUT(wVk=vk, wScan=0, dwFlags=flags, time=0, dwExtraInfo=0)
    ctypes.windll.user32.SendInput(len(events), arr, ctypes.sizeof(_INPUT))


def _send_hotkey(modifier_vk: int, key_vk: int) -> None:
    _send_keys(
        (modifier_vk, 0),
        (key_vk, 0),
        (key_vk, _KEYEVENTF_KEYUP),
        (modifier_vk, _KEYEVENTF_KEYUP),
    )


def _is_target_foreground(target_hwnds: set[int], target_pids: set[int]) -> bool:
    """Return True if the current Windows foreground window matches a target HWND or PID."""
    user32 = ctypes.windll.user32
    fg_hwnd = user32.GetForegroundWindow()
    if not fg_hwnd:
        return False
    if fg_hwnd in target_hwnds:
        return True
    pid = ctypes.wintypes.DWORD()
    user32.GetWindowThreadProcessId(fg_hwnd, ctypes.byref(pid))
    return int(pid.value) > 0 and int(pid.value) in target_pids


def _navigate_active_tab(url: str, browser: str) -> str:
    """Focus an open browser window and navigate its active tab via Ctrl+L / Ctrl+V / Enter."""
    matching = find_matching_windows(browser)
    if not matching:
        exe = resolve_app_executable(browser)
        if not exe:
            return f"Browser '{browser}' is not installed or could not be found."
        subprocess.Popen([exe, url])
        return f"Opened {url} in {browser}"

    target_hwnds = {hwnd for hwnd, _, _, _ in matching}
    target_pids = {pid for _, pid, _, _ in matching if pid}
    manage_window(browser, "focus")

    verified = False
    deadline = time.monotonic() + 0.4
    while True:
        if _is_target_foreground(target_hwnds, target_pids):
            verified = True
            break
        if time.monotonic() >= deadline:
            break
        time.sleep(0.05)

    if not verified:
        exe = resolve_app_executable(browser)
        if not exe:
            return f"Browser '{browser}' is not installed or could not be found."
        subprocess.Popen([exe, url])
        return f"Opened {url} in {browser}"

    time.sleep(0.05)
    prev_clipboard: str | None = None
    try:
        prev_clipboard = get_clipboard()
    except Exception:
        prev_clipboard = None

    try:
        set_clipboard(url)
        _send_hotkey(_VK_CONTROL, _VK_L)
        time.sleep(0.05)
        _send_hotkey(_VK_CONTROL, _VK_V)
        time.sleep(0.05)
        _send_keys((_VK_RETURN, 0), (_VK_RETURN, _KEYEVENTF_KEYUP))
        time.sleep(0.1)
    finally:
        if prev_clipboard is not None:
            try:
                set_clipboard(prev_clipboard)
            except Exception:
                pass
    return f"Navigated active {browser} tab to {url}"


def _normalize_http_url(url: str) -> str | None:
    raw = url.strip()
    if not raw or " " in raw:
        return None
    if "://" not in raw and not raw.startswith(("mailto:", "javascript:", "data:", "file:")):
        if "." in raw:
            raw = f"https://{raw}"
    parsed = urlparse(raw)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return None
    return raw


def _launch_url(
    url: str, browser: str | None, success_label: str, reuse_tab: bool = False
) -> str:
    chosen = (browser or os.getenv("DEFAULT_BROWSER", "")).strip()
    if reuse_tab and chosen:
        return _navigate_active_tab(url, chosen)
    if chosen:
        exe = resolve_app_executable(chosen)
        if not exe:
            return f"Browser '{chosen}' is not installed or could not be found."
        subprocess.Popen([exe, url])
        return f"{success_label} in {chosen}"
    webbrowser.open(url)
    return success_label


@mcp.tool
def open_url(
    url: str, browser: str | None = None, reuse_tab: bool = False
) -> str:
    """Open an http:// or https:// URL, optionally in a specific browser or active tab."""
    normalized = _normalize_http_url(url)
    if normalized is None:
        return "Refused: only http:// and https:// URLs are allowed."
    return _launch_url(normalized, browser, f"Opened {normalized}", reuse_tab=reuse_tab)


@mcp.tool
def web_search(
    query: str,
    browser: str | None = None,
    site: str | None = None,
    reuse_tab: bool = False,
) -> str:
    """Search the web (or a specific site like 'youtube') in the chosen or active tab."""
    cleaned = query.strip()
    if not cleaned:
        return "Please provide a search query."

    encoded = quote_plus(cleaned)
    if site and site.strip():
        site_key = site.strip().lower().removeprefix("www.").removesuffix(".com")
        if site_key in SITE_SEARCH_URLS:
            url = SITE_SEARCH_URLS[site_key].format(q=encoded)
        else:
            url = f"https://www.google.com/search?q={quote_plus(f'site:{site.strip()} {cleaned}')}"
        label = f"Searched {site.strip()} for {cleaned}"
    else:
        url = f"https://www.google.com/search?q={encoded}"
        label = f"Searched the web for {cleaned}"

    return _launch_url(url, browser, label, reuse_tab=reuse_tab)


@mcp.tool
def play_youtube(
    query: str,
    browser: str | None = None,
    reuse_tab: bool = False,
) -> str:
    """Look up the top YouTube video for query and open its watch URL directly to play."""
    cleaned = query.strip()
    if not cleaned:
        return "Please provide a video or song name."

    search_url = f"https://www.youtube.com/results?search_query={quote_plus(cleaned)}"
    video_id: str | None = None
    try:
        req = urllib.request.Request(search_url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            html = resp.read().decode("utf-8", errors="ignore")
        match = _VIDEO_ID_RE.search(html)
        if match:
            video_id = match.group(1)
    except Exception:
        video_id = None

    chosen = (browser or os.getenv("DEFAULT_BROWSER", "")).strip()
    if video_id:
        watch_url = f"https://www.youtube.com/watch?v={video_id}"
        res = _launch_url(
            watch_url,
            browser,
            f"Playing YouTube video: {watch_url}",
            reuse_tab=reuse_tab,
        )
        if "not installed" in res.lower() or "could not be found" in res.lower():
            return res
        if chosen:
            return f"Playing YouTube video in {chosen}: {watch_url}"
        return f"Playing YouTube video: {watch_url}"

    res = _launch_url(
        search_url,
        browser,
        f"Direct video lookup failed; opened YouTube search: {search_url}",
        reuse_tab=reuse_tab,
    )
    if "not installed" in res.lower() or "could not be found" in res.lower():
        return res
    if chosen:
        return f"Direct video lookup failed; opened YouTube search in {chosen}: {search_url}"
    return f"Direct video lookup failed; opened YouTube search: {search_url}"
