import difflib
import json
import os
import subprocess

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
}

_APPS_CACHE: dict[str, tuple[str, str]] | None = None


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
