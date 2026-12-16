import asyncio
import ctypes
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import docx
import pytest

from maya.skills import notes as notes_skill
from maya.skills.files import (
    create_document,
    delete_file,
    find_files,
    open_path,
    overwrite_document,
)
from maya.skills.notes import (
    cancel_alarm,
    cancel_timer,
    list_alarms,
    list_notes,
    list_timers,
    save_note,
    set_alarm,
    set_reminder,
    set_timer,
)
from maya.skills.web import _navigate_active_tab, open_url, play_youtube, web_search


@pytest.fixture(autouse=True)
def cleanup_note_tasks():
    yield
    notes_skill.cancel_all_tasks()


def test_find_files_searches_safe_folders_and_caps_at_15(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    for folder in ("Desktop", "Documents", "Downloads"):
        (tmp_path / folder).mkdir(parents=True, exist_ok=True)
    for i in range(20):
        target_folder = ("Desktop", "Documents", "Downloads")[i % 3]
        (tmp_path / target_folder / f"resume_{i:02d}.pdf").write_text("x", encoding="utf-8")
    (tmp_path / "Documents" / ".git").mkdir()
    (tmp_path / "Documents" / ".git" / "resume_git.txt").write_text("x", encoding="utf-8")
    (tmp_path / "SecretOutside").mkdir()
    (tmp_path / "SecretOutside" / "resume_secret.txt").write_text("x", encoding="utf-8")

    res = find_files("resume")
    lines = [line for line in res.splitlines() if line.strip()]
    assert len(lines) == 15
    assert all("resume_secret" not in line and ".git" not in line for line in lines)

    assert "Folder must be one of" in find_files("resume", folder="C:\\Windows")


def test_open_path_opens_existing_with_optional_app_and_shorthands(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    dl = tmp_path / "Downloads"
    dl.mkdir()
    shots = tmp_path / "Pictures" / "MayaScreenshots"
    shots.mkdir(parents=True)

    target = tmp_path / "report.txt"
    target.write_text("hello", encoding="utf-8")
    started = []
    popens = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)
    monkeypatch.setattr(
        "maya.skills.files.subprocess.Popen",
        lambda args, **kw: popens.append(args) or MagicMock(),
    )
    monkeypatch.setattr(
        "maya.skills.files.resolve_app_executable",
        lambda app: "C:\\VSCode\\Code.exe" if app == "vscode" else None,
    )

    assert open_path(str(target)) == f"Opened {target}"
    assert started == [str(target)]

    # Shorthand folders
    assert open_path("downloads") == f"Opened {dl}"
    assert open_path("screenshots") == f"Opened {shots}"
    assert started[-2:] == [str(dl), str(shots)]

    # App-aware opening
    res_app = open_path(str(target), app="vscode")
    assert "vscode" in res_app
    assert popens == [["C:\\VSCode\\Code.exe", str(target)]]

    # Refuses silent fallback if requested app is missing
    err_app = open_path(str(target), app="missing-editor")
    assert "not found" in err_app.lower()
    assert len(started) == 3

    assert "Path not found" in open_path(str(tmp_path / "missing.txt"))


def test_create_document_formats_and_refuses_overwrite(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    started = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)

    res_docx = create_document("Project Plan", "Line 1\nLine 2", format="docx", open_after=True)
    docx_path = tmp_path / "Documents" / "MayaDocs" / "Project Plan.docx"
    assert docx_path.is_file()
    assert str(docx_path) in res_docx
    assert started == [str(docx_path)]

    parsed = docx.Document(docx_path)
    texts = [p.text for p in parsed.paragraphs if p.text]
    assert "Project Plan" in texts[0]
    assert "Line 1" in texts and "Line 2" in texts

    res_md = create_document("Notes", "# Heading", format="md", open_after=False)
    md_path = tmp_path / "Documents" / "MayaDocs" / "Notes.md"
    assert md_path.read_text(encoding="utf-8") == "# Heading"
    assert str(md_path) in res_md
    assert len(started) == 1

    res_txt = create_document("Todo", "Buy milk", format="txt", open_after=False)
    txt_path = tmp_path / "Documents" / "MayaDocs" / "Todo.txt"
    assert txt_path.read_text(encoding="utf-8") == "Buy milk"
    assert str(txt_path) in res_txt

    refusal = create_document("Todo", "Overwrite attempt", format="txt", open_after=False)
    assert "already exists" in refusal.lower()
    assert txt_path.read_text(encoding="utf-8") == "Buy milk"


def test_overwrite_document_replaces_existing(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))
    create_document("Todo", "Old", format="txt", open_after=False)
    res = overwrite_document("Todo", "New", format="txt", open_after=False)
    txt_path = tmp_path / "Documents" / "MayaDocs" / "Todo.txt"
    assert str(txt_path) in res
    assert txt_path.read_text(encoding="utf-8") == "New"


def test_delete_file_deletes_file_and_refuses_directory(tmp_path):
    target = tmp_path / "temp.txt"
    target.write_text("bye", encoding="utf-8")

    assert delete_file(str(target)) == f"Deleted {target}"
    assert not target.exists()
    assert "File not found" in delete_file(str(target))

    sub = tmp_path / "folder"
    sub.mkdir()
    assert "Refusing to delete a directory" in delete_file(str(sub))
    assert sub.is_dir()


def test_open_url_validates_scheme_auto_prefixes_and_uses_browser(monkeypatch):
    monkeypatch.delenv("DEFAULT_BROWSER", raising=False)
    opened = []
    popens = []
    monkeypatch.setattr("maya.skills.web.webbrowser.open", opened.append)
    monkeypatch.setattr(
        "maya.skills.web.subprocess.Popen",
        lambda args, **kw: popens.append(args) or MagicMock(),
    )
    monkeypatch.setattr(
        "maya.skills.web.resolve_app_executable",
        lambda b: "C:\\Zen\\zen.exe" if b.lower() == "zen" else None,
    )

    assert open_url("https://example.com/docs") == "Opened https://example.com/docs"
    assert open_url("netflix.com") == "Opened https://netflix.com"
    assert opened == ["https://example.com/docs", "https://netflix.com"]

    # Explicit browser launches via Popen without shell=True
    res_zen = open_url("netflix.com", browser="zen")
    assert "zen" in res_zen.lower()
    assert popens == [["C:\\Zen\\zen.exe", "https://netflix.com"]]

    # Unknown browser must return an error without silent fallback
    err = open_url("https://example.com", browser="nonexistent-browser")
    assert "not installed" in err.lower() or "could not be found" in err.lower()
    assert len(opened) == 2

    # DEFAULT_BROWSER env var applies when browser=None
    monkeypatch.setenv("DEFAULT_BROWSER", "zen")
    open_url("youtube.com")
    assert popens[-1] == ["C:\\Zen\\zen.exe", "https://youtube.com"]

    for bad in ("file:///C:/Windows/win.ini", "javascript:alert(1)", "not a url"):
        msg = open_url(bad)
        assert "only http:// and https://" in msg.lower()


def test_web_search_supports_site_and_browser(monkeypatch):
    monkeypatch.delenv("DEFAULT_BROWSER", raising=False)
    opened = []
    popens = []
    monkeypatch.setattr("maya.skills.web.webbrowser.open", opened.append)
    monkeypatch.setattr(
        "maya.skills.web.subprocess.Popen",
        lambda args, **kw: popens.append(args) or MagicMock(),
    )
    monkeypatch.setattr(
        "maya.skills.web.resolve_app_executable",
        lambda b: "C:\\Zen\\zen.exe" if b.lower() == "zen" else None,
    )

    res = web_search("fastmcp python")
    assert res == "Searched the web for fastmcp python"
    assert opened == ["https://www.google.com/search?q=fastmcp+python"]

    res_yt = web_search("lofi beats", browser="zen", site="youtube")
    assert "zen" in res_yt.lower()
    assert popens == [
        ["C:\\Zen\\zen.exe", "https://www.youtube.com/results?search_query=lofi+beats"]
    ]

    assert "provide a search query" in web_search("   ").lower()


def test_navigate_active_tab_restores_clipboard_and_sends_keys(monkeypatch):
    clipboard = {"text": "keep-me"}
    history = []
    send_calls = []

    monkeypatch.setattr("maya.skills.web.time.sleep", lambda _s: None)
    monkeypatch.setattr(
        "maya.skills.web.find_matching_windows",
        lambda b: [(555, 2001, "YouTube", f"{b}.exe")],
    )
    monkeypatch.setattr(
        "maya.skills.web.manage_window",
        lambda b, action: f"Focused 'YouTube' ({b}.exe)",
    )
    monkeypatch.setattr("maya.skills.web.get_clipboard", lambda: clipboard["text"])

    def fake_set(val):
        history.append(val)
        clipboard["text"] = val
        return "Copied text to clipboard."

    monkeypatch.setattr("maya.skills.web.set_clipboard", fake_set)

    windll = MagicMock()
    windll.user32.GetForegroundWindow.return_value = 555
    windll.user32.SendInput.side_effect = lambda n, arr, sz: send_calls.append((n, sz)) or n
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)

    res = _navigate_active_tab("https://netflix.com", "brave")

    assert "brave" in res.lower()
    assert history == ["https://netflix.com", "keep-me"]
    assert clipboard["text"] == "keep-me"
    # Three hotkey steps: Ctrl+L, Ctrl+V, Enter
    assert len(send_calls) == 3
    assert send_calls[0][0] == 4
    assert send_calls[1][0] == 4
    assert send_calls[2][0] == 2


def test_navigate_active_tab_skips_sendinput_if_focus_not_verified(monkeypatch):
    popens = []
    t = {"now": 0.0}
    monkeypatch.setattr("maya.skills.web.time.monotonic", lambda: t["now"])

    def fake_sleep(dt):
        t["now"] += dt

    monkeypatch.setattr("maya.skills.web.time.sleep", fake_sleep)
    monkeypatch.setattr(
        "maya.skills.web.find_matching_windows",
        lambda b: [(555, 2001, "YouTube", f"{b}.exe")],
    )
    monkeypatch.setattr(
        "maya.skills.web.manage_window",
        lambda b, action: f"Focused 'YouTube' ({b}.exe)",
    )
    monkeypatch.setattr(
        "maya.skills.web.resolve_app_executable",
        lambda b: "C:\\Brave\\brave.exe" if b == "brave" else None,
    )
    monkeypatch.setattr(
        "maya.skills.web.subprocess.Popen",
        lambda args, **kw: popens.append(args) or MagicMock(),
    )

    windll = MagicMock()
    # Foreground remains terminal (hwnd=999, pid=9999), never target browser.
    windll.user32.GetForegroundWindow.return_value = 999
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)

    res = _navigate_active_tab("https://netflix.com", "brave")

    windll.user32.SendInput.assert_not_called()
    assert popens == [["C:\\Brave\\brave.exe", "https://netflix.com"]]
    assert "brave" in res.lower()


def test_navigate_active_tab_falls_back_when_browser_not_open(monkeypatch):
    popens = []
    monkeypatch.setattr("maya.skills.web.find_matching_windows", lambda b: [])
    monkeypatch.setattr(
        "maya.skills.web.manage_window",
        lambda b, action: f"No open window found matching '{b}'",
    )
    monkeypatch.setattr(
        "maya.skills.web.resolve_app_executable",
        lambda b: "C:\\Brave\\brave.exe" if b == "brave" else None,
    )
    monkeypatch.setattr(
        "maya.skills.web.subprocess.Popen",
        lambda args, **kw: popens.append(args) or MagicMock(),
    )

    res = _navigate_active_tab("https://netflix.com", "brave")
    assert "brave" in res.lower()
    assert popens == [["C:\\Brave\\brave.exe", "https://netflix.com"]]


def test_play_youtube_extracts_videoid_and_handles_reuse_tab_and_fallback(monkeypatch):
    navigated = []

    class FakeResp:
        def __init__(self, body: bytes):
            self._body = body

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self):
            return self._body

    monkeypatch.setattr(
        "maya.skills.web.urllib.request.urlopen",
        lambda req, timeout=5.0: FakeResp(b'<html>"videoId":"AbCdEfGh123"</html>'),
    )
    monkeypatch.setattr(
        "maya.skills.web._navigate_active_tab",
        lambda url, browser: navigated.append((url, browser, True))
        or f"Navigated active {browser} tab to {url}",
    )

    res = play_youtube("Pasoori", browser="brave", reuse_tab=True)
    assert res == "Playing YouTube video in brave: https://www.youtube.com/watch?v=AbCdEfGh123"
    assert navigated[-1] == ("https://www.youtube.com/watch?v=AbCdEfGh123", "brave", True)

    # Network timeout falls back to search URL and reports fallback honestly
    def fail_open(req, timeout=5.0):
        raise TimeoutError("timed out")

    monkeypatch.setattr("maya.skills.web.urllib.request.urlopen", fail_open)
    res_fb = play_youtube("Pasoori", browser="brave", reuse_tab=True)
    assert res_fb.startswith("Direct video lookup failed; opened YouTube search in brave:")
    assert navigated[-1] == (
        "https://www.youtube.com/results?search_query=Pasoori",
        "brave",
        True,
    )


def test_save_note_and_list_notes(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    assert list_notes() == "No notes saved yet."
    r1 = save_note("Ideas", "Build Phase 2")
    r2 = save_note("Groceries", "Coffee")

    assert "Saved note" in r1
    assert "Saved note" in r2
    listing = list_notes()
    assert "Ideas" in listing and "Build Phase 2" in listing
    assert "Groceries" in listing and "Coffee" in listing


async def test_set_timer_list_cancel_and_toast(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    beeps = []
    printed = []
    toasts = []
    real_sleep = asyncio.sleep

    async def fast_sleep(delay):
        await real_sleep(0)

    monkeypatch.setattr("maya.skills.notes.asyncio.sleep", fast_sleep)
    monkeypatch.setattr("maya.skills.notes._beep", lambda: beeps.append(True))
    monkeypatch.setattr(
        "maya.skills.notes._show_toast",
        lambda title, msg, kind="reminder": toasts.append((title, msg, kind)),
    )
    monkeypatch.setattr("builtins.print", lambda *a, **kw: printed.append(" ".join(map(str, a))))

    assert "greater than 0" in await set_timer(0, "Bad")

    # Test cancel_timer while pending (use real_sleep mock that yields once before firing)
    res_cancel = await set_timer(30, "Pasta")
    assert "Pasta" in res_cancel
    assert "Pasta" in list_timers()
    assert "Cancelled timer" in cancel_timer("Pasta")
    assert "No active timers" in list_timers()

    res = await set_timer(5, "Tea")
    assert "Timer set for 5 seconds: Tea" in res

    await real_sleep(0)
    await real_sleep(0)

    assert len(beeps) == 1
    assert any("Tea" in line and "Timer" in line for line in printed)
    assert ("Maya Timer", "Tea (5s) finished!", "reminder") in toasts
    assert len(notes_skill._ACTIVE_TASKS) == 0


def test_persistent_alarms_and_reminders_via_schtasks_and_winrt_toast(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    schtasks_calls = []

    def fake_run(cmd, **kwargs):
        schtasks_calls.append(cmd)
        return SimpleNamespace(returncode=0, stdout="SUCCESS", stderr="")

    monkeypatch.setattr("maya.skills.notes.subprocess.run", fake_run)
    monkeypatch.setattr("maya.skills.notes._short_date_format", lambda: "%m/%d/%Y")

    res = set_alarm("11:15 PM", "Sleep")
    assert "Windows Task Scheduler" in res
    assert "Sleep" in res

    schedules_path = tmp_path / "maya" / "schedules.json"
    assert schedules_path.is_file()
    data = json.loads(schedules_path.read_text(encoding="utf-8"))
    assert len(data) == 1
    assert data[0]["kind"] == "alarm"
    assert data[0]["label"] == "Sleep"

    # Verify notify script includes WinRT ToastNotificationManager + alarm looping sound.
    notify_script = (tmp_path / "maya" / "notify.ps1").read_text(encoding="utf-8")
    assert "ToastNotificationManager" in notify_script
    assert "Notification.Looping.Alarm" in notify_script
    assert 'scenario="alarm"' in notify_script

    # Verify schtasks /Create was invoked with /SC ONCE.
    assert schtasks_calls[0][0] == "schtasks"
    assert "/Create" in schtasks_calls[0]
    assert "/SC" in schtasks_calls[0] and "ONCE" in schtasks_calls[0]

    # list_alarms reflects persisted schedule
    listing = list_alarms()
    assert "Sleep" in listing
    assert data[0]["id"] in listing

    # set_reminder also persists and creates a scheduled task
    rem_res = set_reminder("in 20 minutes", "Stretch")
    assert "Windows Task Scheduler" in rem_res
    assert "Stretch" in rem_res
    assert len(json.loads(schedules_path.read_text(encoding="utf-8"))) == 2

    # cancel_alarm deletes via schtasks /Delete and removes from schedules.json
    cancel_res = cancel_alarm("Sleep")
    assert "Cancelled" in cancel_res
    assert any("/Delete" in c for c in schtasks_calls)
    remaining = json.loads(schedules_path.read_text(encoding="utf-8"))
    assert len(remaining) == 1
    assert remaining[0]["label"] == "Stretch"
