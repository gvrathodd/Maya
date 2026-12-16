import asyncio
import os
from pathlib import Path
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
from maya.skills.notes import list_notes, save_note, set_reminder, set_timer
from maya.skills.web import open_url, web_search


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
    # Hidden/excluded and outside-scope files must not appear.
    (tmp_path / "Documents" / ".git").mkdir()
    (tmp_path / "Documents" / ".git" / "resume_git.txt").write_text("x", encoding="utf-8")
    (tmp_path / "SecretOutside").mkdir()
    (tmp_path / "SecretOutside" / "resume_secret.txt").write_text("x", encoding="utf-8")

    res = find_files("resume")
    lines = [line for line in res.splitlines() if line.strip()]
    assert len(lines) == 15
    assert all("resume_secret" not in line and ".git" not in line for line in lines)

    assert "Folder must be one of" in find_files("resume", folder="C:\\Windows")


def test_open_path_opens_existing_and_handles_missing(monkeypatch, tmp_path):
    target = tmp_path / "report.txt"
    target.write_text("hello", encoding="utf-8")
    started = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)

    assert open_path(str(target)) == f"Opened {target}"
    assert started == [str(target)]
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

    # Must refuse to silently overwrite existing file.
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


def test_open_url_validates_scheme(monkeypatch):
    opened = []
    monkeypatch.setattr("maya.skills.web.webbrowser.open", opened.append)

    assert open_url("https://example.com/docs") == "Opened https://example.com/docs"
    assert open_url("http://127.0.0.1:8080") == "Opened http://127.0.0.1:8080"
    assert opened == ["https://example.com/docs", "http://127.0.0.1:8080"]

    for bad in ("file:///C:/Windows/win.ini", "javascript:alert(1)", "example.com"):
        msg = open_url(bad)
        assert "only http:// and https://" in msg.lower()
    assert len(opened) == 2


def test_web_search_opens_google_query(monkeypatch):
    opened = []
    monkeypatch.setattr("maya.skills.web.webbrowser.open", opened.append)

    res = web_search("fastmcp python")
    assert "Searched the web for fastmcp python" == res
    assert opened == ["https://www.google.com/search?q=fastmcp+python"]
    assert "provide a search query" in web_search("   ").lower()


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


async def test_set_timer_runs_async_and_notifies(monkeypatch):
    beeps = []
    printed = []
    real_sleep = asyncio.sleep

    async def fast_sleep(delay):
        await real_sleep(0)

    monkeypatch.setattr("maya.skills.notes.asyncio.sleep", fast_sleep)
    monkeypatch.setattr(
        "maya.skills.notes._beep",
        lambda: beeps.append(True),
    )
    monkeypatch.setattr("builtins.print", lambda *a, **kw: printed.append(" ".join(map(str, a))))

    assert "greater than 0" in await set_timer(0, "Bad")
    res = await set_timer(5, "Tea")
    assert "Timer set for 5 seconds: Tea" == res

    await real_sleep(0)
    await real_sleep(0)

    assert len(beeps) == 1
    assert any("Tea" in line and "Timer" in line for line in printed)
    assert len(notes_skill._ACTIVE_TASKS) == 0


async def test_set_reminder_parses_time_and_notifies(monkeypatch):
    beeps = []
    printed = []
    real_sleep = asyncio.sleep

    async def fast_sleep(delay):
        assert delay > 0
        await real_sleep(0)

    monkeypatch.setattr("maya.skills.notes.asyncio.sleep", fast_sleep)
    monkeypatch.setattr("maya.skills.notes._beep", lambda: beeps.append(True))
    monkeypatch.setattr("builtins.print", lambda *a, **kw: printed.append(" ".join(map(str, a))))

    assert "Could not parse time" in await set_reminder("not-a-time", "Stretch")
    res = await set_reminder("6:30 PM", "Stretch")
    assert "Reminder set for" in res and "Stretch" in res

    await real_sleep(0)
    await real_sleep(0)

    assert len(beeps) == 1
    assert any("Stretch" in line and "Reminder" in line for line in printed)
    assert len(notes_skill._ACTIVE_TASKS) == 0
