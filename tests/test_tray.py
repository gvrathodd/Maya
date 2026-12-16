import asyncio
import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from PIL import Image

import maya.ui.confirm as confirm_mod
import maya.ui.tray as tray_mod
from maya.runtime import SessionStats
from maya.ui.confirm import gui_confirm, make_gui_confirm
from maya.ui.tray import (
    MayaTrayApp,
    create_tray_icon_image,
    get_startup_shortcut_path,
    install_startup_shortcut,
)
from maya.ui.tray import main as tray_main
from maya.ui.tray import remove_startup_shortcut
from maya.voice.listener import WakeListener


def test_gui_confirm_uses_topmost_default_no_and_formats_actions(monkeypatch):
    calls = []

    def fake_msgbox(hwnd, text, caption, flags):
        calls.append((hwnd, text, caption, flags))
        return 6 if len(calls) == 1 else (7 if len(calls) == 2 else 2)

    fake_user32 = SimpleNamespace(MessageBoxW=fake_msgbox)
    monkeypatch.setattr(confirm_mod, "ctypes", SimpleNamespace(windll=SimpleNamespace(user32=fake_user32)))

    expected_flags = 0x00000004 | 0x00000030 | 0x00000100 | 0x00040000 | 0x00010000
    assert gui_confirm("delete_file", {"path": "C:/secret/notes.txt"}) is True
    assert gui_confirm("force_close_app", {"name": "zen"}) is False
    assert gui_confirm("get_clipboard", {}) is False

    assert calls[0][3] == expected_flags
    assert "delete_file" in calls[0][1]
    assert "C:/secret/notes.txt" in calls[0][1]
    assert "force_close_app" in calls[1][1]
    assert "zen" in calls[1][1]
    assert "get_clipboard" in calls[2][1]


async def test_make_gui_confirm_speaks_popup_prompt_then_shows_dialog(monkeypatch):
    events = []

    class FakeSpeaker:
        def speak(self, text):
            events.append(("speak", text))

    def fake_gui_confirm(name, args):
        events.append(("dialog", name, args))
        return True

    monkeypatch.setattr(confirm_mod, "gui_confirm", fake_gui_confirm)
    confirm_fn = make_gui_confirm(FakeSpeaker())
    allowed = await confirm_fn("open_path", {"path": "C:/tool.exe"})

    assert allowed is True
    assert events == [
        ("speak", "Please confirm in the popup dialog"),
        ("dialog", "open_path", {"path": "C:/tool.exe"}),
    ]


def test_create_tray_icon_image_renders_distinct_icons_for_all_states():
    images = {state: create_tray_icon_image(state) for state in ("idle", "listening", "speaking", "muted")}
    for state, img in images.items():
        assert isinstance(img, Image.Image), state
        assert img.size == (64, 64)
        assert img.mode == "RGBA"
    raw_bytes = {state: img.tobytes() for state, img in images.items()}
    assert len(set(raw_bytes.values())) == 4


def test_tray_app_menu_toggle_open_log_and_quit(monkeypatch, tmp_path):
    log_path = tmp_path / "logs" / "maya.log"
    stats = SessionStats(fast_count=3, gemini_count=2)
    started_files = []
    cancelled = []

    monkeypatch.setattr(tray_mod.os, "startfile", lambda p: started_files.append(p), raising=False)
    monkeypatch.setattr(tray_mod, "cancel_all_tasks", lambda: cancelled.append(True))

    app = MayaTrayApp(stats=stats, log_path=log_path)
    fake_icon = MagicMock()
    app._icon = fake_icon

    # Menu items: status (disabled), toggle, open log, quit
    items = list(app._build_menu().items)
    status_item, toggle_item, log_item, quit_item = items

    assert status_item.enabled is False
    assert "Idle" in status_item.text
    assert "FAST 3 / Gemini 2" in status_item.text
    assert toggle_item.text == "Pause Mic"
    assert log_item.text == "Open Log File"
    assert quit_item.text == "Quit"

    # Pause Mic
    app.toggle_pause()
    assert app.pause_event.is_set() is True
    assert app.state == "muted"
    assert "Muted" in status_item.text
    assert toggle_item.text == "Resume Mic"
    fake_icon.update_menu.assert_called()

    # Resume Mic
    app.toggle_pause()
    assert app.pause_event.is_set() is False
    assert app.state == "idle"
    assert toggle_item.text == "Pause Mic"

    # Open Log File
    app.open_log_file()
    assert log_path.exists()
    assert started_files == [str(log_path)]

    # Quit
    app.quit()
    assert app.stop_event.is_set() is True
    assert cancelled == [True]
    fake_icon.stop.assert_called_once()


def test_tray_app_run_rejects_duplicate_instance(monkeypatch, tmp_path):
    class FakeDupLock:
        def __init__(self, *a, **kw):
            self.acquired = False
            self.released = False

        def acquire(self):
            return False

        def release(self):
            self.released = True

        def __enter__(self):
            return self

        def __exit__(self, *a):
            self.release()

    icon_created = []
    monkeypatch.setattr(tray_mod, "SingleInstanceLock", FakeDupLock)
    monkeypatch.setattr(tray_mod.pystray, "Icon", lambda *a, **kw: icon_created.append(True))

    app = MayaTrayApp(log_path=tmp_path / "maya.log")
    assert app.run() == 0
    assert icon_created == []


def test_tray_app_run_starts_voice_thread_and_releases_lock(monkeypatch, tmp_path):
    lock_events = []

    class FakeLock:
        def __init__(self, *a, **kw):
            self.acquired = True

        def __enter__(self):
            lock_events.append("enter")
            return self

        def __exit__(self, *a):
            lock_events.append("exit")

    monkeypatch.setattr(tray_mod, "SingleInstanceLock", FakeLock)
    monkeypatch.setattr(tray_mod, "redirect_stdio_to_log", lambda log_path=None: None)
    monkeypatch.setattr(tray_mod, "cancel_all_tasks", lambda: lock_events.append("cancel"))

    loop_calls = []

    async def fake_voice_runner(
        *,
        stop_event,
        pause_event,
        on_state_change,
        stats,
        no_tts=False,
    ):
        loop_calls.append((stop_event, pause_event, no_tts))
        on_state_change("listening")
        stop_event.wait(timeout=1.0)

    class FakeIcon:
        def __init__(self, name, icon=None, title=None, menu=None):
            self.name = name
            self.icon = icon
            self.title = title
            self.menu = menu
            self.visible = False
            self.stopped = False

        def update_menu(self):
            pass

        def run(self, setup=None):
            if setup is not None:
                # Start worker thread via setup, then quit shortly after
                def _run_setup():
                    setup(self)
                    # wait briefly for loop_calls to populate
                    for _ in range(50):
                        if loop_calls:
                            break
                        import time
                        time.sleep(0.01)
                    app.quit()

                _run_setup()

        def stop(self):
            self.stopped = True

    monkeypatch.setattr(tray_mod.pystray, "Icon", FakeIcon)

    app = MayaTrayApp(log_path=tmp_path / "maya.log", voice_loop_fn=fake_voice_runner)
    exit_code = app.run()

    assert exit_code == 0
    assert len(loop_calls) == 1
    assert app.stop_event.is_set() is True
    assert "enter" in lock_events
    assert "exit" in lock_events
    assert "cancel" in lock_events


def test_startup_shortcut_install_and_remove(monkeypatch, tmp_path):
    monkeypatch.setenv("APPDATA", str(tmp_path))
    expected_lnk = tmp_path / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "Maya.lnk"
    assert get_startup_shortcut_path() == expected_lnk

    ps_calls = []

    def fake_run(cmd, **kwargs):
        ps_calls.append(cmd)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(tray_mod.subprocess, "run", fake_run)

    rc = tray_main(["--install-startup"])
    assert rc == 0
    assert len(ps_calls) == 1
    ps_script = " ".join(ps_calls[0])
    assert "WScript.Shell" in ps_script
    assert "pythonw.exe" in ps_script
    assert "-m maya.ui.tray" in ps_script
    assert str(expected_lnk) in ps_script

    expected_lnk.parent.mkdir(parents=True, exist_ok=True)
    expected_lnk.write_bytes(b"lnk")
    rc_rm = tray_main(["--remove-startup"])
    assert rc_rm == 0
    assert not expected_lnk.exists()


def test_wake_listener_pauses_and_stops_cleanly_with_state_callbacks():
    import threading

    stop_event = threading.Event()
    pause_event = threading.Event()
    states = []

    vad = MagicMock()

    def fake_record(**kwargs):
        pause_event.set()
        return None

    vad.record_utterance.side_effect = fake_record

    def _on_state(state):
        states.append(state)
        if state == "muted":
            stop_event.set()

    listener = WakeListener(
        vad=vad,
        transcriber=MagicMock(),
        stop_event=stop_event,
        pause_event=pause_event,
        on_state_change=_on_state,
    )
    text, audio = listener.listen_for_command_with_audio()
    assert (text, audio) == (None, None)
    assert "idle" in states
    assert "muted" in states
