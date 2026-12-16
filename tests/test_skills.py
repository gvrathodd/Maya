import ctypes
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastmcp import Client

from maya.hub import hub
from maya.skills import apps as apps_skill
from maya.skills.apps import open_app
from maya.skills.media import play_song
from maya.skills.system import (
    battery_status,
    get_brightness,
    get_volume,
    lock_laptop,
    mute_volume,
    set_brightness,
    set_volume,
    take_screenshot,
)

SAMPLE_START_APPS = [
    {"Name": "Visual Studio Code", "AppID": "Microsoft.VisualStudioCode"},
    {"Name": "Google Chrome", "AppID": "Chrome"},
    {"Name": "Microsoft Edge", "AppID": "MSEdge"},
    {"Name": "Terminal", "AppID": "Microsoft.WindowsTerminal_8wekyb3d8bbwe!App"},
    {"Name": "Settings", "AppID": "windows.immersivecontrolpanel_cw5n1h2txyewy!microsoft.windows.settings"},
    {"Name": "Notepad", "AppID": "Microsoft.WindowsNotepad_8wekyb3d8bbwe!App"},
    {"Name": "Word", "AppID": "Microsoft.Office.WINWORD.EXE.15"},
    {"Name": "Excel", "AppID": "Microsoft.Office.EXCEL.EXE.15"},
    {"Name": "WhatsApp", "AppID": "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"},
    {"Name": "Spotify", "AppID": "SpotifyAB.SpotifyMusic_zpdnekdrzrea0!Spotify"},
]


@pytest.fixture(autouse=True)
def reset_apps_cache():
    apps_skill._APPS_CACHE = None
    yield
    apps_skill._APPS_CACHE = None


def _mock_start_apps(monkeypatch, payload=SAMPLE_START_APPS):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append(cmd)
        return SimpleNamespace(stdout=json.dumps(payload), returncode=0)

    monkeypatch.setattr("maya.skills.apps.subprocess.run", fake_run)
    return calls


def test_lock_laptop_success(monkeypatch):
    windll = MagicMock()
    windll.user32.LockWorkStation.return_value = 1
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)

    assert lock_laptop() == "Locked"
    windll.user32.LockWorkStation.assert_called_once_with()


def test_lock_laptop_failure(monkeypatch):
    windll = MagicMock()
    windll.user32.LockWorkStation.return_value = 0
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)

    assert lock_laptop() == "Lock failed"
    windll.user32.LockWorkStation.assert_called_once_with()


def test_battery_status_charging(monkeypatch):
    monkeypatch.setattr(
        "maya.skills.system.psutil.sensors_battery",
        lambda: SimpleNamespace(percent=82.4, power_plugged=True),
    )
    assert battery_status() == "82%, charging"


def test_battery_status_on_battery(monkeypatch):
    monkeypatch.setattr(
        "maya.skills.system.psutil.sensors_battery",
        lambda: SimpleNamespace(percent=45.0, power_plugged=False),
    )
    assert battery_status() == "45%, on battery"


def test_battery_status_none(monkeypatch):
    monkeypatch.setattr("maya.skills.system.psutil.sensors_battery", lambda: None)
    assert battery_status() == "No battery found"


@pytest.mark.parametrize(
    "query,expected_name,expected_id",
    [
        ("vscode", "Visual Studio Code", "Microsoft.VisualStudioCode"),
        ("chrome", "Google Chrome", "Chrome"),
        ("edge", "Microsoft Edge", "MSEdge"),
        ("terminal", "Terminal", "Microsoft.WindowsTerminal_8wekyb3d8bbwe!App"),
        ("word", "Word", "Microsoft.Office.WINWORD.EXE.15"),
        ("excel", "Excel", "Microsoft.Office.EXCEL.EXE.15"),
        ("whatsapp", "WhatsApp", "5319275A.WhatsAppDesktop_cv1g1gvanyjgm!App"),
        ("settings", "Settings", "windows.immersivecontrolpanel_cw5n1h2txyewy!microsoft.windows.settings"),
        ("Visual Studio Cod", "Visual Studio Code", "Microsoft.VisualStudioCode"),
    ],
)
def test_open_app_resolves_aliases_and_fuzzy_matches(
    monkeypatch, query, expected_name, expected_id
):
    _mock_start_apps(monkeypatch)
    started = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)

    result = open_app(query)

    assert result == f"Opened {expected_name}"
    assert started == [f"shell:AppsFolder\\{expected_id}"]


def test_open_app_caches_index_and_handles_single_dict(monkeypatch):
    calls = _mock_start_apps(
        monkeypatch, payload={"Name": "Notepad", "AppID": "Microsoft.Notepad"}
    )
    started = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)

    assert open_app("notepad") == "Opened Notepad"
    assert open_app("notepad") == "Opened Notepad"
    assert len(calls) == 1
    assert started == [
        "shell:AppsFolder\\Microsoft.Notepad",
        "shell:AppsFolder\\Microsoft.Notepad",
    ]


def test_open_app_not_found_returns_top_three_close_matches(monkeypatch):
    _mock_start_apps(
        monkeypatch,
        payload=[
            {"Name": "NotePad Plus", "AppID": "id1"},
            {"Name": "Notepad", "AppID": "id2"},
            {"Name": "Notepads App", "AppID": "id3"},
            {"Name": "Notes", "AppID": "id4"},
            {"Name": "Calculator", "AppID": "id5"},
        ],
    )
    started = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)

    result = open_app("note editor")

    assert started == []
    assert "App not found" in result
    assert "Notepad" in result


def test_volume_controls_with_mocked_pycaw(monkeypatch):
    endpoint = MagicMock()
    endpoint.GetMasterVolumeLevelScalar.return_value = 0.42
    endpoint.GetMute.return_value = 0

    coinit_calls = []
    couninit_calls = []
    monkeypatch.setattr(
        "maya.skills.system.comtypes.CoInitialize",
        lambda: coinit_calls.append(True),
    )
    monkeypatch.setattr(
        "maya.skills.system.comtypes.CoUninitialize",
        lambda: couninit_calls.append(True),
    )
    monkeypatch.setattr(
        "maya.skills.system.AudioUtilities.GetSpeakers",
        lambda: SimpleNamespace(EndpointVolume=endpoint),
    )

    assert get_volume() == "Volume: 42% (unmuted)"
    assert set_volume(30) == "Volume set to 30%"
    endpoint.SetMasterVolumeLevelScalar.assert_called_once_with(0.30, None)
    assert mute_volume(True) == "Muted"
    endpoint.SetMute.assert_called_once_with(1, None)
    assert set_volume(150) == "Volume must be between 0 and 100"
    assert len(coinit_calls) == 3
    assert len(couninit_calls) == 3


def test_brightness_controls_with_mocked_sbc(monkeypatch):
    set_calls = []
    monkeypatch.setattr("maya.skills.system.sbc.get_brightness", lambda: [65])
    monkeypatch.setattr(
        "maya.skills.system.sbc.set_brightness",
        lambda level: set_calls.append(level),
    )

    assert get_brightness() == "Brightness: 65%"
    assert set_brightness(80) == "Brightness set to 80%"
    assert set_calls == [80]
    assert set_brightness(-5) == "Brightness must be between 0 and 100"


def test_take_screenshot_saves_png_in_pictures_maya_screenshots(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: tmp_path))

    raw_bytes = bytes([10, 20, 30, 255] * 4)  # 2x2 BGRA
    fake_grab = SimpleNamespace(size=(2, 2), bgra=raw_bytes)

    class FakeMSS:
        monitors = [{"left": 0, "top": 0, "width": 2, "height": 2}] * 2

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def grab(self, monitor):
            return fake_grab

    monkeypatch.setattr("maya.skills.system.mss.mss", FakeMSS)

    result = take_screenshot("../../nested/my_shot")
    expected_dir = tmp_path / "Pictures" / "MayaScreenshots"
    expected_file = expected_dir / "my_shot.png"

    assert expected_dir.is_dir()
    assert expected_file.is_file()
    assert str(expected_file) in result


def test_play_song_non_premium(monkeypatch):
    monkeypatch.setenv("SPOTIFY_PREMIUM", "no")
    started = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)

    result = play_song("Chunri song")

    assert result == "Opened the search results. The user has to press play."
    assert started == ["spotify:search:Chunri%20song"]


def test_play_song_premium_uses_explicit_cache_and_plays(monkeypatch, tmp_path):
    monkeypatch.setenv("SPOTIFY_PREMIUM", "yes")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    oauth_calls = []

    def fake_oauth(**kwargs):
        oauth_calls.append(kwargs)
        return "fake-auth"

    sp_mock = MagicMock()
    sp_mock.search.return_value = {
        "tracks": {
            "items": [
                {
                    "uri": "spotify:track:123",
                    "name": "Chunri",
                    "artists": [{"name": "Artist A"}],
                }
            ]
        }
    }
    sp_mock.devices.return_value = {
        "devices": [
            {"id": "phone-1", "type": "Smartphone"},
            {"id": "pc-1", "type": "Computer"},
        ]
    }

    monkeypatch.setattr("maya.skills.media.SpotifyOAuth", fake_oauth)
    monkeypatch.setattr("maya.skills.media.spotipy.Spotify", lambda auth_manager: sp_mock)

    result = play_song("Chunri")

    assert result == "Playing Chunri by Artist A"
    assert len(oauth_calls) == 1
    cache_path = Path(oauth_calls[0]["cache_path"])
    assert cache_path == tmp_path / "maya" / ".spotify_cache"
    assert cache_path.parent.is_dir()
    sp_mock.start_playback.assert_called_once_with(
        device_id="pc-1", uris=["spotify:track:123"]
    )


def test_play_song_premium_no_hits(monkeypatch, tmp_path):
    monkeypatch.setenv("SPOTIFY_PREMIUM", "yes")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    sp_mock = MagicMock()
    sp_mock.search.return_value = {"tracks": {"items": []}}

    monkeypatch.setattr("maya.skills.media.SpotifyOAuth", lambda **kw: "fake-auth")
    monkeypatch.setattr("maya.skills.media.spotipy.Spotify", lambda auth_manager: sp_mock)

    assert play_song("Nonexistent Track") == "No song found"


def test_play_song_premium_no_devices_opens_spotify(monkeypatch, tmp_path):
    monkeypatch.setenv("SPOTIFY_PREMIUM", "yes")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    started = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)

    sp_mock = MagicMock()
    sp_mock.search.return_value = {
        "tracks": {
            "items": [
                {
                    "uri": "spotify:track:123",
                    "name": "Chunri",
                    "artists": [{"name": "Artist A"}],
                }
            ]
        }
    }
    sp_mock.devices.return_value = {"devices": []}

    monkeypatch.setattr("maya.skills.media.SpotifyOAuth", lambda **kw: "fake-auth")
    monkeypatch.setattr("maya.skills.media.spotipy.Spotify", lambda auth_manager: sp_mock)

    result = play_song("Chunri")

    assert result == "Spotify was closed. I opened it. Ask again in a few seconds."
    assert started == ["spotify:"]


async def test_hub_mounts_phase1_and_phase2_tools():
    async with Client(hub) as mcp:
        names = {t.name for t in await mcp.list_tools()}
    expected = {
        "lock_laptop",
        "battery_status",
        "get_volume",
        "set_volume",
        "mute_volume",
        "get_brightness",
        "set_brightness",
        "take_screenshot",
        "open_app",
        "play_song",
        "find_files",
        "open_path",
        "create_document",
        "overwrite_document",
        "delete_file",
        "open_url",
        "web_search",
        "save_note",
        "list_notes",
        "set_timer",
        "set_reminder",
    }
    assert expected.issubset(names)
