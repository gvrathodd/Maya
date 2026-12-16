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
from maya.skills.apps import (
    PROTECTED_PROCESSES,
    close_app,
    force_close_app,
    get_active_window,
    list_open_apps,
    manage_window,
    open_app,
    resolve_app_executable,
)
from maya.skills.media import (
    list_spotify_playlists,
    media_control,
    play_song,
    play_spotify_playlist,
)
from maya.skills.system import (
    adjust_brightness,
    adjust_volume,
    battery_status,
    get_brightness,
    get_clipboard,
    get_volume,
    lock_laptop,
    mute_volume,
    set_brightness,
    set_clipboard,
    set_volume,
    system_stats,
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
    monkeypatch.setattr("maya.skills.apps._discover_registry_app_paths", lambda: [])
    monkeypatch.setattr("maya.skills.apps._discover_start_menu_browsers", lambda: [])
    monkeypatch.setattr("maya.skills.apps._discover_lnk_shortcuts", lambda: [])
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


def test_play_song_ranks_title_and_artist_matches_over_popular_unrelated(monkeypatch, tmp_path):
    monkeypatch.setenv("SPOTIFY_PREMIUM", "yes")
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))

    sp_mock = MagicMock()
    sp_mock.devices.return_value = {"devices": [{"id": "pc-1", "type": "Computer"}]}
    sp_mock.search.return_value = {
        "tracks": {
            "items": [
                {
                    "uri": "spotify:track:wrong",
                    "name": "Sooraj Dooba Hain",
                    "artists": [{"name": "Arijit Singh"}],
                },
                {
                    "uri": "spotify:track:right",
                    "name": 'Raat Bhar (From "Heropanti")',
                    "artists": [{"name": "Arijit Singh"}],
                },
                {
                    "uri": "spotify:track:shreya",
                    "name": "Raat Bhar",
                    "artists": [{"name": "Shreya Ghoshal"}],
                },
            ]
        }
    }

    monkeypatch.setattr("maya.skills.media.SpotifyOAuth", lambda **kw: "fake-auth")
    monkeypatch.setattr("maya.skills.media.spotipy.Spotify", lambda auth_manager: sp_mock)

    res1 = play_song("Raat Bhar")
    assert res1 == 'Playing Raat Bhar (From "Heropanti") by Arijit Singh'
    sp_mock.search.assert_called_with(q="Raat Bhar", type="track", limit=10)
    sp_mock.start_playback.assert_called_with(device_id="pc-1", uris=["spotify:track:right"])

    # Artist boost when query specifies "by <artist>"
    res2 = play_song("Raat Bhar by Shreya Ghoshal")
    assert res2 == "Playing Raat Bhar by Shreya Ghoshal"
    sp_mock.start_playback.assert_called_with(device_id="pc-1", uris=["spotify:track:shreya"])

    # Fallback to items[0] if no candidate matches the title
    res3 = play_song("Totally Different Song")
    assert res3 == "Playing Sooraj Dooba Hain by Arijit Singh"


async def test_hub_mounts_phase1_and_phase2_tools():
    async with Client(hub) as mcp:
        names = {t.name for t in await mcp.list_tools()}
    expected = {
        "lock_laptop",
        "battery_status",
        "get_volume",
        "set_volume",
        "adjust_volume",
        "mute_volume",
        "get_brightness",
        "set_brightness",
        "adjust_brightness",
        "take_screenshot",
        "system_stats",
        "get_clipboard",
        "set_clipboard",
        "open_app",
        "list_open_apps",
        "get_active_window",
        "close_app",
        "force_close_app",
        "manage_window",
        "play_song",
        "media_control",
        "list_spotify_playlists",
        "play_spotify_playlist",
        "find_files",
        "open_path",
        "create_document",
        "overwrite_document",
        "delete_file",
        "open_url",
        "web_search",
        "play_youtube",
        "save_note",
        "list_notes",
        "set_timer",
        "list_timers",
        "cancel_timer",
        "set_reminder",
        "set_alarm",
        "list_alarms",
        "cancel_alarm",
    }
    assert expected.issubset(names)


def test_list_open_apps_formats_windows_and_empty(monkeypatch):
    monkeypatch.setattr("maya.skills.apps._enumerate_windows", lambda: [])
    assert list_open_apps() == "No open application windows found."

    windows = [
        (101, 2001, "YouTube - Zen Browser", "zen.exe"),
        (102, 2002, "Calculator", "ApplicationFrameHost.exe"),
    ]
    monkeypatch.setattr("maya.skills.apps._enumerate_windows", lambda: windows)
    res = list_open_apps()
    assert "YouTube - Zen Browser (zen.exe)" in res
    assert "Calculator (ApplicationFrameHost.exe)" in res


def test_close_app_matches_title_process_alias_and_uwp(monkeypatch):
    windows = [
        (101, 2001, "YouTube - Zen Browser", "zen.exe"),
        (102, 2002, "Calculator", "ApplicationFrameHost.exe"),
        (103, 2003, "README.md - Visual Studio Code", "Code.exe"),
        (104, 4, "Program Manager", "explorer.exe"),
        (105, os.getpid(), "Maya Console", "python.exe"),
    ]
    monkeypatch.setattr("maya.skills.apps._enumerate_windows", lambda: windows)
    windll = MagicMock()
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)

    res_zen = close_app("zen")
    assert "1 window" in res_zen
    windll.user32.PostMessageW.assert_called_with(101, 0x0010, 0, 0)

    windll.user32.PostMessageW.reset_mock()
    res_calc = close_app("calc")
    assert "1 window" in res_calc
    windll.user32.PostMessageW.assert_called_with(102, 0x0010, 0, 0)

    windll.user32.PostMessageW.reset_mock()
    res_code = close_app("vscode")
    assert "1 window" in res_code
    windll.user32.PostMessageW.assert_called_with(103, 0x0010, 0, 0)

    # Refuses protected processes & Maya's own PID.
    windll.user32.PostMessageW.reset_mock()
    assert "Refused" in close_app("explorer")
    assert "Refused" in close_app("Maya Console")
    windll.user32.PostMessageW.assert_not_called()

    assert "No open window found" in close_app("nonexistent")


def test_force_close_app_terminates_and_protects_system_and_self_pids(monkeypatch):
    monkeypatch.setattr("maya.skills.apps._enumerate_windows", lambda: [])
    my_pid = os.getpid()
    parent_pid = os.getppid()

    zen_proc = MagicMock()
    zen_proc.info = {"pid": 3001, "name": "zen.exe"}
    explorer_proc = MagicMock()
    explorer_proc.info = {"pid": 4001, "name": "explorer.exe"}
    svchost_proc = MagicMock()
    svchost_proc.info = {"pid": 4002, "name": "svchost.exe"}
    self_proc = MagicMock()
    self_proc.info = {"pid": my_pid, "name": "python.exe"}
    parent_proc = MagicMock()
    parent_proc.info = {"pid": parent_pid, "name": "uv.exe"}

    monkeypatch.setattr(
        "maya.skills.apps.psutil.process_iter",
        lambda attrs: [zen_proc, explorer_proc, svchost_proc, self_proc, parent_proc],
    )

    res = force_close_app("zen")
    assert "Force closed 1 process" in res
    zen_proc.terminate.assert_called_once_with()

    for protected in ("explorer.exe", "svchost.exe", *sorted(PROTECTED_PROCESSES)[:3]):
        res_prot = force_close_app(protected)
        assert "Refused" in res_prot or "No running process" in res_prot
    explorer_proc.terminate.assert_not_called()
    svchost_proc.terminate.assert_not_called()

    # Matching Maya's own PID or parent PID by process name must never kill self/parent.
    res_self = force_close_app("python.exe")
    assert "Refused" in res_self
    self_proc.terminate.assert_not_called()

    res_parent = force_close_app("uv.exe")
    assert "Refused" in res_parent
    parent_proc.terminate.assert_not_called()


def test_manage_window_actions(monkeypatch):
    windows = [(555, 2001, "YouTube - Zen Browser", "zen.exe")]
    monkeypatch.setattr("maya.skills.apps._enumerate_windows", lambda: windows)
    windll = MagicMock()
    windll.user32.IsIconic.return_value = 1
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)

    assert "Minimized" in manage_window("zen", "minimize")
    windll.user32.ShowWindow.assert_called_with(555, 6)

    assert "Maximized" in manage_window("zen", "maximize")
    windll.user32.ShowWindow.assert_called_with(555, 3)

    assert "Restored" in manage_window("zen", "restore")
    windll.user32.ShowWindow.assert_called_with(555, 9)

    windll.user32.ShowWindow.reset_mock()
    assert "Focused" in manage_window("zen", "focus")
    windll.user32.ShowWindow.assert_called_with(555, 9)
    windll.user32.SetForegroundWindow.assert_called_with(555)

    assert "No open window found" in manage_window("missing", "focus")


@pytest.mark.parametrize(
    "action,vk,expected_msg",
    [
        ("play_pause", 0xB3, "Toggled playback."),
        ("next", 0xB0, "Skipped to next track."),
        ("previous", 0xB1, "Went back to previous track."),
    ],
)
def test_media_control_sends_virtual_media_keys(monkeypatch, action, vk, expected_msg):
    windll = MagicMock()
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)

    res = media_control(action)

    assert res == expected_msg
    assert windll.user32.keybd_event.call_args_list == [
        ((vk, 0, 0, 0),),
        ((vk, 0, 0x0002, 0),),
    ]


def test_spotify_playlists_list_and_play_and_scopes(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("SPOTIFY_PREMIUM", "no")
    monkeypatch.delenv("SPOTIPY_CLIENT_ID", raising=False)
    started = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)

    assert "SPOTIFY_PREMIUM=yes" in list_spotify_playlists()
    assert "Spotify Premium" in play_spotify_playlist("Road Trip")
    assert started == ["spotify:search:Road%20Trip"]

    monkeypatch.setenv("SPOTIFY_PREMIUM", "yes")
    oauth_scopes = []

    def fake_oauth(**kwargs):
        oauth_scopes.append(kwargs["scope"])
        return "fake-auth"

    sp_mock = MagicMock()
    sp_mock.devices.return_value = {"devices": [{"id": "pc-1", "type": "Computer"}]}
    sp_mock.current_user_playlists.return_value = {
        "items": [
            {"name": "Bollywood Chill", "uri": "spotify:playlist:1"},
            {"name": "Coding Focus", "uri": "spotify:playlist:2"},
        ]
    }
    sp_mock.current_user_saved_tracks.return_value = {
        "items": [{"track": {"uri": "spotify:track:t1"}}, {"track": {"uri": "spotify:track:t2"}}]
    }

    monkeypatch.setattr("maya.skills.media.SpotifyOAuth", fake_oauth)
    monkeypatch.setattr("maya.skills.media.spotipy.Spotify", lambda auth_manager: sp_mock)

    listing = list_spotify_playlists()
    assert "Bollywood Chill" in listing and "Coding Focus" in listing
    for req_scope in (
        "user-read-playback-state",
        "user-modify-playback-state",
        "playlist-read-private",
        "playlist-read-collaborative",
        "user-library-read",
    ):
        assert req_scope in oauth_scopes[0]

    # Fuzzy named match
    res_named = play_spotify_playlist("bollywood")
    assert "Bollywood Chill" in res_named
    sp_mock.start_playback.assert_called_with(
        device_id="pc-1", context_uri="spotify:playlist:1"
    )

    # Generic "any" picks a user playlist
    sp_mock.start_playback.reset_mock()
    res_any = play_spotify_playlist("any")
    assert "Playing playlist" in res_any
    assert sp_mock.start_playback.call_args.kwargs["device_id"] == "pc-1"
    assert sp_mock.start_playback.call_args.kwargs["context_uri"] in (
        "spotify:playlist:1",
        "spotify:playlist:2",
    )

    # Liked songs
    sp_mock.start_playback.reset_mock()
    res_liked = play_spotify_playlist("liked songs")
    assert "Liked Songs" in res_liked
    sp_mock.start_playback.assert_called_with(
        device_id="pc-1", uris=["spotify:track:t1", "spotify:track:t2"]
    )

    # Unknown playlist lists available ones
    res_missing = play_spotify_playlist("Metal Workout")
    assert "not found" in res_missing.lower()
    assert "Bollywood Chill" in res_missing


def test_adjust_volume_clamps_to_0_100(monkeypatch):
    state = {"scalar": 0.85}
    endpoint = MagicMock()
    endpoint.GetMasterVolumeLevelScalar.side_effect = lambda: state["scalar"]
    endpoint.SetMasterVolumeLevelScalar.side_effect = lambda val, _: state.__setitem__("scalar", val)

    monkeypatch.setattr("maya.skills.system.comtypes.CoInitialize", lambda: None)
    monkeypatch.setattr("maya.skills.system.comtypes.CoUninitialize", lambda: None)
    monkeypatch.setattr(
        "maya.skills.system.AudioUtilities.GetSpeakers",
        lambda: SimpleNamespace(EndpointVolume=endpoint),
    )

    assert adjust_volume(30) == "Volume adjusted to 100%"
    assert state["scalar"] == 1.0
    assert adjust_volume(-120) == "Volume adjusted to 0%"
    assert state["scalar"] == 0.0
    assert adjust_volume(25) == "Volume adjusted to 25%"
    assert state["scalar"] == 0.25


def test_adjust_brightness_clamps_to_0_100(monkeypatch):
    state = {"level": 90}
    monkeypatch.setattr("maya.skills.system.sbc.get_brightness", lambda: [state["level"]])
    monkeypatch.setattr(
        "maya.skills.system.sbc.set_brightness",
        lambda val: state.__setitem__("level", val),
    )

    assert adjust_brightness(25) == "Brightness adjusted to 100%"
    assert state["level"] == 100
    assert adjust_brightness(-150) == "Brightness adjusted to 0%"
    assert state["level"] == 0
    assert adjust_brightness(40) == "Brightness adjusted to 40%"
    assert state["level"] == 40


def test_system_stats_formats_cpu_ram_and_disk(monkeypatch):
    gb = 1024**3
    monkeypatch.setattr("maya.skills.system.psutil.cpu_percent", lambda interval=0.1: 23.4)
    monkeypatch.setattr(
        "maya.skills.system.psutil.virtual_memory",
        lambda: SimpleNamespace(used=8 * gb, total=16 * gb, percent=50.0),
    )
    monkeypatch.setattr(
        "maya.skills.system.psutil.disk_usage",
        lambda path: SimpleNamespace(free=120 * gb, total=500 * gb),
    )

    res = system_stats()
    assert "CPU: 23%" in res
    assert "8.0/16.0 GB (50%)" in res
    assert "120.0/500.0 GB free" in res


def test_open_app_penalizes_private_and_modifier_variants(monkeypatch):
    payload = [
        {"Name": "Zen Private Browsing", "AppID": "Zen.Private"},
        {"Name": "Zen Browser Troubleshoot", "AppID": "Zen.Troubleshoot"},
        {"Name": "Zen", "AppID": "Zen.Main"},
        {"Name": "Visual Studio Code", "AppID": "Microsoft.VisualStudioCode"},
        {"Name": "Visual Studio Code Uninstall", "AppID": "VSCode.Uninstall"},
    ]
    _mock_start_apps(monkeypatch, payload=payload)
    started = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)

    assert open_app("zen") == "Opened Zen"
    assert started[-1] == "shell:AppsFolder\\Zen.Main"

    # Explicit modifier selects the modifier variant.
    assert open_app("Zen private browsing") == "Opened Zen Private Browsing"
    assert started[-1] == "shell:AppsFolder\\Zen.Private"


def test_unified_app_discovery_resolves_executables_across_sources(monkeypatch, tmp_path):
    zen_exe = tmp_path / "Zen Browser" / "zen.exe"
    zen_exe.parent.mkdir(parents=True)
    zen_exe.write_text("", encoding="utf-8")

    code_exe = tmp_path / "VSCode" / "Code.exe"
    code_exe.parent.mkdir(parents=True)
    code_exe.write_text("", encoding="utf-8")

    vlc_exe = tmp_path / "VLC" / "vlc.exe"
    vlc_exe.parent.mkdir(parents=True)
    vlc_exe.write_text("", encoding="utf-8")

    monkeypatch.setattr("maya.skills.apps._discover_start_apps", lambda: [])
    monkeypatch.setattr(
        "maya.skills.apps._discover_registry_app_paths",
        lambda: [("code", str(code_exe)), ("code.exe", str(code_exe))],
    )
    monkeypatch.setattr(
        "maya.skills.apps._discover_start_menu_browsers",
        lambda: [("Zen Browser", str(zen_exe)), ("zen", str(zen_exe))],
    )
    monkeypatch.setattr(
        "maya.skills.apps._discover_lnk_shortcuts",
        lambda: [("VLC media player", str(vlc_exe))],
    )

    assert resolve_app_executable("zen") == str(zen_exe)
    assert resolve_app_executable("vscode") == str(code_exe)
    assert resolve_app_executable("vlc") == str(vlc_exe)
    assert resolve_app_executable("nonexistent-browser-xyz") is None

    # open_app launches executable directly when no StartApps AppID exists.
    popens = []
    monkeypatch.setattr(
        "maya.skills.apps.subprocess.Popen",
        lambda args, **kw: popens.append(args) or MagicMock(),
    )
    res = open_app("vlc")
    assert "Opened" in res
    assert popens == [[str(vlc_exe)]]


def test_get_active_window_and_this_targeting_and_modifier_close(monkeypatch):
    windll = MagicMock()
    windll.user32.GetForegroundWindow.return_value = 777
    windll.user32.GetWindowTextLengthW.return_value = len("Zen Private Browsing")

    def fake_get_text(hwnd, buf, size):
        buf.value = "Zen Private Browsing" if hwnd == 777 else ""
        return len(buf.value)

    def fake_get_pid(hwnd, pid_ref):
        # Write 4321 into ctypes DWORD byref.
        ctypes.cast(pid_ref, ctypes.POINTER(ctypes.c_ulong))[0] = 4321
        return 1

    windll.user32.GetWindowTextW.side_effect = fake_get_text
    windll.user32.GetWindowThreadProcessId.side_effect = fake_get_pid
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)
    monkeypatch.setattr(
        "maya.skills.apps.psutil.Process",
        lambda pid: SimpleNamespace(name=lambda: "zen.exe"),
    )

    assert get_active_window() == "Zen Private Browsing (zen.exe)"

    # Modifier-aware close_app: "close Zen private browsing" closes ONLY the private window.
    windows = [
        (101, 2001, "YouTube - Zen Browser", "zen.exe"),
        (777, 4321, "Zen Private Browsing", "zen.exe"),
    ]
    monkeypatch.setattr("maya.skills.apps._enumerate_windows", lambda: windows)

    windll.user32.PostMessageW.reset_mock()
    res_priv = close_app("Zen private browsing")
    assert "1 window" in res_priv
    windll.user32.PostMessageW.assert_called_once_with(777, 0x0010, 0, 0)

    # "close this" and "minimize this" act on the active foreground window.
    windll.user32.PostMessageW.reset_mock()
    assert "1 window" in close_app("this")
    windll.user32.PostMessageW.assert_called_once_with(777, 0x0010, 0, 0)

    assert "Minimized" in manage_window("this", "minimize")
    windll.user32.ShowWindow.assert_called_with(777, 6)


def test_clipboard_get_and_set(monkeypatch):
    clipboard_state = {"text": "copied link"}

    def fake_run(cmd, **kwargs):
        script = cmd[-1]
        if "Get-Clipboard" in script:
            return SimpleNamespace(stdout=clipboard_state["text"], returncode=0)
        if "Set-Clipboard" in script:
            clipboard_state["text"] = kwargs.get("input", "")
            return SimpleNamespace(stdout="", returncode=0)
        raise AssertionError(f"Unexpected cmd: {cmd}")

    monkeypatch.setattr("maya.skills.system.subprocess.run", fake_run)

    assert get_clipboard() == "copied link"
    assert set_clipboard("new value") == "Copied text to clipboard."
    assert get_clipboard() == "new value"
