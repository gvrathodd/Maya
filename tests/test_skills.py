import ctypes
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastmcp import Client

from maya.hub import hub
from maya.skills.apps import APPS, open_app
from maya.skills.media import play_song
from maya.skills.system import battery_status, lock_laptop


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


@pytest.mark.parametrize("name,target", list(APPS.items()))
def test_open_app_supported(monkeypatch, name, target):
    started = []
    monkeypatch.setattr(os, "startfile", started.append, raising=False)

    result = open_app(name)

    assert result == f"Opened {name}"
    assert started == [target]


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


async def test_hub_mounts_phase1_tools():
    async with Client(hub) as mcp:
        names = {t.name for t in await mcp.list_tools()}
    assert {"lock_laptop", "battery_status", "open_app", "play_song"}.issubset(names)
