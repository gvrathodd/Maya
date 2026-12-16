import ctypes
import os
from pathlib import Path
from typing import Literal
from urllib.parse import quote

import spotipy
from fastmcp import FastMCP
from spotipy.oauth2 import SpotifyOAuth

mcp = FastMCP("media")

MEDIA_KEYS = {
    "play_pause": 0xB3,  # VK_MEDIA_PLAY_PAUSE
    "next": 0xB0,        # VK_MEDIA_NEXT_TRACK
    "previous": 0xB1,    # VK_MEDIA_PREV_TRACK
}
KEYEVENTF_KEYUP = 0x0002


def _spotify_cache_path() -> Path:
    base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    cache_path = base / "maya" / ".spotify_cache"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    return cache_path


@mcp.tool
def play_song(query: str) -> str:
    """Play a song on Spotify. query is the title, plus artist or film if given."""
    if os.getenv("SPOTIFY_PREMIUM") != "yes":
        os.startfile("spotify:search:" + quote(query))
        return "Opened the search results. The user has to press play."
    sp = spotipy.Spotify(
        auth_manager=SpotifyOAuth(
            scope="user-modify-playback-state user-read-playback-state",
            cache_path=str(_spotify_cache_path()),
        )
    )
    hits = sp.search(q=query, type="track", limit=1)["tracks"]["items"]
    if not hits:
        return "No song found"
    devices = sp.devices()["devices"]
    if not devices:
        os.startfile("spotify:")
        return "Spotify was closed. I opened it. Ask again in a few seconds."
    device = next((d for d in devices if d["type"] == "Computer"), devices[0])
    sp.start_playback(device_id=device["id"], uris=[hits[0]["uri"]])
    return f"Playing {hits[0]['name']} by {hits[0]['artists'][0]['name']}"


@mcp.tool
def media_control(action: Literal["play_pause", "next", "previous"]) -> str:
    """Control active media playback (Spotify, YouTube, players) via Windows media keys."""
    vk = MEDIA_KEYS[action]
    user32 = ctypes.windll.user32
    user32.keybd_event(vk, 0, 0, 0)
    user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
    return f"Media action: {action}"
