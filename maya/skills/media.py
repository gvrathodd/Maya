import ctypes
import difflib
import os
import random
from pathlib import Path
from typing import Literal
from urllib.parse import quote

import spotipy
from fastmcp import FastMCP
from spotipy.oauth2 import SpotifyOAuth

mcp = FastMCP("media")

SPOTIFY_SCOPES = (
    "user-read-playback-state "
    "user-modify-playback-state "
    "playlist-read-private "
    "playlist-read-collaborative "
    "user-library-read"
)

MEDIA_KEYS = {
    "play_pause": 0xB3,  # VK_MEDIA_PLAY_PAUSE
    "next": 0xB0,        # VK_MEDIA_NEXT_TRACK
    "previous": 0xB1,    # VK_MEDIA_PREV_TRACK
}
MEDIA_MESSAGES = {
    "play_pause": "Toggled playback.",
    "next": "Skipped to next track.",
    "previous": "Went back to previous track.",
}
KEYEVENTF_KEYUP = 0x0002

_GENERIC_PLAYLIST_QUERIES = {
    "",
    "any",
    "random",
    "shuffle",
    "anything",
    "one of my playlists",
    "my playlist",
    "playlist",
}


def _spotify_cache_path() -> Path:
    base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    cache_path = base / "maya" / ".spotify_cache"
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    return cache_path


def _spotify_client() -> spotipy.Spotify:
    return spotipy.Spotify(
        auth_manager=SpotifyOAuth(
            scope=SPOTIFY_SCOPES,
            cache_path=str(_spotify_cache_path()),
        )
    )


def _pick_device_id(sp: spotipy.Spotify) -> str | None:
    devices = sp.devices().get("devices", [])
    if not devices:
        return None
    device = next((d for d in devices if d.get("type") == "Computer"), devices[0])
    return device["id"]


@mcp.tool
def play_song(query: str) -> str:
    """Play a song on Spotify. query is the title, plus artist or film if given."""
    if os.getenv("SPOTIFY_PREMIUM") != "yes":
        os.startfile("spotify:search:" + quote(query))
        return "Opened the search results. The user has to press play."
    sp = _spotify_client()
    hits = sp.search(q=query, type="track", limit=1)["tracks"]["items"]
    if not hits:
        return "No song found"
    device_id = _pick_device_id(sp)
    if not device_id:
        os.startfile("spotify:")
        return "Spotify was closed. I opened it. Ask again in a few seconds."
    sp.start_playback(device_id=device_id, uris=[hits[0]["uri"]])
    return f"Playing {hits[0]['name']} by {hits[0]['artists'][0]['name']}"


@mcp.tool
def list_spotify_playlists() -> str:
    """List the user's Spotify playlists (including private/collaborative)."""
    if os.getenv("SPOTIFY_PREMIUM") != "yes" and not os.getenv("SPOTIPY_CLIENT_ID"):
        return "Listing your personal Spotify playlists requires SPOTIFY_PREMIUM=yes and Spotify credentials in .env."
    sp = _spotify_client()
    items = sp.current_user_playlists(limit=50).get("items", [])
    if not items:
        return "No playlists found in your Spotify account (you can still ask for Liked Songs)."
    names = ", ".join(p["name"] for p in items if p.get("name"))
    return f"Your Spotify playlists: {names} (plus Liked Songs)."


@mcp.tool
def play_spotify_playlist(name: str | None = None) -> str:
    """Play one of the user's Spotify playlists (by name, 'any', or 'liked songs')."""
    if os.getenv("SPOTIFY_PREMIUM") != "yes":
        if name and name.strip():
            os.startfile("spotify:search:" + quote(name.strip()))
        else:
            os.startfile("spotify:")
        return (
            "Spotify Premium is disabled; opened Spotify search instead of "
            "playing a personal playlist."
        )

    sp = _spotify_client()
    device_id = _pick_device_id(sp)
    if not device_id:
        os.startfile("spotify:")
        return "Spotify was closed. I opened it. Ask again in a few seconds."

    raw = (name or "").strip()
    if raw and any(k in raw.lower() for k in ("liked", "saved")):
        saved = sp.current_user_saved_tracks(limit=20).get("items", [])
        uris = [
            item["track"]["uri"]
            for item in saved
            if item.get("track") and item["track"].get("uri")
        ]
        if not uris:
            return "No liked songs found in your Spotify library."
        sp.start_playback(device_id=device_id, uris=uris)
        return "Playing your Liked Songs on Spotify."

    playlists = [
        p
        for p in sp.current_user_playlists(limit=50).get("items", [])
        if p.get("name") and p.get("uri")
    ]
    if not playlists:
        return "No playlists found in your Spotify account."

    if raw.lower() in _GENERIC_PLAYLIST_QUERIES:
        chosen = random.choice(playlists)
        sp.start_playback(device_id=device_id, context_uri=chosen["uri"])
        return f"Playing playlist {chosen['name']} on Spotify."

    needle = raw.lower()
    exact = next((p for p in playlists if p["name"].lower() == needle), None)
    substr = next((p for p in playlists if needle in p["name"].lower()), None)
    chosen = exact or substr
    if chosen is None:
        by_name = {p["name"].lower(): p for p in playlists}
        close = difflib.get_close_matches(needle, list(by_name.keys()), n=1, cutoff=0.5)
        if close:
            chosen = by_name[close[0]]

    if chosen is None:
        available = ", ".join(p["name"] for p in playlists[:10])
        return f"Playlist '{name}' not found. Available playlists: {available}."

    sp.start_playback(device_id=device_id, context_uri=chosen["uri"])
    return f"Playing playlist {chosen['name']} on Spotify."


@mcp.tool
def media_control(action: Literal["play_pause", "next", "previous"]) -> str:
    """Control active media playback (Spotify, YouTube, players) via Windows media keys."""
    vk = MEDIA_KEYS[action]
    user32 = ctypes.windll.user32
    user32.keybd_event(vk, 0, 0, 0)
    user32.keybd_event(vk, 0, KEYEVENTF_KEYUP, 0)
    return MEDIA_MESSAGES[action]
