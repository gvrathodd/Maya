import ctypes
import difflib
import os
import random
import re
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


def _clean_title(text: str) -> str:
    """Normalize a track or artist title for fuzzy ranking."""
    stripped = re.sub(r"\([^)]*\)|\[[^\]]*\]", " ", text)
    alnum = re.sub(r"[^a-z0-9\s]", " ", stripped.lower())
    return " ".join(alnum.split())


def _pick_best_track(query: str, items: list[dict]) -> dict:
    """Rank candidate Spotify tracks by title match and optional artist match."""
    parts = re.split(r"\s+by\s+", query.strip(), maxsplit=1, flags=re.IGNORECASE)
    title_query = _clean_title(parts[0])
    artist_query = _clean_title(parts[1]) if len(parts) > 1 else ""
    q_words = set(title_query.split())

    best_item = items[0]
    best_total = float("-inf")
    best_title_score = 0.0

    for idx, item in enumerate(items):
        clean_name = _clean_title(str(item.get("name") or ""))
        title_score = 0.0
        if title_query and clean_name:
            if clean_name == title_query:
                title_score = 100.0
            elif clean_name.startswith(title_query) or title_query in clean_name:
                extra_len = max(0, len(clean_name) - len(title_query))
                title_score = 60.0 + max(0.0, 10.0 - extra_len * 0.2)
            else:
                name_words = set(clean_name.split())
                overlap = q_words & name_words
                if overlap and q_words:
                    title_score = 40.0 * (len(overlap) / len(q_words))
                else:
                    ratio = difflib.SequenceMatcher(None, title_query, clean_name).ratio()
                    if ratio >= 0.6:
                        title_score = 20.0 * ratio

        artist_score = 0.0
        if artist_query:
            artist_names = [
                _clean_title(str(a.get("name") or ""))
                for a in (item.get("artists") or [])
            ]
            if any(
                artist_query == a or artist_query in a or a in artist_query
                for a in artist_names
                if a
            ):
                artist_score = 25.0

        total = title_score + artist_score - idx * 0.001
        if total > best_total:
            best_total = total
            best_item = item
            best_title_score = title_score

    return best_item if best_title_score > 0.0 else items[0]


@mcp.tool
def play_song(query: str) -> str:
    """Play a song on Spotify. query is the title, plus artist or film if given."""
    if os.getenv("SPOTIFY_PREMIUM") != "yes":
        os.startfile("spotify:search:" + quote(query))
        return "Opened the search results. The user has to press play."
    sp = _spotify_client()
    hits = sp.search(q=query, type="track", limit=10)["tracks"]["items"]
    if not hits:
        return "No song found"
    device_id = _pick_device_id(sp)
    if not device_id:
        os.startfile("spotify:")
        return "Spotify was closed. I opened it. Ask again in a few seconds."
    best = _pick_best_track(query, hits)
    sp.start_playback(device_id=device_id, uris=[best["uri"]])
    return f"Playing {best['name']} by {best['artists'][0]['name']}"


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
