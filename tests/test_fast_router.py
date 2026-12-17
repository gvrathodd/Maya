from types import SimpleNamespace

import pytest

from maya.fast_router import try_fast_route


class RecordingMCP:
    def __init__(self):
        self.calls: list[tuple[str, dict]] = []

    async def call_tool(self, name: str, args: dict):
        self.calls.append((name, args))
        return SimpleNamespace(data=f"ok:{name}", content=[])


@pytest.mark.parametrize(
    "text,expected_tool,expected_args",
    [
        ("Hey, Maya, lock my laptop", "lock_laptop", {}),
        ("lock the screen", "lock_laptop", {}),
        ("battery status", "battery_status", {}),
        ("what is my battery", "battery_status", {}),
        ("system stats", "system_stats", {}),
        ("check cpu usage", "system_stats", {}),
        ("take a screenshot", "take_screenshot", {}),
        ("what is open", "list_open_apps", {}),
        ("set volume to 30", "set_volume", {"level": 30}),
        ("volume up", "adjust_volume", {"delta": 10}),
        ("turn the volume up by 15", "adjust_volume", {"delta": 15}),
        ("volume down by 20", "adjust_volume", {"delta": -20}),
        ("lower volume", "adjust_volume", {"delta": -10}),
        ("5% less", "adjust_volume", {"delta": -5}),
        ("lower by 5%", "adjust_volume", {"delta": -5}),
        ("volume down 5", "adjust_volume", {"delta": -5}),
        ("increase volume by 10%", "adjust_volume", {"delta": 10}),
        ("10% louder", "adjust_volume", {"delta": 10}),
        ("edges the volume to 60%.", "set_volume", {"level": 60}),
        ("adjust the volume to 45%", "set_volume", {"level": 45}),
        ("mute", "mute_volume", {"mute": True}),
        ("unmute the speakers", "mute_volume", {"mute": False}),
        ("set brightness to 70", "set_brightness", {"level": 70}),
        ("brightness up", "adjust_brightness", {"delta": 10}),
        ("turn brightness down by 25", "adjust_brightness", {"delta": -25}),
        ("pause", "media_control", {"action": "play_pause"}),
        ("resume music", "media_control", {"action": "play_pause"}),
        ("next song", "media_control", {"action": "next"}),
        ("previous track", "media_control", {"action": "previous"}),
        ("set a timer for 5 minutes", "set_timer", {"seconds": 300, "label": "Timer"}),
        ("timer for 30 seconds for tea", "set_timer", {"seconds": 30, "label": "tea"}),
        ("set timer for 1 hour called focus", "set_timer", {"seconds": 3600, "label": "focus"}),
        ("open zen", "open_app", {"name": "zen"}),
        ("open VS Code", "open_app", {"name": "vs code"}),
        ("close zen", "close_app", {"name": "zen"}),
        ("close zen private browsing", "close_app", {"name": "zen private browsing"}),
        ("minimize notepad", "manage_window", {"name": "notepad", "action": "minimize"}),
        ("maximize zen", "manage_window", {"name": "zen", "action": "maximize"}),
        ("restore notepad", "manage_window", {"name": "notepad", "action": "restore"}),
        ("switch to chrome", "manage_window", {"name": "chrome", "action": "focus"}),
    ],
)
async def test_try_fast_route_matches_non_destructive_single_commands(
    text, expected_tool, expected_args
):
    mcp = RecordingMCP()
    handled, reply = await try_fast_route(text, mcp)
    assert handled is True
    assert reply == f"ok:{expected_tool}"
    assert mcp.calls == [(expected_tool, expected_args)]


@pytest.mark.parametrize(
    "text",
    [
        "open youtube on brave",
        "close zen private browsing and open zen",
        "mute volume then lock laptop",
        "open netflix.com",
        "open https://docs.python.org",
        "search google for fastmcp",
        "minimize it",
        "close this",
        "focus that",
        "play Pasoori",
        "play Raat Bhar on Spotify",
        "play any of my playlists on spotify",
        "delete C:/temp.txt",
        "force close zen",
        "overwrite my Todo document",
        "open my resume",
        "open downloads",
        "open the file",
        "set an alarm for 7 AM",
        "remind me in 10 minutes to stretch",
        "don't lock my laptop",
        "don't lower volume by 5%",
        "volume down 5 and open zen",
        "do not mute",
        "never open zen",
        "can you please lock my laptop later maybe",
        "open path C:/demo/app.exe",
        "read my clipboard",
        "get clipboard",
        "",
    ],
)
async def test_try_fast_route_bails_out_on_compound_browser_media_or_destructive(text):
    mcp = RecordingMCP()
    handled, reply = await try_fast_route(text, mcp)
    assert handled is False
    assert reply is None
    assert mcp.calls == []
