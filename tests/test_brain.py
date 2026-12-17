import asyncio
import ctypes
import os
from types import SimpleNamespace
from unittest.mock import MagicMock

import httpx2
import pytest
from fastmcp import Client
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)
from openai.types.chat import ChatCompletion

from maya.brain import ACTION_TOOLS, SAFE, ask, make_client, run_tool, trim_history
from maya.hub import hub
from maya.main import main, parse_command, process_turn


def completion(**message):
    return ChatCompletion.model_validate({
        "id": "x", "object": "chat.completion", "created": 0, "model": "m",
        "choices": [{"index": 0, "finish_reason": "stop",
                     "message": {"role": "assistant", **message}}]})


def fake(*replies, calls_log=None):
    queue = list(replies)

    def get_client(name):
        async def create(**kwargs):
            if calls_log is not None:
                calls_log.append((name, kwargs))
            item = queue.pop(0)
            if isinstance(item, Exception):
                raise item
            return item

        llm = SimpleNamespace(chat=SimpleNamespace(
            completions=SimpleNamespace(create=create)))
        return llm, name

    return get_client


CALL = completion(tool_calls=[{
    "id": "c1", "type": "function",
    "function": {"name": "battery_status", "arguments": "{}"},
    "extra_content": {"google": {"thought_signature": "sig"}}}])


async def test_tool_loop_keeps_signature(monkeypatch):
    monkeypatch.setattr(
        "maya.skills.system.psutil.sensors_battery",
        lambda: SimpleNamespace(percent=85.0, power_plugged=True),
    )
    calls_log = []
    history = []
    async with Client(hub) as mcp:
        reply = await ask(
            "battery?",
            history,
            mcp,
            lambda *a: False,
            fake(CALL, completion(content="85 percent."), calls_log=calls_log),
        )
    assert reply == "85 percent."
    assert history[1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig"
    assert "85%" in history[2]["content"]
    # Step 2 Gemini request must preserve extra_content thought signature.
    step2_assistant = calls_log[1][1]["messages"][2]
    assert step2_assistant["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "sig"


async def test_offline_falls_back():
    down = APIConnectionError(request=httpx2.Request("POST", "http://x"))
    async with Client(hub) as mcp:
        reply = await ask("hi", [], mcp, lambda *a: False,
                          fake(down, completion(content="Hello.")))
    assert reply == "Hello."


def test_make_client_reuses_clients(monkeypatch):
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("OLLAMA_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_API_KEY", raising=False)

    g1, g_model_1 = make_client("gemini")
    g2, g_model_2 = make_client("gemini")
    q1, q_model_1 = make_client("qwen")
    q2, q_model_2 = make_client("qwen")

    assert g1 is g2
    assert g_model_1 == g_model_2 == os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
    assert g1.timeout == 20.0
    assert g1.max_retries == 1
    assert q1 is q2
    assert q_model_1 == q_model_2 == "qwen2.5:3b"
    assert str(q1.base_url).rstrip("/") == "http://127.0.0.1:11434/v1"
    assert q1.api_key == "ollama"
    assert q1.timeout == 45.0
    assert q1.max_retries == 1
    assert g1 is not q1

    monkeypatch.setenv("OLLAMA_BASE_URL", "http://127.0.0.1:11435/v1")
    monkeypatch.setenv("OLLAMA_MODEL", "qwen2.5:7b")
    monkeypatch.setenv("OLLAMA_API_KEY", "custom-key")
    q3, q_model_3 = make_client("qwen")
    assert q_model_3 == "qwen2.5:7b"
    assert str(q3.base_url).rstrip("/") == "http://127.0.0.1:11435/v1"
    assert q3.api_key == "custom-key"


@pytest.mark.parametrize(
    "exc_factory",
    [
        lambda: APIConnectionError(request=httpx2.Request("POST", "http://x")),
        lambda: APITimeoutError(request=httpx2.Request("POST", "http://x")),
        lambda: RateLimitError(
            "rate limit",
            response=httpx2.Response(429, request=httpx2.Request("POST", "http://x")),
            body=None,
        ),
        lambda: InternalServerError(
            "server error",
            response=httpx2.Response(500, request=httpx2.Request("POST", "http://x")),
            body=None,
        ),
        lambda: APIStatusError(
            "bad gateway",
            response=httpx2.Response(502, request=httpx2.Request("POST", "http://x")),
            body=None,
        ),
        lambda: httpx2.ConnectError("network unreachable"),
        lambda: OSError("DNS lookup failed"),
    ],
)
async def test_fallback_on_retriable_errors(exc_factory):
    calls_log = []
    async with Client(hub) as mcp:
        reply = await ask(
            "hi",
            [],
            mcp,
            lambda *a: False,
            fake(exc_factory(), completion(content="Fallback ok."), calls_log=calls_log),
        )
    assert reply == "Fallback ok."
    assert [name for name, _ in calls_log] == ["gemini", "qwen"]


async def test_fallback_strips_extra_content_for_qwen_without_mutating_history(monkeypatch):
    monkeypatch.setattr(
        "maya.skills.system.psutil.sensors_battery",
        lambda: SimpleNamespace(percent=90.0, power_plugged=True),
    )
    history = [
        {"role": "user", "content": "lock it"},
        {
            "role": "assistant",
            "extra_content": {"google": {"thought_signature": "msg-sig"}},
            "tool_calls": [
                {
                    "id": "prev-1",
                    "type": "function",
                    "function": {"name": "lock_laptop", "arguments": "{}"},
                    "extra_content": {"google": {"thought_signature": "tc-sig"}},
                }
            ],
        },
        {"role": "tool", "tool_call_id": "prev-1", "content": '"Locked"'},
        {"role": "assistant", "content": "Locked."},
    ]
    qwen_tool_call = completion(
        tool_calls=[
            {
                "id": "q1",
                "type": "function",
                "function": {"name": "battery_status", "arguments": "{}"},
            }
        ]
    )
    calls_log = []
    down = APIConnectionError(request=httpx2.Request("POST", "http://x"))

    async with Client(hub) as mcp:
        reply = await ask(
            "battery?",
            history,
            mcp,
            lambda *a: False,
            fake(down, qwen_tool_call, completion(content="90%, charging."), calls_log=calls_log),
        )

    assert reply == "90%, charging."
    # Gemini saw original history on first attempt; Qwen saw stripped messages on both steps.
    qwen_calls = [kwargs for provider, kwargs in calls_log if provider == "qwen"]
    assert len(qwen_calls) == 2
    for kwargs in qwen_calls:
        for msg in kwargs["messages"]:
            assert "extra_content" not in msg
            for tc in msg.get("tool_calls") or []:
                assert "extra_content" not in tc
    # Original history still preserves Gemini's extra_content.
    assert history[1]["extra_content"]["google"]["thought_signature"] == "msg-sig"
    assert history[1]["tool_calls"][0]["extra_content"]["google"]["thought_signature"] == "tc-sig"


async def test_run_tool_falls_back_to_text_content_when_structured_none():
    call = SimpleNamespace(
        function=SimpleNamespace(name="battery_status", arguments="{}")
    )

    class FakeMCP:
        async def call_tool(self, name, args):
            return SimpleNamespace(
                structured_content=None,
                content=[
                    SimpleNamespace(type="text", text="line 1"),
                    SimpleNamespace(type="text", text="line 2"),
                ],
            )

    result = await run_tool(call, FakeMCP(), lambda *a: False)
    assert result == "line 1\nline 2"


async def test_run_tool_enforces_confirmation_for_unsafe_tool():
    call = SimpleNamespace(
        function=SimpleNamespace(name="unlisted_tool", arguments='{"x": 1}')
    )
    called = []

    class FakeMCP:
        async def call_tool(self, name, args):
            called.append((name, args))
            return SimpleNamespace(structured_content={"ok": True}, content=[])

    declined = await run_tool(call, FakeMCP(), lambda name, args: False)
    assert declined == "The user declined this action."
    assert called == []

    async def async_confirm(name, args):
        return name == "unlisted_tool" and args == {"x": 1}

    approved = await run_tool(call, FakeMCP(), async_confirm)
    assert approved == '{"ok": true}'
    assert called == [("unlisted_tool", {"x": 1})]


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("Hey, Maya, lock my laptop", "lock my laptop"),
        ("Hey Maya! Battery status?", "battery status"),
        ("Maya: lock my laptop.", "lock my laptop"),
        ("Hey, lock my laptop", "lock my laptop"),
        ("Hey, Maya!", ""),
        ("Maya", ""),
        ("Hey", "hey"),
        ("Maya's notes", "maya's notes"),
        ("Hey, Maya, quit!", "quit"),
    ],
)
def test_parse_command_strips_wake_phrases(raw, expected):
    assert parse_command(raw) == expected


async def test_fast_command_appends_to_history(monkeypatch):
    monkeypatch.setattr(
        "maya.skills.system.psutil.sensors_battery",
        lambda: SimpleNamespace(percent=77.0, power_plugged=True),
    )
    history = []
    async with Client(hub) as mcp:
        reply = await process_turn(
            "Hey, Maya, battery status", history, mcp, lambda *a: False
        )
    assert reply == "77%, charging"
    assert len(history) == 2
    assert history[0] == {"role": "user", "content": "Hey, Maya, battery status"}
    assert "77%, charging" in history[1]["content"]
    assert "battery_status" in history[1]["content"]
    assert "executed via local FAST tool" in history[1]["content"]


async def test_main_uses_to_thread_for_input(monkeypatch):
    recorded = []
    real_to_thread = asyncio.to_thread

    async def spy_to_thread(func, *args, **kwargs):
        recorded.append((func, args))
        return await real_to_thread(func, *args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", spy_to_thread)
    monkeypatch.setattr("builtins.input", lambda prompt="": "Hey, Maya, exit")

    await main()

    assert len(recorded) == 1
    assert recorded[0][0] is input
    assert recorded[0][1] == ("You: ",)


def test_safe_list_excludes_destructive_tools():
    assert "delete_file" not in SAFE
    assert "overwrite_document" not in SAFE
    assert "force_close_app" not in SAFE
    assert "open_path" not in SAFE
    assert "get_clipboard" not in SAFE
    expected_safe = {
        "lock_laptop",
        "battery_status",
        "open_app",
        "list_open_apps",
        "get_active_window",
        "close_app",
        "manage_window",
        "play_song",
        "media_control",
        "list_spotify_playlists",
        "play_spotify_playlist",
        "get_volume",
        "set_volume",
        "adjust_volume",
        "mute_volume",
        "get_brightness",
        "set_brightness",
        "adjust_brightness",
        "take_screenshot",
        "system_stats",
        "set_clipboard",
        "find_files",
        "create_document",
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
    assert expected_safe.issubset(SAFE)


async def test_system_prompt_injects_current_datetime_and_browser_honesty_rules(monkeypatch):
    from datetime import datetime

    fixed_now = datetime(2026, 12, 17, 23, 15)
    monkeypatch.setattr("maya.brain._current_local_datetime", lambda: fixed_now)

    calls_log = []
    async with Client(hub) as mcp:
        reply = await ask(
            "open netflix on zen",
            [],
            mcp,
            lambda *a: False,
            fake(completion(content="Opened Netflix in Zen."), calls_log=calls_log),
        )
    assert reply == "Opened Netflix in Zen."
    sys_msg = calls_log[0][1]["messages"][0]
    assert sys_msg["role"] == "system"
    content = sys_msg["content"]
    assert "2026-12-17" in content
    assert "Thursday" in content
    assert "23:15" in content
    assert "browser=" in content
    assert "play_youtube" in content
    assert "reuse_tab=True" in content
    assert "phonetic" in content.lower()
    assert "error" in content.lower()
    assert "clipboard" in content.lower()
    assert "screen content" in content.lower()


async def test_single_action_tool_skips_second_llm_call(monkeypatch):
    assert "lock_laptop" in ACTION_TOOLS
    assert "battery_status" not in ACTION_TOOLS

    windll = MagicMock()
    windll.user32.LockWorkStation.return_value = 1
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)

    action_call = completion(
        tool_calls=[
            {
                "id": "a1",
                "type": "function",
                "function": {"name": "lock_laptop", "arguments": "{}"},
            }
        ]
    )
    calls_log = []
    history = []
    async with Client(hub) as mcp:
        reply = await ask(
            "lock it",
            history,
            mcp,
            lambda *a: False,
            fake(action_call, calls_log=calls_log),
        )
    assert reply == "Locked"
    assert len(calls_log) == 1
    assert history[-1] == {"role": "assistant", "content": "Locked"}


async def test_action_tool_error_and_multi_tool_still_make_summary_call(monkeypatch):
    # Tool error inside an ACTION_TOOL still calls Gemini a second time.
    monkeypatch.setattr(
        "maya.skills.apps._load_apps",
        lambda: (_ for _ in ()).throw(RuntimeError("registry failed")),
    )
    err_call = completion(
        tool_calls=[
            {
                "id": "e1",
                "type": "function",
                "function": {"name": "open_app", "arguments": '{"name": "zen"}'},
            }
        ]
    )
    err_log = []
    async with Client(hub) as mcp:
        err_reply = await ask(
            "open zen",
            [],
            mcp,
            lambda *a: False,
            fake(err_call, completion(content="Could not load apps."), calls_log=err_log),
        )
    assert err_reply == "Could not load apps."
    assert len(err_log) == 2

    # Multi-tool response always makes the second summary call.
    windll = MagicMock()
    windll.user32.LockWorkStation.return_value = 1
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)
    multi_call = completion(
        tool_calls=[
            {"id": "m1", "type": "function", "function": {"name": "media_control", "arguments": '{"action": "play_pause"}'}},
            {"id": "m2", "type": "function", "function": {"name": "lock_laptop", "arguments": "{}"}},
        ]
    )
    multi_log = []
    async with Client(hub) as mcp:
        multi_reply = await ask(
            "pause and lock",
            [],
            mcp,
            lambda *a: False,
            fake(multi_call, completion(content="Paused and locked."), calls_log=multi_log),
        )
    assert multi_reply == "Paused and locked."
    assert len(multi_log) == 2


async def test_fast_media_and_system_shortcuts(monkeypatch):
    async def fail_ask(*args, **kwargs):
        raise AssertionError("FAST command should not call ask()")

    monkeypatch.setattr("maya.main.ask", fail_ask)
    windll = MagicMock()
    monkeypatch.setattr(ctypes, "windll", windll, raising=False)
    gb = 1024**3
    monkeypatch.setattr("maya.skills.system.psutil.cpu_percent", lambda interval=0.1: 12.0)
    monkeypatch.setattr(
        "maya.skills.system.psutil.virtual_memory",
        lambda: SimpleNamespace(used=4 * gb, total=16 * gb, percent=25.0),
    )
    monkeypatch.setattr(
        "maya.skills.system.psutil.disk_usage",
        lambda path: SimpleNamespace(free=100 * gb, total=200 * gb),
    )

    history = []
    async with Client(hub) as mcp:
        r1 = await process_turn("Hey, Maya, pause music", history, mcp, lambda *a: False)
        r2 = await process_turn("next track", history, mcp, lambda *a: False)
        r3 = await process_turn("system stats", history, mcp, lambda *a: False)

    assert r1 == "Toggled playback."
    assert r2 == "Skipped to next track."
    assert "CPU: 12%" in r3
    assert len(history) == 6


def test_trim_history_respects_max_turns_and_preserves_tool_pairs(monkeypatch):
    history = [
        {"role": "tool", "tool_call_id": "orphan", "content": "x"},
        {"role": "user", "content": "turn 1"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "a", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "content": "ok"},
        {"role": "assistant", "content": "r1"},
        {"role": "user", "content": "turn 2"},
        {
            "role": "assistant",
            "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "b", "arguments": "{}"}}],
        },
        {"role": "tool", "tool_call_id": "c2", "content": "ok2"},
        {"role": "assistant", "content": "r2"},
        {"role": "user", "content": "turn 3"},
        {"role": "assistant", "content": "r3"},
    ]
    trim_history(history, max_turns=2)
    assert history[0] == {"role": "user", "content": "turn 2"}
    assert [m for m in history if m["role"] == "user"] == [
        {"role": "user", "content": "turn 2"},
        {"role": "user", "content": "turn 3"},
    ]
    assert history[1]["tool_calls"][0]["id"] == "c2"
    assert history[2]["role"] == "tool"

    monkeypatch.setenv("MAYA_MAX_HISTORY_TURNS", "1")
    trim_history(history)
    assert history == [
        {"role": "user", "content": "turn 3"},
        {"role": "assistant", "content": "r3"},
    ]


async def test_ask_with_audio_wav_b64_sends_to_gemini_only_and_not_history():
    calls_log = []
    history = []
    async with Client(hub) as mcp:
        reply = await ask(
            "play aradh bhar on spotify",
            history,
            mcp,
            lambda *a: False,
            fake(completion(content="Playing Raat Bhar."), calls_log=calls_log),
            audio_wav_b64="ZmFrZXdhdg==",
        )
    assert reply == "Playing Raat Bhar."
    # Gemini received multimodal content with input_audio.
    sent_user = calls_log[0][1]["messages"][-1]
    assert sent_user["role"] == "user"
    assert isinstance(sent_user["content"], list)
    assert any(p.get("type") == "input_audio" and p["input_audio"]["data"] == "ZmFrZXdhdg==" for p in sent_user["content"])
    # History stores plain text only (no base64 audio).
    assert history[0] == {"role": "user", "content": "play aradh bhar on spotify"}
    assert "ZmFrZXdhdg==" not in str(history)

    # Fallback to Qwen strips input_audio back to plain text.
    qwen_calls = []
    down = APIConnectionError(request=httpx2.Request("POST", "http://x"))
    async with Client(hub) as mcp:
        reply2 = await ask(
            "play aradh bhar on spotify",
            [],
            mcp,
            lambda *a: False,
            fake(down, completion(content="Fallback ok."), calls_log=qwen_calls),
            audio_wav_b64="ZmFrZXdhdg==",
        )
    assert reply2 == "Fallback ok."
    qwen_user = qwen_calls[1][1]["messages"][-1]
    assert qwen_user["role"] == "user"
    assert isinstance(qwen_user["content"], str)
    assert "ZmFrZXdhdg==" not in qwen_user["content"]


async def test_fallback_when_both_gemini_and_ollama_unreachable_returns_clean_message():
    gemini_down = APIConnectionError(request=httpx2.Request("POST", "https://gemini.invalid"))
    ollama_down = APIConnectionError(request=httpx2.Request("POST", "http://127.0.0.1:11434/v1"))
    calls_log = []
    history = []
    async with Client(hub) as mcp:
        reply = await ask(
            "explain quantum tunneling",
            history,
            mcp,
            lambda *a: False,
            fake(gemini_down, ollama_down, calls_log=calls_log),
        )
    assert [name for name, _ in calls_log] == ["gemini", "qwen"]
    assert "offline" in reply.lower()
    assert "qwen" in reply.lower()
    assert history[-1] == {"role": "assistant", "content": reply}


async def test_hallucinated_action_with_zero_tools_retries_and_executes_tool(monkeypatch):
    calls_log = []
    # Call through MCP with mocked AudioUtilities/COM so real set_volume tool runs cleanly
    fake_vol_ctrl = MagicMock()
    fake_device = SimpleNamespace(EndpointVolume=fake_vol_ctrl)
    monkeypatch.setattr("maya.skills.system.comtypes.CoInitialize", lambda: None)
    monkeypatch.setattr("maya.skills.system.comtypes.CoUninitialize", lambda: None)
    monkeypatch.setattr("maya.skills.system.AudioUtilities.GetSpeakers", lambda: fake_device)

    fake_tool_call = completion(
        tool_calls=[
            {
                "id": "call-vol-73",
                "type": "function",
                "function": {"name": "set_volume", "arguments": '{"level": 73}'},
            }
        ]
    )
    hallucinated = completion(content="I've adjusted the volume to 73%.")

    history = []
    async with Client(hub) as mcp:
        reply = await ask(
            "I said 73.",
            history,
            mcp,
            lambda *a: False,
            fake(hallucinated, fake_tool_call, calls_log=calls_log),
        )

    assert len(calls_log) == 2
    assert "without calling any tool" in calls_log[1][1]["messages"][-1]["content"].lower()
    fake_vol_ctrl.SetMasterVolumeLevelScalar.assert_called_once_with(0.73, None)
    assert "73%" in reply
    # Clean final history should not retain the rejected hallucination/correction pair
    assert all("without calling any tool" not in str(m) for m in history)


async def test_repeated_hallucination_with_zero_tools_returns_honest_failure(caplog):
    import logging

    calls_log = []
    h1 = completion(content="I've adjusted the volume to 73%.")
    h2 = completion(content="Volume set to 73%.")
    history = []
    async with Client(hub) as mcp:
        with caplog.at_level(logging.WARNING, logger="maya"):
            reply = await ask(
                "I said 73.",
                history,
                mcp,
                lambda *a: False,
                fake(h1, h2, calls_log=calls_log),
            )

    assert len(calls_log) == 2
    assert "73%" not in reply
    assert "didn't actually run a command" in reply.lower()
    assert "0 tool calls" in caplog.text


async def test_conversational_zero_tool_reply_passes_through_without_retry():
    calls_log = []
    factual = completion(content="Gravity is the attraction between masses.")
    async with Client(hub) as mcp:
        reply = await ask(
            "What is gravity?",
            [],
            mcp,
            lambda *a: False,
            fake(factual, calls_log=calls_log),
        )

    assert reply == "Gravity is the attraction between masses."
    assert len(calls_log) == 1

