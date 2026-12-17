import argparse
import asyncio
import logging
import os
import re
import threading
import time

import numpy as np
from dotenv import load_dotenv
from fastmcp import Client

from maya.brain import ask, trim_history
from maya.fast_router import match_fast_route, normalize_command, try_fast_route
from maya.hub import hub
from maya.runtime import SessionStats
from maya.skills.notes import cancel_all_tasks
from maya.voice import (
    Recorder,
    Speaker,
    Transcriber,
    WakeListener,
    encode_wav_base64,
    load_active_speaker_verifier,
)

load_dotenv()

_MEDIA_AUDIO_RE = re.compile(
    r"\b(play|song|music|spotify|youtube|playlist|track|singer|album)\b",
    re.IGNORECASE,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for typed, hands-free voice, and PTT fallback modes."""
    parser = argparse.ArgumentParser(description="Maya personal laptop assistant")
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Use Hands-Free 'Hey Maya' voice mode with spoken replies.",
    )
    parser.add_argument(
        "--ptt",
        action="store_true",
        help="Use Phase 3 Push-to-Talk voice mode (press Enter to start/stop).",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable spoken replies in voice modes (STT testing).",
    )
    return parser.parse_args(argv)


def parse_command(text: str) -> str:
    """Strip leading wake phrase/punctuation and normalize command text."""
    return normalize_command(text)


def should_attach_audio(text: str, mode: str | None = None) -> bool:
    """Decide whether to attach WAV audio to Gemini based on GEMINI_AUDIO_MODE."""
    chosen = (
        mode if mode is not None else os.getenv("GEMINI_AUDIO_MODE", "media")
    ).strip().lower() or "media"
    if chosen == "off":
        return False
    if chosen == "always":
        return True
    return bool(_MEDIA_AUDIO_RE.search(text))


async def confirm(name, args) -> bool:
    """Prompt the user via a worker thread before running an unlisted tool."""
    answer = await asyncio.to_thread(input, f"Run {name} {args}? [y/N] ")
    return answer.strip().lower() == "y"


def _make_voice_confirm(speaker):
    async def _voice_confirm(name, args) -> bool:
        if speaker is not None:
            await asyncio.to_thread(speaker.speak, "Please confirm in the terminal")
        return await confirm(name, args)

    return _voice_confirm


async def process_turn(
    text: str,
    history: list[dict],
    mcp: Client,
    confirm_fn=confirm,
    audio: np.ndarray | None = None,
    stats: SessionStats | None = None,
) -> str:
    """Handle one user command via offline router or LLM brain, preserving context."""
    mark = len(history)
    started = time.perf_counter()
    route = "FAST"
    error_msg: str | None = None
    logger = logging.getLogger("maya")
    try:
        handled, fast_reply = await try_fast_route(text, mcp)
        if handled:
            reply = fast_reply or ""
            matched = match_fast_route(text)
            tool_label = f"{matched[0]}({matched[1]})" if matched else "local_tool"
            history.append({"role": "user", "content": text})
            history.append(
                {
                    "role": "assistant",
                    "content": f"[executed via local FAST tool {tool_label}: {reply}]",
                }
            )
        else:
            route = "Gemini"
            audio_b64 = (
                encode_wav_base64(audio)
                if (audio is not None and should_attach_audio(text))
                else None
            )
            reply = await ask(text, history, mcp, confirm_fn, audio_wav_b64=audio_b64)
    except Exception as exc:
        del history[mark:]  # drop the half-finished turn
        error_msg = str(exc) or type(exc).__name__
        logger.exception("Turn failed for command=%r", text)
        reply = f"That failed: {exc}"
    latency_ms = (time.perf_counter() - started) * 1000.0
    if stats is not None:
        stats.record_turn(
            route,
            latency_ms=latency_ms,
            command=text,
            error=error_msg,
            logger=logger,
        )
    elif logger.handlers and not error_msg:
        logger.info("route=%s latency=%.1fms command=%r", route, latency_ms, text)
    trim_history(history)
    return reply


async def _run_typed_loop(history: list[dict], mcp: Client) -> None:
    while True:
        text = (await asyncio.to_thread(input, "You: ")).strip()
        command = parse_command(text)
        if command in ("exit", "quit"):
            break
        if not command:
            continue
        reply = await process_turn(text, history, mcp, confirm)
        print("Maya:", reply)


async def _load_voice_io(no_tts: bool):
    transcriber = Transcriber()
    speaker = None if no_tts else Speaker()

    print("Loading voice models...")
    await asyncio.to_thread(transcriber.load)
    if speaker is not None:
        await asyncio.to_thread(speaker.load)
    return transcriber, speaker


async def _run_ptt_loop(history: list[dict], mcp: Client, no_tts: bool) -> None:
    recorder = Recorder()
    transcriber, speaker = await _load_voice_io(no_tts)
    voice_confirm = _make_voice_confirm(speaker)
    print("Maya Push-to-Talk ready.")

    while True:
        start_text = (
            await asyncio.to_thread(
                input, "\nPress Enter to talk (or type 'exit' to quit): "
            )
        ).strip()
        if parse_command(start_text) in ("exit", "quit"):
            break

        audio = await asyncio.to_thread(recorder.record, wait_for_start=False)
        if audio is None:
            print("Maya: Didn't catch that (too short or silent).")
            continue

        text = (await asyncio.to_thread(transcriber.transcribe, audio)).strip()
        if not text:
            print("Maya: Didn't catch any speech.")
            continue

        print(f"You (voice): {text}")
        command = parse_command(text)
        if command in ("exit", "quit"):
            break
        if not command:
            continue

        reply = await process_turn(text, history, mcp, voice_confirm, audio=audio)
        print("Maya:", reply)
        if speaker is not None and reply:
            await asyncio.to_thread(speaker.speak, reply)


def _listen_once(listener: WakeListener, in_followup: bool) -> tuple[str | None, np.ndarray | None]:
    if hasattr(listener, "listen_for_command_with_audio"):
        return listener.listen_for_command_with_audio(in_followup=in_followup)
    return listener.listen_for_command(in_followup=in_followup), None


async def _run_hands_free_loop(
    history: list[dict],
    mcp: Client,
    no_tts: bool,
    confirm_fn_factory=None,
    stop_event: threading.Event | None = None,
    pause_event: threading.Event | None = None,
    on_state_change=None,
    stats: SessionStats | None = None,
) -> None:
    transcriber, speaker = await _load_voice_io(no_tts)
    speaker_verifier = await asyncio.to_thread(load_active_speaker_verifier)
    listener = WakeListener(transcriber=transcriber, speaker=speaker)
    if speaker_verifier is not None:
        listener.speaker_verifier = speaker_verifier
    if stats is not None:
        listener.stats = stats
    if stop_event is not None:
        listener.stop_event = stop_event
    if pause_event is not None:
        listener.pause_event = pause_event
    if on_state_change is not None:
        listener.on_state_change = on_state_change

    voice_confirm = (
        confirm_fn_factory(speaker)
        if confirm_fn_factory is not None
        else _make_voice_confirm(speaker)
    )
    last_reply_at: float | None = None

    def _set_state(state: str) -> None:
        if on_state_change is not None:
            on_state_change(state)

    print("Listening for 'Hey Maya'... (Ctrl+C to quit)")
    _set_state("muted" if (pause_event is not None and pause_event.is_set()) else "idle")
    while stop_event is None or not stop_event.is_set():
        in_followup = (
            last_reply_at is not None
            and (time.monotonic() - last_reply_at) <= listener.followup_window_sec
        )
        text, audio = await asyncio.to_thread(_listen_once, listener, in_followup)
        if stop_event is not None and stop_event.is_set():
            break
        if not text:
            last_reply_at = None
            continue

        print(f"You (voice): {text}")
        command = parse_command(text)
        if command in ("exit", "quit"):
            break
        if not command:
            continue

        _set_state("speaking")
        reply = await process_turn(
            text, history, mcp, voice_confirm, audio=audio, stats=stats
        )
        print("Maya:", reply)
        if speaker is not None and reply:
            await asyncio.to_thread(speaker.speak, reply)
        last_reply_at = time.monotonic()
        _set_state("muted" if (pause_event is not None and pause_event.is_set()) else "idle")


async def main(
    voice: bool = False,
    ptt: bool = False,
    no_tts: bool = False,
) -> None:
    """Run Maya in typed mode (default), Hands-Free --voice mode, or --ptt mode."""
    load_dotenv()
    history: list[dict] = []
    try:
        async with Client(hub) as mcp:
            if ptt:
                await _run_ptt_loop(history, mcp, no_tts=no_tts)
            elif voice:
                await _run_hands_free_loop(history, mcp, no_tts=no_tts)
            else:
                await _run_typed_loop(history, mcp)
    finally:
        cancel_all_tasks()


if __name__ == "__main__":
    cli_args = parse_args()
    try:
        asyncio.run(main(voice=cli_args.voice, ptt=cli_args.ptt, no_tts=cli_args.no_tts))
    except KeyboardInterrupt:
        print("\nGoodbye.")
