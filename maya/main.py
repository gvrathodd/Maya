import argparse
import asyncio
import re

from fastmcp import Client

from maya.brain import ask
from maya.hub import hub
from maya.skills.notes import cancel_all_tasks
from maya.voice import Recorder, Speaker, Transcriber

# Handled on the laptop: works offline and uses no API quota.
FAST: dict[str, tuple[str, dict]] = {
    "lock my laptop": ("lock_laptop", {}),
    "battery status": ("battery_status", {}),
    "pause": ("media_control", {"action": "play_pause"}),
    "pause music": ("media_control", {"action": "play_pause"}),
    "play pause": ("media_control", {"action": "play_pause"}),
    "resume music": ("media_control", {"action": "play_pause"}),
    "next track": ("media_control", {"action": "next"}),
    "next song": ("media_control", {"action": "next"}),
    "previous track": ("media_control", {"action": "previous"}),
    "system stats": ("system_stats", {}),
    "what is open": ("list_open_apps", {}),
}
WAKE_RE = re.compile(
    r"^\s*(?:hey[\s,!.:;-]+maya(?:[\s,!.:;-]+|$)|maya(?:[\s,!.:;-]+|$)|hey[\s,!.:;-]+)",
    re.IGNORECASE,
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI flags for typed vs. push-to-talk voice mode."""
    parser = argparse.ArgumentParser(description="Maya personal laptop assistant")
    parser.add_argument(
        "--voice",
        action="store_true",
        help="Use Push-to-Talk voice input and spoken replies.",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Disable spoken replies in --voice mode (STT testing).",
    )
    return parser.parse_args(argv)


def parse_command(text: str) -> str:
    """Strip leading wake phrase/punctuation and normalize command text."""
    return WAKE_RE.sub("", text.strip()).strip(" ,.!?:;").lower()


async def confirm(name, args) -> bool:
    """Prompt the user via a worker thread before running an unlisted tool."""
    answer = await asyncio.to_thread(input, f"Run {name} {args}? [y/N] ")
    return answer.strip().lower() == "y"


async def process_turn(text: str, history: list[dict], mcp: Client, confirm_fn=confirm) -> str:
    """Handle one user command via FAST path or LLM brain, preserving context."""
    command = parse_command(text)
    mark = len(history)
    try:
        if command in FAST:
            tool_name, tool_args = FAST[command]
            result = await mcp.call_tool(tool_name, tool_args)
            reply = str(result.data) if result.data is not None else ""
            history.append({"role": "user", "content": text})
            history.append({"role": "assistant", "content": reply})
        else:
            reply = await ask(text, history, mcp, confirm_fn)
    except Exception as exc:
        del history[mark:]  # drop the half-finished turn
        reply = f"That failed: {exc}"
    users = [i for i, m in enumerate(history) if m["role"] == "user"]
    if len(users) > 6:
        del history[: users[-6]]  # keep the last six exchanges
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


async def _run_voice_loop(history: list[dict], mcp: Client, no_tts: bool) -> None:
    recorder = Recorder()
    transcriber = Transcriber()
    speaker = None if no_tts else Speaker()

    print("Loading voice models...")
    await asyncio.to_thread(transcriber.load)
    if speaker is not None:
        await asyncio.to_thread(speaker.load)
    print("Maya voice mode ready.")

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

        reply = await process_turn(text, history, mcp, confirm)
        print("Maya:", reply)
        if speaker is not None and reply:
            await asyncio.to_thread(speaker.speak, reply)


async def main(voice: bool = False, no_tts: bool = False) -> None:
    """Run Maya in typed mode (default) or Push-to-Talk voice mode."""
    history: list[dict] = []
    try:
        async with Client(hub) as mcp:
            if voice:
                await _run_voice_loop(history, mcp, no_tts=no_tts)
            else:
                await _run_typed_loop(history, mcp)
    finally:
        cancel_all_tasks()


if __name__ == "__main__":
    cli_args = parse_args()
    asyncio.run(main(voice=cli_args.voice, no_tts=cli_args.no_tts))
