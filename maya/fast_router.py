import re

_WAKE_RE = re.compile(
    r"^\s*(?:(?:hey|ok|okay|hi)\b[\s,!.:;-]+maya(?!['’]s\b)(?:[\s,!.:;-]+|$)"
    r"|maya(?!['’]s\b)(?:[\s,!.:;-]+|$)"
    r"|hey[\s,!.:;-]+)",
    re.IGNORECASE,
)

_DESTRUCTIVE_RE = re.compile(
    r"\b(?:delete|remove|erase|overwrite|replace|force\s+close|kill|terminate|open\s+path|clipboard)\b",
    re.IGNORECASE,
)

_BAILOUT_SUBSTRINGS = (
    "http",
    ".com",
    "youtube",
    "netflix",
    "google",
    "spotify",
    "search",
)

_BAILOUT_WORDS_RE = re.compile(
    r"\b(?:and|then|on|in|this|it|that|don't|do\s+not|never)\b",
    re.IGNORECASE,
)

_NON_APP_TARGET_RE = re.compile(
    r"(?:\b(?:file|folder|document|documents|downloads|desktop|pictures|screenshots|docs|my|the|a|an)\b|\.[a-z0-9]{1,5}$)",
    re.IGNORECASE,
)

_TIMER_RE = re.compile(
    r"^(?:set\s+)?(?:a\s+)?timer\s+(?:for\s+)?(\d+)\s*"
    r"(seconds?|secs?|s|minutes?|mins?|m|hours?|hrs?|h)"
    r"(?:\s+(?:called|named|for)\s+(.+))?$"
)
_SET_VOL_RE = re.compile(
    r"^(?:set|change|put|adjust|edges?)\s+(?:the\s+)?volume\s+(?:to\s+)?(\d{1,3})\s*%?$"
)
_ADJ_VOL_RE = re.compile(
    r"^(?:turn\s+(?:the\s+)?volume\s+(up|down)"
    r"|volume\s+(up|down)"
    r"|(increase|raise|decrease|lower)\s+(?:the\s+)?volume)"
    r"(?:\s+(?:by\s+)?(\d{1,3})\s*(?:%|percent)?)?$"
)
_REL_PCT_VOL_RE = re.compile(
    r"^(?:(\d{1,3})\s*(?:%|percent)\s+(less|lower|quieter|down|more|louder|up|higher)"
    r"|(lower|decrease|reduce|turn\s+down|raise|increase|turn\s+up)\s+(?:by\s+)?(\d{1,3})\s*(?:%|percent)?)$"
)
_SET_BRI_RE = re.compile(
    r"^(?:set|change|put)\s+(?:the\s+)?(?:screen\s+)?brightness\s+(?:to\s+)?(\d{1,3})\s*%?$"
)
_ADJ_BRI_RE = re.compile(
    r"^(?:turn\s+(?:the\s+)?brightness\s+(up|down)"
    r"|brightness\s+(up|down)"
    r"|(increase|raise|decrease|lower)\s+(?:the\s+)?brightness)"
    r"(?:\s+by\s+(\d{1,3}))?$"
)
_MUTE_RE = re.compile(
    r"^(mute|unmute)(?:\s+(?:the\s+)?(?:volume|audio|sound|speakers|laptop))?$"
)
_OPEN_APP_RE = re.compile(r"^(?:open|launch|start)\s+(.+)$")
_CLOSE_APP_RE = re.compile(r"^close\s+(.+)$")
_MANAGE_WIN_RE = re.compile(r"^(minimize|maximize|restore|focus|switch\s+to)\s+(.+)$")


def normalize_command(text: str) -> str:
    """Strip optional wake phrase and surrounding punctuation, lowercased."""
    return _WAKE_RE.sub("", text.strip()).strip(" ,.!?:;").lower()


def _should_bail_out(command: str) -> bool:
    if not command:
        return True
    if _DESTRUCTIVE_RE.search(command):
        return True
    if any(tok in command for tok in _BAILOUT_SUBSTRINGS):
        return True
    if _BAILOUT_WORDS_RE.search(command):
        return True
    if command.startswith("play ") and command != "play pause":
        return True
    return False


def match_fast_route(text: str) -> tuple[str, dict] | None:
    """Match a clear, single-intent, non-destructive command or return None."""
    cmd = normalize_command(text)
    if _should_bail_out(cmd):
        return None

    # System & telemetry
    if cmd in ("lock", "lock laptop", "lock my laptop", "lock the laptop", "lock screen", "lock my screen", "lock the screen"):
        return ("lock_laptop", {})
    if cmd in ("battery", "battery status", "check battery", "what is my battery", "how much battery"):
        return ("battery_status", {})
    if cmd in ("system stats", "check system stats", "cpu usage", "check cpu usage", "ram usage"):
        return ("system_stats", {})
    if cmd in ("screenshot", "take screenshot", "take a screenshot"):
        return ("take_screenshot", {})
    if cmd in ("what is open", "list open apps", "open windows"):
        return ("list_open_apps", {})

    # Media
    if re.fullmatch(r"(?:pause|resume)(?:\s+(?:the\s+)?(?:music|song|track|video|playback))?|play[\s/]+pause", cmd):
        return ("media_control", {"action": "play_pause"})
    if re.fullmatch(r"(?:next|skip)(?:\s+(?:song|track|video))?", cmd):
        return ("media_control", {"action": "next"})
    if re.fullmatch(r"(?:previous|prev|back)(?:\s+(?:song|track|video))?", cmd):
        return ("media_control", {"action": "previous"})

    # Volume
    if m := re.fullmatch(_SET_VOL_RE, cmd):
        return ("set_volume", {"level": int(m.group(1))})
    if m := re.fullmatch(_ADJ_VOL_RE, cmd):
        direction = m.group(1) or m.group(2) or m.group(3)
        step = int(m.group(4) or 10)
        sign = -1 if direction in ("down", "decrease", "lower") else 1
        return ("adjust_volume", {"delta": sign * step})
    if m := re.fullmatch(_REL_PCT_VOL_RE, cmd):
        if m.group(1) is not None:
            step = int(m.group(1))
            direction = m.group(2)
        else:
            direction = m.group(3)
            step = int(m.group(4))
        sign = (
            -1
            if direction in ("less", "lower", "quieter", "down", "decrease", "reduce", "turn down")
            else 1
        )
        return ("adjust_volume", {"delta": sign * step})
    if m := re.fullmatch(_MUTE_RE, cmd):
        return ("mute_volume", {"mute": m.group(1) == "mute"})

    # Brightness
    if m := re.fullmatch(_SET_BRI_RE, cmd):
        return ("set_brightness", {"level": int(m.group(1))})
    if m := re.fullmatch(_ADJ_BRI_RE, cmd):
        direction = m.group(1) or m.group(2) or m.group(3)
        step = int(m.group(4) or 10)
        sign = -1 if direction in ("down", "decrease", "lower") else 1
        return ("adjust_brightness", {"delta": sign * step})

    # Simple timers
    if m := re.fullmatch(_TIMER_RE, cmd):
        qty = int(m.group(1))
        unit = m.group(2).lower()
        mult = 1 if unit.startswith("s") else 60 if unit.startswith("m") else 3600
        label = (m.group(3) or "").strip() or "Timer"
        return ("set_timer", {"seconds": qty * mult, "label": label})

    # Single-app lifecycle
    if m := re.fullmatch(_OPEN_APP_RE, cmd):
        target = m.group(1).strip()
        if not _NON_APP_TARGET_RE.search(target):
            return ("open_app", {"name": target})
    if m := re.fullmatch(_CLOSE_APP_RE, cmd):
        target = m.group(1).strip()
        if not _NON_APP_TARGET_RE.search(target):
            return ("close_app", {"name": target})
    if m := re.fullmatch(_MANAGE_WIN_RE, cmd):
        raw_action, target = m.group(1), m.group(2).strip()
        action = "focus" if raw_action.startswith("switch") else raw_action
        if not _NON_APP_TARGET_RE.search(target):
            return ("manage_window", {"name": target, "action": action})

    return None


def _extract_result_text(result) -> str:
    if getattr(result, "data", None) is not None:
        return str(result.data)
    texts = [
        block.text
        for block in (getattr(result, "content", None) or [])
        if getattr(block, "text", None) is not None
    ]
    return "\n".join(texts)


async def try_fast_route(text: str, mcp) -> tuple[bool, str | None]:
    """Execute clear non-destructive single-intent commands locally with 0 LLM calls."""
    matched = match_fast_route(text)
    if matched is None:
        return False, None
    tool_name, tool_args = matched
    result = await mcp.call_tool(tool_name, tool_args)
    return True, _extract_result_text(result)
