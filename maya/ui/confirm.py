import asyncio
import ctypes
from typing import Any

MB_YESNO = 0x00000004
MB_ICONWARNING = 0x00000030
MB_DEFBUTTON2 = 0x00000100
MB_TOPMOST = 0x00040000
MB_SETFOREGROUND = 0x00010000

CONFIRM_FLAGS = (
    MB_YESNO | MB_ICONWARNING | MB_DEFBUTTON2 | MB_TOPMOST | MB_SETFOREGROUND
)

IDYES = 6


def format_confirmation_message(tool_name: str, args: dict[str, Any] | None) -> str:
    """Build a concise, human-readable confirmation summary for gated tools."""
    data = args or {}
    if tool_name == "delete_file":
        summary = f"Permanently delete this file?\n\nPath: {data.get('path', '')}"
    elif tool_name == "overwrite_document":
        summary = f"Overwrite an existing document?\n\nTitle: {data.get('title', '')}"
    elif tool_name == "force_close_app":
        summary = (
            "Force-close this application (unsaved changes may be lost)?\n\n"
            f"Target: {data.get('name', '')}"
        )
    elif tool_name == "open_path":
        app = data.get("app")
        app_line = f"\nApp: {app}" if app else ""
        summary = (
            f"Open this local file or folder?\n\nPath: {data.get('path', '')}{app_line}"
        )
    elif tool_name == "get_clipboard":
        summary = "Allow Maya to read your current clipboard contents?"
    else:
        details = ", ".join(f"{k}={v!r}" for k, v in data.items()) or "no arguments"
        summary = f"Run gated action?\n\nDetails: {details}"

    return f"Action: {tool_name}\n\n{summary}"


def gui_confirm(tool_name: str, args: dict[str, Any] | None = None) -> bool:
    """Show a top-most native Win32 Yes/No dialog with 'No' selected by default."""
    message = format_confirmation_message(tool_name, args)
    result = ctypes.windll.user32.MessageBoxW(
        0,
        message,
        "Maya — Confirm Action",
        CONFIRM_FLAGS,
    )
    return int(result) == IDYES


def make_gui_confirm(speaker=None):
    """Create an async confirm_fn for headless tray mode."""

    async def _gui_confirm(tool_name: str, args: dict[str, Any]) -> bool:
        if speaker is not None:
            await asyncio.to_thread(
                speaker.speak, "Please confirm in the popup dialog"
            )
        return await asyncio.to_thread(gui_confirm, tool_name, args)

    return _gui_confirm
