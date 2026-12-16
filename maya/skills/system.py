import ctypes
import subprocess
from datetime import datetime
from pathlib import Path

import comtypes
import mss
import psutil
import screen_brightness_control as sbc
from fastmcp import FastMCP
from PIL import Image
from pycaw.pycaw import AudioUtilities

mcp = FastMCP("system")


def _with_endpoint_volume(fn):
    """Run a callback with the default speaker EndpointVolume under COM init."""
    initialized = False
    try:
        comtypes.CoInitialize()
        initialized = True
    except OSError:
        pass
    try:
        endpoint = AudioUtilities.GetSpeakers().EndpointVolume
        return fn(endpoint)
    finally:
        if initialized:
            comtypes.CoUninitialize()


@mcp.tool
def lock_laptop() -> str:
    """Lock the screen when the user asks to lock the laptop."""
    return "Locked" if ctypes.windll.user32.LockWorkStation() else "Lock failed"


@mcp.tool
def battery_status() -> str:
    """Report battery charge and whether the charger is connected."""
    b = psutil.sensors_battery()
    if b is None:
        return "No battery found"
    return f"{b.percent:.0f}%, {'charging' if b.power_plugged else 'on battery'}"


@mcp.tool
def get_volume() -> str:
    """Report the current speaker volume percentage and mute state."""
    def _read(endpoint):
        level = round(endpoint.GetMasterVolumeLevelScalar() * 100)
        muted = bool(endpoint.GetMute())
        return f"Volume: {level}% ({'muted' if muted else 'unmuted'})"

    return _with_endpoint_volume(_read)


@mcp.tool
def set_volume(level: int) -> str:
    """Set the speaker volume percentage between 0 and 100."""
    if not 0 <= level <= 100:
        return "Volume must be between 0 and 100"

    def _write(endpoint):
        endpoint.SetMasterVolumeLevelScalar(level / 100.0, None)
        return f"Volume set to {level}%"

    return _with_endpoint_volume(_write)


@mcp.tool
def adjust_volume(delta: int) -> str:
    """Adjust speaker volume by a signed delta (e.g. +15 or -20), clamped to 0-100."""
    def _adjust(endpoint):
        current = round(endpoint.GetMasterVolumeLevelScalar() * 100)
        new_level = max(0, min(100, current + delta))
        endpoint.SetMasterVolumeLevelScalar(new_level / 100.0, None)
        return f"Volume adjusted to {new_level}%"

    return _with_endpoint_volume(_adjust)


@mcp.tool
def mute_volume(mute: bool) -> str:
    """Mute or unmute the laptop speakers."""
    def _write(endpoint):
        endpoint.SetMute(1 if mute else 0, None)
        return "Muted" if mute else "Unmuted"

    return _with_endpoint_volume(_write)


@mcp.tool
def get_brightness() -> str:
    """Report the current display brightness percentage."""
    levels = sbc.get_brightness()
    if not levels or levels[0] is None:
        return "Could not read brightness"
    return f"Brightness: {levels[0]}%"


@mcp.tool
def set_brightness(level: int) -> str:
    """Set the display brightness percentage between 0 and 100."""
    if not 0 <= level <= 100:
        return "Brightness must be between 0 and 100"
    sbc.set_brightness(level)
    return f"Brightness set to {level}%"


@mcp.tool
def adjust_brightness(delta: int) -> str:
    """Adjust display brightness by a signed delta (e.g. +15 or -20), clamped to 0-100."""
    levels = sbc.get_brightness()
    if not levels or levels[0] is None:
        return "Could not read brightness"
    new_level = max(0, min(100, int(levels[0]) + delta))
    sbc.set_brightness(new_level)
    return f"Brightness adjusted to {new_level}%"


@mcp.tool
def take_screenshot(filename: str | None = None) -> str:
    """Capture the primary monitor and save a PNG into ~/Pictures/MayaScreenshots/."""
    out_dir = Path.home() / "Pictures" / "MayaScreenshots"
    out_dir.mkdir(parents=True, exist_ok=True)

    if filename and filename.strip():
        name = Path(filename.strip()).name
        if not name.lower().endswith(".png"):
            name = f"{name}.png"
    else:
        name = f"screenshot_{datetime.now():%Y%m%d_%H%M%S}.png"

    out_path = out_dir / name
    with mss.mss() as sct:
        monitor = sct.monitors[1] if len(sct.monitors) > 1 else sct.monitors[0]
        shot = sct.grab(monitor)
        img = Image.frombytes("RGB", shot.size, shot.bgra, "raw", "BGRX")
        img.save(out_path, format="PNG")
    return f"Saved screenshot to {out_path}"


@mcp.tool
def system_stats() -> str:
    """Report CPU usage percentage, RAM usage, and primary disk free space."""
    cpu = psutil.cpu_percent(interval=0.1)
    vm = psutil.virtual_memory()
    drive = Path.home().anchor or "C:\\"
    disk = psutil.disk_usage(drive)
    gb = 1024**3
    return (
        f"CPU: {cpu:.0f}%, "
        f"RAM: {vm.used / gb:.1f}/{vm.total / gb:.1f} GB ({vm.percent:.0f}%), "
        f"Disk ({drive}): {disk.free / gb:.1f}/{disk.total / gb:.1f} GB free"
    )


@mcp.tool
def get_clipboard() -> str:
    """Read the current plain-text contents of the Windows clipboard."""
    proc = subprocess.run(
        ["powershell", "-NoProfile", "-Command", "Get-Clipboard -Raw"],
        capture_output=True,
        text=True,
        check=True,
    )
    return proc.stdout or ""


@mcp.tool
def set_clipboard(text: str) -> str:
    """Copy plain text onto the Windows clipboard."""
    subprocess.run(
        [
            "powershell",
            "-NoProfile",
            "-Command",
            "[Console]::In.ReadToEnd() | Set-Clipboard",
        ],
        input=text,
        text=True,
        check=True,
    )
    return "Copied text to clipboard."
