import ctypes

import psutil
from fastmcp import FastMCP

mcp = FastMCP("system")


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
