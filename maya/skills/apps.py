import os
from typing import Literal

from fastmcp import FastMCP

mcp = FastMCP("apps")
APPS = {
    "spotify": "spotify:",
    "chrome": "chrome",
    "notepad": "notepad",
    "calculator": "calc",
}


@mcp.tool
def open_app(name: Literal["spotify", "chrome", "notepad", "calculator"]) -> str:
    """Open an application on this laptop."""
    os.startfile(APPS[name])
    return f"Opened {name}"
