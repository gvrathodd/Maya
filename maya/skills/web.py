import webbrowser
from urllib.parse import quote_plus, urlparse

from fastmcp import FastMCP

mcp = FastMCP("web")


@mcp.tool
def open_url(url: str) -> str:
    """Open an http:// or https:// URL in the default browser."""
    cleaned = url.strip()
    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
        return "Refused: only http:// and https:// URLs are allowed."
    webbrowser.open(cleaned)
    return f"Opened {cleaned}"


@mcp.tool
def web_search(query: str) -> str:
    """Search the web for a query in the default browser."""
    cleaned = query.strip()
    if not cleaned:
        return "Please provide a search query."
    webbrowser.open(f"https://www.google.com/search?q={quote_plus(cleaned)}")
    return f"Searched the web for {cleaned}"
