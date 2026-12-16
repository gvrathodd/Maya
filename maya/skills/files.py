import os
import re
import subprocess
from pathlib import Path
from typing import Literal

import docx
from fastmcp import FastMCP

from maya.skills.apps import resolve_app_executable

mcp = FastMCP("files")

_SKIP_DIRS = {".git", ".venv", "node_modules", "__pycache__"}
_MAX_RESULTS = 15
_INVALID_CHARS_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def _safe_roots(folder: str) -> list[Path] | None:
    home = Path.home()
    mapping = {
        "desktop": [home / "Desktop"],
        "documents": [home / "Documents"],
        "downloads": [home / "Downloads"],
        "home": [home / "Desktop", home / "Documents", home / "Downloads"],
        "all": [home / "Desktop", home / "Documents", home / "Downloads"],
    }
    return mapping.get(folder.strip().lower())


def _safe_filename(title: str) -> str:
    stem = _INVALID_CHARS_RE.sub("_", Path(title.strip()).name).strip(" .")
    return stem or "document"


def _write_document(
    title: str,
    content: str,
    format: Literal["docx", "md", "txt"],
    open_after: bool,
    allow_overwrite: bool,
) -> str:
    docs_dir = Path.home() / "Documents" / "MayaDocs"
    docs_dir.mkdir(parents=True, exist_ok=True)
    target = docs_dir / f"{_safe_filename(title)}.{format}"

    if target.exists() and not allow_overwrite:
        return (
            f"File already exists: {target}. "
            "Use overwrite_document if you want to replace it."
        )

    if format == "docx":
        doc = docx.Document()
        doc.add_heading(title.strip() or "Document", level=1)
        for line in content.splitlines():
            if line.strip():
                doc.add_paragraph(line)
        doc.save(target)
    else:
        target.write_text(content, encoding="utf-8")

    if open_after:
        os.startfile(str(target))
    return f"Saved document to {target}"


@mcp.tool
def find_files(query: str, folder: str = "home") -> str:
    """Search filenames inside safe user folders (Desktop, Documents, Downloads)."""
    needle = query.strip().lower()
    if not needle:
        return "Please provide a search query."

    roots = _safe_roots(folder)
    if roots is None:
        return "Folder must be one of: home, desktop, documents, downloads"

    matches: list[str] = []
    for root in roots:
        if not root.is_dir():
            continue
        for dirpath, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if d not in _SKIP_DIRS]
            for fname in filenames:
                if needle in fname.lower():
                    matches.append(str(Path(dirpath) / fname))
                    if len(matches) >= _MAX_RESULTS:
                        return "\n".join(matches)
    return "\n".join(matches) if matches else "No matching files found"


def _resolve_shorthand(path: str) -> Path:
    key = path.strip().lower()
    home = Path.home()
    shorthands = {
        "desktop": home / "Desktop",
        "documents": home / "Documents",
        "docs": home / "Documents" / "MayaDocs",
        "downloads": home / "Downloads",
        "pictures": home / "Pictures",
        "screenshots": home / "Pictures" / "MayaScreenshots",
    }
    return shorthands[key] if key in shorthands else Path(path).expanduser()


@mcp.tool
def open_path(path: str, app: str | None = None) -> str:
    """Open an existing file or folder shorthand, optionally with a specific app."""
    target = _resolve_shorthand(path)
    if not target.exists():
        return f"Path not found: {target}"
    if app and app.strip():
        exe = resolve_app_executable(app.strip())
        if not exe:
            return f"Application '{app}' was not found; could not open {target}."
        subprocess.Popen([exe, str(target)])
        return f"Opened {target} with {app.strip()}"
    os.startfile(str(target))
    return f"Opened {target}"


@mcp.tool
def create_document(
    title: str,
    content: str,
    format: Literal["docx", "md", "txt"] = "docx",
    open_after: bool = True,
) -> str:
    """Create a .docx, .md, or .txt document in ~/Documents/MayaDocs/ without overwriting."""
    return _write_document(title, content, format, open_after, allow_overwrite=False)


@mcp.tool
def overwrite_document(
    title: str,
    content: str,
    format: Literal["docx", "md", "txt"] = "docx",
    open_after: bool = True,
) -> str:
    """Create or replace an existing document in ~/Documents/MayaDocs/."""
    return _write_document(title, content, format, open_after, allow_overwrite=True)


@mcp.tool
def delete_file(path: str) -> str:
    """Delete a single file (never a directory). Always requires confirmation."""
    target = Path(path).expanduser()
    if not target.exists():
        return f"File not found: {target}"
    if target.is_dir():
        return f"Refusing to delete a directory: {target}"
    target.unlink()
    return f"Deleted {target}"
