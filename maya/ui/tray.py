import argparse
import asyncio
import logging
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Literal

import pystray
from dotenv import load_dotenv
from fastmcp import Client
from PIL import Image, ImageDraw

from maya.hub import hub
from maya.main import _run_hands_free_loop
from maya.runtime import SessionStats, SingleInstanceLock, get_log_path, redirect_stdio_to_log
from maya.skills.notes import cancel_all_tasks
from maya.ui.confirm import make_gui_confirm

TrayState = Literal["idle", "listening", "speaking", "muted"]

STATE_LABELS: dict[str, str] = {
    "idle": "Idle (Hey Maya)",
    "listening": "Listening",
    "speaking": "Speaking / Thinking",
    "muted": "Muted",
}

_STATE_COLORS: dict[str, tuple[tuple[int, int, int, int], tuple[int, int, int, int]]] = {
    "idle": ((20, 184, 166, 255), (204, 251, 241, 255)),      # teal ring
    "listening": ((34, 197, 94, 255), (220, 252, 231, 255)),  # bright green ring
    "speaking": ((245, 158, 11, 255), (254, 243, 199, 255)),  # amber ring
    "muted": ((100, 116, 139, 255), (239, 68, 68, 255)),      # slate + red slash
}


def create_tray_icon_image(state: TrayState) -> Image.Image:
    """Render a crisp 64x64 RGBA status icon programmatically for the tray state."""
    ring_color, accent_color = _STATE_COLORS.get(state, _STATE_COLORS["idle"])
    img = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    # Dark circular backdrop + colored status ring
    draw.ellipse((4, 4, 60, 60), fill=(15, 23, 42, 255), outline=ring_color, width=6)

    if state == "muted":
        draw.ellipse((24, 24, 40, 40), fill=(71, 85, 105, 255))
        draw.line((16, 48, 48, 16), fill=accent_color, width=6)
    elif state == "speaking":
        draw.rounded_rectangle((18, 24, 24, 40), radius=3, fill=accent_color)
        draw.rounded_rectangle((29, 16, 35, 48), radius=3, fill=accent_color)
        draw.rounded_rectangle((40, 24, 46, 40), radius=3, fill=accent_color)
    elif state == "listening":
        draw.ellipse((18, 18, 46, 46), outline=accent_color, width=4)
        draw.ellipse((25, 25, 39, 39), fill=accent_color)
    else:  # idle
        draw.rounded_rectangle((26, 17, 38, 35), radius=6, fill=accent_color)
        draw.arc((21, 23, 43, 43), start=0, end=180, fill=accent_color, width=3)
        draw.line((32, 43, 32, 49), fill=accent_color, width=3)
        draw.line((25, 49, 39, 49), fill=accent_color, width=3)

    return img


def get_project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_pythonw_path() -> Path:
    venv_pythonw = get_project_root() / ".venv" / "Scripts" / "pythonw.exe"
    if venv_pythonw.exists():
        return venv_pythonw
    return Path(sys.executable).with_name("pythonw.exe")


def get_startup_shortcut_path() -> Path:
    appdata = os.getenv("APPDATA", "").strip()
    base = Path(appdata) if appdata else (Path.home() / "AppData" / "Roaming")
    return base / "Microsoft" / "Windows" / "Start Menu" / "Programs" / "Startup" / "Maya.lnk"


def _ps_quote(value: str) -> str:
    return "'" + value.replace("'", "''") + "'"


def install_startup_shortcut() -> Path:
    """Create %APPDATA%\\...\\Startup\\Maya.lnk pointing to .venv\\Scripts\\pythonw.exe."""
    shortcut_path = get_startup_shortcut_path()
    shortcut_path.parent.mkdir(parents=True, exist_ok=True)
    pythonw = get_pythonw_path()
    workdir = get_project_root()

    script = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$sc = $ws.CreateShortcut({_ps_quote(str(shortcut_path))}); "
        f"$sc.TargetPath = {_ps_quote(str(pythonw))}; "
        "$sc.Arguments = '-m maya.ui.tray'; "
        f"$sc.WorkingDirectory = {_ps_quote(str(workdir))}; "
        "$sc.Description = 'Maya Voice Assistant'; "
        "$sc.Save()"
    )
    subprocess.run(["powershell", "-NoProfile", "-Command", script], check=True)
    return shortcut_path


def remove_startup_shortcut() -> bool:
    """Remove Maya.lnk from the Windows Startup folder if present."""
    shortcut_path = get_startup_shortcut_path()
    existed = shortcut_path.exists()
    shortcut_path.unlink(missing_ok=True)
    return existed


class MayaTrayApp:
    """Windows system tray daemon hosting Maya's hands-free voice assistant."""

    def __init__(
        self,
        *,
        no_tts: bool = False,
        stats: SessionStats | None = None,
        log_path: Path | None = None,
        voice_loop_fn=None,
    ) -> None:
        self.no_tts = no_tts
        self.stats = stats or SessionStats()
        self.log_path = Path(log_path) if log_path is not None else get_log_path()
        self.voice_loop_fn = voice_loop_fn
        self.stop_event = threading.Event()
        self.pause_event = threading.Event()
        self.state: TrayState = "idle"
        self._state_lock = threading.Lock()
        self._icon: pystray.Icon | None = None
        self._worker_thread: threading.Thread | None = None
        self._icons: dict[TrayState, Image.Image] = {
            s: create_tray_icon_image(s)  # type: ignore[arg-type]
            for s in ("idle", "listening", "speaking", "muted")
        }

    def set_state(self, state: str) -> None:
        normalized: TrayState = (
            state if state in self._icons else "idle"  # type: ignore[assignment]
        )
        if self.pause_event.is_set() and normalized == "idle":
            normalized = "muted"
        with self._state_lock:
            self.state = normalized
            icon = self._icon
        if icon is not None:
            try:
                icon.icon = self._icons[normalized]
                icon.title = f"Maya - {STATE_LABELS[normalized]}"
                icon.update_menu()
            except Exception:
                pass

    def toggle_pause(self, *_args) -> None:
        if self.pause_event.is_set():
            self.pause_event.clear()
            self.set_state("idle")
        else:
            self.pause_event.set()
            self.set_state("muted")

    def open_log_file(self, *_args) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.log_path.exists():
            self.log_path.touch()
        os.startfile(str(self.log_path))

    def quit(self, *_args) -> None:
        self.stop_event.set()
        cancel_all_tasks()
        icon = self._icon
        if icon is not None:
            try:
                icon.stop()
            except Exception:
                pass

    def _status_text(self, _item=None) -> str:
        with self._state_lock:
            label = STATE_LABELS.get(self.state, self.state)
        return f"Status: {label} | {self.stats.summary()}"

    def _pause_label(self, _item=None) -> str:
        return "Resume Mic" if self.pause_event.is_set() else "Pause Mic"

    def _build_menu(self) -> pystray.Menu:
        return pystray.Menu(
            pystray.MenuItem(self._status_text, None, enabled=False),
            pystray.MenuItem(self._pause_label, self.toggle_pause),
            pystray.MenuItem("Open Log File", self.open_log_file),
            pystray.MenuItem("Quit", self.quit),
        )

    async def _run_default_voice_loop(self) -> None:
        load_dotenv()
        history: list[dict] = []
        try:
            async with Client(hub) as mcp:
                await _run_hands_free_loop(
                    history,
                    mcp,
                    no_tts=self.no_tts,
                    confirm_fn_factory=make_gui_confirm,
                    stop_event=self.stop_event,
                    pause_event=self.pause_event,
                    on_state_change=self.set_state,
                    stats=self.stats,
                )
        finally:
            cancel_all_tasks()

    def _worker_main(self) -> None:
        logger = logging.getLogger("maya")
        try:
            if self.voice_loop_fn is not None:
                asyncio.run(
                    self.voice_loop_fn(
                        stop_event=self.stop_event,
                        pause_event=self.pause_event,
                        on_state_change=self.set_state,
                        stats=self.stats,
                        no_tts=self.no_tts,
                    )
                )
            else:
                asyncio.run(self._run_default_voice_loop())
        except Exception:
            logger.exception("Maya tray worker thread exited with an error")
        finally:
            if not self.stop_event.is_set():
                self.quit()

    def run(self) -> int:
        with SingleInstanceLock() as lock:
            if not lock.acquired:
                return 0

            redirect_stdio_to_log(log_path=self.log_path)
            logger = logging.getLogger("maya")
            logger.info("Starting Maya tray daemon")

            self._icon = pystray.Icon(
                "maya",
                icon=self._icons[self.state],
                title=f"Maya - {STATE_LABELS[self.state]}",
                menu=self._build_menu(),
            )

            def _setup(icon) -> None:
                icon.visible = True
                self._worker_thread = threading.Thread(
                    target=self._worker_main,
                    name="maya-voice-loop",
                    daemon=True,
                )
                self._worker_thread.start()

            try:
                self._icon.run(setup=_setup)
            finally:
                self.stop_event.set()
                cancel_all_tasks()
                if self._worker_thread is not None and self._worker_thread.is_alive():
                    self._worker_thread.join(timeout=2.0)
                logger.info("Maya tray daemon stopped")

        return 0


def parse_tray_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Maya Windows System Tray Daemon")
    parser.add_argument(
        "--install-startup",
        action="store_true",
        help="Install Maya.lnk into the Windows Startup folder.",
    )
    parser.add_argument(
        "--remove-startup",
        action="store_true",
        help="Remove Maya.lnk from the Windows Startup folder.",
    )
    parser.add_argument(
        "--no-tts",
        action="store_true",
        help="Run tray daemon without spoken Piper TTS output.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_tray_args(argv)
    if args.install_startup:
        shortcut = install_startup_shortcut()
        print(f"Installed startup shortcut: {shortcut}")
        return 0
    if args.remove_startup:
        removed = remove_startup_shortcut()
        print("Removed startup shortcut." if removed else "Startup shortcut was not present.")
        return 0
    return MayaTrayApp(no_tts=args.no_tts).run()


if __name__ == "__main__":
    raise SystemExit(main())
