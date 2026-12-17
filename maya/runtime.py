import ctypes
import logging
import os
import sys
import threading
from dataclasses import dataclass, field
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import Literal

LOG_MAX_BYTES = 2 * 1024 * 1024  # 2 MB
LOG_BACKUP_COUNT = 3
ERROR_ALREADY_EXISTS = 183
DEFAULT_MUTEX_NAME = "Local\\MayaTrayDaemon"


def get_log_path() -> Path:
    """Return %LOCALAPPDATA%\\maya\\logs\\maya.log."""
    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
    return base / "maya" / "logs" / "maya.log"


def setup_logging(log_path: Path | None = None) -> logging.Logger:
    """Configure Maya's rotating file logger (2 MB max, 3 backups)."""
    target = Path(log_path) if log_path is not None else get_log_path()
    target.parent.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger("maya")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    for existing in list(logger.handlers):
        existing.close()
        logger.removeHandler(existing)

    handler = RotatingFileHandler(
        target,
        maxBytes=LOG_MAX_BYTES,
        backupCount=LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    )
    logger.addHandler(handler)
    return logger


class _LogStream:
    """Minimal text stream adapter so headless print() calls write cleanly to logs."""

    encoding = "utf-8"

    def __init__(self, logger: logging.Logger, level: int = logging.INFO) -> None:
        self._logger = logger
        self._level = level
        self._buffer = ""

    def write(self, text: str) -> int:
        if not text:
            return 0
        self._buffer += text
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            stripped = line.rstrip("\r")
            if stripped:
                self._logger.log(self._level, stripped)
        return len(text)

    def flush(self) -> None:
        if self._buffer:
            stripped = self._buffer.rstrip("\r\n")
            self._buffer = ""
            if stripped:
                self._logger.log(self._level, stripped)

    def isatty(self) -> bool:
        return False


def redirect_stdio_to_log(
    log_path: Path | None = None,
    force: bool = False,
) -> logging.Logger:
    """Ensure pythonw headless launches never crash on None stdout/stderr or unhandled errors."""
    logger = setup_logging(log_path)

    if sys.stdout is None or force:
        sys.stdout = _LogStream(logger, logging.INFO)
    if sys.stderr is None or force:
        sys.stderr = _LogStream(logger, logging.ERROR)

    def _excepthook(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            return
        logger.critical(
            "Uncaught exception", exc_info=(exc_type, exc_value, exc_tb)
        )

    def _thread_excepthook(args: threading.ExceptHookArgs) -> None:
        if args.exc_type is SystemExit:
            return
        thread_name = args.thread.name if args.thread is not None else "unknown"
        logger.critical(
            "Uncaught exception in thread %s",
            thread_name,
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )

    sys.excepthook = _excepthook
    threading.excepthook = _thread_excepthook
    return logger


@dataclass
class SessionStats:
    """Thread-safe counter and latency tracker for FAST vs. Gemini turns."""

    fast_count: int = 0
    gemini_count: int = 0
    error_count: int = 0
    rejected_speaker_count: int = 0
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def summary(self) -> str:
        with self._lock:
            base = f"FAST {self.fast_count} / Gemini {self.gemini_count}"
            if self.rejected_speaker_count > 0:
                return f"{base} | Rejected {self.rejected_speaker_count}"
            return base

    def record_rejected_speaker(
        self,
        score: float,
        threshold: float,
        context: str = "wake",
        logger: logging.Logger | None = None,
        *,
        result=None,
    ) -> None:
        with self._lock:
            self.rejected_speaker_count += 1
            rejected_total = self.rejected_speaker_count

        target_logger = logger or logging.getLogger("maya")
        if result is not None:
            target_logger.warning(
                "Rejected unverified speaker (%s): cosine=%.3f < threshold=%.2f "
                "(centroid=%.3f, max=%.3f, raw=%.2fs, speech=%.2fs, rms=%.3f, reason=%s) "
                "rejected_total=%d",
                context,
                score,
                threshold,
                getattr(result, "centroid_score", 0.0),
                getattr(result, "max_sample_score", 0.0),
                getattr(result, "raw_sec", 0.0),
                getattr(result, "speech_sec", 0.0),
                getattr(result, "rms", 0.0),
                getattr(result, "reason", "below_threshold"),
                rejected_total,
            )
        else:
            target_logger.warning(
                "Rejected unverified speaker (%s): cosine=%.3f < threshold=%.2f rejected_total=%d",
                context,
                score,
                threshold,
                rejected_total,
            )

    def record_turn(
        self,
        route: Literal["FAST", "Gemini"],
        latency_ms: float,
        command: str = "",
        error: str | None = None,
        logger: logging.Logger | None = None,
    ) -> None:
        with self._lock:
            if route == "FAST":
                self.fast_count += 1
            else:
                self.gemini_count += 1
            if error:
                self.error_count += 1
            fast_total = self.fast_count
            gemini_total = self.gemini_count

        target_logger = logger or logging.getLogger("maya")
        msg = (
            f"route={route} latency={latency_ms:.1f}ms "
            f"counts=FAST:{fast_total}/Gemini:{gemini_total}"
        )
        if command:
            msg += f" command={command!r}"
        if error:
            target_logger.error("%s error=%s", msg, error)
        else:
            target_logger.info(msg)


class SingleInstanceLock:
    """Windows named mutex guard ensuring only one tray daemon runs at a time."""

    def __init__(self, name: str = DEFAULT_MUTEX_NAME) -> None:
        self.name = name
        self._handle: int | None = None
        self.acquired: bool = False

    def acquire(self) -> bool:
        if self.acquired:
            return True
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.CreateMutexW(None, False, self.name)
        last_error = kernel32.GetLastError()
        if not handle:
            self.acquired = False
            return False
        if last_error == ERROR_ALREADY_EXISTS:
            kernel32.CloseHandle(handle)
            self._handle = None
            self.acquired = False
            return False
        self._handle = handle
        self.acquired = True
        return True

    def release(self) -> None:
        if self._handle is None:
            self.acquired = False
            return
        kernel32 = ctypes.windll.kernel32
        handle = self._handle
        was_acquired = self.acquired
        self._handle = None
        self.acquired = False
        if was_acquired:
            try:
                kernel32.ReleaseMutex(handle)
            except Exception:
                pass
        try:
            kernel32.CloseHandle(handle)
        except Exception:
            pass

    def __enter__(self) -> "SingleInstanceLock":
        self.acquire()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.release()
