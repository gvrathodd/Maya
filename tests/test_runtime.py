import logging
import sys
from logging.handlers import RotatingFileHandler
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from maya.main import process_turn
from maya.runtime import (
    ERROR_ALREADY_EXISTS,
    LOG_BACKUP_COUNT,
    LOG_MAX_BYTES,
    SessionStats,
    SingleInstanceLock,
    get_log_path,
    redirect_stdio_to_log,
    setup_logging,
)


def _close_maya_handlers() -> None:
    logger = logging.getLogger("maya")
    for handler in list(logger.handlers):
        handler.close()
        logger.removeHandler(handler)


def test_get_log_path_uses_localappdata(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert get_log_path() == tmp_path / "maya" / "logs" / "maya.log"


def test_setup_logging_configures_rotating_handler_without_duplicates(tmp_path):
    log_file = tmp_path / "logs" / "maya.log"
    try:
        logger = setup_logging(log_file)
        setup_logging(log_file)

        rotating = [h for h in logger.handlers if isinstance(h, RotatingFileHandler)]
        assert len(rotating) == 1
        handler = rotating[0]
        assert handler.maxBytes == LOG_MAX_BYTES == 2 * 1024 * 1024
        assert handler.backupCount == LOG_BACKUP_COUNT == 3
        assert log_file.parent.is_dir()

        logger.info("hello runtime log")
        handler.flush()
        text = log_file.read_text(encoding="utf-8")
        assert "hello runtime log" in text
        assert "[INFO]" in text
    finally:
        _close_maya_handlers()


def test_redirect_stdio_to_log_handles_none_streams_and_excepthook(monkeypatch, tmp_path):
    log_file = tmp_path / "logs" / "maya.log"
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    orig_excepthook = sys.excepthook
    try:
        logger = redirect_stdio_to_log(log_file)
        assert sys.stdout is not None
        assert sys.stderr is not None

        print("Headless print reached log")
        for h in logger.handlers:
            h.flush()

        try:
            raise RuntimeError("boom in headless thread")
        except RuntimeError as exc:
            sys.excepthook(type(exc), exc, exc.__traceback__)
        for h in logger.handlers:
            h.flush()

        content = log_file.read_text(encoding="utf-8")
        assert "Headless print reached log" in content
        assert "RuntimeError: boom in headless thread" in content
        assert "Traceback" in content
    finally:
        sys.excepthook = orig_excepthook
        _close_maya_handlers()


def test_session_stats_counts_and_logs_latency(tmp_path):
    log_file = tmp_path / "maya.log"
    try:
        logger = setup_logging(log_file)
        stats = SessionStats()
        stats.record_turn("FAST", latency_ms=12.3, command="battery status", logger=logger)
        stats.record_turn("Gemini", latency_ms=345.6, command="open yt on brave", logger=logger)
        stats.record_turn("Gemini", latency_ms=50.0, command="bad", error="API down", logger=logger)

        assert stats.fast_count == 1
        assert stats.gemini_count == 2
        assert stats.error_count == 1
        assert stats.summary() == "FAST 1 / Gemini 2"

        for h in logger.handlers:
            h.flush()
        text = log_file.read_text(encoding="utf-8")
        assert "FAST" in text and "12.3ms" in text
        assert "Gemini" in text and "345.6ms" in text
        assert "API down" in text

        stats.record_rejected_speaker(score=0.25, threshold=0.60, context="wake", logger=logger)
        assert stats.rejected_speaker_count == 1
        assert stats.summary() == "FAST 1 / Gemini 2 | Rejected 1"
        for h in logger.handlers:
            h.flush()
        text_after = log_file.read_text(encoding="utf-8")
        assert "0.250" in text_after
        assert "0.60" in text_after
    finally:
        _close_maya_handlers()


async def test_process_turn_updates_stats_and_logs_errors(monkeypatch, tmp_path):
    log_file = tmp_path / "maya.log"
    try:
        setup_logging(log_file)
        stats = SessionStats()

        class FakeMCP:
            async def call_tool(self, name, args):
                return SimpleNamespace(data="90%, charging", content=[])

        history = []
        reply_fast = await process_turn("battery status", history, FakeMCP(), stats=stats)
        assert reply_fast == "90%, charging"
        assert stats.fast_count == 1
        assert stats.gemini_count == 0

        async def fake_ask(text, hist, mcp, confirm_fn, audio_wav_b64=None):
            return "Opened Brave."

        monkeypatch.setattr("maya.main.ask", fake_ask)
        reply_gemini = await process_turn("open youtube on brave", history, FakeMCP(), stats=stats)
        assert reply_gemini == "Opened Brave."
        assert stats.fast_count == 1
        assert stats.gemini_count == 1

        async def failing_ask(*a, **kw):
            raise ValueError("gemini stalled")

        monkeypatch.setattr("maya.main.ask", failing_ask)
        reply_err = await process_turn("summarize this", history, FakeMCP(), stats=stats)
        assert "gemini stalled" in reply_err
        assert stats.error_count == 1

        logger = logging.getLogger("maya")
        for h in logger.handlers:
            h.flush()
        text = log_file.read_text(encoding="utf-8")
        assert "ValueError: gemini stalled" in text
    finally:
        _close_maya_handlers()


def test_single_instance_lock_acquires_and_rejects_duplicate(monkeypatch):
    fake_kernel32 = MagicMock()
    fake_ctypes = SimpleNamespace(windll=SimpleNamespace(kernel32=fake_kernel32))
    monkeypatch.setattr("maya.runtime.ctypes", fake_ctypes)

    # First instance: no existing mutex
    fake_kernel32.CreateMutexW.return_value = 101
    fake_kernel32.GetLastError.return_value = 0

    with SingleInstanceLock("Local\\MayaTestMutex") as lock:
        assert lock.acquired is True
        fake_kernel32.CreateMutexW.assert_called_once_with(None, False, "Local\\MayaTestMutex")
    fake_kernel32.ReleaseMutex.assert_called_once_with(101)
    fake_kernel32.CloseHandle.assert_called_once_with(101)

    # Second instance: ERROR_ALREADY_EXISTS (183)
    fake_kernel32.reset_mock()
    fake_kernel32.CreateMutexW.return_value = 102
    fake_kernel32.GetLastError.return_value = ERROR_ALREADY_EXISTS

    with SingleInstanceLock("Local\\MayaTestMutex") as dup_lock:
        assert dup_lock.acquired is False
    fake_kernel32.ReleaseMutex.assert_not_called()
    fake_kernel32.CloseHandle.assert_called_once_with(102)
