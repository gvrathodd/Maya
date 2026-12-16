import os
import re
import sys
from pathlib import Path

import numpy as np
import sounddevice as sd
from piper_tts import PiperVoice
from piper_tts.download_voices import download_voice

DEFAULT_VOICE = "en_GB-alba-medium"
_TRAILING_SILENCE_SEC = 0.15

_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((?:https?://|mailto:)[^)]+\)")
_URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_HEADING_OR_BULLET_RE = re.compile(r"(?m)^\s*(?:#{1,6}\s+|[-*•]\s+)")
_EMPHASIS_RE = re.compile(r"[*`]+|(?<!\w)_+|_+(?!\w)")
_WHITESPACE_RE = re.compile(r"\s+")


def _default_voices_dir() -> Path:
    base = Path(os.getenv("LOCALAPPDATA") or (Path.home() / "AppData" / "Local"))
    return base / "maya" / "voices"


def clean_for_speech(text: str) -> str:
    """Strip Markdown formatting, code fences, and URLs for natural TTS output."""
    cleaned = _CODE_FENCE_RE.sub(" ", text)
    cleaned = _MD_LINK_RE.sub(r"\1", cleaned)
    cleaned = _URL_RE.sub("", cleaned)
    cleaned = _HEADING_OR_BULLET_RE.sub("", cleaned)
    cleaned = _EMPHASIS_RE.sub("", cleaned)
    return _WHITESPACE_RE.sub(" ", cleaned).strip()


class Speaker:
    """Local neural Piper TTS speaker using blocking half-duplex playback."""

    def __init__(
        self,
        voice_name: str | None = None,
        voices_dir: Path | None = None,
    ) -> None:
        self.voice_name = (
            voice_name or os.getenv("PIPER_VOICE", DEFAULT_VOICE)
        ).strip() or DEFAULT_VOICE
        self.voices_dir = voices_dir or _default_voices_dir()
        self._voice: PiperVoice | None = None

    def _ensure_voice_files(self) -> tuple[Path, Path]:
        self.voices_dir.mkdir(parents=True, exist_ok=True)
        onnx_path = self.voices_dir / f"{self.voice_name}.onnx"
        config_path = self.voices_dir / f"{self.voice_name}.onnx.json"
        if not (onnx_path.is_file() and config_path.is_file()):
            resolved = download_voice(self.voice_name, self.voices_dir)
            onnx_path = self.voices_dir / f"{resolved}.onnx"
            config_path = self.voices_dir / f"{resolved}.onnx.json"
        return onnx_path, config_path

    def load(self) -> PiperVoice:
        """Load PiperVoice once and keep it warm in memory."""
        if self._voice is None:
            onnx_path, config_path = self._ensure_voice_files()
            self._voice = PiperVoice.load(
                onnx_path, config_path=config_path, use_cuda=False
            )
        return self._voice

    def speak(self, text: str) -> None:
        """Synthesize full reply, pad 150ms silence, and play synchronously."""
        clean = clean_for_speech(text)
        if not clean:
            return
        try:
            voice = self.load()
            chunks: list[np.ndarray] = []
            sample_rate = 22050
            for chunk in voice.synthesize(clean):
                arr = np.asarray(chunk.audio_float_array, dtype=np.float32).reshape(-1)
                if arr.size > 0:
                    chunks.append(arr)
                    sample_rate = int(chunk.sample_rate)
            if not chunks:
                return
            silence = np.zeros(int(sample_rate * _TRAILING_SILENCE_SEC), dtype=np.float32)
            audio = np.ascontiguousarray(np.concatenate([*chunks, silence]), dtype=np.float32)
            sd.play(audio, samplerate=sample_rate, blocking=True)
            sd.wait()
        except Exception as exc:
            print(f"TTS playback error: {exc}", file=sys.stderr)
