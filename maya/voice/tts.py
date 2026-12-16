import os
import re
from pathlib import Path

import numpy as np
import sounddevice as sd
from piper_tts import PiperVoice
from piper_tts.download_voices import download_voice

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
    """Local neural Piper TTS speaker streaming half-duplex audio chunks."""

    def __init__(
        self,
        voice_name: str | None = None,
        voices_dir: Path | None = None,
    ) -> None:
        self.voice_name = (
            voice_name or os.getenv("PIPER_VOICE", "en_US-amy-medium")
        ).strip() or "en_US-amy-medium"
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
        """Synthesize and stream text synchronously through sounddevice.OutputStream."""
        clean = clean_for_speech(text)
        if not clean:
            return
        voice = self.load()
        stream = None
        current_rate: int | None = None
        try:
            for chunk in voice.synthesize(clean):
                audio = np.asarray(chunk.audio_float_array, dtype=np.float32)
                if audio.size == 0:
                    continue
                rate = int(chunk.sample_rate)
                if stream is None or rate != current_rate:
                    if stream is not None:
                        stream.stop()
                        stream.close()
                    stream = sd.OutputStream(
                        samplerate=rate, channels=1, dtype="float32"
                    )
                    stream.start()
                    current_rate = rate
                stream.write(audio)
        finally:
            if stream is not None:
                stream.stop()
                stream.close()
