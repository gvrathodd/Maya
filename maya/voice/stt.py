import os

import numpy as np
from faster_whisper import WhisperModel

DEFAULT_WHISPER_MODEL = "small.en"
DEFAULT_WHISPER_LANGUAGE = "en"
DEFAULT_INITIAL_PROMPT = (
    "Hey Maya. Indian English voice commands with Hindi song titles and desktop apps: "
    "Zen, Brave, Chrome, Spotify, YouTube, Netflix, VS Code, pause, play, next, "
    "previous, volume, brightness, alarm, timer."
)


class Transcriber:
    """CPU int8 faster-whisper transcriber tuned for Indian English & Hinglish."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
        vad_filter: bool = True,
        language: str | None = None,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
    ) -> None:
        self.model_name = (
            model_name or os.getenv("WHISPER_MODEL", DEFAULT_WHISPER_MODEL)
        ).strip() or DEFAULT_WHISPER_MODEL
        self.device = device
        self.compute_type = compute_type
        self.vad_filter = vad_filter

        raw_lang = (
            language
            if language is not None
            else os.getenv("WHISPER_LANGUAGE", DEFAULT_WHISPER_LANGUAGE)
        ).strip()
        self.language: str | None = (
            None if (not raw_lang or raw_lang.lower() == "auto") else raw_lang
        )

        if initial_prompt is not None:
            self.initial_prompt = initial_prompt
        else:
            env_prompt = os.getenv("WHISPER_INITIAL_PROMPT", "").strip()
            self.initial_prompt = env_prompt or DEFAULT_INITIAL_PROMPT

        raw_hotwords = (
            hotwords
            if hotwords is not None
            else os.getenv("WHISPER_HOTWORDS", "")
        ).strip()
        self.hotwords: str | None = raw_hotwords or None

        self._model: WhisperModel | None = None

    def load(self) -> WhisperModel:
        """Load WhisperModel once and reuse it across turns, with offline cache fallback."""
        if self._model is None:
            try:
                self._model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                )
            except Exception:
                self._model = WhisperModel(
                    self.model_name,
                    device=self.device,
                    compute_type=self.compute_type,
                    local_files_only=True,
                )
        return self._model

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a 16 kHz mono float32 numpy array directly without temp WAV files."""
        if audio is None or audio.size == 0:
            return ""
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        model = self.load()
        kwargs: dict = {
            "vad_filter": self.vad_filter,
            "condition_on_previous_text": False,
            "initial_prompt": self.initial_prompt,
        }
        if not self.model_name.lower().endswith(".en") and self.language is not None:
            kwargs["language"] = self.language
        if self.hotwords:
            kwargs["hotwords"] = self.hotwords
        segments, _info = model.transcribe(arr, **kwargs)
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
