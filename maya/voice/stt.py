import os

import numpy as np
from faster_whisper import WhisperModel


class Transcriber:
    """CPU int8 faster-whisper transcriber kept warm across turns."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str = "cpu",
        compute_type: str = "int8",
        vad_filter: bool = True,
    ) -> None:
        self.model_name = (
            model_name or os.getenv("WHISPER_MODEL", "small.en")
        ).strip() or "small.en"
        self.device = device
        self.compute_type = compute_type
        self.vad_filter = vad_filter
        self._model: WhisperModel | None = None

    def load(self) -> WhisperModel:
        """Load WhisperModel once and reuse it across turns."""
        if self._model is None:
            self._model = WhisperModel(
                self.model_name,
                device=self.device,
                compute_type=self.compute_type,
            )
        return self._model

    def transcribe(self, audio: np.ndarray) -> str:
        """Transcribe a 16 kHz mono float32 numpy array directly without temp WAV files."""
        if audio is None or audio.size == 0:
            return ""
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        model = self.load()
        segments, _info = model.transcribe(
            arr,
            vad_filter=self.vad_filter,
            condition_on_previous_text=False,
        )
        return " ".join(seg.text.strip() for seg in segments if seg.text.strip()).strip()
