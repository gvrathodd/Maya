import base64
import io
import wave
from collections.abc import Callable

import numpy as np
import sounddevice as sd


def encode_wav_base64(audio: np.ndarray, sample_rate: int = 16000) -> str:
    """Encode 1D float32 audio in [-1.0, 1.0] into base64 16-bit mono PCM WAV."""
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    clipped = np.clip(arr, -1.0, 1.0)
    pcm16 = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return base64.b64encode(buf.getvalue()).decode("ascii")


class Recorder:
    """Push-to-talk 16 kHz mono float32 microphone recorder."""

    def __init__(
        self,
        sample_rate: int = 16000,
        min_seconds: float = 0.3,
        input_fn: Callable[[str], str] = input,
    ) -> None:
        self.sample_rate = sample_rate
        self.min_seconds = min_seconds
        self.input_fn = input_fn

    def record(self, wait_for_start: bool = True) -> np.ndarray | None:
        """Record audio between Enter presses; discard clips shorter than min_seconds."""
        if wait_for_start:
            self.input_fn("Press Enter to talk: ")

        chunks: list[np.ndarray] = []

        def _callback(indata, _frames, _time_info, _status) -> None:
            chunks.append(indata.copy())

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            callback=_callback,
        ):
            self.input_fn("Listening... press Enter to stop.")

        if not chunks:
            return None
        audio = np.concatenate(chunks, axis=0).reshape(-1).astype(np.float32)
        if audio.size < int(self.sample_rate * self.min_seconds):
            return None
        return audio
