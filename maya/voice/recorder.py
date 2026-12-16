from collections.abc import Callable

import numpy as np
import sounddevice as sd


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
