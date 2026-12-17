import inspect
import logging
import os
import queue
import re
import threading
import time
import winsound
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
import openwakeword
import sounddevice as sd
from openwakeword.model import Model as OWWModel

WAKE_PREFIX_RE = re.compile(
    r"^\s*(?:(?:hey|ok|okay|hi)\b[\s,!.:;-]+)?(?:maya|mya|maia)(?!['’]s\b)(?:[\s,!.:;-]+|$)",
    re.IGNORECASE,
)


def extract_wake_command(text: str) -> tuple[bool, str]:
    """Check if text starts with a Maya wake phrase and return (triggered, remainder)."""
    stripped = text.strip()
    match = WAKE_PREFIX_RE.match(stripped)
    if not match:
        return False, ""
    remainder = stripped[match.end() :].lstrip(" ,.!?:;").strip()
    return True, remainder


def _wake_beep() -> None:
    try:
        winsound.Beep(660, 120)
    except Exception:
        pass


_SILERO_LOCK = threading.Lock()
_SHARED_SILERO_VAD = None


def get_silero_vad():
    """Lazily initialize and share a single Silero ONNX VAD instance across modules."""
    global _SHARED_SILERO_VAD
    if _SHARED_SILERO_VAD is None:
        with _SILERO_LOCK:
            if _SHARED_SILERO_VAD is None:
                _SHARED_SILERO_VAD = openwakeword.VAD()
    return _SHARED_SILERO_VAD


class _SileroDetector:
    """Lazy Silero ONNX VAD + RMS floor detector."""

    def __init__(self, threshold: float = 0.5, min_rms: float = 0.008) -> None:
        self.threshold = threshold
        self.min_rms = min_rms
        self._vad = None

    def reset(self) -> None:
        if self._vad is not None:
            self._vad.reset_states()

    def __call__(self, frame: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(np.square(frame))))
        if rms < self.min_rms:
            return False
        if self._vad is None:
            self._vad = get_silero_vad()
        pcm = np.clip(frame * 32767.0, -32768, 32767).astype(np.int16)
        return float(self._vad.predict(pcm, frame_size=len(pcm))) >= self.threshold


class VADRecorder:
    """Continuous 16 kHz mono VAD capture with pre-roll and auto-silence stop."""

    def __init__(
        self,
        sample_rate: int = 16000,
        frame_samples: int = 480,
        pre_roll_sec: float = 0.5,
        silence_sec: float = 0.9,
        max_sec: float = 15.0,
        min_sec: float = 0.3,
        speech_fn: Callable[[np.ndarray], bool] | None = None,
    ) -> None:
        self.sample_rate = sample_rate
        self.frame_samples = frame_samples
        frame_sec = frame_samples / sample_rate
        self.pre_roll_frames = max(1, round(pre_roll_sec / frame_sec))
        self.silence_frames = max(1, round(silence_sec / frame_sec))
        self.max_frames = max(1, round(max_sec / frame_sec))
        self.min_samples = int(sample_rate * min_sec)
        self._detector = speech_fn or _SileroDetector()

    def record_utterance(
        self,
        idle_timeout: float | None = None,
        stop_event: threading.Event | None = None,
        pause_event: threading.Event | None = None,
        on_speech_start: Callable[[], None] | None = None,
    ) -> np.ndarray | None:
        """Capture one utterance starting on speech and stopping after silence_sec."""
        if (stop_event is not None and stop_event.is_set()) or (
            pause_event is not None and pause_event.is_set()
        ):
            return None

        if hasattr(self._detector, "reset"):
            self._detector.reset()

        frame_queue: queue.Queue[np.ndarray] = queue.Queue()
        pre_roll: deque[np.ndarray] = deque(maxlen=self.pre_roll_frames)
        captured: list[np.ndarray] = []
        triggered = False
        trailing_silence = 0
        start_time = time.monotonic()

        def _callback(indata, _frames, _time_info, _status) -> None:
            frame_queue.put(indata[:, 0].copy())

        with sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.frame_samples,
            callback=_callback,
        ):
            while True:
                if (stop_event is not None and stop_event.is_set()) or (
                    pause_event is not None and pause_event.is_set()
                ):
                    return None
                try:
                    frame = frame_queue.get(timeout=0.05)
                except queue.Empty:
                    if (
                        not triggered
                        and idle_timeout is not None
                        and (time.monotonic() - start_time) >= idle_timeout
                    ):
                        return None
                    continue

                is_speech = self._detector(frame)
                if not triggered:
                    if is_speech:
                        triggered = True
                        if on_speech_start is not None:
                            on_speech_start()
                        captured.extend(pre_roll)
                        captured.append(frame)
                        trailing_silence = 0
                    else:
                        pre_roll.append(frame)
                else:
                    captured.append(frame)
                    if is_speech:
                        trailing_silence = 0
                    else:
                        trailing_silence += 1
                    if (
                        trailing_silence >= self.silence_frames
                        or len(captured) >= self.max_frames
                    ):
                        break

        if not captured:
            return None
        audio = np.concatenate(captured).astype(np.float32)
        if audio.size < self.min_samples:
            return None
        return audio


def _resolve_oww_model_path(model_spec: str) -> str:
    candidate = Path(model_spec).expanduser()
    if candidate.is_file():
        return str(candidate)
    needle = model_spec.strip().lower()
    for path in openwakeword.get_pretrained_model_paths():
        if Path(path).name.lower().startswith(needle):
            return path
    raise FileNotFoundError(f"Wake word ONNX model not found: {model_spec}")


class WakeListener:
    """Hands-free wake-word + VAD listener with strict half-duplex speaker support."""

    def __init__(
        self,
        vad: VADRecorder | None = None,
        transcriber=None,
        speaker=None,
        engine: str | None = None,
        wake_model: str | None = None,
        followup_window_sec: float | None = None,
        wake_threshold: float = 0.5,
        stop_event: threading.Event | None = None,
        pause_event: threading.Event | None = None,
        on_state_change: Callable[[str], None] | None = None,
        speaker_verifier=None,
        stats=None,
    ) -> None:
        self.vad = vad or VADRecorder()
        self.transcriber = transcriber
        self.speaker = speaker
        self.engine = (
            engine or os.getenv("WAKE_ENGINE", "vad_whisper")
        ).strip().lower() or "vad_whisper"
        self.wake_model = (
            wake_model or os.getenv("WAKE_WORD_MODEL", "hey_jarvis")
        ).strip() or "hey_jarvis"
        if followup_window_sec is None:
            followup_window_sec = float(os.getenv("FOLLOWUP_WINDOW_SEC", "8"))
        self.followup_window_sec = followup_window_sec
        self.wake_threshold = wake_threshold
        self.stop_event = stop_event
        self.pause_event = pause_event
        self.on_state_change = on_state_change
        self.speaker_verifier = speaker_verifier
        self.stats = stats
        self._oww_model = None

    def _emit_state(self, state: str) -> None:
        if self.on_state_change is not None:
            self.on_state_change(state)

    def _should_stop(self) -> bool:
        return self.stop_event is not None and self.stop_event.is_set()

    def _is_paused(self) -> bool:
        return self.pause_event is not None and self.pause_event.is_set()

    def _wait_while_paused(self) -> bool:
        while not self._should_stop() and self._is_paused():
            self._emit_state("muted")
            if self.stop_event is not None:
                self.stop_event.wait(0.1)
            else:
                time.sleep(0.1)
        return not self._should_stop()

    def _record_utterance(self, idle_timeout: float | None = None) -> np.ndarray | None:
        params = inspect.signature(self.vad.record_utterance).parameters
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        kwargs: dict = {}
        if idle_timeout is not None or "idle_timeout" in params:
            kwargs["idle_timeout"] = idle_timeout
        if has_varkw or "stop_event" in params:
            kwargs["stop_event"] = self.stop_event
        if has_varkw or "pause_event" in params:
            kwargs["pause_event"] = self.pause_event
        if has_varkw or "on_speech_start" in params:
            kwargs["on_speech_start"] = lambda: self._emit_state("listening")
        return self.vad.record_utterance(**kwargs)

    def _beep_if_enabled(self) -> None:
        if os.getenv("MAYA_BEEP", "yes").strip().lower() in ("yes", "true", "1", "on"):
            _wake_beep()

    def _get_oww_model(self):
        if self._oww_model is None:
            path = _resolve_oww_model_path(self.wake_model)
            self._oww_model = OWWModel(wakeword_model_paths=[path])
        return self._oww_model

    def _wait_for_oww_wake(self) -> bool:
        model = self._get_oww_model()
        frame_queue: queue.Queue[np.ndarray] = queue.Queue()

        def _callback(indata, _frames, _time_info, _status) -> None:
            frame_queue.put(indata[:, 0].copy())

        with sd.InputStream(
            samplerate=16000,
            channels=1,
            dtype="int16",
            blocksize=1280,
            callback=_callback,
        ):
            while not self._should_stop() and not self._is_paused():
                try:
                    frame = frame_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                scores = model.predict(frame)
                if max(scores.values(), default=0.0) >= self.wake_threshold:
                    model.reset()
                    return True
        return False

    def _verify_speaker(self, audio: np.ndarray | None, context: str) -> bool:
        if self.speaker_verifier is None:
            return True
        if hasattr(self.speaker_verifier, "verify_detailed"):
            result = self.speaker_verifier.verify_detailed(audio)
            allowed, score = bool(result.accepted), float(result.score)
        else:
            result = None
            allowed, score = self.speaker_verifier.verify(audio)
        if allowed:
            return True
        threshold = float(getattr(self.speaker_verifier, "threshold", 0.0))
        if self.stats is not None:
            self.stats.record_rejected_speaker(
                score=score, threshold=threshold, context=context, result=result
            )
        elif result is not None:
            logging.getLogger("maya").warning(
                "Rejected unverified speaker (%s): cosine=%.3f < threshold=%.2f "
                "(centroid=%.3f, max=%.3f, raw=%.2fs, speech=%.2fs, rms=%.3f, reason=%s)",
                context,
                score,
                threshold,
                result.centroid_score,
                result.max_sample_score,
                result.raw_sec,
                result.speech_sec,
                result.rms,
                result.reason,
            )
        else:
            logging.getLogger("maya").warning(
                "Rejected unverified speaker (%s): cosine=%.3f < threshold=%.2f",
                context,
                score,
                threshold,
            )
        if os.getenv("SPEAKER_REJECT_REPLY", "no").strip().lower() in (
            "yes",
            "true",
            "1",
            "on",
        ) and self.speaker is not None:
            self._emit_state("speaking")
            self.speaker.speak("Speaker not recognized.")
        return False

    def _capture_followup_with_audio(self) -> tuple[str | None, np.ndarray | None]:
        audio = self._record_utterance(idle_timeout=self.followup_window_sec)
        if audio is None:
            return None, None
        text = self.transcriber.transcribe(audio).strip()
        if not text:
            return None, None
        if not self._verify_speaker(audio, context="followup"):
            return None, None
        woke, remainder = extract_wake_command(text)
        if woke:
            return (remainder or None), (audio if remainder else None)
        return text, audio

    def listen_for_command_with_audio(
        self, in_followup: bool = False
    ) -> tuple[str | None, np.ndarray | None]:
        """Listen for a command and return (command_text, raw_float32_audio)."""
        if not self._wait_while_paused():
            return None, None

        if in_followup:
            self._emit_state("idle")
            return self._capture_followup_with_audio()

        if self.engine == "oww":
            while not self._should_stop():
                if not self._wait_while_paused():
                    return None, None
                self._emit_state("idle")
                if not self._wait_for_oww_wake():
                    continue
                self._emit_state("listening")
                self._beep_if_enabled()
                if self.speaker is not None:
                    self._emit_state("speaking")
                    self.speaker.speak("Yes?")
                self._emit_state("idle")
                return self._capture_followup_with_audio()
            return None, None

        while not self._should_stop():
            if not self._wait_while_paused():
                return None, None
            self._emit_state("idle")
            audio = self._record_utterance()
            if self._should_stop():
                return None, None
            if self._is_paused():
                continue
            if audio is None:
                continue
            text = self.transcriber.transcribe(audio).strip()
            if not text:
                continue
            woke, remainder = extract_wake_command(text)
            if not woke:
                continue
            if not self._verify_speaker(audio, context="wake"):
                continue
            self._beep_if_enabled()
            if remainder:
                return remainder, audio
            if self.speaker is not None:
                self._emit_state("speaking")
                self.speaker.speak("Yes?")
            self._emit_state("idle")
            return self._capture_followup_with_audio()
        return None, None

    def listen_for_command(self, in_followup: bool = False) -> str | None:
        """Listen for a command via follow-up window or wake phrase/model."""
        text, _audio = self.listen_for_command_with_audio(in_followup=in_followup)
        return text
