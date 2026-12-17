from maya.voice.listener import VADRecorder, WakeListener, extract_wake_command
from maya.voice.recorder import Recorder, encode_wav_base64
from maya.voice.stt import Transcriber
from maya.voice.tts import Speaker, clean_for_speech

__all__ = [
    "Recorder",
    "Speaker",
    "SpeakerVerifier",
    "Transcriber",
    "VADRecorder",
    "WakeListener",
    "clean_for_speech",
    "encode_wav_base64",
    "extract_wake_command",
    "load_active_speaker_verifier",
]


def __getattr__(name: str):
    if name in ("SpeakerVerifier", "load_active_speaker_verifier"):
        from maya.voice import speaker as _speaker

        return getattr(_speaker, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
