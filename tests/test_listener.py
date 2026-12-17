from types import SimpleNamespace

import numpy as np
import pytest

from maya.voice.listener import (
    VADRecorder,
    WakeListener,
    extract_wake_command,
)


def _fake_stream_from_sequences(sequences):
    """Build a fake sd.InputStream emitting one sequence of frames per context entry."""
    stream_events = []

    class FakeInputStream:
        def __init__(self, samplerate, channels, dtype, blocksize, callback):
            self.samplerate = samplerate
            self.channels = channels
            self.dtype = dtype
            self.blocksize = blocksize
            self.callback = callback
            self.closed = False
            stream_events.append(("open", self))

        def __enter__(self):
            frames = sequences.pop(0) if sequences else []
            for frame in frames:
                col = frame.reshape(-1, 1)
                self.callback(col, len(frame), None, None)
            return self

        def __exit__(self, *args):
            self.closed = True
            stream_events.append(("close", self))
            return False

    return FakeInputStream, stream_events


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Hey Maya, open Zen", (True, "open Zen")),
        ("Hey, Mya! What is my battery?", (True, "What is my battery?")),
        ("Maia, pause music", (True, "pause music")),
        ("OK Maya lock my laptop", (True, "lock my laptop")),
        ("Okay, Maya: set volume to 30", (True, "set volume to 30")),
        ("Hi Maya", (True, "")),
        ("Maya", (True, "")),
        ("Maya's notes", (False, "")),
        ("Please turn up the volume", (False, "")),
        ("Tell Maya hello", (False, "")),
    ],
)
def test_extract_wake_command(text, expected):
    assert extract_wake_command(text) == expected


def test_vad_recorder_includes_preroll_and_stops_on_silence(monkeypatch):
    # 30ms frames @ 16kHz = 480 samples.
    silent = np.zeros(480, dtype=np.float32)
    loud = np.full(480, 0.4, dtype=np.float32)
    # 25 silent (pre-roll window is 17 frames), 10 loud, 30 silent (0.9s silence).
    frames = [silent] * 25 + [loud] * 10 + [silent] * 35
    FakeStream, events = _fake_stream_from_sequences([frames])
    monkeypatch.setattr("maya.voice.listener.sd.InputStream", FakeStream)

    rec = VADRecorder(
        sample_rate=16000,
        frame_samples=480,
        pre_roll_sec=0.5,
        silence_sec=0.9,
        max_sec=15.0,
        speech_fn=lambda f: float(np.max(np.abs(f))) > 0.1,
    )
    clip = rec.record_utterance()

    assert clip is not None
    assert clip.dtype == np.float32
    assert clip.ndim == 1
    # 17 pre-roll frames (round(0.5/0.03)=17) + 10 speech + 30 trailing silence = 57 frames.
    pre_roll_frames = round(0.5 / (480 / 16000))
    silence_frames = round(0.9 / (480 / 16000))
    assert clip.size == (pre_roll_frames + 10 + silence_frames) * 480
    assert events[0][0] == "open"
    assert events[1][0] == "close"
    assert events[1][1].closed is True


def test_vad_recorder_caps_max_utterance_and_times_out_when_idle(monkeypatch):
    loud = np.full(480, 0.4, dtype=np.float32)
    FakeLongStream, _ = _fake_stream_from_sequences([[loud] * 40])
    monkeypatch.setattr("maya.voice.listener.sd.InputStream", FakeLongStream)

    rec = VADRecorder(
        max_sec=0.6,  # 20 frames max
        speech_fn=lambda f: float(np.max(np.abs(f))) > 0.1,
    )
    clip = rec.record_utterance()
    assert clip is not None
    assert clip.size == 20 * 480

    # Idle timeout returns None if no speech arrives.
    FakeEmptyStream, _ = _fake_stream_from_sequences([[]])
    monkeypatch.setattr("maya.voice.listener.sd.InputStream", FakeEmptyStream)
    assert rec.record_utterance(idle_timeout=0.05) is None


def test_wake_listener_vad_whisper_single_breath_and_ignores_background(monkeypatch):
    monkeypatch.setenv("WAKE_ENGINE", "vad_whisper")
    monkeypatch.setenv("MAYA_BEEP", "yes")

    clips = [
        np.ones(8000, dtype=np.float32),
        np.ones(8000, dtype=np.float32),
    ]
    transcripts = [
        "Background conversation without wake word",
        "Hey Maya, open Zen",
    ]
    beeps = []

    fake_vad = SimpleNamespace(record_utterance=lambda idle_timeout=None: clips.pop(0))
    fake_stt = SimpleNamespace(transcribe=lambda audio: transcripts.pop(0))
    monkeypatch.setattr("maya.voice.listener._wake_beep", lambda: beeps.append(True))

    listener = WakeListener(vad=fake_vad, transcriber=fake_stt)
    cmd = listener.listen_for_command(in_followup=False)

    assert cmd == "open Zen"
    assert len(beeps) == 1
    assert clips == []


def test_wake_listener_standalone_wake_speaks_yes_half_duplex(monkeypatch):
    monkeypatch.setenv("WAKE_ENGINE", "vad_whisper")
    monkeypatch.setenv("MAYA_BEEP", "no")

    events = []
    clips = [np.ones(8000, dtype=np.float32), np.ones(8000, dtype=np.float32)]
    transcripts = ["Hey Maya", "lock my laptop"]

    class TrackingVAD:
        def record_utterance(self, idle_timeout=None):
            events.append(("mic_open", idle_timeout))
            clip = clips.pop(0)
            events.append(("mic_close", idle_timeout))
            return clip

    class TrackingSpeaker:
        def speak(self, text):
            events.append(("speak", text))

    fake_stt = SimpleNamespace(transcribe=lambda audio: transcripts.pop(0))
    beeps = []
    monkeypatch.setattr("maya.voice.listener._wake_beep", lambda: beeps.append(True))

    listener = WakeListener(
        vad=TrackingVAD(),
        transcriber=fake_stt,
        speaker=TrackingSpeaker(),
        followup_window_sec=8.0,
    )
    cmd = listener.listen_for_command(in_followup=False)

    assert cmd == "lock my laptop"
    assert beeps == []
    # Half-duplex: first mic capture must close BEFORE speaker.speak("Yes?"),
    # and second mic capture must open AFTER speaker.speak("Yes?") finishes.
    assert events == [
        ("mic_open", None),
        ("mic_close", None),
        ("speak", "Yes?"),
        ("mic_open", 8.0),
        ("mic_close", 8.0),
    ]


def test_wake_listener_followup_mode_skips_wake_word_and_expires(monkeypatch):
    monkeypatch.setenv("WAKE_ENGINE", "vad_whisper")
    clips = [np.ones(8000, dtype=np.float32), None]
    fake_vad = SimpleNamespace(record_utterance=lambda idle_timeout=None: clips.pop(0))
    fake_stt = SimpleNamespace(transcribe=lambda audio: "set volume to 40")

    listener = WakeListener(vad=fake_vad, transcriber=fake_stt, followup_window_sec=8.0)

    assert listener.listen_for_command(in_followup=True) == "set volume to 40"
    assert listener.listen_for_command(in_followup=True) is None


def test_wake_listener_with_audio_returns_command_and_clip(monkeypatch):
    monkeypatch.setenv("WAKE_ENGINE", "vad_whisper")
    monkeypatch.setenv("MAYA_BEEP", "no")
    expected_clip = np.full(8000, 0.25, dtype=np.float32)
    fake_vad = SimpleNamespace(record_utterance=lambda idle_timeout=None: expected_clip)
    fake_stt = SimpleNamespace(transcribe=lambda audio: "Hey Maya, play Raat Bhar on Spotify")

    listener = WakeListener(vad=fake_vad, transcriber=fake_stt)
    text, audio = listener.listen_for_command_with_audio(in_followup=False)

    assert text == "play Raat Bhar on Spotify"
    assert audio is expected_clip


def test_wake_listener_oww_mode_triggers_and_records_command(monkeypatch, tmp_path):
    monkeypatch.setenv("WAKE_ENGINE", "oww")
    monkeypatch.setenv("WAKE_WORD_MODEL", "hey_jarvis")
    monkeypatch.setenv("MAYA_BEEP", "yes")

    fake_model_path = tmp_path / "hey_jarvis_v0.1.onnx"
    fake_model_path.write_bytes(b"onnx")
    monkeypatch.setattr(
        "maya.voice.listener.openwakeword.get_pretrained_model_paths",
        lambda: [str(fake_model_path)],
    )

    oww_init_calls = []
    oww_resets = []
    scores = [{"hey_jarvis_v0.1": 0.1}, {"hey_jarvis_v0.1": 0.85}]

    class FakeOWWModel:
        def __init__(self, wakeword_model_paths):
            oww_init_calls.append(wakeword_model_paths)

        def predict(self, frame):
            assert frame.dtype == np.int16
            return scores.pop(0)

        def reset(self):
            oww_resets.append(True)

    monkeypatch.setattr("maya.voice.listener.OWWModel", FakeOWWModel)

    oww_frames = [np.zeros(1280, dtype=np.int16), np.ones(1280, dtype=np.int16)]
    FakeOWWStream, stream_events = _fake_stream_from_sequences([oww_frames])
    monkeypatch.setattr("maya.voice.listener.sd.InputStream", FakeOWWStream)

    spoken = []
    beeps = []
    monkeypatch.setattr("maya.voice.listener._wake_beep", lambda: beeps.append(True))
    fake_vad = SimpleNamespace(
        record_utterance=lambda idle_timeout=None: np.ones(8000, dtype=np.float32)
    )
    fake_stt = SimpleNamespace(transcribe=lambda audio: "open Spotify")
    fake_speaker = SimpleNamespace(speak=spoken.append)

    listener = WakeListener(
        vad=fake_vad,
        transcriber=fake_stt,
        speaker=fake_speaker,
        followup_window_sec=8.0,
    )
    cmd = listener.listen_for_command(in_followup=False)

    assert cmd == "open Spotify"
    assert oww_init_calls == [[str(fake_model_path)]]
    assert oww_resets == [True]
    assert stream_events[-1][0] == "close"
    assert len(beeps) == 1
    assert spoken == ["Yes?"]


def test_wake_listener_speaker_verifier_gates_wake_and_followup_silently(monkeypatch):
    from maya.runtime import SessionStats

    monkeypatch.setenv("WAKE_ENGINE", "vad_whisper")
    monkeypatch.setenv("MAYA_BEEP", "yes")
    monkeypatch.setenv("SPEAKER_REJECT_REPLY", "no")

    impostor_clip = np.full(8000, -0.3, dtype=np.float32)
    standalone_impostor_clip = np.full(8000, -0.4, dtype=np.float32)
    owner_clip = np.full(8000, 0.3, dtype=np.float32)
    followup_impostor_clip = np.full(8000, -0.5, dtype=np.float32)
    clips = [impostor_clip, standalone_impostor_clip, owner_clip, followup_impostor_clip]
    transcripts = [
        "Hey Maya, lock my laptop",
        "Hey Maya",
        "Hey Maya, battery status",
        "open zen",
    ]

    fake_vad = SimpleNamespace(record_utterance=lambda idle_timeout=None: clips.pop(0))
    fake_stt = SimpleNamespace(transcribe=lambda audio: transcripts.pop(0))
    spoken = []
    beeps = []
    monkeypatch.setattr("maya.voice.listener._wake_beep", lambda: beeps.append(True))

    class FakeVerifier:
        threshold = 0.60

        def verify(self, audio):
            if float(np.mean(audio)) > 0:
                return True, 0.88
            return False, 0.22

    stats = SessionStats()
    listener = WakeListener(
        vad=fake_vad,
        transcriber=fake_stt,
        speaker=SimpleNamespace(speak=spoken.append),
        speaker_verifier=FakeVerifier(),
        stats=stats,
    )

    cmd, audio = listener.listen_for_command_with_audio(in_followup=False)
    assert cmd == "battery status"
    assert audio is owner_clip
    assert stats.rejected_speaker_count == 2
    assert len(beeps) == 1
    assert spoken == []

    # Impostor hijacking follow-up window is also silently dropped
    cmd_fu, audio_fu = listener.listen_for_command_with_audio(in_followup=True)
    assert (cmd_fu, audio_fu) == (None, None)
    assert stats.rejected_speaker_count == 3
    assert spoken == []


def test_wake_listener_passes_full_audio_to_stt_and_logs_detailed_rejection(
    monkeypatch, caplog
):
    import logging
    from maya.runtime import SessionStats
    from maya.voice.speaker import VerificationResult

    monkeypatch.setenv("WAKE_ENGINE", "vad_whisper")
    monkeypatch.setenv("MAYA_BEEP", "no")
    monkeypatch.setenv("SPEAKER_REJECT_REPLY", "no")

    imp_clip = np.full(33600, -0.05, dtype=np.float32)  # 2.1s
    owner_clip = np.full(32000, 0.08, dtype=np.float32)  # 2.0s
    clips = [imp_clip, owner_clip]
    transcripts = ["Hey Maya, pause", "Hey Maya, play Raat Bhar"]
    stt_lengths = []

    def _transcribe(audio):
        stt_lengths.append(audio.size)
        return transcripts.pop(0)

    class DetailedVerifier:
        threshold = 0.55

        def verify_detailed(self, audio):
            if float(np.mean(audio)) < 0:
                return VerificationResult(
                    accepted=False,
                    score=0.416,
                    centroid_score=0.398,
                    max_sample_score=0.458,
                    raw_sec=2.10,
                    speech_sec=0.68,
                    rms=0.042,
                    reason="below_threshold",
                )
            return VerificationResult(
                accepted=True,
                score=0.84,
                centroid_score=0.82,
                max_sample_score=0.89,
                raw_sec=2.00,
                speech_sec=0.95,
                rms=0.075,
                reason="accepted",
            )

    stats = SessionStats()
    listener = WakeListener(
        vad=SimpleNamespace(record_utterance=lambda idle_timeout=None: clips.pop(0)),
        transcriber=SimpleNamespace(transcribe=_transcribe),
        speaker_verifier=DetailedVerifier(),
        stats=stats,
    )

    with caplog.at_level(logging.WARNING, logger="maya"):
        cmd, returned_audio = listener.listen_for_command_with_audio(in_followup=False)

    assert cmd == "play Raat Bhar"
    # Critical: STT and caller/Gemini still receive full unstripped clips.
    assert stt_lengths == [33600, 32000]
    assert returned_audio is owner_clip
    assert "0.416" in caplog.text
    assert "raw=2.10s" in caplog.text
    assert "speech=0.68s" in caplog.text
    assert "rms=0.042" in caplog.text
    assert "reason=below_threshold" in caplog.text


