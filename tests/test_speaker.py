import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest

import maya.voice.speaker as speaker_mod
from maya.voice.speaker import (
    DEFAULT_SPEAKER_MODEL,
    PREPROCESS_VERSION,
    SpeakerVerifier,
    VerificationResult,
    _ENROLL_PROMPTS,
    extract_speech_audio,
    l2_normalize,
    load_active_speaker_verifier,
    main as speaker_main,
    normalize_speech,
    parse_speaker_args,
)


def _tone(freq: float = 220.0, sec: float = 0.8, amp: float = 0.15, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(sec * sr), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


def _zero_crossings(samples) -> int:
    arr = np.asarray(samples, dtype=np.float32)
    return int(np.sum((arr[:-1] <= 0) & (arr[1:] > 0)))


def _fake_extractor_factory(vec_fn):
    calls = []

    class FakeStream:
        def __init__(self):
            self.frames = []
            self.finished = False

        def accept_waveform(self, sr, samples):
            self.frames.append((sr, samples))

        def input_finished(self):
            self.finished = True

    class FakeExtractor:
        def create_stream(self):
            return FakeStream()

        def compute(self, stream):
            calls.append((stream.frames, stream.finished))
            return vec_fn(stream.frames[0][1])

    return FakeExtractor(), calls


def test_l2_normalize_and_extract_embedding_rejects_short_clips(tmp_path):
    vec = l2_normalize(np.array([3.0, 4.0, 0.0], dtype=np.float32))
    assert np.allclose(vec, [0.6, 0.8, 0.0])
    assert pytest.approx(float(np.linalg.norm(vec)), abs=1e-5) == 1.0

    with pytest.raises(ValueError):
        l2_normalize(np.zeros(4, dtype=np.float32))

    extractor, calls = _fake_extractor_factory(lambda _s: [2.0, 0.0, 0.0, 0.0])
    verifier = SpeakerVerifier(speaker_dir=tmp_path, extractor=extractor, vad="energy")

    assert verifier.extract_embedding(np.array([], dtype=np.float32)) is None
    assert verifier.extract_embedding(_tone(sec=0.1)) is None  # 0.1s < 0.35s
    assert calls == []

    emb = verifier.extract_embedding(_tone(sec=0.5), sample_rate=16000)
    assert emb is not None
    assert emb.dtype == np.float32
    assert np.allclose(emb, [1.0, 0.0, 0.0, 0.0])
    assert len(calls) == 1
    assert calls[0][1] is True


def test_ensure_model_atomic_download_and_cache_reuse(monkeypatch, tmp_path):
    verifier = SpeakerVerifier(speaker_dir=tmp_path)
    expected_path = tmp_path / "models" / DEFAULT_SPEAKER_MODEL
    urls = []

    class FakeResp:
        def __init__(self, payload):
            self._data = payload
            self._pos = 0

        def read(self, n=-1):
            if n == -1:
                out = self._data[self._pos :]
                self._pos = len(self._data)
                return out
            out = self._data[self._pos : self._pos + n]
            self._pos += n
            return out

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    monkeypatch.setattr(
        speaker_mod.urllib.request,
        "urlopen",
        lambda url, timeout=60: urls.append(url) or FakeResp(b"fake-onnx-model"),
    )

    first = verifier.ensure_model()
    assert first == expected_path
    assert expected_path.read_bytes() == b"fake-onnx-model"
    assert not (tmp_path / "models" / f"{DEFAULT_SPEAKER_MODEL}.tmp").exists()
    assert len(urls) == 1
    assert "speaker-recongition-models" in urls[0]

    # Second call uses cache with no network request
    second = verifier.ensure_model()
    assert second == expected_path
    assert len(urls) == 1


def test_enroll_and_verify_owner_vs_impostor_and_model_mismatch(tmp_path):
    # Low-frequency AC tone (200 Hz -> few zero-crossings) = owner [1, 0, 0];
    # High-frequency AC tone (800 Hz -> many zero-crossings) = impostor [0, 1, 0].
    def _vec(samples):
        return [3.0, 0.0, 0.0] if _zero_crossings(samples) < 250 else [0.0, 5.0, 0.0]

    extractor, _ = _fake_extractor_factory(_vec)
    verifier = SpeakerVerifier(
        speaker_dir=tmp_path, threshold=0.60, extractor=extractor, vad="energy"
    )

    owner_clips = [_tone(freq=180.0 + i * 5.0, sec=0.8, amp=0.05 + i * 0.03) for i in range(4)]
    summary = verifier.enroll(owner_clips)
    assert summary["sample_count"] == 4
    assert summary["mean_intra_cosine"] == pytest.approx(1.0, abs=1e-4)
    assert verifier.profile_path.exists()

    saved = json.loads(verifier.profile_path.read_text(encoding="utf-8"))
    assert saved["preprocess_version"] == PREPROCESS_VERSION == 2
    assert saved["model_name"] == DEFAULT_SPEAKER_MODEL
    assert len(saved["embeddings"]) == 4
    assert np.allclose(saved["centroid"], [1.0, 0.0, 0.0])

    # Owner accepted (even at quieter amplitude)
    ok_owner, score_owner = verifier.verify(_tone(freq=190.0, sec=0.8, amp=0.02))
    assert ok_owner is True
    assert score_owner >= 0.99

    # Impostor rejected
    ok_imp, score_imp = verifier.verify(_tone(freq=900.0, sec=0.8, amp=0.15))
    assert ok_imp is False
    assert score_imp == pytest.approx(0.0, abs=1e-4)

    # Short clip safely rejected
    ok_short, score_short = verifier.verify(_tone(sec=0.15))
    assert (ok_short, score_short) == (False, 0.0)

    # Model mismatch warns & rejects cleanly
    other_verifier = SpeakerVerifier(
        speaker_dir=tmp_path,
        model_name="nemo_en_speakerverification_speakernet.onnx",
        extractor=extractor,
        vad="energy",
    )
    ok_mismatch, score_mismatch = other_verifier.verify(_tone(freq=190.0, sec=0.8))
    assert (ok_mismatch, score_mismatch) == (False, 0.0)


def test_load_active_speaker_verifier_handles_disabled_and_missing_profile(
    monkeypatch, tmp_path, caplog
):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("SPEAKER_VERIFY", "no")
    assert load_active_speaker_verifier() is None

    monkeypatch.setenv("SPEAKER_VERIFY", "yes")
    with caplog.at_level(logging.WARNING, logger="maya"):
        active = load_active_speaker_verifier()
    assert active is None
    assert "speaker --enroll" in caplog.text


def test_speaker_cli_status_and_reset(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    assert speaker_main(["--status"]) == 0
    assert "not enrolled" in capsys.readouterr().out.lower()

    profile_dir = tmp_path / "maya" / "speaker"
    profile_dir.mkdir(parents=True)
    profile_file = profile_dir / "owner_profile.json"
    profile_file.write_text(
        json.dumps(
            {
                "version": 1,
                "model_name": DEFAULT_SPEAKER_MODEL,
                "sample_count": 6,
                "mean_intra_cosine": 0.91,
                "created_at": "2026-12-17T10:00:00+00:00",
                "centroid": [1.0, 0.0],
                "embeddings": [[1.0, 0.0]],
            }
        ),
        encoding="utf-8",
    )

    assert speaker_main(["--status"]) == 0
    out = capsys.readouterr().out
    assert DEFAULT_SPEAKER_MODEL in out
    assert "6" in out

    assert speaker_main(["--reset"]) == 0
    assert not profile_file.exists()


async def test_voice_pipeline_rejects_impostor_zero_quota_and_keeps_confirm_for_owner(
    monkeypatch,
):
    import threading
    from maya.main import _run_hands_free_loop
    from maya.runtime import SessionStats

    impostor_clip = np.full(8000, -0.2, dtype=np.float32)
    owner_clip = np.full(8000, 0.2, dtype=np.float32)
    clips = [impostor_clip, owner_clip]
    transcripts = ["Hey Maya, battery status", "Hey Maya, delete C:/tmp/secret.txt"]
    stop_event = threading.Event()
    router_calls = []
    ask_calls = []
    confirm_calls = []

    class FakeVerifier:
        threshold = 0.60

        def verify(self, audio):
            if float(np.mean(audio)) > 0:
                return True, 0.91
            return False, 0.15

    monkeypatch.setattr("maya.main.load_active_speaker_verifier", lambda: FakeVerifier())
    monkeypatch.setattr(
        "maya.main.Transcriber",
        lambda: SimpleNamespace(
            load=lambda: None,
            transcribe=lambda a: transcripts.pop(0),
        ),
    )
    monkeypatch.setattr(
        "maya.main.WakeListener",
        lambda transcriber=None, speaker=None: __import__(
            "maya.voice.listener", fromlist=["WakeListener"]
        ).WakeListener(
            vad=SimpleNamespace(record_utterance=lambda idle_timeout=None: clips.pop(0)),
            transcriber=transcriber,
            speaker=speaker,
        ),
    )
    monkeypatch.setattr("maya.voice.listener._wake_beep", lambda: None)

    async def spy_fast_route(text, mcp):
        router_calls.append(text)
        return False, None

    async def spy_ask(text, history, mcp, confirm_fn, audio_wav_b64=None):
        ask_calls.append(text)
        allowed = await confirm_fn("delete_file", {"path": "C:/tmp/secret.txt"})
        stop_event.set()
        return "Aborted." if not allowed else "Deleted."

    monkeypatch.setattr("maya.main.try_fast_route", spy_fast_route)
    monkeypatch.setattr("maya.main.ask", spy_ask)

    def make_spy_confirm(_speaker):
        async def _confirm(name, args):
            confirm_calls.append((name, args))
            return False

        return _confirm

    stats = SessionStats()
    await _run_hands_free_loop(
        [],
        mcp=SimpleNamespace(),
        no_tts=True,
        confirm_fn_factory=make_spy_confirm,
        stop_event=stop_event,
        stats=stats,
    )

    # Impostor turn never reached fast_router or ask(); owner turn still hit confirm_fn
    assert stats.rejected_speaker_count == 1
    assert router_calls == ["delete C:/tmp/secret.txt"]
    assert ask_calls == ["delete C:/tmp/secret.txt"]
    assert confirm_calls == [("delete_file", {"path": "C:/tmp/secret.txt"})]


def test_extract_speech_audio_strips_silence_and_normalize_speech_scales_quiet_audio():
    class FakeSilero:
        def __init__(self):
            self.resets = 0

        def reset_states(self):
            self.resets += 1

        def predict(self, pcm, frame_size=480):
            rms = float(np.sqrt(np.mean(np.square(pcm.astype(np.float32) / 32767.0))))
            return 0.9 if rms > 0.03 else 0.05

    silence_lead = np.zeros(8000, dtype=np.float32)
    voiced = _tone(freq=220.0, sec=0.6, amp=0.12)
    silence_trail = np.zeros(14400, dtype=np.float32)
    raw = np.concatenate([silence_lead, voiced, silence_trail])

    vad = FakeSilero()
    trimmed = extract_speech_audio(raw, sample_rate=16000, vad=vad, pad_ms=32)
    assert vad.resets == 1
    assert trimmed.dtype == np.float32
    assert voiced.size <= trimmed.size <= voiced.size + int(16000 * 0.12)

    # DC offset removal + RMS normalization + spike peak limiting
    quiet_clean = _tone(freq=220.0, sec=0.6, amp=0.015) + 0.05
    normed_clean = normalize_speech(quiet_clean, target_rms=0.08)
    assert abs(float(np.mean(normed_clean))) < 1e-4
    assert float(np.sqrt(np.mean(np.square(normed_clean)))) == pytest.approx(0.08, abs=1e-4)

    quiet_spike = quiet_clean.copy()
    quiet_spike[100] = 0.40
    normed_spike = normalize_speech(quiet_spike, target_rms=0.08)
    assert float(np.max(np.abs(normed_spike))) <= 0.98 + 1e-5


def test_padded_clip_matches_unpadded_preprocessing_and_verification(tmp_path):
    def _vec(samples):
        arr = np.asarray(samples, dtype=np.float32)
        zc = _zero_crossings(arr)
        rms = float(np.sqrt(np.mean(np.square(arr))))
        return [rms * 10.0, float(zc) / 100.0, 1.0]

    extractor, calls = _fake_extractor_factory(_vec)
    verifier = SpeakerVerifier(
        speaker_dir=tmp_path, threshold=0.60, extractor=extractor, vad="energy"
    )
    speech = _tone(freq=210.0, sec=0.8, amp=0.10)
    verifier.enroll([speech])

    padded = np.concatenate(
        [np.zeros(8000, dtype=np.float32), speech, np.zeros(16000, dtype=np.float32)]
    )
    res_unpadded = verifier.verify_detailed(speech)
    res_padded = verifier.verify_detailed(padded)

    assert isinstance(res_padded, VerificationResult)
    assert res_unpadded.accepted is True
    assert res_padded.accepted is True
    assert res_padded.raw_sec == pytest.approx(2.3, abs=0.02)
    assert res_padded.speech_sec == pytest.approx(res_unpadded.speech_sec, abs=0.12)
    assert abs(res_padded.score - res_unpadded.score) < 0.01
    # Both extracted embeddings came from ~0.8s active speech, not 2.3s padded audio
    assert len(calls[-1][0][0][1]) <= int(16000 * 0.95)


def test_verify_detailed_short_active_speech_and_legacy_v1_profile_warning(
    tmp_path, caplog
):
    extractor, _ = _fake_extractor_factory(lambda _s: [1.0, 0.0, 0.0])
    verifier = SpeakerVerifier(
        speaker_dir=tmp_path, threshold=0.55, extractor=extractor, vad="energy"
    )

    legacy_profile = {
        "version": 1,
        "model_name": DEFAULT_SPEAKER_MODEL,
        "sample_count": 6,
        "mean_intra_cosine": 0.90,
        "created_at": "2026-12-17T00:00:00+00:00",
        "centroid": [1.0, 0.0, 0.0],
        "embeddings": [[1.0, 0.0, 0.0]],
    }
    verifier.speaker_dir.mkdir(parents=True, exist_ok=True)
    verifier.profile_path.write_text(json.dumps(legacy_profile), encoding="utf-8")

    with caplog.at_level(logging.WARNING, logger="maya"):
        loaded = verifier.load_profile()
    assert loaded is not None
    assert "preprocess_version" in caplog.text or "re-enroll" in caplog.text.lower()
    assert "speaker --enroll" in caplog.text

    # 2.0s raw silence + only 0.2s active speech -> must reject on speech_sec < 0.35
    short_padded = np.concatenate(
        [np.zeros(16000, dtype=np.float32), _tone(sec=0.2, amp=0.15), np.zeros(16000, dtype=np.float32)]
    )
    res = verifier.verify_detailed(short_padded)
    assert res.accepted is False
    assert res.reason == "too_short"
    assert res.raw_sec >= 2.0
    assert res.speech_sec < 0.35


def test_enroll_defaults_to_8_prompts_and_cli_prints_diagnostics(
    monkeypatch, tmp_path, capsys
):
    assert parse_speaker_args(["--enroll"]).samples == 8
    assert len(_ENROLL_PROMPTS) == 8

    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    clips = [
        _tone(sec=0.15, amp=0.1),  # too short active speech -> re-prompt
        np.concatenate([np.zeros(8000, dtype=np.float32), _tone(freq=200.0, sec=0.7, amp=0.12)]),
        np.concatenate([np.zeros(8000, dtype=np.float32), _tone(freq=210.0, sec=0.6, amp=0.06)]),
        _tone(freq=195.0, sec=0.8, amp=0.10),
        _tone(freq=900.0, sec=0.7, amp=0.10),
    ]

    class FakeVAD:
        def __init__(self, *a, **kw):
            pass

        def record_utterance(self, idle_timeout=None):
            return clips.pop(0)

    monkeypatch.setattr("maya.voice.listener.VADRecorder", FakeVAD)
    monkeypatch.setattr("maya.voice.listener.get_silero_vad", lambda: None)
    monkeypatch.setattr(
        speaker_mod.SpeakerVerifier,
        "load_extractor",
        lambda self: _fake_extractor_factory(
            lambda s: [1.0, 0.0] if _zero_crossings(s) < 250 else [0.0, 1.0]
        )[0],
    )
    monkeypatch.setattr(
        speaker_mod.SpeakerVerifier,
        "verify_detailed",
        lambda self, audio, sample_rate=16000: (
            VerificationResult(True, 0.88, 0.86, 0.92, 0.80, 0.80, 0.10, "accepted")
            if _zero_crossings(audio) < 250
            else VerificationResult(False, 0.12, 0.10, 0.15, 0.70, 0.70, 0.10, "below_threshold")
        ),
    )

    assert speaker_main(["--enroll", "--samples", "2"]) == 0
    enroll_out = capsys.readouterr().out
    assert "raw=" in enroll_out and "speech=" in enroll_out

    assert speaker_main(["--verify-test", "--trials", "2"]) == 0
    verify_out = capsys.readouterr().out
    assert "ACCEPTED" in verify_out and "REJECTED" in verify_out
    assert "centroid=" in verify_out
    assert "max_sample=" in verify_out
    assert "raw_sec=" in verify_out
    assert "speech_sec=" in verify_out
    assert "median=" in verify_out.lower()


