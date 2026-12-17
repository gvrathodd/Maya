import json
import logging
from types import SimpleNamespace

import numpy as np
import pytest

import maya.voice.speaker as speaker_mod
from maya.voice.speaker import (
    DEFAULT_SPEAKER_MODEL,
    SpeakerVerifier,
    l2_normalize,
    load_active_speaker_verifier,
    main as speaker_main,
)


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
    verifier = SpeakerVerifier(speaker_dir=tmp_path, extractor=extractor)

    assert verifier.extract_embedding(np.array([], dtype=np.float32)) is None
    assert verifier.extract_embedding(np.ones(1600, dtype=np.float32)) is None  # 0.1s < 0.4s
    assert calls == []

    emb = verifier.extract_embedding(np.ones(8000, dtype=np.float32), sample_rate=16000)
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
    # Signal mean > 0 -> owner embedding [1, 0, 0]; negative -> impostor [0, 1, 0]
    def _vec(samples):
        return [3.0, 0.0, 0.0] if sum(samples) >= 0 else [0.0, 5.0, 0.0]

    extractor, _ = _fake_extractor_factory(_vec)
    verifier = SpeakerVerifier(speaker_dir=tmp_path, threshold=0.60, extractor=extractor)

    owner_clips = [np.ones(16000, dtype=np.float32) * (i + 1) * 0.1 for i in range(4)]
    summary = verifier.enroll(owner_clips)
    assert summary["sample_count"] == 4
    assert summary["mean_intra_cosine"] == pytest.approx(1.0, abs=1e-4)
    assert verifier.profile_path.exists()

    saved = json.loads(verifier.profile_path.read_text(encoding="utf-8"))
    assert saved["model_name"] == DEFAULT_SPEAKER_MODEL
    assert len(saved["embeddings"]) == 4
    assert np.allclose(saved["centroid"], [1.0, 0.0, 0.0])

    # Owner accepted
    ok_owner, score_owner = verifier.verify(np.ones(16000, dtype=np.float32) * 0.25)
    assert ok_owner is True
    assert score_owner >= 0.99

    # Impostor rejected
    ok_imp, score_imp = verifier.verify(-np.ones(16000, dtype=np.float32) * 0.25)
    assert ok_imp is False
    assert score_imp == pytest.approx(0.0, abs=1e-4)

    # Short clip safely rejected
    ok_short, score_short = verifier.verify(np.ones(1000, dtype=np.float32))
    assert (ok_short, score_short) == (False, 0.0)

    # Model mismatch warns & rejects cleanly
    other_verifier = SpeakerVerifier(
        speaker_dir=tmp_path,
        model_name="nemo_en_speakerverification_speakernet.onnx",
        extractor=extractor,
    )
    ok_mismatch, score_mismatch = other_verifier.verify(np.ones(16000, dtype=np.float32))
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

