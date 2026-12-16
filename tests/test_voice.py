import asyncio
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from openai.types.chat import ChatCompletion

from maya.main import main, parse_args
from maya.voice.recorder import Recorder
from maya.voice.stt import Transcriber
from maya.voice.tts import Speaker, clean_for_speech


def _fake_input_stream(chunks_to_emit):
    created = []

    class FakeInputStream:
        def __init__(self, samplerate, channels, dtype, callback):
            self.samplerate = samplerate
            self.channels = channels
            self.dtype = dtype
            self.callback = callback
            created.append(self)

        def __enter__(self):
            for chunk in chunks_to_emit:
                self.callback(chunk, len(chunk), None, None)
            return self

        def __exit__(self, *args):
            return False

    return FakeInputStream, created


def test_recorder_discards_empty_and_short_clips(monkeypatch):
    FakeStream, _ = _fake_input_stream([])
    monkeypatch.setattr("maya.voice.recorder.sd.InputStream", FakeStream)
    rec = Recorder(input_fn=lambda _="": "")
    assert rec.record(wait_for_start=False) is None

    # 4000 samples at 16 kHz = 0.25s (< 0.3s minimum)
    short_chunk = np.ones((4000, 1), dtype=np.float32)
    FakeShortStream, _ = _fake_input_stream([short_chunk])
    monkeypatch.setattr("maya.voice.recorder.sd.InputStream", FakeShortStream)
    assert rec.record(wait_for_start=False) is None


def test_recorder_captures_16khz_mono_float32_and_waits_for_enter(monkeypatch):
    chunk1 = np.full((3000, 1), 0.25, dtype=np.float32)
    chunk2 = np.full((3000, 1), 0.5, dtype=np.float32)
    FakeStream, created = _fake_input_stream([chunk1, chunk2])
    monkeypatch.setattr("maya.voice.recorder.sd.InputStream", FakeStream)

    prompts = []

    def fake_input(prompt=""):
        prompts.append(prompt)
        return ""

    rec = Recorder(input_fn=fake_input)
    audio = rec.record(wait_for_start=True)

    assert len(prompts) == 2
    assert len(created) == 1
    assert created[0].samplerate == 16000
    assert created[0].channels == 1
    assert created[0].dtype == "float32"
    assert isinstance(audio, np.ndarray)
    assert audio.ndim == 1
    assert audio.dtype == np.float32
    assert audio.size == 6000


def test_transcriber_loads_once_and_transcribes_array(monkeypatch):
    monkeypatch.setenv("WHISPER_MODEL", "base.en")
    init_calls = []
    transcribe_calls = []

    class FakeModel:
        def __init__(self, model_name, device, compute_type):
            init_calls.append((model_name, device, compute_type))

        def transcribe(self, audio, **kwargs):
            transcribe_calls.append((audio, kwargs))
            return [SimpleNamespace(text=" Hey Maya "), SimpleNamespace(text="battery status")], None

    monkeypatch.setattr("maya.voice.stt.WhisperModel", FakeModel)

    stt = Transcriber()
    clip = np.ones(8000, dtype=np.float32)
    t1 = stt.transcribe(clip)
    t2 = stt.transcribe(clip)

    assert t1 == "Hey Maya battery status"
    assert t2 == "Hey Maya battery status"
    assert init_calls == [("base.en", "cpu", "int8")]
    assert len(transcribe_calls) == 2
    assert isinstance(transcribe_calls[0][0], np.ndarray)
    assert transcribe_calls[0][1]["vad_filter"] is True
    assert stt.transcribe(np.array([], dtype=np.float32)) == ""


def test_clean_for_speech_strips_markdown_and_urls():
    raw = "## Status\n**85%**, `charging`. See [Docs](https://docs.python.org) or https://example.com/a."
    cleaned = clean_for_speech(raw)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "https://" not in cleaned
    assert "85%" in cleaned
    assert "charging" in cleaned
    assert "Docs" in cleaned


def test_speaker_auto_downloads_to_localappdata_caches_and_streams(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.setenv("PIPER_VOICE", "en_US-lessac-medium")

    downloads = []
    loads = []
    streams = []

    def fake_download(voice_name, download_dir):
        downloads.append((voice_name, Path(download_dir)))
        (Path(download_dir) / f"{voice_name}.onnx").write_bytes(b"onnx")
        (Path(download_dir) / f"{voice_name}.onnx.json").write_text("{}", encoding="utf-8")
        return voice_name

    synthesized_texts = []

    class FakeVoice:
        def synthesize(self, text):
            synthesized_texts.append(text)
            yield SimpleNamespace(
                audio_float_array=np.array([0.1, 0.2], dtype=np.float32),
                sample_rate=22050,
            )
            yield SimpleNamespace(
                audio_float_array=np.array([0.3, 0.4], dtype=np.float32),
                sample_rate=22050,
            )

    def fake_load(model_path, config_path=None, use_cuda=False):
        loads.append((Path(model_path), Path(config_path), use_cuda))
        return FakeVoice()

    class FakeOutputStream:
        def __init__(self, samplerate, channels, dtype):
            self.samplerate = samplerate
            self.channels = channels
            self.dtype = dtype
            self.started = False
            self.stopped = False
            self.closed = False
            self.written = []
            streams.append(self)

        def start(self):
            self.started = True

        def write(self, data):
            self.written.append(data.copy())

        def stop(self):
            self.stopped = True

        def close(self):
            self.closed = True

    monkeypatch.setattr("maya.voice.tts.download_voice", fake_download)
    monkeypatch.setattr("maya.voice.tts.PiperVoice.load", fake_load)
    monkeypatch.setattr("maya.voice.tts.sd.OutputStream", FakeOutputStream)

    speaker = Speaker()
    speaker.speak("**Battery** is `80%` at https://example.com")
    speaker.speak("Second sentence")

    expected_dir = tmp_path / "maya" / "voices"
    assert downloads == [("en_US-lessac-medium", expected_dir)]
    assert len(loads) == 1
    assert loads[0][0] == expected_dir / "en_US-lessac-medium.onnx"
    assert loads[0][1] == expected_dir / "en_US-lessac-medium.onnx.json"
    assert loads[0][2] is False
    assert synthesized_texts[0] == "Battery is 80% at"
    assert len(streams) == 2
    assert streams[0].samplerate == 22050
    assert streams[0].channels == 1
    assert streams[0].dtype == "float32"
    assert len(streams[0].written) == 2
    assert streams[0].started and streams[0].stopped and streams[0].closed


def test_parse_args_flags():
    default = parse_args([])
    assert default.voice is False
    assert default.no_tts is False

    voice_only = parse_args(["--voice"])
    assert voice_only.voice is True
    assert voice_only.no_tts is False

    voice_no_tts = parse_args(["--voice", "--no-tts"])
    assert voice_no_tts.voice is True
    assert voice_no_tts.no_tts is True


async def test_voice_mode_fast_path_prints_before_speaking(monkeypatch):
    events = []
    clips = [np.ones(8000, dtype=np.float32), np.ones(8000, dtype=np.float32)]
    transcripts = ["Hey, Maya, battery status", "exit"]

    class FakeRecorder:
        def record(self, wait_for_start=True):
            return clips.pop(0)

    class FakeTranscriber:
        def load(self):
            events.append(("load", "stt"))

        def transcribe(self, audio):
            return transcripts.pop(0)

    class FakeSpeaker:
        def load(self):
            events.append(("load", "tts"))

        def speak(self, text):
            events.append(("speak", text))

    monkeypatch.setattr("maya.main.Recorder", FakeRecorder)
    monkeypatch.setattr("maya.main.Transcriber", FakeTranscriber)
    monkeypatch.setattr("maya.main.Speaker", FakeSpeaker)
    monkeypatch.setattr(
        "maya.skills.system.psutil.sensors_battery",
        lambda: SimpleNamespace(percent=91.0, power_plugged=False),
    )
    monkeypatch.setattr("builtins.input", lambda _="": "")
    monkeypatch.setattr(
        "builtins.print",
        lambda *args, **kwargs: events.append(("print", " ".join(map(str, args)))),
    )

    async def fail_ask(*args, **kwargs):
        raise AssertionError("FAST voice command should not call ask()")

    monkeypatch.setattr("maya.main.ask", fail_ask)

    await main(voice=True, no_tts=False)

    print_lines = [val for kind, val in events if kind == "print"]
    assert "You (voice): Hey, Maya, battery status" in print_lines
    assert "Maya: 91%, on battery" in print_lines

    speak_idx = next(i for i, e in enumerate(events) if e == ("speak", "91%, on battery"))
    maya_print_idx = next(
        i for i, e in enumerate(events) if e == ("print", "Maya: 91%, on battery")
    )
    assert maya_print_idx < speak_idx


async def test_voice_mode_no_tts_and_typed_confirmation_on_destructive_tool(monkeypatch):
    clips = [np.ones(8000, dtype=np.float32)]
    transcripts = ["force close zen"]
    prompts = []

    class FakeRecorder:
        def record(self, wait_for_start=True):
            return clips.pop(0)

    class FakeTranscriber:
        def load(self):
            pass

        def transcribe(self, audio):
            return transcripts.pop(0)

    class ForbiddenSpeaker:
        def __init__(self, *args, **kwargs):
            raise AssertionError("Speaker must not be created with --no-tts")

    def fake_input(prompt=""):
        prompts.append(prompt)
        if "[y/N]" in prompt:
            return "n"
        if len(prompts) == 1:
            return ""
        return "exit"

    monkeypatch.setattr("maya.main.Recorder", FakeRecorder)
    monkeypatch.setattr("maya.main.Transcriber", FakeTranscriber)
    monkeypatch.setattr("maya.main.Speaker", ForbiddenSpeaker)
    monkeypatch.setattr("builtins.input", fake_input)

    tool_call_resp = ChatCompletion.model_validate(
        {
            "id": "c1",
            "object": "chat.completion",
            "created": 0,
            "model": "fake",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "id": "call-1",
                                "type": "function",
                                "function": {
                                    "name": "force_close_app",
                                    "arguments": '{"name": "zen"}',
                                },
                            }
                        ],
                    },
                }
            ],
        }
    )
    final_resp = ChatCompletion.model_validate(
        {
            "id": "c2",
            "object": "chat.completion",
            "created": 0,
            "model": "fake",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": "stop",
                    "message": {"role": "assistant", "content": "Cancelled as requested."},
                }
            ],
        }
    )
    queue = [tool_call_resp, final_resp]

    async def fake_create(**_):
        return queue.pop(0)

    fake_llm = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    monkeypatch.setattr("maya.brain.make_client", lambda name: (fake_llm, name))

    force_called = []
    monkeypatch.setattr("maya.skills.apps.psutil.process_iter", lambda attrs: force_called.append(attrs) or [])

    await main(voice=True, no_tts=True)

    assert any("[y/N]" in p and "force_close_app" in p for p in prompts)
    assert force_called == []
