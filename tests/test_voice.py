import asyncio
import base64
import io
import wave
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
from openai.types.chat import ChatCompletion

from maya.hub import hub
from maya.main import main, parse_args, process_turn, should_attach_audio
from maya.voice.recorder import Recorder, encode_wav_base64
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
    assert transcribe_calls[0][1]["condition_on_previous_text"] is False
    assert "language" not in transcribe_calls[0][1]
    assert "Indian English" in transcribe_calls[0][1]["initial_prompt"]
    assert stt.transcribe(np.array([], dtype=np.float32)) == ""


def test_transcriber_defaults_and_language_prompt_env_overrides(monkeypatch):
    monkeypatch.delenv("WHISPER_MODEL", raising=False)
    monkeypatch.delenv("WHISPER_LANGUAGE", raising=False)
    monkeypatch.delenv("WHISPER_INITIAL_PROMPT", raising=False)
    monkeypatch.delenv("WHISPER_HOTWORDS", raising=False)

    default_stt = Transcriber()
    assert default_stt.model_name == "small.en"
    assert default_stt.language == "en"
    assert "Indian English" in default_stt.initial_prompt

    monkeypatch.setenv("WHISPER_MODEL", "small")
    monkeypatch.setenv("WHISPER_LANGUAGE", "en")
    monkeypatch.setenv("WHISPER_INITIAL_PROMPT", "Custom Hindi prompt: Pasoori")
    transcribe_calls = []

    class FakeModel:
        def __init__(self, *a, **kw):
            pass

        def transcribe(self, audio, **kwargs):
            transcribe_calls.append(kwargs)
            return [SimpleNamespace(text="Pasoori")], None

    monkeypatch.setattr("maya.voice.stt.WhisperModel", FakeModel)
    multilingual_stt = Transcriber()
    assert multilingual_stt.transcribe(np.ones(8000, dtype=np.float32)) == "Pasoori"
    assert transcribe_calls[0]["language"] == "en"
    assert transcribe_calls[0]["initial_prompt"] == "Custom Hindi prompt: Pasoori"

    monkeypatch.setenv("WHISPER_LANGUAGE", "auto")
    auto_stt = Transcriber()
    auto_stt.transcribe(np.ones(8000, dtype=np.float32))
    assert "language" not in transcribe_calls[1] or transcribe_calls[1]["language"] is None
    assert "hotwords" not in transcribe_calls[1]

    monkeypatch.setenv("WHISPER_HOTWORDS", "Pasoori, Raat Bhar, Arijit Singh")
    hotword_stt = Transcriber()
    hotword_stt.transcribe(np.ones(8000, dtype=np.float32))
    assert transcribe_calls[2]["hotwords"] == "Pasoori, Raat Bhar, Arijit Singh"


def test_transcriber_retries_local_files_only_when_offline(monkeypatch):
    monkeypatch.setenv("WHISPER_MODEL", "small.en")
    init_calls = []

    class FakeModel:
        def __init__(self, model_name, **kwargs):
            init_calls.append((model_name, kwargs))
            if not kwargs.get("local_files_only"):
                raise OSError("HuggingFace Hub unreachable offline")

        def transcribe(self, audio, **kwargs):
            return [SimpleNamespace(text="battery status")], None

    monkeypatch.setattr("maya.voice.stt.WhisperModel", FakeModel)
    stt = Transcriber()
    assert stt.transcribe(np.ones(8000, dtype=np.float32)) == "battery status"
    assert len(init_calls) == 2
    assert init_calls[0][1].get("local_files_only") is None
    assert init_calls[1][1]["local_files_only"] is True


def test_clean_for_speech_strips_markdown_and_urls():
    raw = "## Status\n**85%**, `charging`. See [Docs](https://docs.python.org) or https://example.com/a."
    cleaned = clean_for_speech(raw)
    assert "**" not in cleaned
    assert "`" not in cleaned
    assert "https://" not in cleaned
    assert "85%" in cleaned
    assert "charging" in cleaned
    assert "Docs" in cleaned


def test_speaker_defaults_to_alba_and_plays_padded_contiguous_audio(monkeypatch, tmp_path):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    monkeypatch.delenv("PIPER_VOICE", raising=False)
    assert Speaker().voice_name == "en_GB-alba-medium"

    monkeypatch.setenv("PIPER_VOICE", "en_US-lessac-medium")

    downloads = []
    loads = []
    play_calls = []
    wait_calls = []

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

    def fake_play(data, samplerate=None, blocking=False):
        play_calls.append((data.copy(), samplerate, blocking))

    monkeypatch.setattr("maya.voice.tts.download_voice", fake_download)
    monkeypatch.setattr("maya.voice.tts.PiperVoice.load", fake_load)
    monkeypatch.setattr("maya.voice.tts.sd.play", fake_play)
    monkeypatch.setattr("maya.voice.tts.sd.wait", lambda: wait_calls.append(True))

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
    assert len(play_calls) == 2
    assert len(wait_calls) == 2

    audio0, sr0, blocking0 = play_calls[0]
    pad_samples = int(22050 * 0.15)
    assert sr0 == 22050
    assert blocking0 is True
    assert audio0.dtype == np.float32
    assert audio0.ndim == 1
    assert audio0.size == 4 + pad_samples
    assert np.allclose(audio0[:4], [0.1, 0.2, 0.3, 0.4])
    assert np.all(audio0[4:] == 0.0)


def test_speaker_surfaces_playback_error(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("LOCALAPPDATA", str(tmp_path))
    voices_dir = tmp_path / "maya" / "voices"
    voices_dir.mkdir(parents=True)
    (voices_dir / "en_GB-alba-medium.onnx").write_bytes(b"onnx")
    (voices_dir / "en_GB-alba-medium.onnx.json").write_text("{}", encoding="utf-8")

    class FakeVoice:
        def synthesize(self, text):
            yield SimpleNamespace(
                audio_float_array=np.array([0.1, 0.2], dtype=np.float32),
                sample_rate=22050,
            )

    monkeypatch.setattr("maya.voice.tts.PiperVoice.load", lambda *a, **kw: FakeVoice())
    monkeypatch.setattr(
        "maya.voice.tts.sd.play",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("WASAPI device lost")),
    )

    Speaker(voices_dir=voices_dir).speak("Hello")
    captured = capsys.readouterr()
    assert "WASAPI device lost" in (captured.out + captured.err)


def test_parse_args_flags():
    default = parse_args([])
    assert default.voice is False
    assert default.ptt is False
    assert default.no_tts is False

    voice_only = parse_args(["--voice"])
    assert voice_only.voice is True
    assert voice_only.ptt is False
    assert voice_only.no_tts is False

    ptt_only = parse_args(["--ptt"])
    assert ptt_only.ptt is True
    assert ptt_only.voice is False

    voice_no_tts = parse_args(["--voice", "--no-tts"])
    assert voice_no_tts.voice is True
    assert voice_no_tts.no_tts is True


async def test_ptt_mode_fast_path_prints_before_speaking(monkeypatch):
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

    await main(ptt=True, no_tts=False)

    print_lines = [val for kind, val in events if kind == "print"]
    assert "You (voice): Hey, Maya, battery status" in print_lines
    assert "Maya: 91%, on battery" in print_lines

    speak_idx = next(i for i, e in enumerate(events) if e == ("speak", "91%, on battery"))
    maya_print_idx = next(
        i for i, e in enumerate(events) if e == ("print", "Maya: 91%, on battery")
    )
    assert maya_print_idx < speak_idx


async def test_ptt_mode_no_tts_and_typed_confirmation_on_destructive_tool(monkeypatch):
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

    await main(ptt=True, no_tts=True)

    assert any("[y/N]" in p and "force_close_app" in p for p in prompts)
    assert force_called == []


async def test_hands_free_voice_mode_listens_speaks_and_tracks_followup(monkeypatch):
    events = []
    followup_flags = []
    commands = ["battery status", "exit"]

    class FakeTranscriber:
        def load(self):
            events.append(("load", "stt"))

    class FakeSpeaker:
        def load(self):
            events.append(("load", "tts"))

        def speak(self, text):
            events.append(("speak", text))

    class FakeWakeListener:
        def __init__(self, transcriber=None, speaker=None):
            self.followup_window_sec = 8.0

        def listen_for_command(self, in_followup=False):
            followup_flags.append(in_followup)
            return commands.pop(0)

    monkeypatch.setattr("maya.main.Transcriber", FakeTranscriber)
    monkeypatch.setattr("maya.main.Speaker", FakeSpeaker)
    monkeypatch.setattr("maya.main.WakeListener", FakeWakeListener)
    monkeypatch.setattr(
        "maya.skills.system.psutil.sensors_battery",
        lambda: SimpleNamespace(percent=91.0, power_plugged=False),
    )
    monkeypatch.setattr(
        "builtins.print",
        lambda *args, **kwargs: events.append(("print", " ".join(map(str, args)))),
    )

    await main(voice=True, no_tts=False)

    assert followup_flags == [False, True]
    print_lines = [val for kind, val in events if kind == "print"]
    assert any("Listening for 'Hey Maya'" in line for line in print_lines)
    assert "You (voice): battery status" in print_lines
    assert "Maya: 91%, on battery" in print_lines
    assert ("speak", "91%, on battery") in events


async def test_hands_free_voice_mode_speaks_confirm_prompt_for_destructive_tool(monkeypatch):
    events = []
    commands = ["force close zen", "exit"]

    class FakeTranscriber:
        def load(self):
            pass

    class FakeSpeaker:
        def load(self):
            pass

        def speak(self, text):
            events.append(("speak", text))

    class FakeWakeListener:
        def __init__(self, transcriber=None, speaker=None):
            self.followup_window_sec = 8.0

        def listen_for_command(self, in_followup=False):
            return commands.pop(0)

    monkeypatch.setattr("maya.main.Transcriber", FakeTranscriber)
    monkeypatch.setattr("maya.main.Speaker", FakeSpeaker)
    monkeypatch.setattr("maya.main.WakeListener", FakeWakeListener)

    def fake_input(prompt=""):
        events.append(("input", prompt))
        return "n"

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
                    "message": {"role": "assistant", "content": "Cancelled."},
                }
            ],
        }
    )
    queue = [tool_call_resp, final_resp]

    async def fake_create(**_):
        return queue.pop(0)

    fake_llm = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=fake_create)))
    monkeypatch.setattr("maya.brain.make_client", lambda name: (fake_llm, name))

    await main(voice=True, no_tts=False)

    speak_confirm_idx = next(
        i for i, e in enumerate(events) if e == ("speak", "Please confirm in the terminal")
    )
    input_idx = next(
        i for i, e in enumerate(events) if e[0] == "input" and "[y/N]" in e[1]
    )
    assert speak_confirm_idx < input_idx


def test_encode_wav_base64_valid_16khz_mono_pcm16():
    samples = np.array([0.0, 0.5, -0.5, 2.0, -2.0], dtype=np.float32)
    b64 = encode_wav_base64(samples, sample_rate=16000)
    raw = base64.b64decode(b64.encode("ascii"))
    with wave.open(io.BytesIO(raw), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getsampwidth() == 2
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 5
        pcm = np.frombuffer(wf.readframes(5), dtype=np.int16)
    assert pcm[0] == 0
    assert pcm[3] == 32767
    assert pcm[4] == -32767


def test_should_attach_audio_modes(monkeypatch):
    monkeypatch.delenv("GEMINI_AUDIO_MODE", raising=False)
    assert should_attach_audio("play raat bhar on spotify") is True
    assert should_attach_audio("write an essay on AI") is False

    monkeypatch.setenv("GEMINI_AUDIO_MODE", "off")
    assert should_attach_audio("play raat bhar on spotify") is False

    monkeypatch.setenv("GEMINI_AUDIO_MODE", "always")
    assert should_attach_audio("write an essay on AI") is True


async def test_process_turn_selective_audio_and_fast_routing(monkeypatch):
    monkeypatch.setenv("GEMINI_AUDIO_MODE", "media")
    ask_calls = []

    async def fake_ask(text, history, mcp, confirm_fn, client=None, audio_wav_b64=None):
        ask_calls.append((text, audio_wav_b64))
        history.append({"role": "user", "content": text})
        history.append({"role": "assistant", "content": "ok"})
        return "ok"

    monkeypatch.setattr("maya.main.ask", fake_ask)

    clip = np.ones(4800, dtype=np.float32)
    history = []

    class FakeMCP:
        def __init__(self):
            self.calls = []

        async def call_tool(self, name, args):
            self.calls.append((name, args))
            return SimpleNamespace(data=f"Opened {args['name']}", content=[])

    mcp = FakeMCP()
    # Fast-routed command skips ask() and records history
    r_fast = await process_turn("open zen", history, mcp, lambda *a: False, audio=clip)
    assert r_fast == "Opened zen"
    assert mcp.calls == [("open_app", {"name": "zen"})]
    assert ask_calls == []
    assert len(history) == 2
    assert history[0] == {"role": "user", "content": "open zen"}
    assert "Opened zen" in history[1]["content"]
    assert "open_app" in history[1]["content"]

    # Non-media Gemini call omits audio in media mode
    await process_turn("write an essay on AI", history, mcp, lambda *a: False, audio=clip)
    assert ask_calls[-1] == ("write an essay on AI", None)

    # Media Gemini call attaches encoded WAV base64
    await process_turn("play aradh bhar on spotify", history, mcp, lambda *a: False, audio=clip)
    assert ask_calls[-1][0] == "play aradh bhar on spotify"
    assert isinstance(ask_calls[-1][1], str) and len(ask_calls[-1][1]) > 20
