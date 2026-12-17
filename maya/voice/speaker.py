import argparse
import json
import logging
import os
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote

import numpy as np
import sherpa_onnx
from dotenv import load_dotenv

DEFAULT_SPEAKER_MODEL = "wespeaker_en_voxceleb_resnet34_LM.onnx"
SPEAKER_MODEL_RELEASE_BASE = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models"
)
DEFAULT_SPEAKER_THRESHOLD = 0.60
MIN_SPEECH_SECONDS = 0.35
PREPROCESS_VERSION = 2

_ENROLL_PROMPTS = [
    "Wake command 1/4: Hey Maya, turn down the volume",
    "Wake command 2/4: Hey Maya, open Brave",
    "Wake command 3/4: Hey Maya, play Raat Bhar on Spotify",
    "Wake command 4/4: Hey Maya, what time is it",
    "Short follow-up 1/4: Pause",
    "Short follow-up 2/4: Volume down",
    "Short follow-up 3/4: Next song",
    "Short follow-up 4/4: Minimize it",
]


@dataclass
class VerificationResult:
    """Detailed speaker verification verdict and signal diagnostics."""

    accepted: bool
    score: float
    centroid_score: float
    max_sample_score: float
    raw_sec: float
    speech_sec: float
    rms: float
    reason: str


def get_speaker_dir() -> Path:
    """Return %LOCALAPPDATA%\\maya\\speaker."""
    local_app_data = os.getenv("LOCALAPPDATA", "").strip()
    base = Path(local_app_data) if local_app_data else (Path.home() / "AppData" / "Local")
    return base / "maya" / "speaker"


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """Return L2-normalized float32 1D embedding vector."""
    arr = np.asarray(vec, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12 or not np.isfinite(norm):
        raise ValueError("Zero-norm or non-finite speaker embedding")
    return (arr / norm).astype(np.float32)


def _energy_active_mask(
    frames: list[np.ndarray], min_rms: float = 0.012
) -> list[bool]:
    rms_vals = [float(np.sqrt(np.mean(np.square(f)))) for f in frames]
    peak_rms = max(rms_vals, default=0.0)
    gate = max(min_rms, peak_rms * 0.15)
    return [r >= gate for r in rms_vals]


def extract_speech_audio(
    audio: np.ndarray | None,
    sample_rate: int = 16000,
    vad=None,
    pad_ms: int = 32,
) -> np.ndarray:
    """Strip DC offset and leading/trailing silence, retaining voiced frames + pad_ms."""
    if audio is None or sample_rate <= 0:
        return np.array([], dtype=np.float32)
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.array([], dtype=np.float32)

    centered = (arr - float(np.mean(arr))).astype(np.float32)
    frame_samples = max(160, round(sample_rate * 0.030))  # 480 samples (30 ms @ 16 kHz)
    n_samples = centered.size

    frames: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []
    for start in range(0, n_samples, frame_samples):
        end = min(start + frame_samples, n_samples)
        chunk = centered[start:end]
        if chunk.size < frame_samples:
            padded = np.zeros(frame_samples, dtype=np.float32)
            padded[: chunk.size] = chunk
            frames.append(padded)
        else:
            frames.append(chunk)
        spans.append((start, end))

    if vad == "energy":
        active_flags = _energy_active_mask(frames)
    elif callable(vad):
        active_flags = [bool(vad(f)) for f in frames]
    else:
        detector = vad
        if detector is None:
            try:
                from maya.voice.listener import get_silero_vad

                detector = get_silero_vad()
            except Exception:
                detector = None

        if detector is not None and hasattr(detector, "predict"):
            if hasattr(detector, "reset_states"):
                detector.reset_states()
            active_flags = []
            for frame in frames:
                rms = float(np.sqrt(np.mean(np.square(frame))))
                if rms < 0.008:
                    active_flags.append(False)
                    continue
                pcm = np.clip(frame * 32767.0, -32768, 32767).astype(np.int16)
                active_flags.append(
                    float(detector.predict(pcm, frame_size=len(pcm))) >= 0.45
                )
        else:
            active_flags = _energy_active_mask(frames)

    if not any(active_flags):
        return np.array([], dtype=np.float32)

    pad_samples = max(0, int(round(sample_rate * pad_ms / 1000.0)))
    mask = np.zeros(n_samples, dtype=bool)
    for is_active, (start, end) in zip(active_flags, spans):
        if is_active:
            mask[max(0, start - pad_samples) : min(n_samples, end + pad_samples)] = True

    return centered[mask].astype(np.float32)


def normalize_speech(
    audio: np.ndarray | None,
    target_rms: float = 0.08,
) -> np.ndarray:
    """Remove DC offset and scale active speech to target_rms with <= 0.98 peak cap."""
    if audio is None:
        return np.array([], dtype=np.float32)
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.array([], dtype=np.float32)

    centered = (arr - float(np.mean(arr))).astype(np.float32)
    rms = float(np.sqrt(np.mean(np.square(centered))))
    if rms <= 1e-8:
        return centered
    scaled = centered * (float(target_rms) / rms)
    peak = float(np.max(np.abs(scaled)))
    if peak > 0.98:
        scaled = scaled * (0.98 / peak)
    return scaled.astype(np.float32)


def preprocess_speech(
    audio: np.ndarray | None,
    sample_rate: int = 16000,
    vad=None,
) -> tuple[np.ndarray, float, float, float]:
    """Return (normalized_speech, raw_sec, speech_sec, pre_norm_rms)."""
    if audio is None or sample_rate <= 0:
        return np.array([], dtype=np.float32), 0.0, 0.0, 0.0
    arr = np.asarray(audio, dtype=np.float32).reshape(-1)
    raw_sec = float(arr.size) / float(sample_rate)
    if arr.size == 0:
        return np.array([], dtype=np.float32), 0.0, 0.0, 0.0

    speech = extract_speech_audio(arr, sample_rate=sample_rate, vad=vad)
    speech_sec = float(speech.size) / float(sample_rate)
    if speech.size == 0:
        return np.array([], dtype=np.float32), raw_sec, 0.0, 0.0

    centered = speech - float(np.mean(speech))
    rms = float(np.sqrt(np.mean(np.square(centered))))
    normalized = normalize_speech(centered)
    return normalized, raw_sec, speech_sec, rms


class SpeakerVerifier:
    """CPU-only sherpa-onnx speaker embedding verifier & enrollment manager."""

    def __init__(
        self,
        model_name: str | None = None,
        threshold: float | None = None,
        speaker_dir: str | Path | None = None,
        extractor=None,
        vad=None,
    ) -> None:
        env_model = os.getenv("SPEAKER_MODEL_NAME", "").strip()
        self.model_name = (model_name or env_model or DEFAULT_SPEAKER_MODEL).strip()

        if threshold is not None:
            self.threshold = float(threshold)
        else:
            raw_thresh = os.getenv("SPEAKER_THRESHOLD", "").strip()
            self.threshold = float(raw_thresh) if raw_thresh else DEFAULT_SPEAKER_THRESHOLD

        self.speaker_dir = Path(speaker_dir) if speaker_dir is not None else get_speaker_dir()
        self.models_dir = self.speaker_dir / "models"
        self.profile_path = self.speaker_dir / "owner_profile.json"
        self._extractor = extractor
        self._vad = vad
        self._profile: dict | None = None

    @property
    def model_path(self) -> Path:
        return self.models_dir / self.model_name

    def ensure_model(self) -> Path:
        """Return cached ONNX speaker model path, downloading atomically once if missing."""
        target = self.model_path
        if target.is_file() and target.stat().st_size > 0:
            return target

        self.models_dir.mkdir(parents=True, exist_ok=True)
        url = f"{SPEAKER_MODEL_RELEASE_BASE}/{quote(self.model_name)}"
        tmp_path = target.with_name(f"{target.name}.tmp")
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, tmp_path.open("wb") as out:
                while True:
                    chunk = resp.read(65536)
                    if not chunk:
                        break
                    out.write(chunk)
            tmp_path.replace(target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
        return target

    def load_extractor(self):
        """Initialize and cache sherpa-onnx SpeakerEmbeddingExtractor on CPU."""
        if self._extractor is None:
            path = self.ensure_model()
            cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
                model=str(path),
                num_threads=1,
                debug=False,
                provider="cpu",
            )
            self._extractor = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        return self._extractor

    def _compute_embedding_from_prepared(
        self, prepared: np.ndarray, sample_rate: int = 16000
    ) -> np.ndarray:
        extractor = self.load_extractor()
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate, prepared.tolist())
        stream.input_finished()
        raw = extractor.compute(stream)
        return l2_normalize(np.asarray(raw, dtype=np.float32))

    def extract_embedding(
        self, audio: np.ndarray | None, sample_rate: int = 16000
    ) -> np.ndarray | None:
        """Extract an L2-normalized embedding from speech-trimmed audio, or None if < 0.35s."""
        prepared, _raw_sec, speech_sec, _rms = preprocess_speech(
            audio, sample_rate=sample_rate, vad=self._vad
        )
        if speech_sec < MIN_SPEECH_SECONDS or prepared.size == 0:
            return None
        return self._compute_embedding_from_prepared(prepared, sample_rate=sample_rate)

    def has_profile(self) -> bool:
        return self.profile_path.is_file()

    def load_profile(self) -> dict | None:
        if self._profile is not None:
            return self._profile
        if not self.profile_path.is_file():
            return None
        data = json.loads(self.profile_path.read_text(encoding="utf-8"))
        if int(data.get("preprocess_version", 1)) < PREPROCESS_VERSION:
            logging.getLogger("maya").warning(
                "Loaded legacy v1 speaker profile (preprocess_version=%s < %d). "
                "Please re-run `uv run python -m maya.voice.speaker --enroll` so stored embeddings match speech-trimmed audio.",
                data.get("preprocess_version", 1),
                PREPROCESS_VERSION,
            )
        self._profile = data
        return data

    def reset_profile(self) -> bool:
        existed = self.profile_path.is_file()
        self.profile_path.unlink(missing_ok=True)
        self._profile = None
        return existed

    def profile_matches_model(self, profile: dict | None) -> bool:
        if not profile:
            return False
        return str(profile.get("model_name") or "").strip() == self.model_name

    def enroll(self, clips: list[np.ndarray], sample_rate: int = 16000) -> dict:
        """Enroll owner voice from >= 1 valid clips and persist owner_profile.json."""
        embeddings: list[np.ndarray] = []
        for clip in clips:
            emb = self.extract_embedding(clip, sample_rate=sample_rate)
            if emb is not None:
                embeddings.append(emb)

        if not embeddings:
            raise ValueError(
                f"No valid voice samples (>= {MIN_SPEECH_SECONDS:.2f}s active speech) were captured for enrollment."
            )

        stacked = np.stack(embeddings, axis=0)
        centroid = l2_normalize(np.mean(stacked, axis=0))

        if len(embeddings) >= 2:
            sims: list[float] = []
            for i in range(len(embeddings)):
                for j in range(i + 1, len(embeddings)):
                    sims.append(float(np.dot(embeddings[i], embeddings[j])))
            mean_intra_cosine = float(np.mean(sims))
        else:
            mean_intra_cosine = 1.0

        logger = logging.getLogger("maya")
        if mean_intra_cosine < 0.45:
            logger.warning(
                "Low enrollment consistency (mean cosine=%.3f). Consider re-enrolling in a quieter room.",
                mean_intra_cosine,
            )

        created_at = datetime.now(timezone.utc).isoformat()
        profile = {
            "version": 1,
            "preprocess_version": PREPROCESS_VERSION,
            "model_name": self.model_name,
            "sample_count": len(embeddings),
            "mean_intra_cosine": round(mean_intra_cosine, 4),
            "created_at": created_at,
            "centroid": centroid.tolist(),
            "embeddings": [e.tolist() for e in embeddings],
        }

        self.speaker_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = self.profile_path.with_name(f"{self.profile_path.name}.tmp")
        tmp_path.write_text(json.dumps(profile, indent=2), encoding="utf-8")
        tmp_path.replace(self.profile_path)
        self._profile = profile

        return {
            "model_name": self.model_name,
            "preprocess_version": PREPROCESS_VERSION,
            "sample_count": len(embeddings),
            "mean_intra_cosine": round(mean_intra_cosine, 4),
            "created_at": created_at,
            "profile_path": str(self.profile_path),
        }

    def verify_detailed(
        self, audio: np.ndarray | None, sample_rate: int = 16000
    ) -> VerificationResult:
        """Verify incoming 16 kHz audio against enrolled owner profile with diagnostics."""
        logger = logging.getLogger("maya")
        prepared, raw_sec, speech_sec, rms = preprocess_speech(
            audio, sample_rate=sample_rate, vad=self._vad
        )

        profile = self.load_profile()
        if not profile:
            logger.warning(
                "Speaker verification skipped/rejected: no owner profile enrolled. "
                "Run `uv run python -m maya.voice.speaker --enroll`."
            )
            return VerificationResult(
                accepted=False,
                score=0.0,
                centroid_score=0.0,
                max_sample_score=0.0,
                raw_sec=raw_sec,
                speech_sec=speech_sec,
                rms=rms,
                reason="no_profile",
            )

        if not self.profile_matches_model(profile):
            logger.warning(
                "Speaker profile model mismatch (enrolled=%s, active=%s). "
                "Please re-enroll with `uv run python -m maya.voice.speaker --enroll`.",
                profile.get("model_name"),
                self.model_name,
            )
            return VerificationResult(
                accepted=False,
                score=0.0,
                centroid_score=0.0,
                max_sample_score=0.0,
                raw_sec=raw_sec,
                speech_sec=speech_sec,
                rms=rms,
                reason="model_mismatch",
            )

        if speech_sec < MIN_SPEECH_SECONDS or prepared.size == 0:
            return VerificationResult(
                accepted=False,
                score=0.0,
                centroid_score=0.0,
                max_sample_score=0.0,
                raw_sec=raw_sec,
                speech_sec=speech_sec,
                rms=rms,
                reason="too_short",
            )

        emb = self._compute_embedding_from_prepared(prepared, sample_rate=sample_rate)
        centroid = l2_normalize(np.asarray(profile["centroid"], dtype=np.float32))
        centroid_score = float(np.dot(emb, centroid))

        raw_samples = profile.get("embeddings") or []
        if raw_samples:
            max_sample_score = max(
                float(np.dot(emb, l2_normalize(np.asarray(sample, dtype=np.float32))))
                for sample in raw_samples
            )
            score = 0.7 * centroid_score + 0.3 * max_sample_score
        else:
            max_sample_score = centroid_score
            score = centroid_score

        score = float(np.clip(score, -1.0, 1.0))
        accepted = score >= self.threshold
        return VerificationResult(
            accepted=accepted,
            score=score,
            centroid_score=centroid_score,
            max_sample_score=max_sample_score,
            raw_sec=raw_sec,
            speech_sec=speech_sec,
            rms=rms,
            reason="accepted" if accepted else "below_threshold",
        )

    def verify(
        self, audio: np.ndarray | None, sample_rate: int = 16000
    ) -> tuple[bool, float]:
        """Verify incoming 16 kHz audio, returning ``(accepted, cosine_score)``."""
        result = self.verify_detailed(audio, sample_rate=sample_rate)
        return result.accepted, result.score


def load_active_speaker_verifier(
    logger: logging.Logger | None = None,
) -> SpeakerVerifier | None:
    """Load SpeakerVerifier when SPEAKER_VERIFY=yes; warn and fail safe if un-enrolled."""
    enabled = os.getenv("SPEAKER_VERIFY", "no").strip().lower() in (
        "yes",
        "true",
        "1",
        "on",
    )
    if not enabled:
        return None

    target_logger = logger or logging.getLogger("maya")
    verifier = SpeakerVerifier()
    profile = verifier.load_profile()
    if profile is None:
        target_logger.warning(
            "SPEAKER_VERIFY=yes is set, but no owner profile was found at %s. "
            "Run `uv run python -m maya.voice.speaker --enroll` first; continuing without speaker verification.",
            verifier.profile_path,
        )
        return None

    if not verifier.profile_matches_model(profile):
        target_logger.warning(
            "SPEAKER_VERIFY=yes profile uses model %s instead of %s. "
            "Re-run `uv run python -m maya.voice.speaker --enroll`; continuing without speaker verification.",
            profile.get("model_name"),
            verifier.model_name,
        )
        return None

    verifier.load_extractor()
    return verifier


def _run_interactive_enroll(verifier: SpeakerVerifier, samples: int) -> int:
    from maya.voice.listener import VADRecorder

    print(f"Downloading/loading speaker model ({verifier.model_name})...")
    verifier.load_extractor()
    vad = VADRecorder(silence_sec=0.8, min_sec=0.3)

    print(
        f"\nRecording {samples} enrollment phrases at normal desk distance "
        "(mix of full wake commands and short follow-ups):"
    )
    clips: list[np.ndarray] = []
    idx = 0
    while len(clips) < samples:
        prompt = _ENROLL_PROMPTS[idx % len(_ENROLL_PROMPTS)]
        print(f"\n[{len(clips) + 1}/{samples}] {prompt}")
        print("Listening...")
        audio = vad.record_utterance()
        _norm, raw_sec, speech_sec, rms = preprocess_speech(audio, vad=verifier._vad)
        if audio is None or speech_sec < MIN_SPEECH_SECONDS:
            print(
                f"Clip had only {speech_sec:.2f}s of active speech "
                f"(raw={raw_sec:.2f}s, need >= {MIN_SPEECH_SECONDS:.2f}s); please try again."
            )
            continue
        clips.append(audio)
        idx += 1
        print(
            f"Captured: raw={raw_sec:.2f}s, speech={speech_sec:.2f}s, rms={rms:.3f}"
        )

    summary = verifier.enroll(clips)
    print(
        f"\nEnrolled {summary['sample_count']} samples into {summary['profile_path']} "
        f"(preprocess_version={summary['preprocess_version']}, "
        f"mean intra-speaker cosine: {summary['mean_intra_cosine']:.3f})."
    )
    print("Set SPEAKER_VERIFY=yes in .env when ready to enable voice gating.")
    return 0


def _run_interactive_verify_test(verifier: SpeakerVerifier, trials: int) -> int:
    from maya.voice.listener import VADRecorder

    if not verifier.has_profile():
        print("No owner profile enrolled. Run `uv run python -m maya.voice.speaker --enroll` first.")
        return 1

    verifier.load_extractor()
    vad = VADRecorder(silence_sec=0.8, min_sec=0.3)
    accepted = 0
    scores: list[float] = []
    print(
        f"\nRunning {trials} live verification trials "
        f"(model={verifier.model_name}, threshold={verifier.threshold:.2f}). Press Ctrl+C to stop."
    )
    for i in range(1, trials + 1):
        print(f"\nTrial {i}/{trials}: Speak a phrase...")
        audio = vad.record_utterance()
        if audio is None:
            print("Too short / silent; skipped.")
            continue
        res = verifier.verify_detailed(audio)
        verdict = "ACCEPTED" if res.accepted else "REJECTED"
        if res.accepted:
            accepted += 1
        if res.reason != "too_short":
            scores.append(res.score)
        print(
            f"{verdict} | cosine={res.score:.3f} (threshold={verifier.threshold:.2f}) | "
            f"centroid={res.centroid_score:.3f}, max_sample={res.max_sample_score:.3f}, "
            f"raw_sec={res.raw_sec:.2f}s, speech_sec={res.speech_sec:.2f}s, "
            f"rms={res.rms:.3f}, reason={res.reason}"
        )

    print(f"\nSummary: {accepted}/{trials} trials accepted.")
    if scores:
        arr = np.asarray(scores, dtype=np.float32)
        print(
            f"Score stats (n={len(scores)}): "
            f"min={float(np.min(arr)):.3f}, "
            f"median={float(np.median(arr)):.3f}, "
            f"max={float(np.max(arr)):.3f}"
        )
    return 0


def parse_speaker_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Maya Speaker Verification Manager")
    parser.add_argument("--enroll", action="store_true", help="Enroll owner voice samples.")
    parser.add_argument("--samples", type=int, default=8, help="Number of enrollment samples (default: 8).")
    parser.add_argument(
        "--verify-test",
        action="store_true",
        help="Run interactive live verification trials against enrolled profile.",
    )
    parser.add_argument("--trials", type=int, default=20, help="Number of verification trials (default: 20).")
    parser.add_argument("--status", action="store_true", help="Show enrolled speaker profile status.")
    parser.add_argument("--reset", action="store_true", help="Delete saved owner speaker profile.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    load_dotenv()
    args = parse_speaker_args(argv)
    verifier = SpeakerVerifier()

    if args.reset:
        removed = verifier.reset_profile()
        print("Removed owner speaker profile." if removed else "No owner speaker profile existed.")
        return 0

    if args.status:
        profile = verifier.load_profile()
        if not profile:
            print(f"Owner speaker profile is not enrolled (expected at {verifier.profile_path}).")
        else:
            print(
                f"Enrolled: model={profile.get('model_name')}, "
                f"preprocess_version={profile.get('preprocess_version', 1)}, "
                f"samples={profile.get('sample_count')}, "
                f"consistency={profile.get('mean_intra_cosine')}, "
                f"created={profile.get('created_at')}, "
                f"threshold={verifier.threshold:.2f}"
            )
        return 0

    if args.enroll:
        return _run_interactive_enroll(verifier, samples=max(1, args.samples))

    if args.verify_test:
        return _run_interactive_verify_test(verifier, trials=max(1, args.trials))

    print("Specify one of: --enroll, --verify-test, --status, or --reset.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
