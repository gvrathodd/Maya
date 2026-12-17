import argparse
import json
import logging
import os
import urllib.request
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
MIN_SPEECH_SECONDS = 0.4

_ENROLL_PROMPTS = [
    "Normal tone: Hey Maya, what is my battery status and system usage?",
    "Slightly louder: Hey Maya, open Brave and play Pasoori on YouTube.",
    "Slightly quieter: Hey Maya, set volume to thirty five and pause music.",
    "Casual command: Hey Maya, set an alarm for seven AM tomorrow morning.",
    "Clear command: Hey Maya, find my project notes in Documents.",
    "Natural pace: Hey Maya, lock my laptop and take a screenshot.",
]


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


class SpeakerVerifier:
    """CPU-only sherpa-onnx speaker embedding verifier & enrollment manager."""

    def __init__(
        self,
        model_name: str | None = None,
        threshold: float | None = None,
        speaker_dir: str | Path | None = None,
        extractor=None,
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

    def extract_embedding(
        self, audio: np.ndarray | None, sample_rate: int = 16000
    ) -> np.ndarray | None:
        """Extract an L2-normalized embedding from 16 kHz mono float32 audio, or None if < 0.4s."""
        if audio is None:
            return None
        arr = np.asarray(audio, dtype=np.float32).reshape(-1)
        if arr.size == 0 or sample_rate <= 0 or (arr.size / float(sample_rate)) < MIN_SPEECH_SECONDS:
            return None

        extractor = self.load_extractor()
        stream = extractor.create_stream()
        stream.accept_waveform(sample_rate, arr.tolist())
        stream.input_finished()
        raw = extractor.compute(stream)
        return l2_normalize(np.asarray(raw, dtype=np.float32))

    def has_profile(self) -> bool:
        return self.profile_path.is_file()

    def load_profile(self) -> dict | None:
        if self._profile is not None:
            return self._profile
        if not self.profile_path.is_file():
            return None
        data = json.loads(self.profile_path.read_text(encoding="utf-8"))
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
                f"No valid voice samples (>= {MIN_SPEECH_SECONDS:.1f}s) were captured for enrollment."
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
            "sample_count": len(embeddings),
            "mean_intra_cosine": round(mean_intra_cosine, 4),
            "created_at": created_at,
            "profile_path": str(self.profile_path),
        }

    def verify(
        self, audio: np.ndarray | None, sample_rate: int = 16000
    ) -> tuple[bool, float]:
        """Verify incoming 16 kHz audio against enrolled owner profile.

        Computes cosine similarity as ``0.7 * dot(emb, centroid) + 0.3 * max_sample_dot``
        (both L2-normalized) so the centroid captures average speaker identity while the
        max enrollment sample check accommodates normal volume/phrasing variation.
        """
        logger = logging.getLogger("maya")
        profile = self.load_profile()
        if not profile:
            logger.warning(
                "Speaker verification skipped/rejected: no owner profile enrolled. "
                "Run `uv run python -m maya.voice.speaker --enroll`."
            )
            return False, 0.0

        if not self.profile_matches_model(profile):
            logger.warning(
                "Speaker profile model mismatch (enrolled=%s, active=%s). "
                "Please re-enroll with `uv run python -m maya.voice.speaker --enroll`.",
                profile.get("model_name"),
                self.model_name,
            )
            return False, 0.0

        emb = self.extract_embedding(audio, sample_rate=sample_rate)
        if emb is None:
            return False, 0.0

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
            score = centroid_score

        score = float(np.clip(score, -1.0, 1.0))
        return score >= self.threshold, score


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
    vad = VADRecorder(silence_sec=0.8, min_sec=MIN_SPEECH_SECONDS)

    print(f"\nRecording {samples} enrollment phrases (speak naturally for ~3-5s each):")
    clips: list[np.ndarray] = []
    idx = 0
    while len(clips) < samples:
        prompt = _ENROLL_PROMPTS[idx % len(_ENROLL_PROMPTS)]
        print(f"\n[{len(clips) + 1}/{samples}] {prompt}")
        print("Listening...")
        audio = vad.record_utterance()
        if audio is None or (audio.size / 16000.0) < 0.8:
            print("Clip too short; please try that phrase again.")
            continue
        clips.append(audio)
        idx += 1
        print(f"Captured ({audio.size / 16000.0:.1f}s).")

    summary = verifier.enroll(clips)
    print(
        f"\nEnrolled {summary['sample_count']} samples into {summary['profile_path']} "
        f"(mean intra-speaker cosine: {summary['mean_intra_cosine']:.3f})."
    )
    print("Set SPEAKER_VERIFY=yes in .env when ready to enable voice gating.")
    return 0


def _run_interactive_verify_test(verifier: SpeakerVerifier, trials: int) -> int:
    from maya.voice.listener import VADRecorder

    if not verifier.has_profile():
        print("No owner profile enrolled. Run `uv run python -m maya.voice.speaker --enroll` first.")
        return 1

    verifier.load_extractor()
    vad = VADRecorder(silence_sec=0.8, min_sec=MIN_SPEECH_SECONDS)
    accepted = 0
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
        ok, score = verifier.verify(audio)
        verdict = "ACCEPTED" if ok else "REJECTED"
        if ok:
            accepted += 1
        print(f"{verdict} | cosine={score:.3f} (threshold={verifier.threshold:.2f})")

    print(f"\nSummary: {accepted}/{trials} trials accepted.")
    return 0


def parse_speaker_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Maya Speaker Verification Manager")
    parser.add_argument("--enroll", action="store_true", help="Enroll owner voice samples.")
    parser.add_argument("--samples", type=int, default=6, help="Number of enrollment samples (default: 6).")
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
