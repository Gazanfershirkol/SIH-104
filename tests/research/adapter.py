"""Research-only AASIST model adapter.

The Phase 1 task requires the baseline evaluator to score with the EXISTING
AASIST implementation and weights — not a re-implementation and not a copy of
the ONNX graph. This adapter therefore wraps the production
``backend.app.services.aasist_detector.AASISTDetector`` class and re-exposes a
small, standard research interface:

  load()                       -> self  (idempotent)
  predict(audio16k)            -> dict   (single numpy waveform, 16 kHz mono)
  predict_file(path)           -> dict   (path-in -> dict out, decodes audio)
  batch_predict(paths)         -> list[dict]
  name / device / version

Audio decoding mirrors the production-equivalent loader used throughout the
repo's existing evaluation scripts (sf.read float32 -> mono mean -> 16 kHz
resample, ffmpeg fallback for codecs libsndfile cannot open). All inference
latency numbers are captured as ``infer_ms``/``decode_ms`` per call.

Nothing here imports or constructs any model other than the production one at
``models/aasist/aasist.onnx`` via ``AASISTDetector``.
"""

from __future__ import annotations

import subprocess
import time
from pathlib import Path

import numpy as np

from backend.app.services.aasist_detector import AASISTDetector

SR = 16000
TARGET_SAMPLES = 64600

# Reference for the frozen baseline .onnx (recorded in earlier audits).
RPT_MODEL_SHA16 = "130e536266b7c537"


def _sha16(path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def load_mono_16k(path):
    """Production-equivalent decode: float32 -> mono -> 16 kHz.

    Mirrors ``AnalysisService.load_audio`` (sf.read float32, mono mean, librosa
    resample to 16 kHz). Codecs libsndfile cannot open fall back to ffmpeg
    (f32le mono 16 kHz). Raises ValueError on decode failure.
    """
    import soundfile as sf

    try:
        y, sr_ = sf.read(str(path), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        y = y.astype(np.float32)
        if sr_ != SR:
            import librosa
            y = librosa.resample(y, orig_sr=sr_, target_sr=SR).astype(np.float32)
        return y
    except Exception:
        data = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path),
             "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
            capture_output=True, timeout=180,
        )
        if data.returncode != 0 or not data.stdout:
            raise ValueError(
                f"decode failed rc={data.returncode}: "
                f"{data.stderr.decode(errors='replace')[:300]}"
            ) from None
        return np.frombuffer(data.stdout, dtype=np.float32).astype(np.float32).copy()


class AASISTAdapter:
    """Thin research wrapper over the production AASISTDetector."""

    name = "aasist"

    def __init__(self, detector: AASISTDetector | None = None):
        self._det = detector or AASISTDetector()
        self._loaded = True

    def load(self):
        self._loaded = True
        return self

    @property
    def device(self) -> str:
        return str(self._det.session.get_providers())

    @property
    def version(self) -> str:
        return _sha16(self._det.model_path)

    @property
    def model_path(self) -> str:
        return self._det.model_path

    def predict(self, audio) -> dict:
        """Single 16 kHz mono waveform -> {spoof_logit, bona_fide_logit, margin}."""
        t0 = time.perf_counter()
        out = self._det.analyze(audio)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "spoof_logit": float(out["spoof_logit"]),
            "bona_fide_logit": float(out["bona_fide_logit"]),
            "margin": float(out["margin"]),
            "infer_ms": infer_ms,
        }

    def predict_file(self, path) -> dict:
        """Decode path then predict. Adds decode_ms and original sample info."""
        t0 = time.perf_counter()
        audio = load_mono_16k(path)
        decode_ms = (time.perf_counter() - t0) * 1000.0
        out = self.predict(audio)
        out["decode_ms"] = decode_ms
        out["path"] = str(path)
        return out

    def batch_predict(self, paths, resume=None, log_every=100):
        """Evaluate every path. ``resume`` = dict {abs_path: row} to skip already-done."""
        resume = resume or {}
        rows = []
        for i, p in enumerate(paths, start=1):
            key = str(Path(p).resolve())
            if key in resume:
                rows.append(dict(resume[key]))
                continue
            try:
                rows.append(self.predict_file(p))
            except Exception as exc:  # noqa: BLE001 - record failure, keep going
                rows.append({
                    "path": str(p), "spoof_logit": None, "bona_fide_logit": None,
                    "margin": None, "infer_ms": None, "decode_ms": None,
                    "error": f"{type(exc).__name__}: {exc}",
                })
            if i % log_every == 0:
                print(f"  batch_predict {i}/{len(paths)}")
        return rows