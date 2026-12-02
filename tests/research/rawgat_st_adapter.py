"""Research-only RawGAT-ST adapter for VoxShield Phase 2A candidate evaluation.

Mirrors the AASISTAdapter interface used by run_baseline.py:
  load()                       -> self
  predict(audio16k)            -> dict
  predict_file(path)           -> dict
  batch_predict(paths, resume, log_every) -> list[dict]
  name / device / version / model_path

Score convention: spoof_score = spoof_logit - bona_logit; higher = more spoof.
Model output: batch_out[:, 0] = spoof_logit, batch_out[:, 1] = bona_logit.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
import yaml

# ---------------------------------------------------------------------------
# External model code path (configured via environment variables)
# ---------------------------------------------------------------------------
_RAWGAT_MODEL_DIR = (
    os.environ.get("VEYLIX_RAWGAT_MODEL_DIR")
    or os.environ.get("VOXSHIELD_RAWGAT_MODEL_DIR")
    or "external/rawgat_st"
)
_RAWGAT_CKPT = (
    os.environ.get("VEYLIX_RAWGAT_CKPT")
    or os.environ.get("VOXSHIELD_RAWGAT_CKPT")
    or "models/rawgat_st/Best_epoch.pth"
)
_RAWGAT_CFG = (
    os.environ.get("VEYLIX_RAWGAT_CFG")
    or os.environ.get("VOXSHIELD_RAWGAT_CFG")
    or "external/rawgat_st/model_config_RawGAT_ST.yaml"
)

if Path(_RAWGAT_MODEL_DIR).is_dir() and _RAWGAT_MODEL_DIR not in sys.path:
    sys.path.insert(0, _RAWGAT_MODEL_DIR)

from rawgat_model import RawGAT_ST, CONV  # noqa: E402

SR = 16000
TARGET_SAMPLES = 64600


# ---------------------------------------------------------------------------
# Cache the non-learnable sinc filterbank (avoids recomputation per forward)
# ---------------------------------------------------------------------------
_original_conv_forward = CONV.forward

def _cached_conv_forward(self, x, mask=False):
    if not hasattr(self, "_cached_filters") or self._cached_filters is None:
        import random as _rand
        _orig_random = __import__("random")
        for i in range(len(self.mel) - 1):
            fmin = self.mel[i]
            fmax = self.mel[i + 1]
            hHigh = (2 * fmax / self.sample_rate) * np.sinc(
                2 * fmax * self.hsupp / self.sample_rate
            )
            hLow = (2 * fmin / self.sample_rate) * np.sinc(
                2 * fmin * self.hsupp / self.sample_rate
            )
            hideal = hHigh - hLow
            self.band_pass[i, :] = (
                torch.Tensor(np.hamming(self.kernel_size)) * torch.Tensor(hideal)
            )
        self._cached_filters = (
            self.band_pass.view(self.out_channels, 1, self.kernel_size).clone()
        )
    filters = self._cached_filters.to(x.device)
    return torch.nn.functional.conv1d(
        x, filters, stride=self.stride, padding=self.padding,
        dilation=self.dilation, bias=None, groups=1,
    )

CONV.forward = _cached_conv_forward


# ---------------------------------------------------------------------------
# Audio decode (mirrors production-equivalent loader from adapter.py)
# ---------------------------------------------------------------------------
def load_mono_16k(path):
    """sf.read float32 -> mono -> 16 kHz resample; ffmpeg fallback."""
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


def _sha16(path) -> str:
    import hashlib
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------------------
# Adapter
# ---------------------------------------------------------------------------
class RawGATAdapter:
    """Thin research wrapper over the pre-trained RawGAT-ST-mul model."""

    name = "rawgat_st"

    def __init__(self, device_preference: str = "auto"):
        if device_preference == "auto":
            self._dev = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self._dev = device_preference
        self._model: RawGAT_ST | None = None
        self._loaded = False

    def load(self):
        """Instantiate model, load checkpoint, set eval mode."""
        if self._loaded:
            return self
        with open(_RAWGAT_CFG) as f:
            cfg = yaml.safe_load(f)["model"]
        self._model = RawGAT_ST(cfg, self._dev).to(self._dev)
        sd = torch.load(_RAWGAT_CKPT, map_location=self._dev)
        self._model.load_state_dict(sd)
        self._model.eval()
        self._loaded = True
        return self

    @property
    def device(self) -> str:
        return self._dev

    @property
    def version(self) -> str:
        return _sha16(_RAWGAT_CKPT)

    @property
    def model_path(self) -> str:
        return _RAWGAT_CKPT

    def predict(self, audio: np.ndarray) -> dict:
        """16 kHz mono waveform -> dict.

        Returns spoof_logit, bona_fide_logit, margin, spoof_score, infer_ms.
        Convention: high spoof_score = more spoof evidence.
        """
        t0 = time.perf_counter()
        # Truncate/pad to TARGET_SAMPLES
        if len(audio) >= TARGET_SAMPLES:
            audio = audio[:TARGET_SAMPLES]
        else:
            num_repeats = TARGET_SAMPLES // len(audio) + 1
            audio = np.tile(audio, num_repeats)[:TARGET_SAMPLES]
        x = torch.tensor(audio, dtype=torch.float32).unsqueeze(0).to(self._dev)
        with torch.no_grad():
            logits = self._model(x)  # (1, 2)
        infer_ms = (time.perf_counter() - t0) * 1000.0
        spoof_logit = float(logits[0, 0].item())
        bona_logit = float(logits[0, 1].item())
        margin = bona_logit - spoof_logit
        return {
            "spoof_logit": spoof_logit,
            "bona_fide_logit": bona_logit,
            "margin": margin,
            "spoof_score": round(-margin, 6),  # high = spoof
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
        """Evaluate every path. resume = dict {abs_path: row} to skip."""
        resume = resume or {}
        rows = []
        for i, p in enumerate(paths, start=1):
            key = str(Path(p).resolve())
            if key in resume:
                rows.append(dict(resume[key]))
                continue
            try:
                rows.append(self.predict_file(p))
            except Exception as exc:
                rows.append({
                    "path": str(p), "spoof_logit": None, "bona_fide_logit": None,
                    "margin": None, "spoof_score": None,
                    "infer_ms": None, "decode_ms": None,
                    "error": f"{type(exc).__name__}: {exc}",
                })
            if i % log_every == 0:
                print(f"  batch_predict {i}/{len(paths)}")
        return rows
