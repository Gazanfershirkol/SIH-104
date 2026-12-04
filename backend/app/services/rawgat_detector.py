"""RawGAT-ST concrete implementation of the Veylix BaseDetector interface.

Phase 3C - ISOLATED IMPLEMENTATION ONLY.

This module implements the BaseDetector protocol using the RawGAT-ST-mul
pre-trained anti-spoofing model validated in Phase 2B.

PRODUCTION STATUS:
    NOT wired into any API route.
    NOT wired into /analyze.
    NOT wired into WebSocket streaming.
    AASIST runtime path is UNCHANGED.

SCORE SEMANTICS (preserved from validated research adapter):
    Model output: logits[0, 0] = spoof_logit, logits[0, 1] = bona_fide_logit
    margin       = bona_fide_logit - spoof_logit
    spoof_score  = spoof_logit - bona_fide_logit  (== -margin)
    Higher spoof_score -> stronger spoof evidence.

    These values are RAW MODEL OUTPUT, not calibrated risk scores.
    tau ~ 6.1036 is a research EER operating point ONLY and is NOT
    encoded here or used as any threshold.

THRESHOLD POLICY:
    None. Zero. This module deliberately contains no threshold, no risk tier,
    no calibration, no temporal aggregation, no speaker fusion.

PREPROCESSING CONTRACT (matches validated research adapter bit-exactly):
    - Input: 1D float32 ndarray at 16 kHz
    - Fixed model input length: 64 600 samples (~4.04 s)
    - Short audio (<64 600): repeat-tile then truncate to 64 600
    - Long audio (>=64 600): truncate to first 64 600 samples
    - Zero-padding is NOT used.
    - No waveform normalization is applied.

MODEL LOADING:
    - Explicit constructor-time model loading; no model is loaded at module import.
    - Call RawGATDetector(...) to construct; the checkpoint loads in __init__.
    - Device: CUDA if available, else CPU (device='auto'), or explicitly
      set to 'cuda' or 'cpu'. Explicitly requesting 'cuda' when CUDA is
      unavailable raises RuntimeError immediately.
    - model.eval() is called immediately after loading.
    - All inference is under torch.no_grad(). Note: torch.no_grad() and
      model.eval() do NOT prove thread safety. To eliminate first-use
      initialization races under concurrent calls, the sinc filter cache is
      pre-initialized during constructor warmup and guarded by a thread lock.
    - No global mutable model singleton.

SECURITY & PROVENANCE:
    - Audio dtype and shape are validated before preprocessing. Only 1D
      float32 numpy ndarrays are accepted; all other types raise ValueError.
    - Checkpoint path is constructor-supplied, not client-supplied.
    - Filesystem paths are NOT exposed through exceptions.
    - Raw audio is never logged or persisted.
    - model_id is a 16-char display fingerprint only, NOT the canonical
      cryptographic security identity for provenance auditing.

CACHED SINC FILTERBANK:
    The CONV.forward patch caches the non-learnable sinc filterbank weights
    after the first forward pass. This optimization was validated as bit-exact
    in Phase 2B. The patch is applied at model construction time (inside
    __init__), guarded by a thread lock, and warmed up on constructor completion.

FUTURE HARDENING NOTE (sys.path):
    The current implementation inserts the RawGAT source directory into
    sys.path at constructor time. This is adequate for the isolated Phase 3C
    integration but should eventually be replaced by a trusted packaging or
    importlib-based import mechanism that does not mutate the global path.
"""

from __future__ import annotations

import hashlib
import math
import os
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from backend.app.services.detector_interface import BaseDetector, DetectorEvidence

# ---------------------------------------------------------------------------
# Defaults -- configurable via constructor args or environment variables.
# These are NOT hardcoded business-logic thresholds; they are file-system
# paths pointing to read-only research artifacts.
# ---------------------------------------------------------------------------

_DEFAULT_MODEL_DIR: str = "external/rawgat_st"
_DEFAULT_CKPT_PATH: str = "models/rawgat_st/Best_epoch.pth"
_DEFAULT_CFG_PATH: str = "external/rawgat_st/model_config_RawGAT_ST.yaml"

# Fixed architecture constant -- NOT a runtime threshold.
_TARGET_SAMPLES: int = 64_600

# Model output column indices (confirmed by research adapter and architecture).
_COL_SPOOF: int = 0  # logits[:, 0] -> spoof_logit
_COL_BONA: int = 1   # logits[:, 1] -> bona_fide_logit

DETECTOR_NAME: str = "rawgat_st"


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

import threading

_sinc_cache_lock = threading.Lock()


def _sha16(path: "str | Path") -> str:
    """Return first 16 hex chars of SHA-256 of the file at *path*.

    NOTE: This is a short display fingerprint only, NOT the canonical
    cryptographic security identity for provenance auditing. Full 64-char
    SHA-256 is required for immutable security provenance.
    """
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


def _apply_cached_sinc_patch(conv_cls) -> None:
    """Patch CONV.forward with the validated cached sinc filterbank.

    The patch is idempotent: if already applied, no action is taken.
    The initialization is guarded by _sinc_cache_lock to prevent first-use
    races under concurrent inference calls.

    Faithfully mirrors the research adapter implementation
    (tests/research/rawgat_st_adapter.py lines 46-74) which was validated
    as bit-exact in Phase 2B.
    """
    if getattr(conv_cls, "_sinc_cache_patched", False):
        return  # already patched; nothing to do

    def _cached_conv_forward(self, x, mask=False):
        if not hasattr(self, "_cached_filters") or self._cached_filters is None:
            with _sinc_cache_lock:
                if not hasattr(self, "_cached_filters") or self._cached_filters is None:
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
            x,
            filters,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            bias=None,
            groups=1,
        )

    conv_cls.forward = _cached_conv_forward
    conv_cls._sinc_cache_patched = True


def _import_rawgat_classes(model_dir: str):
    """Import RawGAT_ST and CONV from the vendored source directory.

    Inserts *model_dir* into sys.path if not already present, then imports
    the module-level classes. Raises ImportError with a clear message if the
    source is missing.

    Args:
        model_dir: Absolute path to the directory containing rawgat_model.py.

    Returns:
        Tuple (RawGAT_ST class, CONV class).
    """
    model_dir_str = str(model_dir)
    if not Path(model_dir_str).is_dir():
        raise FileNotFoundError(
            f"RawGAT model source directory not found: {model_dir_str!r}. "
            "Set rawgat_model_dir= in the constructor or check the research "
            "artifact path."
        )

    if model_dir_str not in sys.path:
        sys.path.insert(0, model_dir_str)

    try:
        import rawgat_model as _rawgat_module  # noqa: PLC0415
    except ImportError as exc:
        raise ImportError(
            f"Failed to import rawgat_model from {model_dir_str!r}: {exc}"
        ) from exc

    return _rawgat_module.RawGAT_ST, _rawgat_module.CONV


def _prepare_audio(audio: np.ndarray, target: int = _TARGET_SAMPLES) -> np.ndarray:
    """Apply the validated research-adapter preprocessing contract.

    STRICT INPUT CONTRACT (BaseDetector specification):
        - Must be a numpy ndarray. Any other type raises ValueError.
        - Dtype must be np.float32. Any other dtype raises ValueError.
          Silent coercion of float64/int is deliberately rejected to prevent
          undetected caller-side errors.
        - Must be 1D.
        - Must be non-empty.
        - Must contain only finite (non-NaN, non-Inf) values.

    PREPROCESSING (matches validated research adapter bit-exactly):
        - Short audio (len < target): repeat-tile, then truncate to *target*.
        - Long audio (len >= target): truncate to first *target* samples.
        - Zero-padding is NOT applied.
        - Waveform values are NOT normalized.

    Args:
        audio: 1D float32 numpy ndarray at 16 kHz.
        target: Fixed-length model input in samples (default 64 600).

    Returns:
        1D float32 ndarray of exactly *target* samples.

    Raises:
        ValueError: If audio is not a numpy ndarray, dtype is not float32,
                    audio is not 1D, audio is empty, or contains NaN/Inf.
    """
    if not isinstance(audio, np.ndarray):
        raise ValueError(
            f"audio must be a numpy ndarray, got {type(audio).__name__!r}. "
            "The BaseDetector contract requires a 1D float32 numpy array."
        )
    if audio.dtype != np.float32:
        raise ValueError(
            f"audio dtype must be np.float32, got {audio.dtype}. "
            "Caller must supply a float32 array; silent dtype coercion is rejected "
            "to prevent undetected preprocessing errors."
        )
    if audio.ndim != 1:
        raise ValueError(
            f"audio must be 1D, got shape {audio.shape}."
        )
    if len(audio) == 0:
        raise ValueError("audio array is empty.")
    if not np.all(np.isfinite(audio)):
        raise ValueError("audio contains NaN or Inf values.")

    if len(audio) >= target:
        return audio[:target]
    else:
        num_repeats = target // len(audio) + 1
        return np.tile(audio, num_repeats)[:target]


# ---------------------------------------------------------------------------
# RawGATDetector -- concrete BaseDetector implementation
# ---------------------------------------------------------------------------

class RawGATDetector:
    """RawGAT-ST-mul anti-spoofing detector implementing the BaseDetector protocol.

    This class is the Phase 3C isolated production implementation of
    BaseDetector. It is NOT currently wired into any API route.

    Construction loads the model from the checkpoint. Inference runs under
    torch.no_grad() in model.eval() mode.

    Args:
        ckpt_path:        Path to Best_epoch.pth checkpoint.
        cfg_path:         Path to model_config_RawGAT_ST.yaml.
        rawgat_model_dir: Path to directory containing rawgat_model.py.
        device:           'cuda', 'cpu', or 'auto' (default). 'auto' selects
                          CUDA when available, else CPU.

    Raises:
        FileNotFoundError: If checkpoint, config, or model source directory is missing.
        ValueError:        If device argument is invalid.
        RuntimeError:      If device='cuda' is requested but CUDA is unavailable.
        ImportError:       If rawgat_model.py cannot be imported.
    """

    _DETECTOR_NAME: str = DETECTOR_NAME

    def __init__(
        self,
        ckpt_path: "str | None" = None,
        cfg_path: "str | None" = None,
        rawgat_model_dir: "str | None" = None,
        device: str = "auto",
    ) -> None:
        # Resolve paths (constructor args take precedence over env vars, then
        # fall back to the validated research defaults).
        self._ckpt_path = Path(
            ckpt_path
            or os.environ.get("VEYLIX_RAWGAT_CKPT")
            or os.environ.get("VOXSHIELD_RAWGAT_CKPT", _DEFAULT_CKPT_PATH)
        )
        self._cfg_path = Path(
            cfg_path
            or os.environ.get("VEYLIX_RAWGAT_CFG")
            or os.environ.get("VOXSHIELD_RAWGAT_CFG", _DEFAULT_CFG_PATH)
        )
        self._model_dir = str(
            rawgat_model_dir
            or os.environ.get("VEYLIX_RAWGAT_MODEL_DIR")
            or os.environ.get("VOXSHIELD_RAWGAT_MODEL_DIR", _DEFAULT_MODEL_DIR)
        )

        # Validate paths before touching torch.
        if not self._ckpt_path.is_file():
            raise FileNotFoundError(
                "RawGAT checkpoint not found at the configured path. "
                "Check VEYLIX_RAWGAT_CKPT (or VOXSHIELD_RAWGAT_CKPT) or the ckpt_path= argument."
            )
        if not self._cfg_path.is_file():
            raise FileNotFoundError(
                "RawGAT config YAML not found at the configured path. "
                "Check VEYLIX_RAWGAT_CFG (or VOXSHIELD_RAWGAT_CFG) or the cfg_path= argument."
            )

        # Resolve device.
        if device == "auto":
            self._device: str = "cuda" if torch.cuda.is_available() else "cpu"
        elif device == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "device='cuda' was explicitly requested but CUDA is not "
                    "available on this system. Use device='auto' to fall back "
                    "to CPU, or device='cpu' to run on CPU."
                )
            self._device = "cuda"
        elif device == "cpu":
            self._device = "cpu"
        else:
            raise ValueError(
                f"device must be 'auto', 'cuda', or 'cpu', got {device!r}"
            )

        # Import model classes and apply the validated sinc-filterbank cache patch.
        RawGAT_ST, CONV = _import_rawgat_classes(self._model_dir)
        _apply_cached_sinc_patch(CONV)

        # Load YAML config.
        import yaml  # noqa: PLC0415
        with open(self._cfg_path, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh)["model"]

        # Construct model, load state dict, set eval mode.
        self._model = RawGAT_ST(cfg, self._device).to(self._device)

        # weights_only=True prevents arbitrary code execution from untrusted pickles.
        state_dict = torch.load(
            str(self._ckpt_path),
            map_location=self._device,
            weights_only=True,
        )
        self._model.load_state_dict(state_dict)
        self._model.eval()

        # Pre-initialize sinc filter cache via warmup during constructor so first-use cannot race.
        with torch.no_grad():
            dummy_x = torch.zeros(1, _TARGET_SAMPLES, device=self._device, dtype=torch.float32)
            self._model(dummy_x)

        # Compute display fingerprint (NOTE: display only, NOT canonical provenance identity).
        self._model_id: str = _sha16(self._ckpt_path)

    # ------------------------------------------------------------------
    # BaseDetector protocol
    # ------------------------------------------------------------------

    @property
    def name(self) -> str:
        """Stable identifier for this detector."""
        return self._DETECTOR_NAME

    def analyze(self, audio: np.ndarray) -> DetectorEvidence:
        """Run RawGAT-ST inference on a 16 kHz mono float32 audio segment.

        Args:
            audio: 1D numpy float32 array of 16 kHz samples.
                   Length may be anything >=1; preprocessing will tile or
                   truncate to the model's fixed 64 600-sample input.

        Returns:
            DetectorEvidence with raw logits, margin, spoof_score, and
            inference latency. Contains no thresholds, no risk tiers,
            and no policy decisions.

        Raises:
            ValueError: If audio is not 1D, is empty, or contains NaN/Inf.
        """
        # Preprocessing: apply the validated research-adapter contract.
        prepared = _prepare_audio(audio, target=_TARGET_SAMPLES)

        # Build batch tensor: shape (1, 64600).
        x = torch.tensor(prepared, dtype=torch.float32).unsqueeze(0).to(self._device)

        # Synchronize before timing to get accurate GPU wall-clock latency.
        if self._device == "cuda":
            torch.cuda.synchronize()

        t0 = time.perf_counter()
        with torch.no_grad():
            logits = self._model(x)  # shape: (1, 2)
        if self._device == "cuda":
            torch.cuda.synchronize()
        inference_ms = (time.perf_counter() - t0) * 1000.0

        # Extract scalar logits.
        # Column 0 = spoof_logit, column 1 = bona_fide_logit.
        # Confirmed by research adapter lines 168-169 and model architecture.
        spoof_logit = float(logits[0, _COL_SPOOF].item())
        bona_fide_logit = float(logits[0, _COL_BONA].item())

        # Derived values -- must match validated research adapter exactly.
        margin = bona_fide_logit - spoof_logit
        spoof_score = spoof_logit - bona_fide_logit  # == -margin

        return DetectorEvidence(
            detector_name=self._DETECTOR_NAME,
            spoof_score=spoof_score,
            spoof_logit=spoof_logit,
            bona_fide_logit=bona_fide_logit,
            margin=margin,
            inference_ms=inference_ms,
            detector_version=None,  # No source-grounded version string for this checkpoint.
            model_id=self._model_id,
        )
