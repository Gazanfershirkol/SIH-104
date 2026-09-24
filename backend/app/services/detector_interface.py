"""Technology-neutral detector interface contract for Veylix anti-spoofing components.

Defines:
1. DetectorEvidence: Standardized container for model-level anti-spoof evidence.
2. BaseDetector: Protocol defining the standard interface for voice anti-spoof detectors.

This module is strictly detector-agnostic. It does not reference specific models,
weights, thresholds, risk tiers, temporal states, or security policies.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Protocol, runtime_checkable

import numpy as np


@dataclass(frozen=True)
class DetectorEvidence:
    """Standardized, immutable container for model-level anti-spoof evidence.

    Captures only raw model outputs and inference telemetry. Does not contain
    policy decisions, risk tiers, thresholds, speaker identity, or temporal state.
    """

    detector_name: str
    spoof_score: float
    spoof_logit: float
    bona_fide_logit: float
    margin: float
    inference_ms: float
    detector_version: Optional[str] = None
    model_id: Optional[str] = None

    def __post_init__(self) -> None:
        if not self.detector_name or not isinstance(self.detector_name, str):
            raise ValueError("detector_name must be a non-empty string.")

        # Ensure all numeric evidence values are finite numbers
        numeric_fields = {
            "spoof_score": self.spoof_score,
            "spoof_logit": self.spoof_logit,
            "bona_fide_logit": self.bona_fide_logit,
            "margin": self.margin,
            "inference_ms": self.inference_ms,
        }
        for name, val in numeric_fields.items():
            if (
                isinstance(val, bool)
                or not isinstance(val, (int, float))
                or not math.isfinite(val)
            ):
                raise ValueError(f"{name} must be a finite number, got {val!r}")

        if self.inference_ms < 0.0:
            raise ValueError(f"inference_ms must be non-negative, got {self.inference_ms}")


@runtime_checkable
class BaseDetector(Protocol):
    """Protocol defining the standard interface for voice anti-spoofing detectors.

    Implementations accept a 1D float32 numpy array representing 16 kHz audio
    and return standardized DetectorEvidence.
    """

    @property
    def name(self) -> str:
        """Identifier of the detector (e.g. 'rawgat_st')."""
        ...

    def analyze(self, audio: np.ndarray) -> DetectorEvidence:
        """Analyze a 16 kHz mono float32 audio segment and return spoof evidence.

        Args:
            audio: 1D numpy array of float32 samples at 16 kHz. Concrete detector
                   implementations are responsible for satisfying their own fixed-length
                   windowing/padding contract.

        Returns:
            DetectorEvidence containing model logits, margin, spoof score, and latency.
        """
        ...
