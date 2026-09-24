"""Pure temporal evidence engine for Veylix streaming voice anti-spoofing.

Phase 3C implementation.

ARCHITECTURAL PRINCIPLES:
- ML produces evidence. Policy produces security action.
- This module is a PURE evidence aggregation layer.
- It NEVER makes security decisions (BLOCK, WARN, CONTINUE).
- It NEVER applies risk tiers (LOW, MEDIUM, HIGH, CRITICAL).
- It NEVER hardcodes or calibrates a production decision threshold.
- It smooths single-window spikes via rolling statistical dispersion metrics.
- It preserves persistent spoof evidence over temporal windows.
- It detects sequence gaps, missing windows, and degraded detector states.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import math
from typing import Any, Deque, Dict, List, Optional
import numpy as np


class TemporalState(str, Enum):
    """Categorical operational state of temporal evidence."""
    OK = "OK"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"
    DEGRADED = "DEGRADED"
    STREAM_INTERRUPTED = "STREAM_INTERRUPTED"


@dataclass(frozen=True)
class TemporalEvidence:
    """Immutable container of aggregated temporal evidence across rolling windows.

    Contains statistical summaries, persistence metrics, and data sufficiency
    indicators. Contains ZERO security policy actions.
    """
    state: TemporalState
    window_count: int
    valid_window_count: int
    score_median: float
    score_p95: float
    score_volatility: float
    missing_window_fraction: float
    persistent_spoof_fraction: float
    confidence: float
    latest_score: float

    def to_dict(self) -> Dict[str, Any]:
        """Serialize to a standard JSON-compatible dictionary."""
        return {
            "state": self.state.value,
            "window_count": self.window_count,
            "valid_window_count": self.valid_window_count,
            "score_median": round(self.score_median, 4),
            "score_p95": round(self.score_p95, 4),
            "score_volatility": round(self.score_volatility, 4),
            "missing_window_fraction": round(self.missing_window_fraction, 4),
            "persistent_spoof_fraction": round(self.persistent_spoof_fraction, 4),
            "confidence": round(self.confidence, 4),
            "latest_score": round(self.latest_score, 4),
        }


class TemporalEngine:
    """Pure temporal evidence aggregator for rolling anti-spoofing windows.

    Maintains bounded temporal history of window evidence.
    Tracks sequence continuity, variance, and persistence.
    """

    def __init__(
        self,
        max_history: int = 50,
        min_windows_for_confidence: int = 3,
    ) -> None:
        """Initialize the temporal evidence engine.

        Args:
            max_history: Maximum number of recent windows to retain.
            min_windows_for_confidence: Minimum valid windows required before
                                       transitioning from INSUFFICIENT_EVIDENCE.
        """
        if max_history <= 0:
            raise ValueError("max_history must be greater than 0.")
        if min_windows_for_confidence <= 0:
            raise ValueError("min_windows_for_confidence must be greater than 0.")

        self.max_history = max_history
        self.min_windows_for_confidence = min_windows_for_confidence

        self._history: Deque[Dict[str, Any]] = deque(maxlen=max_history)
        self._last_sequence: int = 0
        self._total_windows_received: int = 0
        self._valid_window_count: int = 0
        self._missing_windows_count: int = 0

    @property
    def window_count(self) -> int:
        """Total number of window inputs processed."""
        return self._total_windows_received

    @property
    def valid_window_count(self) -> int:
        """Total number of valid (non-error) windows in active history."""
        return len(self._history)

    def reset(self) -> None:
        """Clear all temporal history and reset counters."""
        self._history.clear()
        self._last_sequence = 0
        self._total_windows_received = 0
        self._valid_window_count = 0
        self._missing_windows_count = 0

    def get_current_evidence(self) -> TemporalEvidence:
        """Return the current temporal evidence state without ingesting a new window."""
        if not self._history:
            return TemporalEvidence(
                state=TemporalState.INSUFFICIENT_EVIDENCE,
                window_count=self._total_windows_received,
                valid_window_count=0,
                score_median=0.0,
                score_p95=0.0,
                score_volatility=0.0,
                missing_window_fraction=0.0,
                persistent_spoof_fraction=0.0,
                confidence=0.0,
                latest_score=0.0,
            )

        scores = [item["score"] for item in self._history]
        qualities = [item["quality"] for item in self._history]
        latest_score = scores[-1]

        score_median = float(np.median(scores))
        score_p95 = float(np.percentile(scores, 95))
        score_volatility = float(np.std(scores)) if len(scores) > 1 else 0.0

        total_windows = self._valid_window_count + self._missing_windows_count
        missing_frac = (
            float(self._missing_windows_count / total_windows)
            if total_windows > 0
            else 0.0
        )

        # Fraction of history with positive spoof logit margin (score > 0.0)
        spoof_count = sum(1 for s in scores if s > 0.0)
        persistent_spoof_frac = float(spoof_count / len(scores))

        # Confidence: scales with window count, quality, and continuity; damped by volatility
        sample_factor = min(1.0, len(scores) / float(self.min_windows_for_confidence * 2))
        quality_factor = float(np.mean(qualities)) if qualities else 1.0
        missing_penalty = 1.0 - min(1.0, missing_frac)
        vol_penalty = 1.0 / (1.0 + 0.05 * score_volatility)
        confidence = float(np.clip(sample_factor * quality_factor * missing_penalty * vol_penalty, 0.0, 1.0))

        # Determine operational state
        last_status = self._history[-1].get("status", "OK")
        if last_status in ("MODEL_ERROR", "DECODE_ERROR", "DEGRADED"):
            state = TemporalState.DEGRADED
        elif missing_frac > 0.40:
            state = TemporalState.STREAM_INTERRUPTED
        elif len(scores) < self.min_windows_for_confidence:
            state = TemporalState.INSUFFICIENT_EVIDENCE
        else:
            state = TemporalState.OK

        return TemporalEvidence(
            state=state,
            window_count=self._total_windows_received,
            valid_window_count=len(scores),
            score_median=score_median,
            score_p95=score_p95,
            score_volatility=score_volatility,
            missing_window_fraction=missing_frac,
            persistent_spoof_fraction=persistent_spoof_frac,
            confidence=confidence,
            latest_score=latest_score,
        )

    def process_window(
        self,
        sequence: int,
        spoof_score: float,
        detector_status: str = "OK",
        evidence_quality: float = 1.0,
        speaker_match: Optional[bool] = None,
        speaker_similarity: Optional[float] = None,
    ) -> TemporalEvidence:
        """Process a new window of detector evidence.

        Args:
            sequence: Monotonically increasing 1-based integer sequence identifier.
            spoof_score: Continuous model output (spoof_logit - bona_fide_logit).
            detector_status: Status string from detector ("OK", "DEGRADED", etc.).
            evidence_quality: Signal quality metric [0.0, 1.0].
            speaker_match: Optional boolean indicating speaker match.
            speaker_similarity: Optional cosine similarity float [0.0, 1.0].

        Returns:
            Updated TemporalEvidence object.

        Raises:
            ValueError: If sequence is out-of-order, duplicate, or score is non-finite when status is OK.
        """
        if not isinstance(sequence, int):
            raise ValueError(f"sequence must be an integer, got {type(sequence).__name__!r}")
        if sequence <= 0:
            raise ValueError(f"sequence must be a positive integer, got {sequence}")

        # Check sequence ordering
        if self._last_sequence > 0:
            if sequence < self._last_sequence:
                raise ValueError(
                    f"Out-of-order window sequence {sequence} received (last was {self._last_sequence})."
                )
            if sequence == self._last_sequence:
                raise ValueError(
                    f"Duplicate window sequence {sequence} received."
                )

        # Detect sequence gap (missing windows)
        if self._last_sequence > 0 and sequence > self._last_sequence + 1:
            gap = sequence - self._last_sequence - 1
            self._missing_windows_count += gap

        self._last_sequence = sequence
        self._total_windows_received += 1

        # Check finite score
        if detector_status == "OK":
            if not isinstance(spoof_score, (int, float)) or isinstance(spoof_score, bool):
                raise ValueError(f"spoof_score must be a finite number, got {spoof_score!r}")
            if not math.isfinite(spoof_score):
                raise ValueError(f"spoof_score must be a finite number, got {spoof_score!r}")

        quality = float(np.clip(evidence_quality, 0.0, 1.0)) if math.isfinite(evidence_quality) else 0.0

        if detector_status != "OK":
            # Degraded or error window: recorded for state tracking but does not add valid score
            self._history.append({
                "sequence": sequence,
                "score": 0.0,
                "status": detector_status,
                "quality": 0.0,
                "valid": False,
            })
            return TemporalEvidence(
                state=TemporalState.DEGRADED,
                window_count=self._total_windows_received,
                valid_window_count=sum(1 for w in self._history if w.get("valid", True)),
                score_median=float(np.median([w["score"] for w in self._history if w.get("valid", True)])) if any(w.get("valid", True) for w in self._history) else 0.0,
                score_p95=float(np.percentile([w["score"] for w in self._history if w.get("valid", True)], 95)) if any(w.get("valid", True) for w in self._history) else 0.0,
                score_volatility=0.0,
                missing_window_fraction=float(self._missing_windows_count / max(1, self._total_windows_received)),
                persistent_spoof_fraction=0.0,
                confidence=0.0,
                latest_score=0.0,
            )

        self._valid_window_count += 1
        self._history.append({
            "sequence": sequence,
            "score": float(spoof_score),
            "status": "OK",
            "quality": quality,
            "speaker_match": speaker_match,
            "speaker_similarity": speaker_similarity,
            "valid": True,
        })

        return self.get_current_evidence()
