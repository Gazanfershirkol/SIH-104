"""Contract and property-based tests for TemporalEngine.

Phase 3C verification suite.

Covers:
1. One spoof spike surrounded by genuine windows (spike damping)
2. Persistent spoof sequence
3. Genuine stable sequence
4. Alternating spoof/genuine
5. Missing windows (sequence gap penalty)
6. NaN/Inf input rejection
7. Detector failure handling (DEGRADED state)
8. Stream interruption (high missing window fraction)
9. Insufficient audio (low initial window count)
10. Empty sequence initial state
11. Out-of-order window rejection
12. Duplicate window handling
13. Deterministic repeated input (idempotence)
14. Strict architectural separation: zero security actions or risk levels in evidence.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
import unittest

import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.temporal_engine import (
    TemporalEngine,
    TemporalEvidence,
    TemporalState,
)


class TestTemporalEngineContract(unittest.TestCase):
    """Rigorous contract test suite for TemporalEngine."""

    def setUp(self) -> None:
        self.engine = TemporalEngine(max_history=50, min_windows_for_confidence=3)

    def test_empty_sequence_state(self) -> None:
        """Empty engine must return INSUFFICIENT_EVIDENCE with zero confidence."""
        ev = self.engine.get_current_evidence()
        self.assertEqual(ev.state, TemporalState.INSUFFICIENT_EVIDENCE)
        self.assertEqual(ev.window_count, 0)
        self.assertEqual(ev.valid_window_count, 0)
        self.assertEqual(ev.confidence, 0.0)
        self.assertEqual(ev.score_median, 0.0)

    def test_insufficient_audio(self) -> None:
        """First 1-2 windows must evaluate to INSUFFICIENT_EVIDENCE."""
        ev1 = self.engine.process_window(sequence=1, spoof_score=-2.5)
        self.assertEqual(ev1.state, TemporalState.INSUFFICIENT_EVIDENCE)
        self.assertEqual(ev1.valid_window_count, 1)

        ev2 = self.engine.process_window(sequence=2, spoof_score=-2.3)
        self.assertEqual(ev2.state, TemporalState.INSUFFICIENT_EVIDENCE)
        self.assertEqual(ev2.valid_window_count, 2)

        # 3rd window reaches min_windows_for_confidence -> OK
        ev3 = self.engine.process_window(sequence=3, spoof_score=-2.4)
        self.assertEqual(ev3.state, TemporalState.OK)
        self.assertEqual(ev3.valid_window_count, 3)

    def test_genuine_stable_sequence(self) -> None:
        """Continuous genuine speech must have negative median, low volatility, 0% spoof."""
        # Negative scores represent bona fide logit superiority (margin > 0)
        scores = [-3.1, -2.9, -3.0, -3.2, -2.8, -3.0, -3.1, -2.9]
        ev = None
        for i, s in enumerate(scores, start=1):
            ev = self.engine.process_window(sequence=i, spoof_score=s)

        self.assertIsNotNone(ev)
        self.assertEqual(ev.state, TemporalState.OK)
        self.assertLess(ev.score_median, -2.5)
        self.assertLess(ev.score_volatility, 0.25)
        self.assertEqual(ev.persistent_spoof_fraction, 0.0)
        self.assertGreater(ev.confidence, 0.6)

    def test_persistent_spoof_sequence(self) -> None:
        """Continuous synthetic speech must produce high positive median and 100% spoof fraction."""
        # Positive scores represent spoof logit superiority (margin < 0)
        scores = [2.8, 3.1, 2.9, 3.4, 3.0, 3.2, 3.5]
        ev = None
        for i, s in enumerate(scores, start=1):
            ev = self.engine.process_window(sequence=i, spoof_score=s)

        self.assertIsNotNone(ev)
        self.assertEqual(ev.state, TemporalState.OK)
        self.assertGreater(ev.score_median, 2.5)
        self.assertEqual(ev.persistent_spoof_fraction, 1.0)
        self.assertGreater(ev.confidence, 0.6)

    def test_one_spoof_spike_damped_by_median(self) -> None:
        """An isolated spoof spike surrounded by genuine windows must not derail the median."""
        # 5 genuine windows, 1 massive spike (+15.0, e.g. room reverberation artifact), 4 genuine
        scores = [-3.0, -3.2, -2.8, -3.1, -2.9, 15.0, -3.0, -3.1, -2.9, -3.0]
        ev = None
        for i, s in enumerate(scores, start=1):
            ev = self.engine.process_window(sequence=i, spoof_score=s)

        self.assertIsNotNone(ev)
        self.assertEqual(ev.state, TemporalState.OK)
        # Median must remain deeply genuine despite the single extreme spike
        self.assertLess(ev.score_median, -2.5)
        # Volatility accurately captures the shock
        self.assertGreater(ev.score_volatility, 1.0)
        # Spoof fraction is only 1 out of 10
        self.assertAlmostEqual(ev.persistent_spoof_fraction, 0.1, places=2)

    def test_alternating_spoof_genuine(self) -> None:
        """Alternating scores produce high volatility and intermediate spoof fraction."""
        scores = [-3.0, 3.0, -3.0, 3.0, -3.0, 3.0, -3.0, 3.0]
        ev = None
        for i, s in enumerate(scores, start=1):
            ev = self.engine.process_window(sequence=i, spoof_score=s)

        self.assertIsNotNone(ev)
        self.assertEqual(ev.state, TemporalState.OK)
        self.assertGreater(ev.score_volatility, 2.5)
        self.assertAlmostEqual(ev.persistent_spoof_fraction, 0.5, places=2)

    def test_missing_windows_and_stream_interruption(self) -> None:
        """Skipped sequence numbers penalize continuity and trigger STREAM_INTERRUPTED."""
        # Windows 1, 2, 3
        self.engine.process_window(sequence=1, spoof_score=-2.0)
        self.engine.process_window(sequence=2, spoof_score=-2.0)
        self.engine.process_window(sequence=3, spoof_score=-2.0)

        # Huge gap: window 15 arrives next (11 missing windows)
        ev = self.engine.process_window(sequence=15, spoof_score=-2.0)
        self.assertGreater(ev.missing_window_fraction, 0.40)
        self.assertEqual(ev.state, TemporalState.STREAM_INTERRUPTED)

    def test_detector_failure_triggers_degraded_state(self) -> None:
        """A window reporting MODEL_ERROR must set state to DEGRADED without crashing."""
        self.engine.process_window(sequence=1, spoof_score=-2.0)
        self.engine.process_window(sequence=2, spoof_score=-2.0)
        self.engine.process_window(sequence=3, spoof_score=-2.0)

        ev_error = self.engine.process_window(
            sequence=4,
            spoof_score=0.0,
            detector_status="MODEL_ERROR",
        )
        self.assertEqual(ev_error.state, TemporalState.DEGRADED)

    def test_nan_and_inf_rejection(self) -> None:
        """Non-finite scores under OK status must be strictly rejected with ValueError."""
        with self.assertRaises(ValueError):
            self.engine.process_window(sequence=1, spoof_score=float("nan"))

        with self.assertRaises(ValueError):
            self.engine.process_window(sequence=2, spoof_score=float("inf"))

        with self.assertRaises(ValueError):
            self.engine.process_window(sequence=3, spoof_score=float("-inf"))

    def test_out_of_order_window_rejection(self) -> None:
        """Sequence regression (e.g. 5 followed by 3) must raise ValueError."""
        self.engine.process_window(sequence=5, spoof_score=-1.0)
        with self.assertRaises(ValueError):
            self.engine.process_window(sequence=3, spoof_score=-1.0)

    def test_duplicate_window_rejection(self) -> None:
        """Duplicate sequence indices must raise ValueError."""
        self.engine.process_window(sequence=1, spoof_score=-1.0)
        with self.assertRaises(ValueError):
            self.engine.process_window(sequence=1, spoof_score=-1.0)

    def test_deterministic_repeated_input(self) -> None:
        """Two fresh engines fed identical inputs must produce bit-exact identical evidence."""
        engine_a = TemporalEngine(max_history=20)
        engine_b = TemporalEngine(max_history=20)

        seq = [1.2, -0.5, 3.4, -2.1, 0.8, 1.9, -1.1]
        ev_a = None
        ev_b = None
        for i, s in enumerate(seq, start=1):
            ev_a = engine_a.process_window(sequence=i, spoof_score=s)
            ev_b = engine_b.process_window(sequence=i, spoof_score=s)

        self.assertIsNotNone(ev_a)
        self.assertIsNotNone(ev_b)
        self.assertEqual(ev_a.to_dict(), ev_b.to_dict())

    def test_strict_separation_no_policy_actions(self) -> None:
        """TemporalEvidence must NEVER contain security actions or qualitative risk tiers."""
        ev = self.engine.process_window(sequence=1, spoof_score=10.0)
        d = ev.to_dict()

        forbidden_keys = [
            "risk_level",
            "action",
            "decision",
            "recommended_action",
            "block",
            "tier",
            "alert",
        ]
        for key in forbidden_keys:
            self.assertNotIn(key, d)

        forbidden_values = [
            "LOW", "MEDIUM", "HIGH", "CRITICAL",
            "CONTINUE", "VERIFY", "WARN", "BLOCK",
        ]
        for val in d.values():
            self.assertNotIn(val, forbidden_values)


if __name__ == "__main__":
    unittest.main(verbosity=2)
