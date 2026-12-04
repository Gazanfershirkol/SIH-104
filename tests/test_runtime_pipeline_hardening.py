"""Comprehensive automated test suite for Sprint 1: End-to-End Runtime Pipeline Hardening.

Covers all 10 required runtime path invariants:
1. Genuine/normal analysis path
2. Spoof/suspicious analysis path using existing fixtures/mocks
3. Temporal state changes across multiple windows
4. Temporal session reset
5. INSUFFICIENT EVIDENCE path
6. WebSocket/stream response contains temporal + decision fields
7. RawGAT cannot alter the production decision
8. Existing API response compatibility
9. Invalid/empty audio handling
10. Two independent streaming sessions do not share temporal state

Strict safety boundaries respected:
- AASIST remains production-authoritative
- RawGAT is research/shadow only and cannot alter production decisions
- No new calibration threshold introduced
- Separates DetectorEvidence, TemporalEvidence, Risk/Policy, FinalDecision
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.schemas.analysis import AnalysisResponse, TemporalDetail
from backend.app.services.analysis_service import AnalysisService
from backend.app.services.detector_interface import BaseDetector, DetectorEvidence
from backend.app.services.streaming_service import (
    StreamSession,
    StreamingService,
    get_streaming_service,
)
from backend.app.services.temporal_engine import (
    TemporalEngine,
    TemporalEvidence,
    TemporalState,
)
from backend.app.services.veylix_risk_engine import VeylixRiskEngine, VeylixRiskResult


def _make_mock_analysis_service(
    spoof_risk: float = 10.0,
    margin: float = 3.5,
    similarity: float = 0.88,
    match: bool = True,
    risk_score: float = 15.0,
    risk_level: str = "LOW",
    action: str = "Continue normally",
    reasons: list[str] | None = None,
) -> MagicMock:
    """Create a mock AnalysisService returning specified metrics."""
    mock = MagicMock(spec=AnalysisService)
    mock.analyze_audio.return_value = {
        "filename": None,
        "aasist": {
            "spoof_logit": 1.0,
            "bona_fide_logit": 1.0 + margin,
            "margin": margin,
            "spoof_risk": spoof_risk,
        },
        "speaker": {
            "similarity": similarity,
            "match": match,
        },
        "context_risk": 0.0,
        "risk": {
            "score": risk_score,
            "level": risk_level,
            "reasons": reasons or ["No significant impersonation indicators detected"],
            "recommended_action": action,
        },
        "timing": {
            "aasist_ms": 12.5,
            "speaker_ms": 15.0,
            "fusion_ms": 0.5,
        },
    }
    return mock


class MockBaseDetector(BaseDetector):
    """Conforming BaseDetector implementation for shadow non-interference testing."""

    def __init__(
        self,
        detector_name: str = "mock_rawgat",
        spoof_score: float = 5.0,
        margin: float = -5.0,
    ) -> None:
        self._name = detector_name
        self._spoof_score = spoof_score
        self._margin = margin

    @property
    def name(self) -> str:
        return self._name

    def analyze(self, audio: np.ndarray) -> DetectorEvidence:
        return DetectorEvidence(
            detector_name=self._name,
            spoof_score=self._spoof_score,
            spoof_logit=self._spoof_score,
            bona_fide_logit=0.0,
            margin=self._margin,
            inference_ms=10.0,
            model_id="mock_rawgat_hash",
        )


class TestRuntimePipelineHardening(unittest.TestCase):
    """Rigorous verification of the end-to-end runtime pipeline."""

    # ----------------------------------------------------------------------
    # 1. Genuine / normal analysis path
    # ----------------------------------------------------------------------
    def test_01_genuine_normal_analysis_path(self):
        """Genuine speech with bona fide margin must produce LOW risk and Continue action."""
        mock_svc = _make_mock_analysis_service(
            spoof_risk=8.5,
            margin=4.2,
            similarity=0.91,
            match=True,
            risk_score=12.0,
            risk_level="LOW",
            action="Continue normally",
        )
        stream_svc = StreamingService(analysis_service=mock_svc)
        session = stream_svc.create_session("sess-genuine")

        # Supply 64,600 samples of realistic speech amplitude (RMS ~0.08)
        audio = np.ones(64600, dtype=np.float32) * 0.08
        stream_svc.add_audio_chunk("sess-genuine", audio)

        result = stream_svc.analyze_if_ready("sess-genuine")
        self.assertIsNotNone(result)
        self.assertEqual(result["type"], "analysis")
        self.assertEqual(result["aasist"]["spoof_risk"], 8.5)
        self.assertGreater(result["aasist"]["margin"], 0.0)
        self.assertTrue(result["speaker"]["match"])
        self.assertEqual(result["risk"]["level"], "LOW")
        self.assertEqual(result["risk"]["recommended_action"], "Continue normally")

        # Temporal evidence received the bona fide score
        self.assertIn("temporal", result)
        self.assertEqual(result["temporal"]["window_count"], 1)
        self.assertEqual(result["temporal"]["persistent_spoof_fraction"], 0.0)
        stream_svc.close_session("sess-genuine")

    # ----------------------------------------------------------------------
    # 2. Spoof / suspicious analysis path
    # ----------------------------------------------------------------------
    def test_02_spoof_suspicious_analysis_path(self):
        """Spoof speech with negative margin must trigger CRITICAL/HIGH risk and escalate/pause."""
        mock_svc = _make_mock_analysis_service(
            spoof_risk=98.5,
            margin=-6.2,
            similarity=0.75,
            match=True,  # Voice clone match against trusted identity
            risk_score=85.0,
            risk_level="CRITICAL",
            action="Block sensitive action and escalate",
            reasons=[
                "AI-generated/spoof speech indicators detected",
                "Voice matches trusted speaker but shows synthetic-speech indicators",
            ],
        )
        stream_svc = StreamingService(analysis_service=mock_svc)
        session = stream_svc.create_session(
            "sess-spoof",
            context_risk=0.8,
            is_internal_trusted=True,
        )

        audio = np.ones(64600, dtype=np.float32) * 0.12
        stream_svc.add_audio_chunk("sess-spoof", audio)

        result = stream_svc.analyze_if_ready("sess-spoof")
        self.assertIsNotNone(result)
        self.assertGreater(result["aasist"]["spoof_risk"], 80.0)
        self.assertLess(result["aasist"]["margin"], 0.0)
        self.assertEqual(result["risk"]["level"], "CRITICAL")
        self.assertEqual(result["risk"]["recommended_action"], "Block sensitive action and escalate")

        # Temporal evidence ingested the positive spoof score (-margin = +6.2)
        self.assertEqual(result["temporal"]["persistent_spoof_fraction"], 1.0)
        self.assertGreater(result["temporal"]["latest_score"], 0.0)
        stream_svc.close_session("sess-spoof")

    # ----------------------------------------------------------------------
    # 3. Temporal state changes across multiple windows
    # ----------------------------------------------------------------------
    def test_03_temporal_state_changes_across_multiple_windows(self):
        """Temporal engine transitions from INSUFFICIENT_EVIDENCE to OK at window 3,
        damps single outlier spikes, and detects sequence gaps."""
        engine = TemporalEngine(max_history=50, min_windows_for_confidence=3)

        # Window 1: insufficient
        ev1 = engine.process_window(sequence=1, spoof_score=-2.5)
        self.assertEqual(ev1.state, TemporalState.INSUFFICIENT_EVIDENCE)
        self.assertEqual(ev1.valid_window_count, 1)

        # Window 2: still insufficient
        ev2 = engine.process_window(sequence=2, spoof_score=-2.4)
        self.assertEqual(ev2.state, TemporalState.INSUFFICIENT_EVIDENCE)
        self.assertEqual(ev2.valid_window_count, 2)

        # Window 3: transitions to OK
        ev3 = engine.process_window(sequence=3, spoof_score=-2.6)
        self.assertEqual(ev3.state, TemporalState.OK)
        self.assertEqual(ev3.valid_window_count, 3)

        # Window 4: isolated suspicious spike (+10.0) among genuine
        ev4 = engine.process_window(sequence=4, spoof_score=10.0)
        self.assertEqual(ev4.state, TemporalState.OK)
        # Median remains deeply bona fide (negative) despite the single spike
        self.assertLess(ev4.score_median, 0.0)
        # Persistent spoof fraction is only 1 out of 4 (0.25)
        self.assertEqual(ev4.persistent_spoof_fraction, 0.25)

        # Window 20: sequence gap (15 missing windows)
        ev20 = engine.process_window(sequence=20, spoof_score=-2.0)
        self.assertEqual(ev20.state, TemporalState.STREAM_INTERRUPTED)
        self.assertGreater(ev20.missing_window_fraction, 0.40)

    # ----------------------------------------------------------------------
    # 4. Temporal session reset
    # ----------------------------------------------------------------------
    def test_04_temporal_session_reset(self):
        """Closing a session resets temporal history and clears all buffers completely."""
        mock_svc = _make_mock_analysis_service()
        stream_svc = StreamingService(analysis_service=mock_svc)
        session = stream_svc.create_session("sess-reset")

        audio = np.ones(64600 + 16000 * 2, dtype=np.float32) * 0.05
        stream_svc.add_audio_chunk("sess-reset", audio)

        # Produce 3 windows
        stream_svc.analyze_if_ready("sess-reset")
        stream_svc.analyze_if_ready("sess-reset")
        stream_svc.analyze_if_ready("sess-reset")

        self.assertEqual(session.temporal_engine.valid_window_count, 3)
        self.assertGreater(len(session.history), 0)

        # Close session
        stream_svc.close_session("sess-reset")
        self.assertTrue(session.is_closed)
        self.assertEqual(len(session.buffer), 0)
        self.assertEqual(len(session.history), 0)
        self.assertEqual(session.temporal_engine.window_count, 0)
        self.assertEqual(session.temporal_engine.valid_window_count, 0)

        # Subsequent call to closed session raises RuntimeError
        with self.assertRaises(RuntimeError):
            session.add_chunk(np.ones(100, dtype=np.float32))

    # ----------------------------------------------------------------------
    # 5. INSUFFICIENT EVIDENCE path
    # ----------------------------------------------------------------------
    def test_05_insufficient_evidence_path(self):
        """Initial windows (<3) must report INSUFFICIENT_EVIDENCE state with quality indicators."""
        mock_svc = _make_mock_analysis_service()
        stream_svc = StreamingService(analysis_service=mock_svc)
        session = stream_svc.create_session("sess-insufficient")

        audio = np.ones(64600, dtype=np.float32) * 0.05
        stream_svc.add_audio_chunk("sess-insufficient", audio)

        result = stream_svc.analyze_if_ready("sess-insufficient")
        self.assertIsNotNone(result)
        temporal = result["temporal"]
        self.assertEqual(temporal["state"], "INSUFFICIENT_EVIDENCE")
        self.assertEqual(temporal["valid_window_count"], 1)
        self.assertLess(temporal["valid_window_count"], 3)
        self.assertIn("confidence", temporal)
        self.assertIn("missing_window_fraction", temporal)
        self.assertIn("score_volatility", temporal)
        stream_svc.close_session("sess-insufficient")

    # ----------------------------------------------------------------------
    # 6. WebSocket / stream response contains temporal + decision fields
    # ----------------------------------------------------------------------
    def test_06_websocket_stream_response_contract(self):
        """Streaming analysis output must strictly contain detector, speaker, risk, temporal, and timing."""
        mock_svc = _make_mock_analysis_service()
        stream_svc = StreamingService(analysis_service=mock_svc)
        session = stream_svc.create_session("sess-contract")

        audio = np.ones(64600, dtype=np.float32) * 0.05
        stream_svc.add_audio_chunk("sess-contract", audio)

        frame = stream_svc.analyze_if_ready("sess-contract")
        self.assertIsNotNone(frame)

        # Required top-level keys
        for key in ["type", "session_id", "timestamp", "sequence", "window_start_sample",
                    "window_end_sample", "window_duration", "audio_duration",
                    "aasist", "speaker", "risk", "temporal", "timing"]:
            self.assertIn(key, frame, f"Missing required streaming field: {key}")

        # Required temporal keys
        temporal = frame["temporal"]
        for tkey in ["state", "window_count", "valid_window_count", "score_median",
                     "score_p95", "score_volatility", "missing_window_fraction",
                     "persistent_spoof_fraction", "confidence", "latest_score"]:
            self.assertIn(tkey, temporal, f"Missing required temporal field: {tkey}")

        # Required risk keys
        risk = frame["risk"]
        for rkey in ["score", "level", "reasons", "recommended_action"]:
            self.assertIn(rkey, risk, f"Missing required risk field: {rkey}")

        stream_svc.close_session("sess-contract")

    # ----------------------------------------------------------------------
    # 7. RawGAT cannot alter the production decision
    # ----------------------------------------------------------------------
    def test_07_rawgat_cannot_alter_production_decision(self):
        """Injected RawGAT detector produces additive shadow telemetry only;
        it NEVER mutates AASIST metrics or the VeylixRiskEngine risk decision."""
        # Baseline service with AASIST mock and VeylixRiskEngine
        mock_aasist = MagicMock()
        mock_aasist.analyze.return_value = {
            "spoof_logit": 1.5,
            "bona_fide_logit": 3.0,
            "margin": 1.5,
        }
        mock_speaker = MagicMock()
        mock_speaker.analyze_audio.return_value = {
            "similarity": 0.85,
            "match": True,
        }
        engine = VeylixRiskEngine()

        # Service A: No RawGAT
        svc_baseline = AnalysisService(
            aasist_detector=mock_aasist,
            speaker_verifier=mock_speaker,
            veylix_risk_engine=engine,
        )

        # Service B: Extreme spoof RawGAT (+100.0)
        rawgat_extreme_spoof = MockBaseDetector(
            detector_name="rawgat_st",
            spoof_score=100.0,
            margin=-100.0,
        )
        svc_shadow_spoof = AnalysisService(
            aasist_detector=mock_aasist,
            speaker_verifier=mock_speaker,
            veylix_risk_engine=engine,
            rawgat_detector=rawgat_extreme_spoof,
        )

        # Service C: Extreme bona fide RawGAT (-100.0)
        rawgat_extreme_bonafide = MockBaseDetector(
            detector_name="rawgat_st",
            spoof_score=-100.0,
            margin=100.0,
        )
        svc_shadow_bona = AnalysisService(
            aasist_detector=mock_aasist,
            speaker_verifier=mock_speaker,
            veylix_risk_engine=engine,
            rawgat_detector=rawgat_extreme_bonafide,
        )

        dummy_audio = np.ones(64600, dtype=np.float32) * 0.05
        res_baseline = svc_baseline.analyze_audio(dummy_audio, context_risk=0.5, is_internal_trusted=True)
        res_spoof = svc_shadow_spoof.analyze_audio(dummy_audio, context_risk=0.5, is_internal_trusted=True)
        res_bona = svc_shadow_bona.analyze_audio(dummy_audio, context_risk=0.5, is_internal_trusted=True)

        # Production decisions must be BIT-EXACT identical across all three
        self.assertEqual(res_baseline["risk"]["score"], res_spoof["risk"]["score"])
        self.assertEqual(res_baseline["risk"]["score"], res_bona["risk"]["score"])
        self.assertEqual(res_baseline["risk"]["level"], res_spoof["risk"]["level"])
        self.assertEqual(res_baseline["risk"]["level"], res_bona["risk"]["level"])
        self.assertEqual(res_baseline["risk"]["recommended_action"], res_spoof["risk"]["recommended_action"])
        self.assertEqual(res_baseline["risk"]["recommended_action"], res_bona["risk"]["recommended_action"])
        self.assertEqual(res_baseline["aasist"], res_spoof["aasist"])
        self.assertEqual(res_baseline["aasist"], res_bona["aasist"])

        # RawGAT shadow telemetry is present additively on B and C, absent on baseline
        self.assertNotIn("rawgat_shadow", res_baseline)
        self.assertIn("rawgat_shadow", res_spoof)
        self.assertIn("rawgat_shadow", res_bona)
        self.assertEqual(res_spoof["rawgat_shadow"]["spoof_score"], 100.0)
        self.assertEqual(res_bona["rawgat_shadow"]["spoof_score"], -100.0)

    # ----------------------------------------------------------------------
    # 8. Existing API response compatibility
    # ----------------------------------------------------------------------
    def test_08_existing_api_response_compatibility(self):
        """Pydantic AnalysisResponse schema validates both baseline responses
        (without temporal) and additive responses (with temporal)."""
        baseline_payload = {
            "filename": "test.wav",
            "aasist": {
                "spoof_logit": 0.5,
                "bona_fide_logit": 2.5,
                "margin": 2.0,
                "spoof_risk": 11.92,
            },
            "speaker": {
                "similarity": 0.88,
                "match": True,
            },
            "context_risk": 0.0,
            "risk": {
                "score": 15.0,
                "level": "LOW",
                "reasons": ["No indicators"],
                "recommended_action": "Continue normally",
            },
        }

        # 1. Baseline parses cleanly
        resp_baseline = AnalysisResponse(**baseline_payload)
        dump_baseline = resp_baseline.model_dump()
        self.assertEqual(dump_baseline["filename"], "test.wav")
        # Ensure temporal is omitted when None (backward compatibility)
        self.assertNotIn("temporal", dump_baseline)

        # 2. Additive temporal block parses cleanly
        additive_payload = dict(baseline_payload)
        additive_payload["temporal"] = {
            "state": "OK",
            "window_count": 5,
            "valid_window_count": 5,
            "score_median": -2.0,
            "score_p95": -1.5,
            "score_volatility": 0.2,
            "missing_window_fraction": 0.0,
            "persistent_spoof_fraction": 0.0,
            "confidence": 0.85,
            "latest_score": -2.0,
        }
        resp_additive = AnalysisResponse(**additive_payload)
        dump_additive = resp_additive.model_dump()
        self.assertIn("temporal", dump_additive)
        self.assertEqual(dump_additive["temporal"]["state"], "OK")
        self.assertEqual(dump_additive["temporal"]["valid_window_count"], 5)

    # ----------------------------------------------------------------------
    # 9. Invalid / empty audio handling
    # ----------------------------------------------------------------------
    def test_09_invalid_empty_audio_handling(self):
        """Invalid audio formats, empty arrays, non-finite values, and bad dimensions are rejected."""
        stream_svc = StreamingService(analysis_service=_make_mock_analysis_service())

        # Empty array
        with self.assertRaises(ValueError):
            stream_svc.validate_audio_chunk(np.array([], dtype=np.float32))

        # Non-float dtype (int16)
        with self.assertRaises(ValueError):
            stream_svc.validate_audio_chunk(np.ones(100, dtype=np.int16))

        # Invalid dimensions (3D)
        with self.assertRaises(ValueError):
            stream_svc.validate_audio_chunk(np.ones((2, 2, 2), dtype=np.float32))

        # Wrong sample rate
        with self.assertRaises(ValueError):
            stream_svc.validate_audio_chunk(np.ones(100, dtype=np.float32), sample_rate=44100)

        # Temporal engine strictly rejects NaN and Inf
        t_engine = TemporalEngine()
        with self.assertRaises(ValueError):
            t_engine.process_window(sequence=1, spoof_score=float("nan"))
        with self.assertRaises(ValueError):
            t_engine.process_window(sequence=2, spoof_score=float("inf"))

    # ----------------------------------------------------------------------
    # 10. Two independent streaming sessions do not share temporal state
    # ----------------------------------------------------------------------
    def test_10_session_temporal_isolation(self):
        """Two concurrent streaming sessions maintain strictly isolated temporal states;
        spoof in Session A never pollutes genuine Session B."""
        mock_svc = MagicMock(spec=AnalysisService)

        def mock_analyze(audio, context_risk=0.0):
            # If audio amplitude is high, simulate spoof; if low, simulate genuine
            is_spoof = float(np.mean(audio)) > 0.1
            margin = -5.0 if is_spoof else 5.0
            return {
                "aasist": {
                    "spoof_logit": 5.0 if is_spoof else 0.0,
                    "bona_fide_logit": 0.0 if is_spoof else 5.0,
                    "margin": margin,
                    "spoof_risk": 99.0 if is_spoof else 1.0,
                },
                "speaker": {"similarity": 0.85, "match": True},
                "risk": {
                    "score": 90.0 if is_spoof else 10.0,
                    "level": "CRITICAL" if is_spoof else "LOW",
                    "reasons": ["spoof"] if is_spoof else ["genuine"],
                    "recommended_action": "Block" if is_spoof else "Continue",
                },
            }

        mock_svc.analyze_audio.side_effect = mock_analyze
        stream_svc = StreamingService(analysis_service=mock_svc)

        # Create Session A (attacker streaming spoof)
        sess_a = stream_svc.create_session("sess-attacker")
        # Create Session B (victim streaming genuine)
        sess_b = stream_svc.create_session("sess-genuine-caller")

        # Session A: 3 windows of spoof audio (amplitude 0.5)
        spoof_audio = np.ones(64600 + 16000 * 2, dtype=np.float32) * 0.5
        stream_svc.add_audio_chunk("sess-attacker", spoof_audio)

        # Session B: 3 windows of genuine audio (amplitude 0.05)
        genuine_audio = np.ones(64600 + 16000 * 2, dtype=np.float32) * 0.05
        stream_svc.add_audio_chunk("sess-genuine-caller", genuine_audio)

        # Process all 3 windows for Session A
        r_a1 = stream_svc.analyze_if_ready("sess-attacker")
        r_a2 = stream_svc.analyze_if_ready("sess-attacker")
        r_a3 = stream_svc.analyze_if_ready("sess-attacker")

        # Process all 3 windows for Session B
        r_b1 = stream_svc.analyze_if_ready("sess-genuine-caller")
        r_b2 = stream_svc.analyze_if_ready("sess-genuine-caller")
        r_b3 = stream_svc.analyze_if_ready("sess-genuine-caller")

        # Verify Session A state: 100% persistent spoof, positive median
        self.assertEqual(r_a3["temporal"]["state"], "OK")
        self.assertEqual(r_a3["temporal"]["persistent_spoof_fraction"], 1.0)
        self.assertGreater(r_a3["temporal"]["score_median"], 0.0)

        # Verify Session B state: 0% persistent spoof, negative median
        self.assertEqual(r_b3["temporal"]["state"], "OK")
        self.assertEqual(r_b3["temporal"]["persistent_spoof_fraction"], 0.0)
        self.assertLess(r_b3["temporal"]["score_median"], 0.0)

        # Close Session A
        stream_svc.close_session("sess-attacker")
        self.assertTrue(sess_a.is_closed)
        self.assertFalse(sess_b.is_closed)

        # Session B remains completely intact and valid
        self.assertEqual(sess_b.temporal_engine.valid_window_count, 3)
        self.assertEqual(sess_b.temporal_engine.get_current_evidence().persistent_spoof_fraction, 0.0)

        stream_svc.close_session("sess-genuine-caller")


if __name__ == "__main__":
    unittest.main(verbosity=2)
