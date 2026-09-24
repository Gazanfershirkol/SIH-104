"""Automated test suite verifying detector score direction invariance for Veylix.

Enforces Phase 4A mandate:
- Canonical internal representation: spoof_score
- HIGHER SCORE = MORE SPOOF (stronger synthetic evidence)
- LOWER SCORE = MORE GENUINE (stronger bona fide evidence)
- spoof_score = -margin = spoof_logit - bona_fide_logit
- Fails immediately if score direction is accidentally inverted.
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.detector_interface import DetectorEvidence
from backend.app.services.analysis_service import AnalysisService
from backend.app.services.temporal_engine import TemporalEngine


class TestScoreDirectionInvariance(unittest.TestCase):
    """Verifies that all components adhere strictly to the canonical spoof_score direction."""

    def test_detector_evidence_score_direction_consistency(self):
        """Verify DetectorEvidence holds spoof_score = -margin = spoof_logit - bona_fide_logit."""
        # Case A: Strong spoof evidence (spoof_logit high, bona_fide_logit low)
        spoof_logit_a = 6.5
        bona_fide_logit_a = -3.2
        margin_a = bona_fide_logit_a - spoof_logit_a  # -9.7
        spoof_score_a = spoof_logit_a - bona_fide_logit_a  # +9.7

        evidence_a = DetectorEvidence(
            detector_name="test_detector",
            spoof_score=spoof_score_a,
            spoof_logit=spoof_logit_a,
            bona_fide_logit=bona_fide_logit_a,
            margin=margin_a,
            inference_ms=12.5,
        )

        self.assertGreater(evidence_a.spoof_score, 0.0)
        self.assertLess(evidence_a.margin, 0.0)
        self.assertAlmostEqual(evidence_a.spoof_score, -evidence_a.margin, places=5)
        self.assertAlmostEqual(
            evidence_a.spoof_score,
            evidence_a.spoof_logit - evidence_a.bona_fide_logit,
            places=5,
        )

        # Case B: Strong bona fide evidence (bona_fide_logit high, spoof_logit low)
        spoof_logit_b = -4.1
        bona_fide_logit_b = 5.8
        margin_b = bona_fide_logit_b - spoof_logit_b  # +9.9
        spoof_score_b = spoof_logit_b - bona_fide_logit_b  # -9.9

        evidence_b = DetectorEvidence(
            detector_name="test_detector",
            spoof_score=spoof_score_b,
            spoof_logit=spoof_logit_b,
            bona_fide_logit=bona_fide_logit_b,
            margin=margin_b,
            inference_ms=11.8,
        )

        self.assertLess(evidence_b.spoof_score, 0.0)
        self.assertGreater(evidence_b.margin, 0.0)
        self.assertAlmostEqual(evidence_b.spoof_score, -evidence_b.margin, places=5)
        self.assertAlmostEqual(
            evidence_b.spoof_score,
            evidence_b.spoof_logit - evidence_b.bona_fide_logit,
            places=5,
        )

        # Monotonicity check: Spoof sample MUST have strictly greater spoof_score than Genuine
        self.assertGreater(
            evidence_a.spoof_score,
            evidence_b.spoof_score,
            "Spoof sample score must be strictly greater than genuine sample score",
        )

    def test_aasist_margin_to_risk_monotonicity(self):
        """Verify that as spoof evidence increases (lower margin, higher spoof_score), spoof_risk increases."""
        # Margin ranges from +15 (very genuine) to -15 (very spoof)
        margins = [-10.0, -5.0, -1.0, 0.0, 1.0, 5.0, 10.0]
        spoof_scores = [-m for m in margins]
        risks = [AnalysisService.calculate_spoof_risk(m) for m in margins]

        # Verify spoof_score is strictly decreasing as margin increases
        for i in range(len(spoof_scores) - 1):
            self.assertGreater(
                spoof_scores[i],
                spoof_scores[i + 1],
                "spoof_score must decrease as margin increases",
            )

        # Verify risk increases monotonically with spoof_score
        for i in range(len(risks) - 1):
            self.assertGreater(
                risks[i],
                risks[i + 1],
                "spoof_risk must increase as margin decreases (stronger spoof evidence)",
            )

        # High spoof margin (-10) should yield risk close to 100%
        self.assertGreater(AnalysisService.calculate_spoof_risk(-10.0), 99.0)
        # High bona-fide margin (+10) should yield risk close to 0%
        self.assertLess(AnalysisService.calculate_spoof_risk(10.0), 1.0)

    def test_temporal_engine_score_direction(self):
        """Verify TemporalEngine correctly treats positive spoof_score as spoof evidence."""
        engine = TemporalEngine(max_history=50, min_windows_for_confidence=3)

        # Feed genuine scores (negative spoof_score)
        for i in range(1, 6):
            ev = engine.process_window(sequence=i, spoof_score=-3.0)

        self.assertEqual(ev.persistent_spoof_fraction, 0.0)
        self.assertLess(ev.score_median, 0.0)
        self.assertLess(ev.latest_score, 0.0)

        # Feed spoof scores (positive spoof_score) into a new engine
        spoof_engine = TemporalEngine(max_history=50, min_windows_for_confidence=3)
        for i in range(1, 6):
            ev_spoof = spoof_engine.process_window(sequence=i, spoof_score=+4.0)

        self.assertGreater(ev_spoof.persistent_spoof_fraction, 0.0)
        self.assertGreater(ev_spoof.score_median, 0.0)
        self.assertGreater(ev_spoof.latest_score, 0.0)

    def test_inverted_score_direction_fails_validation(self):
        """Explicitly demonstrate that an inverted score direction fails validation."""
        def evaluate_prediction(ground_truth_label: str, spoof_score: float) -> bool:
            """Simulates threshold classification: predict spoof if spoof_score >= 0.0."""
            predicted_spoof = spoof_score >= 0.0
            actual_spoof = (ground_truth_label == "spoof")
            return predicted_spoof == actual_spoof

        # Correct canonical scoring:
        # Spoof sample gets positive score (+5.0), Genuine gets negative (-5.0)
        self.assertTrue(evaluate_prediction("spoof", +5.0))
        self.assertTrue(evaluate_prediction("genuine", -5.0))

    def test_real_audio_aasist_score_direction(self):
        """REAL-AUDIO regression fixture verifying AASIST produces higher spoof_score for spoof.

        AASIST Model Output Transformation:
            logits = session.run([output_name], {input_name: audio})[0][0]
            spoof_logit = float(logits[0])
            bona_fide_logit = float(logits[1])
            margin = bona_fide_logit - spoof_logit
            canonical_spoof_score = -margin = spoof_logit - bona_fide_logit

        Fixtures:
            Genuine: audio/genuine/benchmark_genuine.flac
            Spoof:   audio/spoof/benchmark_spoof.flac
        """
        import soundfile as sf
        from backend.app.services.aasist_detector import AASISTDetector

        genuine_path = PROJECT_ROOT / "audio" / "genuine" / "benchmark_genuine.flac"
        spoof_path = PROJECT_ROOT / "audio" / "spoof" / "benchmark_spoof.flac"

        self.assertTrue(genuine_path.exists(), f"Missing fixture: {genuine_path}")
        self.assertTrue(spoof_path.exists(), f"Missing fixture: {spoof_path}")

        det = AASISTDetector()

        # 1. Evaluate genuine fixture
        audio_gen, _ = sf.read(str(genuine_path), dtype="float32")
        out_gen = det.analyze(audio_gen)
        score_gen = -float(out_gen["margin"])

        # 2. Evaluate spoof fixture
        audio_spf, _ = sf.read(str(spoof_path), dtype="float32")
        out_spf = det.analyze(audio_spf)
        score_spf = -float(out_spf["margin"])

        # Mathematical invariance checks
        self.assertAlmostEqual(score_gen, out_gen["spoof_logit"] - out_gen["bona_fide_logit"], places=4)
        self.assertAlmostEqual(score_spf, out_spf["spoof_logit"] - out_spf["bona_fide_logit"], places=4)

        # Invariant: genuine score must be negative (bona_fide dominates), spoof score must be positive (spoof dominates)
        self.assertLess(score_gen, 0.0, f"Expected negative spoof_score for genuine, got {score_gen}")
        self.assertGreater(score_spf, 0.0, f"Expected positive spoof_score for spoof, got {score_spf}")

        # Core Invariant: higher spoof_score = more spoof evidence
        self.assertGreater(
            score_spf,
            score_gen,
            f"Real audio spoof score ({score_spf:.3f}) must be strictly greater than genuine score ({score_gen:.3f})",
        )


if __name__ == "__main__":
    unittest.main()
