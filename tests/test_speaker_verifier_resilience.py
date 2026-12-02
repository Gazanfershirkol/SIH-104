"""
Targeted tests for P1 Runtime Resilience Hardening: Speaker Verification.

Verifies:
1. Normal speaker verification
2. Missing reference recordings
3. Missing model weights
4. Model load failure
5. Inference failure
6. AASIST still returns a decision when speaker verification fails
7. No automatic network download attempt
8. Response schema remains compatible
9. MATCH != SAFE still holds
10. INSUFFICIENT EVIDENCE remains valid
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.schemas.analysis import AnalysisResponse, ContextEvidence, ContextSource
from backend.app.services.aasist_detector import AASISTDetector
from backend.app.services.analysis_service import AnalysisService
from backend.app.services.speaker_verifier import SpeakerVerifier
from backend.app.services.temporal_engine import TemporalEngine
from backend.app.services.veylix_risk_engine import VeylixRiskEngine


class TestSpeakerVerifierResilience(unittest.TestCase):
    """Test suite verifying safe degradation and network isolation of SpeakerVerifier."""

    @classmethod
    def setUpClass(cls):
        # 4-second 16kHz float32 synthetic test tone
        cls.sample_rate = 16000
        t = np.linspace(0, 4.0, int(cls.sample_rate * 4.0), endpoint=False, dtype=np.float32)
        cls.test_audio = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    def test_01_normal_speaker_verification(self):
        """1. Normal speaker verification produces valid evidence when available."""
        profile_dir = PROJECT_ROOT / "audio" / "genuine_dev"
        if not profile_dir.exists() or not list(profile_dir.glob("*.wav")):
            self.skipTest("Normal profile dir audio/genuine_dev not populated on this host")

        verifier = SpeakerVerifier(profile_dir=profile_dir, device="cpu")
        self.assertTrue(verifier.available)
        self.assertEqual(verifier.status, "available")

        result = verifier.analyze_audio(self.test_audio)
        self.assertIn("similarity", result)
        self.assertIn("match", result)
        self.assertIn("available", result)
        self.assertIn("status", result)
        self.assertTrue(result["available"])
        self.assertEqual(result["status"], "available")
        self.assertIsInstance(result["similarity"], float)
        self.assertIsInstance(result["match"], bool)

    def test_02_missing_reference_recordings(self):
        """2. Missing reference recordings degrades safely to UNVERIFIED without crashing."""
        non_existent_dir = PROJECT_ROOT / "audio" / "non_existent_profile_dir_xyz"
        verifier = SpeakerVerifier(profile_dir=non_existent_dir, device="cpu")

        # Must NOT raise RuntimeError, must set UNVERIFIED
        self.assertFalse(verifier.available)
        self.assertEqual(verifier.status, "unverified")

        result = verifier.analyze_audio(self.test_audio)
        self.assertFalse(result["available"])
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["similarity"], 0.0)
        self.assertFalse(result["match"])

    def test_03_missing_model_weights(self):
        """3. Missing model weights degrades safely to UNAVAILABLE without crashing."""
        non_existent_weights = PROJECT_ROOT / "models" / "non_existent_weights.pt"
        verifier = SpeakerVerifier(weights_path=non_existent_weights, device="cpu")

        self.assertFalse(verifier.available)
        self.assertEqual(verifier.status, "unavailable")

        result = verifier.analyze_audio(self.test_audio)
        self.assertFalse(result["available"])
        self.assertEqual(result["status"], "unavailable")
        self.assertEqual(result["similarity"], 0.0)
        self.assertFalse(result["match"])

    def test_04_model_load_failure(self):
        """4. Model load failure degrades safely without crashing startup."""
        with patch("backend.app.services.speaker_verifier.VoiceEncoder", side_effect=RuntimeError("CUDA OOM")):
            verifier = SpeakerVerifier(device="cuda")
            self.assertFalse(verifier.available)
            self.assertEqual(verifier.status, "unavailable")

            result = verifier.analyze_audio(self.test_audio)
            self.assertFalse(result["available"])
            self.assertEqual(result["similarity"], 0.0)
            self.assertFalse(result["match"])

    def test_05_inference_failure(self):
        """5. Inference error during analyze_audio degrades to UNVERIFIED without crashing."""
        # Create an available verifier or mock its encoder to throw on analyze
        verifier = SpeakerVerifier(profile_dir=None)
        verifier.available = True
        verifier.encoder = MagicMock()
        verifier.encoder.embed_utterance.side_effect = RuntimeError("Inference tensor shape error")
        verifier.profile = np.ones((256,), dtype=np.float32)

        result = verifier.analyze_audio(self.test_audio)
        self.assertFalse(result["available"])
        self.assertEqual(result["status"], "unverified")
        self.assertEqual(result["similarity"], 0.0)
        self.assertFalse(result["match"])

    def test_06_aasist_analysis_continues_when_speaker_fails(self):
        """6. AASIST analysis must continue when speaker verification fails or is unverified."""
        # Construct verifier with missing profile so it is unverified
        unverified_speaker = SpeakerVerifier(profile_dir=None)
        self.assertFalse(unverified_speaker.available)

        service = AnalysisService(speaker_verifier=unverified_speaker)
        result = service.analyze_audio(self.test_audio)

        # AASIST block must be fully present and valid
        self.assertIn("aasist", result)
        self.assertIn("spoof_logit", result["aasist"])
        self.assertIn("bona_fide_logit", result["aasist"])
        self.assertIn("margin", result["aasist"])
        self.assertIn("spoof_risk", result["aasist"])
        self.assertIsInstance(result["aasist"]["spoof_risk"], float)

        # Risk decision must be produced
        self.assertIn("risk", result)
        self.assertIn("score", result["risk"])
        self.assertIn("level", result["risk"])
        self.assertIn("reasons", result["risk"])

        # Speaker block must be gracefully unverified
        self.assertIn("speaker", result)
        self.assertEqual(result["speaker"]["similarity"], 0.0)
        self.assertFalse(result["speaker"]["match"])
        self.assertFalse(result["speaker"]["available"])
        self.assertEqual(result["speaker"]["status"], "unverified")

    def test_07_no_automatic_network_download_attempt(self):
        """7. Missing weights must never trigger automatic internet/model download."""
        missing_weights = PROJECT_ROOT / "models" / "absent_model_weights.pt"

        with patch("urllib.request.urlopen") as mock_url, \
             patch("torch.hub.download_url_to_file") as mock_hub:
            verifier = SpeakerVerifier(weights_path=missing_weights)
            mock_url.assert_not_called()
            mock_hub.assert_not_called()
            self.assertFalse(verifier.available)
            self.assertEqual(verifier.status, "unavailable")

    def test_08_response_schema_compatibility(self):
        """8. Response structure must validate against AnalysisResponse schema."""
        unverified_speaker = SpeakerVerifier(profile_dir=None)
        service = AnalysisService(speaker_verifier=unverified_speaker)
        raw_result = service.analyze_audio(self.test_audio, filename="test_resilience.wav")

        # Must parse cleanly into Pydantic schema
        validated = AnalysisResponse.model_validate(raw_result)
        self.assertEqual(validated.filename, "test_resilience.wav")
        self.assertEqual(validated.speaker.similarity, 0.0)
        self.assertFalse(validated.speaker.match)
        self.assertFalse(validated.speaker.available)
        self.assertEqual(validated.speaker.status, "unverified")

    def test_09_match_not_equal_safe_holds(self):
        """9. MATCH != SAFE invariant holds: speaker match never overrides spoof evidence."""
        engine = VeylixRiskEngine()

        # High spoof risk (85%) with trusted speaker match (0.90 similarity)
        result = engine.analyze(
            aasist_risk=85.0,
            speaker_similarity=0.90,
            context_risk=0.5,
        )

        # Must NOT be LOW; must flag voice clone indicators
        self.assertIn(result.risk_level, ("HIGH", "CRITICAL"))
        self.assertTrue(
            any("Voice matches trusted speaker but shows synthetic-speech" in r for r in result.reasons)
            or any("AI-generated" in r for r in result.reasons)
        )

        # UNVERIFIED speaker (0.0 similarity) must NOT be treated as MATCH or AUTHENTIC
        unverified_result = engine.analyze(
            aasist_risk=20.0,
            speaker_similarity=0.0,
            context_risk=0.0,
        )
        self.assertNotEqual(unverified_result.speaker_match, 1.0)
        self.assertFalse(unverified_result.speaker_match >= 0.68)

    def test_10_insufficient_evidence_remains_valid(self):
        """10. Temporal engine maintains valid state tracking with unverified speaker."""
        temporal_engine = TemporalEngine(max_history=10, min_windows_for_confidence=3)

        # Window 1: early window with unverified speaker
        ev1 = temporal_engine.process_window(
            sequence=1,
            spoof_score=1.5,
            detector_status="OK",
            evidence_quality=1.0,
            speaker_match=False,
            speaker_similarity=0.0,
        )

        # Early window count < min_windows (3) yields INSUFFICIENT_EVIDENCE
        self.assertEqual(ev1.state, "INSUFFICIENT_EVIDENCE")
        self.assertEqual(ev1.window_count, 1)

        # Feed enough windows to transition to established state
        for seq in range(2, 6):
            ev = temporal_engine.process_window(
                sequence=seq,
                spoof_score=1.5,
                detector_status="OK",
                evidence_quality=1.0,
                speaker_match=False,
                speaker_similarity=0.0,
            )

        self.assertEqual(ev.state, "OK")
        self.assertEqual(ev.window_count, 5)
        self.assertEqual(ev.valid_window_count, 5)


if __name__ == "__main__":
    unittest.main()
