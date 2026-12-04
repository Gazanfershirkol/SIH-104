import json
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app


class TestBackendAnalyze(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Using context manager triggers FastAPI lifespan, initializing models once
        cls.client_context = TestClient(app)
        cls.client = cls.client_context.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client_context.__exit__(None, None, None)

    def test_health_check(self):
        response = self.client.get("/health")
        self.assertEqual(response.status_code, 200)
        data = response.json()
        self.assertEqual(data.get("status"), "healthy")
        self.assertEqual(data.get("service"), "veylix-api")

    def test_identity_clone_attack(self):
        """
        Test golden identity-preserving clone attack sample:
        audio/identity_clone_eval/identity_clone_02.wav
        Expected: high AASIST spoof risk, trusted speaker similarity match, CRITICAL risk.
        """
        audio_path = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"
        self.assertTrue(audio_path.exists(), f"Audio sample not found at: {audio_path}")

        with patch.dict(os.environ, {"VEYLIX_INTERNAL_CONTEXT_KEY": "test-internal-context-key"}):
            with open(audio_path, "rb") as f:
                response = self.client.post(
                    "/analyze",
                    files={"file": ("identity_clone_02.wav", f, "audio/wav")},
                    data={"context_risk": "0.80"},
                    headers={"X-Internal-Context-Key": "test-internal-context-key"},
                )

        self.assertEqual(response.status_code, 200, f"Response: {response.text}")
        data = response.json()

        # Top-level structure verification
        self.assertEqual(data["filename"], "identity_clone_02.wav")
        self.assertIn("aasist", data)
        self.assertIn("speaker", data)
        self.assertIn("risk", data)
        self.assertEqual(data["context_risk"], 0.8)

        # AASIST verification: real values, high spoof risk
        aasist = data["aasist"]
        self.assertIsInstance(aasist["spoof_logit"], float)
        self.assertIsInstance(aasist["bona_fide_logit"], float)
        self.assertIsInstance(aasist["margin"], float)
        self.assertIsInstance(aasist["spoof_risk"], float)
        self.assertGreater(aasist["spoof_risk"], 80.0, "Spoof risk should be high for clone")

        # Speaker verification: matches trusted speaker (~0.7582 >= 0.68)
        speaker = data["speaker"]
        self.assertIsInstance(speaker["similarity"], float)
        self.assertIsInstance(speaker["match"], bool)
        self.assertGreaterEqual(speaker["similarity"], 0.68)
        self.assertTrue(speaker["match"])

        # Final decision: critical risk level due to synthetic match with trusted identity
        risk = data["risk"]
        self.assertIsInstance(risk["score"], float)
        self.assertGreaterEqual(risk["score"], 80.0)
        self.assertEqual(risk["level"], "CRITICAL")
        self.assertEqual(risk["recommended_action"], "Block sensitive action and escalate")
        self.assertGreater(len(risk["reasons"]), 0)

        print("\n--- Identity Clone Test Passed ---")
        print(f"File: {data['filename']}")
        print(f"Spoof Risk: {aasist['spoof_risk']}%")
        print(f"Speaker Similarity: {speaker['similarity']} (Match: {speaker['match']})")
        print(f"Risk Score: {risk['score']}/100, Level: {risk['level']}")
        print(f"Action: {risk['recommended_action']}")

    def test_genuine_dev_speaker(self):
        """
        Test genuine trusted speaker sample:
        audio/genuine_dev/genuine_dev_01.wav
        Expected: low AASIST spoof risk, high speaker similarity (~0.92), LOW risk.
        """
        audio_path = PROJECT_ROOT / "audio" / "genuine_dev" / "genuine_dev_01.wav"
        self.assertTrue(audio_path.exists(), f"Audio sample not found at: {audio_path}")

        with open(audio_path, "rb") as f:
            response = self.client.post(
                "/analyze",
                files={"file": ("genuine_dev_01.wav", f, "audio/wav")},
                data={"context_risk": "0.10"},
            )

        self.assertEqual(response.status_code, 200, f"Response: {response.text}")
        data = response.json()

        # Top-level checks
        self.assertEqual(data["filename"], "genuine_dev_01.wav")
        aasist = data["aasist"]
        speaker = data["speaker"]
        risk = data["risk"]

        # Genuine speaker should have high similarity and low spoof risk
        self.assertGreater(speaker["similarity"], 0.85)
        self.assertTrue(speaker["match"])
        self.assertLess(aasist["spoof_risk"], 25.0)

        # Risk level should be LOW
        self.assertEqual(risk["level"], "LOW")
        self.assertLessEqual(risk["score"], 30.0)
        self.assertEqual(risk["recommended_action"], "Continue normally")

        print("\n--- Genuine Speaker Test Passed ---")
        print(f"File: {data['filename']}")
        print(f"Spoof Risk: {aasist['spoof_risk']}%")
        print(f"Speaker Similarity: {speaker['similarity']} (Match: {speaker['match']})")
        print(f"Risk Score: {risk['score']}/100, Level: {risk['level']}")
        print(f"Action: {risk['recommended_action']}")

    def test_empty_file_upload(self):
        """Empty uploads should be rejected with HTTP 400."""
        response = self.client.post(
            "/analyze",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn("empty", data.get("detail", "").lower())

    def test_invalid_audio_content(self):
        """Corrupted/non-audio files should return HTTP 400 without crashing."""
        response = self.client.post(
            "/analyze",
            files={"file": ("bad_audio.wav", b"This is plain text, not a valid audio waveform!", "audio/wav")},
        )
        self.assertEqual(response.status_code, 400)
        data = response.json()
        self.assertIn("invalid", data.get("detail", "").lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
