"""
Unit tests for ProsodyAnalyzer service.
Phase 3D - Step 2
"""

import json
from pathlib import Path
import sys
import unittest
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.prosody_analyzer import ProsodyAnalyzer


class TestProsodyAnalyzer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.analyzer = ProsodyAnalyzer()
        cls.genuine_dir = PROJECT_ROOT / "audio" / "genuine_dev"
        cls.clone_path = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"

    def _assert_valid_schema(self, res: dict):
        """Verify that the result dictionary matches the expected schema and contains no NaN/Inf."""
        # Top-level keys
        self.assertIn("prosody_anomaly_score", res)
        self.assertIn("pitch", res)
        self.assertIn("energy", res)
        self.assertIn("pauses", res)
        self.assertIn("speech_rate_proxy", res)
        self.assertIn("estimated_speech_events", res)
        self.assertIn("notes", res)

        # Score range
        self.assertIsInstance(res["prosody_anomaly_score"], (int, float))
        self.assertGreaterEqual(res["prosody_anomaly_score"], 0.0)
        self.assertLessEqual(res["prosody_anomaly_score"], 100.0)
        self.assertFalse(np.isnan(res["prosody_anomaly_score"]))

        # Pitch schema
        pitch = res["pitch"]
        for k in ["voiced_frames", "mean_hz", "median_hz", "std_hz", "min_hz", "max_hz", "range_hz", "cv"]:
            self.assertIn(k, pitch)
            self.assertFalse(np.isnan(pitch[k]), f"NaN found in pitch[{k}]")
            self.assertFalse(np.isinf(pitch[k]), f"Inf found in pitch[{k}]")

        # Energy schema
        energy = res["energy"]
        for k in ["mean_db", "median_db", "std_db", "min_db", "max_db", "dynamic_range_db"]:
            self.assertIn(k, energy)
            self.assertFalse(np.isnan(energy[k]), f"NaN found in energy[{k}]")
            self.assertFalse(np.isinf(energy[k]), f"Inf found in energy[{k}]")

        # Pauses schema
        pauses = res["pauses"]
        for k in ["total_duration_sec", "voiced_duration_sec", "pause_duration_sec", "pause_ratio", "pause_count", "median_pause_seconds", "max_pause_seconds"]:
            self.assertIn(k, pauses)
            self.assertFalse(np.isnan(pauses[k]), f"NaN found in pauses[{k}]")
            self.assertFalse(np.isinf(pauses[k]), f"Inf found in pauses[{k}]")
        self.assertGreaterEqual(pauses["pause_ratio"], 0.0)
        self.assertLessEqual(pauses["pause_ratio"], 1.0)

        # Speech rate proxy
        self.assertIsInstance(res["speech_rate_proxy"], (int, float))
        self.assertFalse(np.isnan(res["speech_rate_proxy"]))

        # Check JSON serializability
        try:
            json_str = json.dumps(res)
            self.assertIsInstance(json_str, str)
        except Exception as e:
            self.fail(f"Result dictionary is not JSON serializable: {e}")

    def test_genuine_dev_01(self):
        path = self.genuine_dir / "genuine_dev_01.wav"
        self.assertTrue(path.exists())
        res = self.analyzer.analyze_file(path)
        self._assert_valid_schema(res)
        self.assertGreater(res["pitch"]["voiced_frames"], 20)
        self.assertGreater(res["pitch"]["mean_hz"], 80.0)

    def test_genuine_dev_02(self):
        path = self.genuine_dir / "genuine_dev_02.wav"
        self.assertTrue(path.exists())
        res = self.analyzer.analyze_file(path)
        self._assert_valid_schema(res)
        self.assertGreater(res["pitch"]["voiced_frames"], 20)

    def test_genuine_dev_03(self):
        path = self.genuine_dir / "genuine_dev_03.wav"
        self.assertTrue(path.exists())
        res = self.analyzer.analyze_file(path)
        self._assert_valid_schema(res)

    def test_genuine_dev_04(self):
        path = self.genuine_dir / "genuine_dev_04.wav"
        self.assertTrue(path.exists())
        res = self.analyzer.analyze_file(path)
        self._assert_valid_schema(res)

    def test_genuine_dev_05(self):
        path = self.genuine_dir / "genuine_dev_05.wav"
        self.assertTrue(path.exists())
        res = self.analyzer.analyze_file(path)
        self._assert_valid_schema(res)

    def test_identity_clone_02(self):
        self.assertTrue(self.clone_path.exists())
        res = self.analyzer.analyze_file(self.clone_path)
        self._assert_valid_schema(res)
        self.assertGreater(res["pitch"]["voiced_frames"], 20)

    def test_silence(self):
        """Audio containing pure zeros should return valid schema without crashing."""
        sr = 16000
        silent_audio = np.zeros(sr * 2, dtype=np.float32)  # 2s of silence
        res = self.analyzer.analyze_audio(silent_audio, sample_rate=sr)
        self._assert_valid_schema(res)
        self.assertEqual(res["pitch"]["voiced_frames"], 0)
        self.assertEqual(res["pauses"]["pause_ratio"], 1.0)

    def test_short_audio(self):
        """Extremely short audio (< 150ms) should be handled safely."""
        short_audio = np.random.uniform(-0.1, 0.1, size=500).astype(np.float32)  # ~31ms
        res = self.analyzer.analyze_audio(short_audio, sample_rate=16000)
        self._assert_valid_schema(res)

    def test_deterministic_output(self):
        """Repeated analysis on identical input should produce deterministic numbers."""
        path = self.genuine_dir / "genuine_dev_01.wav"
        res1 = self.analyzer.analyze_file(path)
        res2 = self.analyzer.analyze_file(path)
        self.assertEqual(res1["prosody_anomaly_score"], res2["prosody_anomaly_score"])
        self.assertEqual(res1["pitch"]["mean_hz"], res2["pitch"]["mean_hz"])
        self.assertEqual(res1["energy"]["mean_db"], res2["energy"]["mean_db"])
        self.assertEqual(res1["pauses"]["pause_ratio"], res2["pauses"]["pause_ratio"])
        self.assertEqual(res1["speech_rate_proxy"], res2["speech_rate_proxy"])

    def test_baseline_builder(self):
        """Verify baseline building from genuine recordings."""
        files = sorted(self.genuine_dir.glob("*.wav"))[:5]
        baseline = self.analyzer.build_baseline(files)
        self.assertIn("f0_std_mean", baseline)
        self.assertIn("f0_cv_mean", baseline)
        self.assertIn("energy_std_mean", baseline)
        self.assertIn("rate_mean", baseline)
        self.assertEqual(baseline["count"], 5)

        # Analyze with baseline
        res = self.analyzer.analyze_file(files[0])
        self._assert_valid_schema(res)


if __name__ == "__main__":
    unittest.main()
