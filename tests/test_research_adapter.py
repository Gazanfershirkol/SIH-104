"""Unit tests for research.adapter — wraps the EXISTING production AASISTDetector.

Live inference tests are kept small (a couple of real audio files) and are
integration-style; the wrapper contract is asserted without modifying the model.
"""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

import numpy as np

from research.adapter import AASISTAdapter, RPT_MODEL_SHA16, load_mono_16k

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENUINE = PROJECT_ROOT / "audio" / "evaluation" / "genuine" / "real_001.wav"
SYNTH = PROJECT_ROOT / "audio" / "evaluation_v2" / "synthetic" / "ai_hindi_voice_001_en.wav"
MODEL = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"


class TestAdapterContract(unittest.TestCase):
    def setUp(self):
        self.adapter = AASISTAdapter()
        self.adapter.load()

    def test_identity_fields(self):
        self.assertEqual(self.adapter.name, "aasist")
        self.assertTrue(self.adapter.device)
        self.assertEqual(len(self.adapter.version), 16)
        self.assertTrue(self.adapter.model_path.endswith("aasist.onnx"))

    def test_reference_hash(self):
        self.assertEqual(RPT_MODEL_SHA16, "130e536266b7c537")

    def test_predict_schema(self):
        y = load_mono_16k(GENUINE)
        out = self.adapter.predict(y)
        self.assertEqual(set(out) & {"spoof_logit", "bona_fide_logit", "margin", "infer_ms"},
                         {"spoof_logit", "bona_fide_logit", "margin", "infer_ms"})
        self.assertGreaterEqual(out["infer_ms"], 0.0)
        # margin = bona - spoof invariant
        self.assertAlmostEqual(out["margin"],
                               out["bona_fide_logit"] - out["spoof_logit"],
                               places=4)

    def test_predict_file_schema(self):
        out = self.adapter.predict_file(GENUINE)
        self.assertIn("decode_ms", out)
        self.assertIn("path", out)
        self.assertIsNotNone(out["margin"])

    def test_deterministic_predict(self):
        y = load_mono_16k(GENUINE)
        a = self.adapter.predict(y)
        b = self.adapter.predict(y)
        self.assertEqual(a["spoof_logit"], b["spoof_logit"])
        self.assertEqual(a["margin"], b["margin"])

    def test_inference_is_repeatably_finite(self):
        for p in (GENUINE, SYNTH):
            out = self.adapter.predict_file(p)
            self.assertTrue(np.isfinite(out["margin"]))
            self.assertTrue(np.isfinite(out["spoof_logit"]))


class TestLoadAudio(unittest.TestCase):
    def test_load_mono_16k_type(self):
        y = load_mono_16k(GENUINE)
        self.assertEqual(y.dtype, np.float32)
        self.assertEqual(y.ndim, 1)


if __name__ == "__main__":
    unittest.main()