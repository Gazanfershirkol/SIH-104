from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock

import numpy as np
import soundfile as sf

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.streaming_service import (
    StreamSession,
    StreamingService,
    get_streaming_service,
)
from backend.app.services.analysis_service import AnalysisService, get_analysis_service


class TestStreamingServiceUnit(unittest.TestCase):
    """Unit tests isolating StreamingService logic using mock AnalysisService."""

    def setUp(self):
        self.mock_analysis_service = MagicMock(spec=AnalysisService)
        self.mock_analysis_service.analyze_audio.return_value = {
            "filename": None,
            "aasist": {
                "spoof_logit": 3.0,
                "bona_fide_logit": -3.0,
                "margin": -6.0,
                "spoof_risk": 99.75,
            },
            "speaker": {
                "similarity": 0.78,
                "match": True,
            },
            "context_risk": 0.5,
            "risk": {
                "score": 81.0,
                "level": "CRITICAL",
                "reasons": ["AI-generated speech indicators detected"],
                "recommended_action": "Block sensitive action and escalate",
            },
        }
        self.service = StreamingService(analysis_service=self.mock_analysis_service)

    def test_session_creation(self):
        session = self.service.create_session(
            "test-session-1",
            context_risk=0.5,
            is_internal_trusted=True,
        )
        self.assertEqual(session.session_id, "test-session-1")
        self.assertEqual(session.context_risk, 0.5)
        self.assertEqual(len(session.buffer), 0)
        self.assertEqual(session.sequence, 0)
        self.assertFalse(session.is_closed)
        self.assertIs(self.service.get_session("test-session-1"), session)

    def test_duplicate_session_creation_rejected(self):
        self.service.create_session("test-duplicate")
        with self.assertRaises(ValueError):
            self.service.create_session("test-duplicate")

    def test_chunk_accumulation(self):
        session = self.service.create_session("test-accumulate")
        chunk1 = np.ones(1600, dtype=np.float32) * 0.1
        chunk2 = np.ones(1600, dtype=np.float32) * 0.2

        self.service.add_audio_chunk("test-accumulate", chunk1)
        self.assertEqual(len(session.buffer), 1600)
        self.assertEqual(session.total_samples_received, 1600)

        self.service.add_audio_chunk("test-accumulate", chunk2)
        self.assertEqual(len(session.buffer), 3200)
        self.assertEqual(session.total_samples_received, 3200)

    def test_threshold_behavior_no_analysis_before_window_size(self):
        session = self.service.create_session("test-threshold")
        # Add 60,000 samples (< 64,600 samples required for AASIST)
        chunk = np.ones(60000, dtype=np.float32) * 0.05
        self.service.add_audio_chunk("test-threshold", chunk)

        result = self.service.analyze_if_ready("test-threshold")
        self.assertIsNone(result)
        self.assertEqual(session.sequence, 0)
        self.mock_analysis_service.analyze_audio.assert_not_called()

    def test_analysis_triggering_and_overlapping_windows(self):
        session = self.service.create_session(
            "test-trigger",
            context_risk=0.5,
            is_internal_trusted=True,
        )

        # Feed exactly 64,600 samples -> Window 1 ready
        chunk = np.ones(64600, dtype=np.float32) * 0.05
        self.service.add_audio_chunk("test-trigger", chunk)

        result1 = self.service.analyze_if_ready("test-trigger")
        self.assertIsNotNone(result1)
        self.assertEqual(result1["sequence"], 1)
        self.assertEqual(result1["window_start_sample"], 0)
        self.assertEqual(result1["window_end_sample"], 64600)
        self.assertEqual(result1["window_duration"], 4.0375)
        self.assertEqual(result1["aasist"]["spoof_risk"], 99.75)
        self.assertEqual(result1["speaker"]["similarity"], 0.78)
        self.assertEqual(result1["risk"]["level"], "CRITICAL")

        # Rolling buffer should have advanced by STEP_SAMPLES (16,000)
        # Remaining buffer: 64,600 - 16,000 = 48,600 samples
        self.assertEqual(len(session.buffer), 48600)

        # Immediate second call should return None (need 16,000 more samples)
        result_none = self.service.analyze_if_ready("test-trigger")
        self.assertIsNone(result_none)

        # Feed 16,000 more samples -> Buffer reaches 64,600 again -> Window 2 ready
        step_chunk = np.ones(16000, dtype=np.float32) * 0.05
        self.service.add_audio_chunk("test-trigger", step_chunk)

        result2 = self.service.analyze_if_ready("test-trigger")
        self.assertIsNotNone(result2)
        self.assertEqual(result2["sequence"], 2)
        self.assertEqual(result2["window_start_sample"], 16000)
        self.assertEqual(result2["window_end_sample"], 80600)
        self.assertEqual(len(session.buffer), 48600)

    def test_session_isolation(self):
        s1 = self.service.create_session("session-A")
        s2 = self.service.create_session("session-B")

        self.service.add_audio_chunk("session-A", np.ones(10000, dtype=np.float32))
        self.service.add_audio_chunk("session-B", np.ones(3000, dtype=np.float32))

        self.assertEqual(len(s1.buffer), 10000)
        self.assertEqual(len(s2.buffer), 3000)
        self.assertNotEqual(id(s1.buffer), id(s2.buffer))

    def test_session_cleanup(self):
        session = self.service.create_session("session-to-close")
        self.service.add_audio_chunk("session-to-close", np.ones(5000, dtype=np.float32))

        closed = self.service.close_session("session-to-close")
        self.assertTrue(closed)
        self.assertIsNone(self.service.get_session("session-to-close"))
        self.assertTrue(session.is_closed)
        self.assertEqual(len(session.buffer), 0)
        self.assertEqual(len(session.history), 0)

        # Adding chunks to closed session raises error
        with self.assertRaises(RuntimeError):
            session.add_chunk(np.ones(100, dtype=np.float32))

    def test_analysis_service_reuse(self):
        s1 = self.service.create_session("reuse-1")
        s2 = self.service.create_session("reuse-2")
        self.assertIs(s1.analysis_service, self.service.analysis_service)
        self.assertIs(s2.analysis_service, self.service.analysis_service)

    def test_chunk_validation(self):
        # Empty chunk
        with self.assertRaises(ValueError):
            self.service.validate_audio_chunk(np.array([], dtype=np.float32))

        # Non-float audio
        with self.assertRaises(ValueError):
            self.service.validate_audio_chunk(np.array([1, 2, 3], dtype=np.int16))

        # Invalid sample rate
        with self.assertRaises(ValueError):
            self.service.validate_audio_chunk(np.ones(100, dtype=np.float32), sample_rate=44100)

        # Invalid multi-channel shape (stereo)
        with self.assertRaises(ValueError):
            self.service.validate_audio_chunk(np.ones((100, 2), dtype=np.float32))

        # Chunk exceeding maximum size
        with self.assertRaises(ValueError):
            self.service.validate_audio_chunk(np.ones(170000, dtype=np.float32))


class TestStreamingServiceIntegrationRealAudio(unittest.TestCase):
    """Integration test streaming real audio through the real ML pipeline."""

    @classmethod
    def setUpClass(cls):
        cls.service = get_streaming_service()

    def test_real_identity_clone_streaming(self):
        audio_path = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"
        self.assertTrue(audio_path.exists(), f"Audio file not found: {audio_path}")

        # Use AnalysisService.load_audio to get mono 16kHz float32 audio as required by the streaming spec
        audio, sr = AnalysisService.load_audio(audio_path)
        self.assertEqual(sr, 16000)

        session_id = "real-clone-stream-test"
        # Ensure session starts clean
        self.service.close_session(session_id)
        session = self.service.create_session(
            session_id,
            context_risk=0.80,
            is_internal_trusted=True,
        )

        # Stream audio in realistic 100ms chunks (1,600 samples each)
        chunk_size = 1600
        total_chunks = len(audio) // chunk_size

        analysis_results = []
        for i in range(total_chunks):
            chunk = audio[i * chunk_size : (i + 1) * chunk_size]
            self.service.add_audio_chunk(session_id, chunk, sample_rate=16000)

            # Attempt analysis after each chunk
            result = self.service.analyze_if_ready(session_id)
            if result is not None:
                analysis_results.append(result)

        # Clean up session
        self.service.close_session(session_id)

        # Verify analysis occurred
        self.assertGreater(len(analysis_results), 0, "At least one analysis window should have been produced.")

        first_window = analysis_results[0]
        self.assertEqual(first_window["session_id"], session_id)
        self.assertEqual(first_window["sequence"], 1)
        self.assertEqual(first_window["window_start_sample"], 0)
        self.assertEqual(first_window["window_end_sample"], 64600)
        self.assertEqual(first_window["window_duration"], 4.0375)

        # Verify real ML detection metrics on golden clone
        self.assertGreater(first_window["aasist"]["spoof_risk"], 80.0, "Spoof risk should be high")
        self.assertGreaterEqual(first_window["speaker"]["similarity"], 0.68, "Speaker similarity should match")
        self.assertTrue(first_window["speaker"]["match"])
        self.assertEqual(first_window["risk"]["level"], "CRITICAL")
        self.assertGreaterEqual(first_window["risk"]["score"], 80.0)

        print("\n--- Real Audio Streaming Test Passed ---")
        print(f"Total analysis windows produced: {len(analysis_results)}")
        print(f"Window 1: start={first_window['window_start_sample']}, end={first_window['window_end_sample']}")
        print(f"Window 1 Spoof Risk: {first_window['aasist']['spoof_risk']}%")
        print(f"Window 1 Speaker Sim: {first_window['speaker']['similarity']} (Match: {first_window['speaker']['match']})")
        print(f"Window 1 Risk: {first_window['risk']['score']}/100 ({first_window['risk']['level']})")


if __name__ == "__main__":
    unittest.main(verbosity=2)
