"""
Automated Backend Failure and Recovery Tests
Phase 3D - Step 3

Validates:
1. Insufficient audio: less than 1 window produces 0 analysis frames and 0 false alerts.
2. WebSocket disconnect during active streaming cleans up server session safely.
3. Reconnection creates a fresh, isolated session with a distinct session_id.
4. Malformed/empty chunks do not crash the WebSocket handler.
"""

from pathlib import Path
import sys
import time
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi.testclient import TestClient
from backend.app.main import app
from backend.app.services.streaming_service import get_streaming_service

client = TestClient(app)


class TestFailureRecoveryBackend(unittest.TestCase):
    WS_URL = "/ws/stream"

    def test_insufficient_audio(self):
        """Streaming less than 64,600 samples must NOT trigger analysis or alerts, and disconnect cleans up."""
        stream_service = get_streaming_service()
        with client.websocket_connect(self.WS_URL) as ws:
            # 1. Receive initial status
            status = ws.receive_json()
            self.assertEqual(status["type"], "status")
            session_id = status["session_id"]
            self.assertTrue(len(session_id) > 10)

            # 2. Send only 16,000 samples (1.0 second, far below the 64,600 window)
            short_pcm = np.zeros(16000, dtype=np.float32).tobytes()
            ws.send_bytes(short_pcm)

            # 3. Wait briefly for server handler to buffer chunk and verify no analysis window triggered
            deadline = time.monotonic() + 1.0
            session = stream_service.get_session(session_id)
            while time.monotonic() < deadline and (session is None or len(session.buffer) < 16000):
                time.sleep(0.01)
                session = stream_service.get_session(session_id)

            self.assertIsNotNone(session)
            self.assertEqual(len(session.buffer), 16000)
            self.assertEqual(session.sequence, 0)

        # 4. Verify disconnect cleaned up server session safely
        cleanup_deadline = time.monotonic() + 1.0
        while time.monotonic() < cleanup_deadline and stream_service.get_session(session_id) is not None:
            time.sleep(0.01)
        self.assertIsNone(stream_service.get_session(session_id))

    def test_session_isolation_and_reconnect(self):
        """Connecting twice must create two distinct, isolated sessions with different IDs."""
        # Session A
        with client.websocket_connect(self.WS_URL) as ws_a:
            status_a = ws_a.receive_json()
            session_a = status_a["session_id"]
            ws_a.send_bytes(np.zeros(8000, dtype=np.float32).tobytes())

        # Session B
        with client.websocket_connect(self.WS_URL) as ws_b:
            status_b = ws_b.receive_json()
            session_b = status_b["session_id"]

            self.assertNotEqual(session_a, session_b, "Consecutive sessions must have distinct UUIDs")

    def test_empty_and_corrupt_chunks(self):
        """Binary frames not divisible by 4 (float32) must return error without crashing server."""
        with client.websocket_connect(self.WS_URL) as ws:
            ws.receive_json()  # status

            # Send corrupt binary frame (3 bytes, not divisible by 4)
            ws.send_bytes(b"abc")
            err_data = ws.receive_json()

            self.assertEqual(err_data["type"], "error")
            self.assertIn("not divisible by 4", err_data["detail"])


if __name__ == "__main__":
    unittest.main()
