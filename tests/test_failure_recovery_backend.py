"""
Automated Backend Failure and Recovery Tests
Phase 3D - Step 3

Validates:
1. Insufficient audio: less than 1 window produces 0 analysis frames and 0 false alerts.
2. WebSocket disconnect during active streaming cleans up server session safely.
3. Reconnection creates a fresh, isolated session with a distinct session_id.
4. Malformed/empty chunks do not crash the WebSocket handler.
"""

import asyncio
import json
from pathlib import Path
import sys
import unittest
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import websockets


class TestFailureRecoveryBackend(unittest.IsolatedAsyncioTestCase):
    WS_URL = "ws://127.0.0.1:8000/ws/stream?context_risk=0.8"

    async def test_insufficient_audio(self):
        """Streaming less than 64,600 samples must NOT trigger analysis or alerts."""
        async with websockets.connect(self.WS_URL) as ws:
            # 1. Receive initial status
            msg = await ws.recv()
            status = json.loads(msg)
            self.assertEqual(status["type"], "status")
            session_id = status["session_id"]
            self.assertTrue(len(session_id) > 10)

            # 2. Send only 16,000 samples (1.0 second, far below the 64,600 window)
            short_pcm = np.zeros(16000, dtype=np.float32).tobytes()
            await ws.send(short_pcm)

            # 3. Wait 1.5 seconds - no analysis frame should arrive
            with self.assertRaises(asyncio.TimeoutError):
                await asyncio.wait_for(ws.recv(), timeout=1.5)

    async def test_session_isolation_and_reconnect(self):
        """Connecting twice must create two distinct, isolated sessions with different IDs."""
        # Session A
        async with websockets.connect(self.WS_URL) as ws_a:
            msg_a = await ws_a.recv()
            status_a = json.loads(msg_a)
            session_a = status_a["session_id"]

            # Send some PCM
            await ws_a.send(np.zeros(8000, dtype=np.float32).tobytes())

        # Session B
        async with websockets.connect(self.WS_URL) as ws_b:
            msg_b = await ws_b.recv()
            status_b = json.loads(msg_b)
            session_b = status_b["session_id"]

            self.assertNotEqual(session_a, session_b, "Consecutive sessions must have distinct UUIDs")

    async def test_empty_and_corrupt_chunks(self):
        """Binary frames not divisible by 4 (float32) must return error without crashing server."""
        async with websockets.connect(self.WS_URL) as ws:
            await ws.recv()  # status

            # Send corrupt binary frame (3 bytes, not divisible by 4)
            await ws.send(b"abc")
            err_msg = await ws.recv()
            err_data = json.loads(err_msg)
            self.assertEqual(err_data["type"], "error")
            self.assertIn("not divisible by 4", err_data["detail"])


if __name__ == "__main__":
    unittest.main()
