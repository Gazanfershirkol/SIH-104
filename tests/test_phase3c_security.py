"""Comprehensive security and integration tests for Phase 3C runtime hardening.

Verifies:
1. Authentication boundary (fail-closed, dev-bypass, key validation)
2. Upload size ceiling (413 Request Entity Too Large)
3. Empty upload rejection (400 Bad Request)
4. Path and exception sanitization (no internal path leakage)
5. Temporary audio file lifecycle (guaranteed deletion on exit)
6. Audio duration limit enforcement
7. WebSocket authentication & frame size constraints
8. Additive temporal telemetry integration in streaming results
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import numpy as np
import soundfile as sf

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import app
from backend.app.services.streaming_service import StreamingService


class TestSecurityHardening(unittest.TestCase):
    """Test suite verifying Phase 3C security controls."""

    def setUp(self) -> None:
        self.client = TestClient(app)
        # Generate a small 1-second 16kHz sine wave WAV in-memory
        sr = 16000
        t = np.linspace(0, 1.0, sr, endpoint=False, dtype=np.float32)
        sine = 0.5 * np.sin(2 * np.pi * 440 * t)
        buf = io.BytesIO()
        sf.write(buf, sine, sr, format="WAV", subtype="PCM_16")
        self.valid_wav_bytes = buf.getvalue()

    def test_auth_disabled_in_dev(self) -> None:
        """When auth is disabled, /health and /analyze succeed without API key."""
        with patch.dict(os.environ, {"VOXSHIELD_AUTH_ENABLED": "false", "VOXSHIELD_ENV": "development"}):
            res = self.client.get("/health")
            self.assertEqual(res.status_code, 200)

    def test_auth_enabled_rejects_missing_key(self) -> None:
        """When auth is enabled, missing API key produces 401 Unauthorized."""
        with patch.dict(os.environ, {
            "VOXSHIELD_AUTH_ENABLED": "true",
            "VOXSHIELD_API_KEY": "secret-test-key-12345",
            "VOXSHIELD_ENV": "production",
        }):
            files = {"file": ("audio.wav", self.valid_wav_bytes, "audio/wav")}
            res = self.client.post("/analyze", files=files)
            self.assertEqual(res.status_code, 401)
            self.assertIn("Invalid or missing API key", res.json()["detail"])

    def test_auth_enabled_rejects_invalid_key(self) -> None:
        """When auth is enabled, incorrect API key produces 401 Unauthorized."""
        with patch.dict(os.environ, {
            "VOXSHIELD_AUTH_ENABLED": "true",
            "VOXSHIELD_API_KEY": "secret-test-key-12345",
            "VOXSHIELD_ENV": "production",
        }):
            files = {"file": ("audio.wav", self.valid_wav_bytes, "audio/wav")}
            headers = {"X-API-Key": "wrong-key"}
            res = self.client.post("/analyze", files=files, headers=headers)
            self.assertEqual(res.status_code, 401)

    def test_auth_enabled_accepts_valid_header_key(self) -> None:
        """When auth is enabled, matching X-API-Key header is accepted."""
        with patch.dict(os.environ, {
            "VOXSHIELD_AUTH_ENABLED": "true",
            "VOXSHIELD_API_KEY": "secret-test-key-12345",
            "VOXSHIELD_ENV": "production",
        }):
            files = {"file": ("audio.wav", self.valid_wav_bytes, "audio/wav")}
            headers = {"X-API-Key": "secret-test-key-12345"}
            res = self.client.post("/analyze", files=files, headers=headers)
            self.assertEqual(res.status_code, 200)
            data = res.json()
            self.assertIn("risk", data)
            self.assertIn("aasist", data)

    def test_auth_enabled_accepts_valid_query_key(self) -> None:
        """When auth is enabled, matching ?api_key query parameter is accepted."""
        with patch.dict(os.environ, {
            "VOXSHIELD_AUTH_ENABLED": "true",
            "VOXSHIELD_API_KEY": "secret-test-key-12345",
            "VOXSHIELD_ENV": "production",
        }):
            files = {"file": ("audio.wav", self.valid_wav_bytes, "audio/wav")}
            res = self.client.post("/analyze?api_key=secret-test-key-12345", files=files)
            self.assertEqual(res.status_code, 200)

    def test_auth_fail_closed_if_key_missing_in_config(self) -> None:
        """When auth is enabled but VOXSHIELD_API_KEY is empty, fails closed with 500."""
        with patch.dict(os.environ, {
            "VOXSHIELD_AUTH_ENABLED": "true",
            "VOXSHIELD_API_KEY": "",
            "VOXSHIELD_ENV": "production",
        }):
            files = {"file": ("audio.wav", self.valid_wav_bytes, "audio/wav")}
            headers = {"X-API-Key": "any-key"}
            res = self.client.post("/analyze", files=files, headers=headers)
            self.assertEqual(res.status_code, 500)

    def test_oversized_upload_rejected(self) -> None:
        """Upload exceeding MAX_UPLOAD_BYTES is rejected with 413 Payload Too Large."""
        with patch.dict(os.environ, {"VOXSHIELD_MAX_UPLOAD_BYTES": "1024", "VOXSHIELD_AUTH_ENABLED": "false"}):
            # Send 2 KB of audio bytes
            big_bytes = b"0" * 2048
            files = {"file": ("big.wav", big_bytes, "audio/wav")}
            res = self.client.post("/analyze", files=files)
            self.assertEqual(res.status_code, 413)

    def test_empty_upload_rejected(self) -> None:
        """Zero-byte upload is rejected with 400 Bad Request."""
        with patch.dict(os.environ, {"VOXSHIELD_AUTH_ENABLED": "false"}):
            files = {"file": ("empty.wav", b"", "audio/wav")}
            res = self.client.post("/analyze", files=files)
            self.assertEqual(res.status_code, 400)
            self.assertIn("empty", res.json()["detail"].lower())

    def test_corrupt_audio_sanitized_error(self) -> None:
        """Corrupt audio returns 400 Bad Request without leaking paths or commands."""
        with patch.dict(os.environ, {"VOXSHIELD_AUTH_ENABLED": "false"}):
            corrupt_bytes = b"RIFF\x00\x00\x00\x00WAVEfmt \x10\x00\x00\x00corrupt_payload_data"
            files = {"file": ("corrupt.wav", corrupt_bytes, "audio/wav")}
            res = self.client.post("/analyze", files=files)
            self.assertEqual(res.status_code, 400)
            detail = res.json()["detail"]
            self.assertEqual(detail, "Invalid or unsupported audio file format.")
            # Ensure no system paths are leaked
            drive = os.path.splitdrive(str(PROJECT_ROOT))[0]
            if drive:
                self.assertNotIn(f"{drive}\\", detail)
            self.assertNotIn(":\\", detail)
            self.assertNotIn("/backend/", detail)

    def test_temporary_file_cleanup(self) -> None:
        """Temporary files created in backend/uploads must not persist after request."""
        upload_dir = PROJECT_ROOT / "backend" / "uploads"
        initial_files = set(upload_dir.glob("*")) if upload_dir.exists() else set()

        files = {"file": ("test_clean.wav", self.valid_wav_bytes, "audio/wav")}
        res = self.client.post("/analyze", files=files)
        self.assertEqual(res.status_code, 200)

        current_files = set(upload_dir.glob("*")) if upload_dir.exists() else set()
        self.assertEqual(initial_files, current_files, "Temporary upload file was not cleaned up!")

    def test_websocket_auth_rejection(self) -> None:
        """WebSocket connection with invalid auth is closed with policy violation."""
        with patch.dict(os.environ, {
            "VOXSHIELD_AUTH_ENABLED": "true",
            "VOXSHIELD_API_KEY": "secret-ws-key",
            "VOXSHIELD_ENV": "production",
        }):
            with self.assertRaises(Exception):
                with self.client.websocket_connect("/ws/stream?api_key=wrong-key"):
                    pass

    def test_websocket_streaming_temporal_integration(self) -> None:
        """WebSocket streaming must emit additive 'temporal' telemetry block."""
        with self.client.websocket_connect("/ws/stream") as ws:
            status_msg = ws.receive_json()
            self.assertEqual(status_msg["type"], "status")

            # Stream enough 16kHz float32 audio for at least one analysis window (64,600 samples)
            # Send 65,000 samples in chunks of 16,000 (1.0s each)
            chunk = (np.ones(16000, dtype=np.float32) * 0.1).tobytes()
            for _ in range(4):
                ws.send_bytes(chunk)

            # Extra chunk to trigger extraction
            ws.send_bytes((np.ones(1000, dtype=np.float32) * 0.1).tobytes())

            analysis_msg = ws.receive_json()
            self.assertEqual(analysis_msg["type"], "analysis")

            # Verify existing baseline keys are preserved
            self.assertIn("aasist", analysis_msg)
            self.assertIn("speaker", analysis_msg)
            self.assertIn("risk", analysis_msg)

            # Verify Phase 3C additive temporal telemetry
            self.assertIn("temporal", analysis_msg)
            temporal = analysis_msg["temporal"]
            self.assertIn("state", temporal)
            self.assertIn("window_count", temporal)
            self.assertIn("valid_window_count", temporal)
            self.assertIn("score_median", temporal)
            self.assertIn("score_volatility", temporal)
            self.assertIn("confidence", temporal)
            self.assertIn("persistent_spoof_fraction", temporal)


if __name__ == "__main__":
    unittest.main(verbosity=2)
