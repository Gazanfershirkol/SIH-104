"""Security Remediation Sprint 1 Tests:
- Phase 1: Fail-closed trust boundaries & distinct internal integration credential
- Phase 2: REST /analyze shared concurrency semaphore & non-blocking to_thread execution
- Phase 3: REST & WebSocket NaN/Inf/bounds input validation
- Phase 4: WebSocket active session cap & dedicated Origin header validation
"""

from __future__ import annotations

import asyncio
import io
import os
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

import httpx
import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.main import app, get_service, get_stream_service
from backend.app.schemas.analysis import ContextEvidence, ContextSource
from backend.app.services.analysis_service import AnalysisService
from backend.app.services.streaming_service import (
    SessionLimitExceededError,
    StreamSession,
    StreamingService,
)
from backend.app.services.veylix_risk_engine import VeylixRiskEngine


def _make_wav_bytes(duration_s: float = 0.5, sr: int = 16000) -> bytes:
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float32)
    wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * t)
    buf = io.BytesIO()
    sf.write(buf, wave, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _fake_analysis_result(
    filename: str = "sample.wav",
    context_risk: float = 0.0,
    context_evidence: ContextEvidence | None = None,
) -> dict:
    resolved = context_evidence or ContextEvidence(
        value=0.0,
        source=ContextSource.SYSTEM_DEFAULT,
        is_authoritative=False,
    )
    eff_ctx = resolved.value if resolved.is_authoritative else 0.0
    score = round(10.0 + eff_ctx * 20.0, 2)
    return {
        "filename": filename,
        "aasist": {
            "spoof_logit": -2.0,
            "bona_fide_logit": 2.0,
            "margin": 4.0,
            "spoof_risk": 1.8,
        },
        "speaker": {
            "similarity": 0.0,
            "match": False,
            "available": False,
            "status": "unverified",
        },
        "context_risk": eff_ctx,
        "context_evidence": resolved.model_dump(),
        "risk": {
            "score": score,
            "level": "LOW" if score <= 30.0 else "MEDIUM",
            "reasons": ["Test stub result"],
            "recommended_action": "Continue normally",
        },
        "timing": {"aasist_ms": 1.0, "speaker_ms": 0.1, "fusion_ms": 0.1},
    }


class _StubAnalysisService:
    """Fast deterministic AnalysisService substitute for boundary/concurrency tests."""

    def __init__(self, delay_s: float = 0.0, exc: Exception | None = None) -> None:
        self.delay_s = delay_s
        self.exc = exc
        self._lock = threading.Lock()
        self.in_flight = 0
        self.max_in_flight = 0
        self.calls = 0

    def analyze_file(
        self,
        audio_path: Path | str,
        context_risk: float = 0.0,
        filename: str | None = None,
        context_evidence: ContextEvidence | None = None,
        is_internal_trusted: bool = False,
    ) -> dict:
        with self._lock:
            self.calls += 1
            self.in_flight += 1
            self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self.delay_s > 0.0:
                time.sleep(self.delay_s)
            if self.exc is not None:
                raise self.exc
            return _fake_analysis_result(
                filename=filename or Path(audio_path).name,
                context_risk=context_risk,
                context_evidence=context_evidence,
            )
        finally:
            with self._lock:
                self.in_flight -= 1


class TestPhase1TrustBoundary(unittest.TestCase):
    """Verify fail-closed trust across REST, WebSocket, and internal services."""

    def setUp(self) -> None:
        self.wav_bytes = _make_wav_bytes()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_1_unauthenticated_rest_context_risk_stripped_in_dev(self) -> None:
        stub = _StubAnalysisService()
        app.dependency_overrides[get_service] = lambda: stub
        env = {
            "VEYLIX_ENV": "development",
            "VEYLIX_AUTH_ENABLED": "false",
            "VOXSHIELD_AUTH_ENABLED": "false",
            "VEYLIX_INTERNAL_CONTEXT_KEY": "",
            "VOXSHIELD_INTERNAL_CONTEXT_KEY": "",
        }
        with patch.dict(os.environ, env):
            res_q = self.client.post(
                "/analyze?context_risk=0.95",
                files={"file": ("probe.wav", self.wav_bytes, "audio/wav")},
            )
            res_f = self.client.post(
                "/analyze",
                files={"file": ("probe.wav", self.wav_bytes, "audio/wav")},
                data={"context_risk": "0.95"},
            )
        for res in (res_q, res_f):
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["context_risk"], 0.0)
            self.assertFalse(body["context_evidence"]["is_authoritative"])
            self.assertEqual(body["context_evidence"]["source"], ContextSource.UNTRUSTED_CLIENT.value)
            self.assertEqual(body["context_evidence"]["raw_client_value"], 0.95)

    def test_2_authenticated_ordinary_client_context_risk_stripped(self) -> None:
        stub = _StubAnalysisService()
        app.dependency_overrides[get_service] = lambda: stub
        env = {
            "VEYLIX_ENV": "production",
            "VEYLIX_AUTH_ENABLED": "true",
            "VEYLIX_API_KEY": "ordinary-client-key",
            "VEYLIX_INTERNAL_CONTEXT_KEY": "distinct-internal-key",
        }
        with patch.dict(os.environ, env):
            # Valid ordinary API key without internal credential: accepted, context stripped
            res = self.client.post(
                "/analyze",
                files={"file": ("probe.wav", self.wav_bytes, "audio/wav")},
                data={"context_risk": "0.90"},
                headers={"X-API-Key": "ordinary-client-key"},
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["context_risk"], 0.0)
            self.assertFalse(body["context_evidence"]["is_authoritative"])
            self.assertEqual(body["context_evidence"]["source"], ContextSource.UNTRUSTED_CLIENT.value)

            # Attempting to pass the general API key as X-Internal-Context-Key -> 403
            res_escalate = self.client.post(
                "/analyze",
                files={"file": ("probe.wav", self.wav_bytes, "audio/wav")},
                data={"context_risk": "0.90"},
                headers={
                    "X-API-Key": "ordinary-client-key",
                    "X-Internal-Context-Key": "ordinary-client-key",
                },
            )
            self.assertEqual(res_escalate.status_code, 403)

    def test_3_explicitly_authorized_internal_integration_context_accepted(self) -> None:
        stub = _StubAnalysisService()
        app.dependency_overrides[get_service] = lambda: stub
        env = {
            "VEYLIX_ENV": "production",
            "VEYLIX_AUTH_ENABLED": "true",
            "VEYLIX_API_KEY": "ordinary-client-key",
            "VEYLIX_INTERNAL_CONTEXT_KEY": "distinct-internal-key",
        }
        with patch.dict(os.environ, env):
            res = self.client.post(
                "/analyze",
                files={"file": ("probe.wav", self.wav_bytes, "audio/wav")},
                data={"context_risk": "0.85"},
                headers={
                    "X-API-Key": "ordinary-client-key",
                    "X-Internal-Context-Key": "distinct-internal-key",
                },
            )
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["context_risk"], 0.85)
            self.assertTrue(body["context_evidence"]["is_authoritative"])
            self.assertEqual(body["context_evidence"]["source"], ContextSource.TRUSTED_INTEGRATION.value)

            # Wrong internal integration credential -> 403
            res_bad_int = self.client.post(
                "/analyze",
                files={"file": ("probe.wav", self.wav_bytes, "audio/wav")},
                data={"context_risk": "0.85"},
                headers={
                    "X-API-Key": "ordinary-client-key",
                    "X-Internal-Context-Key": "wrong-internal-key",
                },
            )
            self.assertEqual(res_bad_int.status_code, 403)

    def test_4_missing_credentials_fail_closed(self) -> None:
        stub = _StubAnalysisService()
        app.dependency_overrides[get_service] = lambda: stub
        env_prod = {
            "VEYLIX_ENV": "production",
            "VEYLIX_AUTH_ENABLED": "true",
            "VEYLIX_API_KEY": "ordinary-client-key",
            "VEYLIX_INTERNAL_CONTEXT_KEY": "",
        }
        with patch.dict(os.environ, env_prod):
            # Missing X-API-Key even with X-Internal-Context-Key -> 401
            res_no_api = self.client.post(
                "/analyze",
                files={"file": ("probe.wav", self.wav_bytes, "audio/wav")},
                data={"context_risk": "0.8"},
                headers={"X-Internal-Context-Key": "anything"},
            )
            self.assertEqual(res_no_api.status_code, 401)

            # Valid API key, internal env key unset, caller sends X-Internal-Context-Key -> 403
            res_no_cfg = self.client.post(
                "/analyze",
                files={"file": ("probe.wav", self.wav_bytes, "audio/wav")},
                data={"context_risk": "0.8"},
                headers={
                    "X-API-Key": "ordinary-client-key",
                    "X-Internal-Context-Key": "anything",
                },
            )
            self.assertEqual(res_no_cfg.status_code, 403)

            # Missing WS API key in production -> 1008
            with self.assertRaises(WebSocketDisconnect) as ctx:
                with self.client.websocket_connect("/ws/stream"):
                    pass
            self.assertEqual(ctx.exception.code, 1008)

    def test_5_websocket_client_context_stripped_even_with_internal_header(self) -> None:
        stub_engine_svc = AnalysisService.__new__(AnalysisService)
        stub_engine_svc.analyze_audio = lambda audio, context_risk=0.0, filename=None, context_evidence=None, is_internal_trusted=False: _fake_analysis_result(
            filename=filename or "stream.wav",
            context_risk=context_risk,
            context_evidence=context_evidence,
        )
        local_stream_svc = StreamingService(analysis_service=stub_engine_svc)
        app.dependency_overrides[get_stream_service] = lambda: local_stream_svc

        env = {
            "VEYLIX_ENV": "production",
            "VEYLIX_AUTH_ENABLED": "true",
            "VEYLIX_API_KEY": "ws-client-key",
            "VEYLIX_INTERNAL_CONTEXT_KEY": "distinct-internal-key",
        }
        with patch.dict(os.environ, env):
            with self.client.websocket_connect(
                "/ws/stream?context_risk=0.95",
                headers={
                    "X-API-Key": "ws-client-key",
                    "X-Internal-Context-Key": "distinct-internal-key",
                },
            ) as ws:
                status_msg = ws.receive_json()
                self.assertEqual(status_msg["type"], "status")
                ws.send_bytes((np.ones(64600, dtype=np.float32) * 0.1).tobytes())
                msg = ws.receive_json()
                self.assertEqual(msg["type"], "analysis")
                self.assertEqual(msg["context_risk"], 0.0)
                self.assertFalse(msg["context_evidence"]["is_authoritative"])
                self.assertEqual(msg["context_evidence"]["source"], ContextSource.UNTRUSTED_CLIENT.value)

    def test_6_default_trust_behavior_fails_closed_in_internal_apis(self) -> None:
        # 1. VeylixRiskEngine default (no context_evidence, no is_internal_trusted=True)
        engine = VeylixRiskEngine()
        res_untrusted = engine.analyze(aasist_risk=10.0, speaker_similarity=0.88, context_risk=0.95)
        self.assertEqual(res_untrusted.context_risk, 0.0)
        self.assertEqual(res_untrusted.risk_level, "LOW")
        self.assertFalse(res_untrusted.context_evidence.is_authoritative)
        self.assertEqual(res_untrusted.context_evidence.source, ContextSource.UNTRUSTED_CLIENT)

        res_trusted = engine.analyze(
            aasist_risk=10.0,
            speaker_similarity=0.88,
            context_risk=0.95,
            is_internal_trusted=True,
        )
        self.assertEqual(res_trusted.context_risk, 95.0)
        self.assertTrue(res_trusted.context_evidence.is_authoritative)

        # 2. StreamSession & StreamingService defaults
        stub = _StubAnalysisService()
        sess_default = StreamSession("s-default", context_risk=0.8, analysis_service=stub)
        self.assertEqual(sess_default.context_risk, 0.0)
        self.assertFalse(sess_default.context_evidence.is_authoritative)

        stream_svc = StreamingService(analysis_service=stub)
        created_default = stream_svc.create_session("svc-default", context_risk=0.8)
        self.assertEqual(created_default.context_risk, 0.0)
        self.assertFalse(created_default.context_evidence.is_authoritative)

        created_trusted = stream_svc.create_session(
            "svc-trusted",
            context_risk=0.8,
            is_internal_trusted=True,
        )
        self.assertEqual(created_trusted.context_risk, 0.8)
        self.assertTrue(created_trusted.context_evidence.is_authoritative)


class TestPhase2RestConcurrency(unittest.TestCase):
    """Verify REST /analyze shares concurrency semaphore & uses non-blocking thread offload."""

    def setUp(self) -> None:
        self.wav_bytes = _make_wav_bytes()

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_rest_obeys_concurrency_cap_and_releases_on_completion(self) -> None:
        stub = _StubAnalysisService(delay_s=0.15)
        app.dependency_overrides[get_service] = lambda: stub

        async def _run() -> list[httpx.Response]:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                tasks = [
                    client.post(
                        "/analyze",
                        files={"file": (f"c{i}.wav", self.wav_bytes, "audio/wav")},
                    )
                    for i in range(5)
                ]
                return await asyncio.gather(*tasks)

        with patch.dict(os.environ, {"VEYLIX_MAX_CONCURRENT_INFERENCES": "2", "VEYLIX_AUTH_ENABLED": "false"}):
            responses = asyncio.run(_run())

        self.assertEqual([r.status_code for r in responses], [200] * 5)
        self.assertEqual(stub.calls, 5)
        self.assertEqual(stub.in_flight, 0)
        self.assertLessEqual(stub.max_in_flight, 2)
        self.assertEqual(stub.max_in_flight, 2)

    def test_event_loop_remains_responsive_during_rest_inference(self) -> None:
        stub = _StubAnalysisService(delay_s=0.35)
        app.dependency_overrides[get_service] = lambda: stub

        async def _run() -> tuple[float, int, int]:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                analyze_task = asyncio.create_task(
                    client.post(
                        "/analyze",
                        files={"file": ("slow.wav", self.wav_bytes, "audio/wav")},
                    )
                )
                await asyncio.sleep(0.05)
                t0 = time.perf_counter()
                health_res = await client.get("/health")
                health_elapsed = time.perf_counter() - t0
                analyze_res = await analyze_task
                return health_elapsed, health_res.status_code, analyze_res.status_code

        with patch.dict(os.environ, {"VEYLIX_MAX_CONCURRENT_INFERENCES": "1", "VEYLIX_AUTH_ENABLED": "false"}):
            health_elapsed, health_status, analyze_status = asyncio.run(_run())

        self.assertEqual(health_status, 200)
        self.assertEqual(analyze_status, 200)
        self.assertLess(health_elapsed, 0.20, "Event loop blocked by synchronous inference")

    def test_semaphore_released_on_failure_and_cancellation(self) -> None:
        upload_dir = PROJECT_ROOT / "backend" / "uploads"
        initial_uploads = set(upload_dir.glob("*")) if upload_dir.exists() else set()

        async def _run() -> int:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                # 1. ValueError -> 400 releases semaphore
                app.dependency_overrides[get_service] = lambda: _StubAnalysisService(exc=ValueError("bad audio"))
                r_bad = await client.post("/analyze", files={"file": ("bad.wav", self.wav_bytes, "audio/wav")})
                self.assertEqual(r_bad.status_code, 400)

                # 2. Unexpected RuntimeError -> 500 releases semaphore
                app.dependency_overrides[get_service] = lambda: _StubAnalysisService(exc=RuntimeError("boom"))
                r_err = await client.post("/analyze", files={"file": ("err.wav", self.wav_bytes, "audio/wav")})
                self.assertEqual(r_err.status_code, 500)

                # 3. Cancelled slow request releases semaphore
                app.dependency_overrides[get_service] = lambda: _StubAnalysisService(delay_s=0.30)
                t = asyncio.create_task(
                    client.post("/analyze", files={"file": ("cancel.wav", self.wav_bytes, "audio/wav")})
                )
                await asyncio.sleep(0.05)
                t.cancel()
                try:
                    await t
                except asyncio.CancelledError:
                    pass
                await asyncio.sleep(0.35)

                # 4. Subsequent request still acquires the single semaphore slot cleanly
                app.dependency_overrides[get_service] = lambda: _StubAnalysisService()
                r_ok = await client.post("/analyze", files={"file": ("ok.wav", self.wav_bytes, "audio/wav")})
                return r_ok.status_code

        with patch.dict(os.environ, {"VEYLIX_MAX_CONCURRENT_INFERENCES": "1", "VEYLIX_AUTH_ENABLED": "false"}):
            final_status = asyncio.run(_run())

        self.assertEqual(final_status, 200)
        remaining_uploads = set(upload_dir.glob("*")) if upload_dir.exists() else set()
        self.assertEqual(initial_uploads, remaining_uploads)


class TestPhase3InputValidation(unittest.TestCase):
    """Verify REST & WebSocket rejection of NaN, +/-Inf, out-of-range context, and bad frames."""

    def setUp(self) -> None:
        self.wav_bytes = _make_wav_bytes()
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_rest_rejects_invalid_and_non_finite_context_risk(self) -> None:
        stub = _StubAnalysisService()
        app.dependency_overrides[get_service] = lambda: stub

        invalid_values = ["-0.1", "1.1", "2.0", "nan", "inf", "-inf"]
        for val in invalid_values:
            res_q = self.client.post(
                f"/analyze?context_risk={val}",
                files={"file": ("probe.wav", self.wav_bytes, "audio/wav")},
            )
            self.assertIn(res_q.status_code, (400, 422), f"Query context_risk={val} got {res_q.status_code}")
            self.assertNotIn("Traceback", res_q.text)

            res_f = self.client.post(
                "/analyze",
                files={"file": ("probe.wav", self.wav_bytes, "audio/wav")},
                data={"context_risk": val},
            )
            self.assertIn(res_f.status_code, (400, 422), f"Form context_risk={val} got {res_f.status_code}")
            self.assertNotIn("Traceback", res_f.text)

    def test_ws_rejects_invalid_context_risk_query_param(self) -> None:
        for bad_ctx in ("nan", "inf", "-inf", "-0.05", "1.05"):
            with self.assertRaises(WebSocketDisconnect) as ctx:
                with self.client.websocket_connect(f"/ws/stream?context_risk={bad_ctx}"):
                    pass
            self.assertEqual(ctx.exception.code, 1008)

    def test_ws_rejects_nan_pos_inf_neg_inf_oversized_and_misaligned_frames(self) -> None:
        stub_svc = StreamingService(analysis_service=_StubAnalysisService())
        app.dependency_overrides[get_stream_service] = lambda: stub_svc

        # Unit level check on NaN, +Inf, -Inf
        for bad_val in (np.nan, np.inf, -np.inf):
            with self.assertRaises(ValueError):
                stub_svc.validate_audio_chunk(np.array([0.1, bad_val, 0.2], dtype=np.float32))

        with patch.dict(os.environ, {"VEYLIX_MAX_WS_FRAME_BYTES": "1024", "VEYLIX_AUTH_ENABLED": "false"}):
            with self.client.websocket_connect("/ws/stream") as ws:
                status_msg = ws.receive_json()
                self.assertEqual(status_msg["type"], "status")
                session_id = status_msg["session_id"]

                # 1. NaN PCM chunk
                ws.send_bytes(np.array([0.1, np.nan, 0.2, 0.3], dtype=np.float32).tobytes())
                err_nan = ws.receive_json()
                self.assertEqual(err_nan["error_code"], "INVALID_AUDIO_CHUNK")

                # 2. +Inf PCM chunk
                ws.send_bytes(np.array([np.inf, 0.1, 0.2, 0.3], dtype=np.float32).tobytes())
                err_pinf = ws.receive_json()
                self.assertEqual(err_pinf["error_code"], "INVALID_AUDIO_CHUNK")

                # 3. -Inf PCM chunk
                ws.send_bytes(np.array([-np.inf, 0.1, 0.2, 0.3], dtype=np.float32).tobytes())
                err_ninf = ws.receive_json()
                self.assertEqual(err_ninf["error_code"], "INVALID_AUDIO_CHUNK")

                # 4. Oversized frame (> 1024 bytes)
                ws.send_bytes(np.ones(512, dtype=np.float32).tobytes())  # 2048 bytes
                err_big = ws.receive_json()
                self.assertEqual(err_big["error_code"], "FRAME_TOO_LARGE")

                # 5. Alignment error preserved
                ws.send_bytes(b"123")
                err_align = ws.receive_json()
                self.assertEqual(err_align["error_code"], "INVALID_FRAME_ALIGNMENT")

                session = stub_svc.get_session(session_id)
                self.assertIsNotNone(session)
                self.assertEqual(len(session.buffer), 0, "Bad frames must never enter session buffer")


class TestPhase4WebSocketResourceProtection(unittest.TestCase):
    """Verify WebSocket active session cap and dedicated Origin validation."""

    def setUp(self) -> None:
        self.client = TestClient(app)

    def tearDown(self) -> None:
        app.dependency_overrides.clear()

    def test_max_active_websocket_sessions_enforced_and_released(self) -> None:
        stub_svc = StreamingService(analysis_service=_StubAnalysisService())
        app.dependency_overrides[get_stream_service] = lambda: stub_svc

        # Unit check for SessionLimitExceededError
        unit_svc = StreamingService(analysis_service=_StubAnalysisService(), max_active_sessions=1)
        s1 = unit_svc.create_session("s1")
        with self.assertRaises(SessionLimitExceededError):
            unit_svc.create_session("s2")
        unit_svc.close_session(s1.session_id)
        s2 = unit_svc.create_session("s2")
        unit_svc.close_session(s2.session_id)

        # Endpoint check
        with patch.dict(os.environ, {"VEYLIX_MAX_ACTIVE_WS_SESSIONS": "2", "VEYLIX_AUTH_ENABLED": "false"}):
            with self.client.websocket_connect("/ws/stream") as ws1:
                self.assertEqual(ws1.receive_json()["type"], "status")
                with self.client.websocket_connect("/ws/stream") as ws2:
                    self.assertEqual(ws2.receive_json()["type"], "status")
                    with self.assertRaises(WebSocketDisconnect) as ctx:
                        with self.client.websocket_connect("/ws/stream"):
                            pass
                    self.assertEqual(ctx.exception.code, 1013)

            # Once sessions close cleanly, new connection succeeds
            with self.client.websocket_connect("/ws/stream") as ws3:
                self.assertEqual(ws3.receive_json()["type"], "status")

    def test_websocket_origin_validation_policy(self) -> None:
        stub_svc = StreamingService(analysis_service=_StubAnalysisService())
        app.dependency_overrides[get_stream_service] = lambda: stub_svc

        env = {
            "VEYLIX_AUTH_ENABLED": "false",
            "VEYLIX_ALLOWED_ORIGINS": "http://localhost:5173,https://app.veylix.example",
            "VEYLIX_WS_REQUIRE_ORIGIN": "false",
        }
        with patch.dict(os.environ, env):
            # 1. Valid configured origin accepted
            with self.client.websocket_connect(
                "/ws/stream",
                headers={"Origin": "http://localhost:5173"},
            ) as ws:
                self.assertEqual(ws.receive_json()["type"], "status")

            # 2. Disallowed, subdomain-spoofed, empty, and 'null' origins rejected
            for bad_origin in (
                "https://evil.example",
                "http://localhost:5173.evil.example",
                "null",
                "",
                "not-a-valid-origin",
            ):
                with self.assertRaises(WebSocketDisconnect) as ctx:
                    with self.client.websocket_connect(
                        "/ws/stream",
                        headers={"Origin": bad_origin},
                    ):
                        pass
                self.assertEqual(ctx.exception.code, 1008)

            # 3. Legitimate non-browser client omitting Origin accepted when VEYLIX_WS_REQUIRE_ORIGIN=false
            with self.client.websocket_connect("/ws/stream") as ws_cli:
                self.assertEqual(ws_cli.receive_json()["type"], "status")

        # 4. Missing Origin rejected when VEYLIX_WS_REQUIRE_ORIGIN=true
        with patch.dict(os.environ, {**env, "VEYLIX_WS_REQUIRE_ORIGIN": "true"}):
            with self.assertRaises(WebSocketDisconnect) as ctx:
                with self.client.websocket_connect("/ws/stream"):
                    pass
            self.assertEqual(ctx.exception.code, 1008)

        # 5. Wildcard '*' in VEYLIX_ALLOWED_ORIGINS does not bypass WS origin check
        with patch.dict(os.environ, {**env, "VEYLIX_ALLOWED_ORIGINS": "*"}):
            with self.assertRaises(WebSocketDisconnect) as ctx:
                with self.client.websocket_connect(
                    "/ws/stream",
                    headers={"Origin": "https://evil.example"},
                ):
                    pass
            self.assertEqual(ctx.exception.code, 1008)


if __name__ == "__main__":
    unittest.main(verbosity=2)
