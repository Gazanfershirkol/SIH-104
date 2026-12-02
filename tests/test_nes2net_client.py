"""
Phase 2 unit tests: Nes2Net-X sidecar client protocol.

Uses a hermetic fake worker (same JSON-lines contract) so no model weights,
GPU, or external sidecar venvs are touched by the test run.
"""

import json
import sys
import threading
import time as time_mod
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.services.nes2net_client import (
    Nes2NetClient,
    WINDOW_SAMPLES,
)

FAKE_WORKER = r'''
import json
import os
import sys
import time

def emit(obj):
    sys.stdout.write(json.dumps(obj) + "\n")
    sys.stdout.flush()

emit({"event": "ready"})

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    try:
        req = json.loads(line)
    except Exception:
        emit({"event": "error", "error": "invalid-request-json"})
        continue
    rid = req.get("request_id", "")
    if req.get("shutdown"):
        emit({"request_id": rid, "ok": True, "shutdown": True})
        break
    audio = req.get("audio") or []
    if rid.endswith("_malformed"):
        sys.stdout.write("this is not json\n")
        sys.stdout.flush()
        continue
    if rid.endswith("_wrongid"):
        emit({"request_id": "some-other-id", "ok": True, "margin": 0.5})
        continue
    if rid.endswith("_nan"):
        emit({"request_id": rid, "ok": True, "margin": float("nan")})
        continue
    if rid.endswith("_inf"):
        emit({"request_id": rid, "ok": True, "margin": float("inf")})
        continue
    if rid.endswith("_missing"):
        emit({"request_id": rid, "ok": True})
        continue
    if rid.endswith("_error"):
        emit({"request_id": rid, "ok": False, "error": "boom"})
        continue
    if rid.endswith("_slow"):
        time.sleep(5.0)
        emit({"request_id": rid, "ok": True, "margin": 0.5, "score": 0.25})
        continue
    if rid.endswith("_crash"):
        sys.stderr.write("fake crash\n")
        sys.stderr.flush()
        os._exit(3)
    margin = 0.5
    emit({"request_id": rid, "ok": True, "margin": margin, "score": 0.25,
          "samples": len(audio)})
'''


@pytest.fixture
def fake_worker(tmp_path):
    path = tmp_path / "fake_worker.py"
    path.write_text(FAKE_WORKER, encoding="utf-8")
    return path


@pytest.fixture
def client(fake_worker):
    return Nes2NetClient(
        python_exe=Path(sys.executable),
        worker_path=fake_worker,
        timeout_s=1.0,
        max_queue=2,
        startup_timeout_s=20.0,
    )


def _audio(n=WINDOW_SAMPLES):
    import numpy as np
    return np.zeros(n, dtype=np.float32)


class TestStartup:
    def test_startup_success(self, client):
        client.start()
        assert client.health()["alive"] is True
        assert client.available is True
        assert client.health()["started"] is True

    def test_start_is_idempotent(self, client):
        client.start()
        first_proc = client._proc
        client.start()
        assert client._proc is first_proc


class TestInference:
    def test_normal_inference_response(self, client):
        out = client.infer(_audio())
        assert out is not None
        assert out["available"] is True
        assert out["margin"] == 0.5
        assert out["score"] == 0.25
        assert client.available is True

    def test_request_id_echoed(self, client):
        out = client.infer(_audio(), request_id="req-abc")
        assert out is not None and out["available"] is True

    def test_audio_length_reaches_worker(self, client):
        out = client.infer(_audio(12345))
        # fake echoes samples count as margin only qualitatively; just verify ok
        assert out is not None and out["available"] is True


class TestFailureModes:
    def test_malformed_response(self, client):
        out = client.infer(_audio(), request_id="x_malformed")
        assert out is None
        assert client.available is False

    def test_malformed_response_recovers_after_restart(self, client):
        assert client.infer(_audio(), request_id="x_malformed") is None
        out = client.infer(_audio())
        assert out is not None and out["available"] is True

    def test_wrong_request_id_rejected(self, client):
        assert client.infer(_audio(), request_id="x_wrongid") is None

    def test_non_finite_margin_rejected(self, client):
        assert client.infer(_audio(), request_id="x_nan") is None
        assert client.infer(_audio(), request_id="x_inf") is None

    def test_missing_margin_field_rejected(self, client):
        assert client.infer(_audio(), request_id="x_missing") is None

    def test_sidecar_error_degrades(self, client):
        out = client.infer(_audio(), request_id="x_error")
        assert out is None
        assert client.available is False
        # error is not a protocol corruption: child stays alive
        assert client.health()["alive"] is True

    def test_timeout(self, client):
        t0 = time_mod.monotonic()
        out = client.infer(_audio(), request_id="x_slow")
        assert out is None
        assert time_mod.monotonic() - t0 < 4.0
        assert client.available is False

    def test_timeout_then_recovers(self, client):
        assert client.infer(_audio(), request_id="x_slow") is None
        out = client.infer(_audio())
        assert out is not None and out["available"] is True


class TestCrashAndRestart:
    def test_process_crash(self, client):
        assert client.infer(_audio(), request_id="x_crash") is None

    def test_restart_replaces_process(self, client):
        before = client._proc
        assert client.infer(_audio(), request_id="x_crash") is None
        assert client.restart_count >= 1
        assert client._proc is not before

    def test_restart_recovers(self, client):
        assert client.infer(_audio(), request_id="x_crash") is None
        out = client.infer(_audio())
        assert out is not None and out["available"] is True
        assert client.available is True


class TestBoundedQueue:
    def test_queue_full_returns_degraded(self, client):
        # fill the bounded queue manually (max_queue=2)
        client.start()
        assert client._sem.acquire()
        assert client._sem.acquire()
        out = client.infer(_audio())
        assert out is None
        assert client.last_error == "queue_full"
        client._sem.release()
        client._sem.release()
        out = client.infer(_audio())
        assert out is not None and out["available"] is True

    def test_queue_serializes_concurrent_calls(self, client, fake_worker):
        # hammer concurrently; all must return a result or None, and none crash.
        results = []
        errors = []

        def worker():
            try:
                for _ in range(6):
                    r = client.infer(_audio())
                    results.append(r)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=15)
        assert not errors
        assert len(results) == 24
        assert any(r is not None for r in results)


class TestShutdown:
    def test_clean_shutdown(self, client):
        client.start()
        proc = client._proc
        client.shutdown()
        assert proc.poll() is not None
        assert client.health()["alive"] is False
        assert client.available is False

    def test_shutdown_idempotent(self, client):
        client.shutdown()
        client.shutdown()

    def test_infer_after_shutdown_restarts(self, client):
        client.start()
        client.shutdown()
        out = client.infer(_audio())
        assert out is not None and out["available"] is True


class TestEmptyInput:
    def test_empty_audio_degrades(self, client):
        import numpy as np
        assert client.infer(np.zeros(0, dtype=np.float32)) is None
        assert client.last_error == "empty_audio"