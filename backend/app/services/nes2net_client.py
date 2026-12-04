"""
VEYLIX - Isolated Nes2Net-X sidecar client (Phase 2 shadow integration).

Architecture:
  * A single long-lived subprocess runs the Nes2Net-X model inside an
    isolated Python environment (`VEYLIX_NES2NET_PYTHON`), loading an
    external checkpoint configured via environment variables.
  * IPC = JSON-lines over stdin/stdout, exactly one in-flight request
    (serialized by a lock), a bounded queue (semaphore; overflow -> DEGRADED),
    per-request timeout, malformed/non-finite response rejection, process
    restart, and clean shutdown.
  * No unbounded queues. No model loading in this (backend) process.
  * This module never starts unless called; the integration layer only starts
    it when VEYLIX_TWO_MODEL_POLICY=true.

The inference contract is identical to the validated diagnostic path
(tests/live_two_model_diagnostic.py, Stage 2):
  * input  = same 64600-sample float32 window passed to AASIST
  * 16 kHz raw waveform
  * margin = logit[1] - logit[0]; lower margin => more spoof evidence
"""

import json
import math
import os
import queue
import subprocess
import sys
import tempfile
import threading
import time as time_mod
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from ..config import (
    NES2NET_MAX_QUEUE,
    NES2NET_TIMEOUT_S,
)

# Isolation boundary for the sidecar subprocess. Paths are configured via
# environment variables (`VEYLIX_NES2NET_*`, with legacy `VOXSHIELD_NES2NET_*`
# fallback) and resolve to unconfigured relative defaults when unset.
NES2NET_VENV_PY = Path(
    os.environ.get("VEYLIX_NES2NET_PYTHON")
    or os.environ.get("VOXSHIELD_NES2NET_PYTHON")
    or "external/nes2net_venv/Scripts/python.exe"
)
NES2NET_SRC_DIR = Path(
    os.environ.get("VEYLIX_NES2NET_SRC_DIR")
    or os.environ.get("VOXSHIELD_NES2NET_SRC_DIR")
    or "external/nes2net/src"
)
NES2NET_CKPT_DIR = Path(
    os.environ.get("VEYLIX_NES2NET_CKPT_DIR")
    or os.environ.get("VOXSHIELD_NES2NET_CKPT_DIR")
    or "models/nes2net"
)
NES2NET_CKPT = Path(
    os.environ.get("VEYLIX_NES2NET_CKPT")
    or os.environ.get("VOXSHIELD_NES2NET_CKPT")
    or str(NES2NET_CKPT_DIR / "nes2net_x_DF1.65.pth")
)
WINDOW_SAMPLES = 64600

_EOF = object()
_CREATE_NO_WINDOW = 0x08000000


# ---------------------------------------------------------------------------
# Worker source executed by the sidecar subprocess (single request loop).
# ---------------------------------------------------------------------------

_WORKER_SOURCE = r'''
import io
import json
import os
import sys
import time

import numpy as np

SRC = (
    os.environ.get("VEYLIX_NES2NET_SRC_DIR")
    or os.environ.get("VOXSHIELD_NES2NET_SRC_DIR")
    or "external/nes2net/src"
)
CKPT_DIR = (
    os.environ.get("VEYLIX_NES2NET_CKPT_DIR")
    or os.environ.get("VOXSHIELD_NES2NET_CKPT_DIR")
    or "models/nes2net"
)
CKPT = (
    os.environ.get("VEYLIX_NES2NET_CKPT")
    or os.environ.get("VOXSHIELD_NES2NET_CKPT")
    or os.path.join(CKPT_DIR, "nes2net_x_DF1.65.pth")
)
WINDOW = 64600

if os.path.isdir(SRC):
    sys.path.insert(0, SRC)
if os.path.isdir(CKPT_DIR):
    os.chdir(CKPT_DIR)

import torch

class A:
    pass

a = A()
a.n_output_logits = 2
a.dilation = 2
a.pool_func = "mean"
a.Nes_ratio = [8, 8]
a.SE_ratio = [1]

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

from model_scripts.wav2vec2_Nes2Net_X import (
    wav2vec2_Nes2Net_no_Res_w_allT as Model,
)

model = Model(a, device).to(device)
sd = torch.load(CKPT, map_location=device)
miss, unexp = model.load_state_dict(sd, strict=True)
if len(miss) != 0 or len(unexp) != 0:
    raise RuntimeError("state_dict mismatch miss=%d unexp=%d" % (len(miss), len(unexp)))
model.eval()

stdin = io.TextIOWrapper(sys.stdin.buffer, encoding="utf-8", errors="replace")
stdout = io.TextIOWrapper(
    sys.stdout.buffer, encoding="utf-8", errors="replace", write_through=True
)

def emit(obj):
    stdout.write(json.dumps(obj) + "\n")
    stdout.flush()

def window(a):
    if len(a) >= WINDOW:
        return a[:WINDOW]
    nrep = int(WINDOW / len(a)) + 1 if len(a) else 0
    if not len(a):
        return np.zeros(WINDOW, dtype=np.float32)
    return np.tile(a, (nrep,))[:WINDOW]

def warm(x):
    with torch.no_grad():
        model(x)
        if torch.cuda.is_available():
            torch.cuda.synchronize()

# Warm the first forward pass (JIT/compile ~seconds) BEFORE advertising ready,
# so the client's first real request hits steady-state latency (~80-200 ms).
warm(torch.tensor(np.zeros(WINDOW, dtype=np.float32)).unsqueeze(0).to(device))

emit({"event": "ready", "device": str(device)})

for line in stdin:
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
    try:
        raw = np.asarray(req.get("audio", []), dtype=np.float32)
        if raw.ndim > 1:
            raw = np.mean(raw, axis=1)
        x = torch.tensor(window(raw)).unsqueeze(0).to(device)
        with torch.no_grad():
            t0 = time.time()
            out = model(x)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            dt = (time.time() - t0) * 1000.0
            lg = out[0].cpu().numpy() if isinstance(out, torch.Tensor) else out
            lg = np.asarray(lg, dtype=np.float64).reshape(-1)
        margin = float(lg[1] - lg[0])
        score = float(lg[1])
        emit({
            "request_id": rid,
            "ok": True,
            "margin": margin,
            "score": score,
            "runtime_ms": round(dt, 2),
        })
    except Exception as exc:
        emit({"request_id": rid, "ok": False, "error": "%s: %s" % (type(exc).__name__, exc)})
'''

# Error taxonomy --------------------------------------------------------------


class Nes2NetSidecarError(Exception):
    """Base class for sidecar protocol failures."""


class ChildFailure(Nes2NetSidecarError):
    """Subprocess died or its stream closed."""


class MalformedResponse(Nes2NetSidecarError):
    """Response was not valid JSON matching the request."""


class NonFiniteMargin(Nes2NetSidecarError):
    """Response carried a non-finite margin/score."""


class StartupFailure(Nes2NetSidecarError):
    """Sidecar did not become ready in time."""


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------


class Nes2NetClient:
    """
    JSON-lines stdio subprocess client for the Nes2Net-X sidecar.

    Thread-safe: all requests are serialized under one lock (exactly one
    in-flight request), and a semaphore of size ``max_queue`` bounds how many
    threads may wait. When the queue is full or any request fails, ``infer``
    returns None -> the integration layer emits arbitration DEGRADED with
    ``nes2net.available=false``. The existing production result is never
    altered by this client.
    """

    def __init__(
        self,
        *,
        python_exe: Optional[Path] = None,
        worker_path: Optional[Path] = None,
        timeout_s: Optional[float] = None,
        max_queue: Optional[int] = None,
        startup_timeout_s: float = 180.0,
    ):
        self.python_exe = Path(python_exe or NES2NET_VENV_PY)
        env_worker = os.environ.get("VEYLIX_NES2NET_WORKER") or os.environ.get("VOXSHIELD_NES2NET_WORKER")
        self.worker_path: Optional[Path] = (
            Path(worker_path)
            if worker_path
            else (Path(env_worker) if env_worker else None)
        )
        self.timeout_s = float(NES2NET_TIMEOUT_S if timeout_s is None else timeout_s)
        self.max_queue = int(NES2NET_MAX_QUEUE if max_queue is None else max_queue)
        self.startup_timeout_s = float(startup_timeout_s)

        self._lock = threading.Lock()
        self._sem = threading.Semaphore(self.max_queue)

        self._proc: Optional[subprocess.Popen] = None
        self._out_q: Optional[queue.Queue] = None
        self._started = False

        self.available: bool = False
        self.last_error: Optional[str] = None
        self.started_successfully: bool = False
        self.restart_count: int = 0

    # -- lifecycle ----------------------------------------------------------

    def start(self) -> None:
        """Spawn the child and wait for its ready handshake (idempotent)."""
        with self._lock:
            if self._proc is not None and self._proc.poll() is None:
                return
            self._spawn_proc()
            self._wait_ready()
            self.available = True
            self._started = True
            self.started_successfully = True

    def _spawn_proc(self) -> None:
        if self.worker_path is None:
            self.worker_path = self._write_worker_temp()
        if not self.python_exe.exists():
            raise StartupFailure(f"sidecar python not found: {self.python_exe}")
        if not self.worker_path.exists():
            raise StartupFailure(f"worker not found: {self.worker_path}")

        try:
            proc = subprocess.Popen(
                [str(self.python_exe), str(self.worker_path)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                creationflags=_CREATE_NO_WINDOW,
            )
        except OSError as exc:
            raise StartupFailure(f"could not spawn sidecar: {exc}") from exc

        self._proc = proc
        self._out_q = queue.Queue(maxsize=32)

        out_reader = threading.Thread(
            target=self._pipe_to_queue,
            args=(proc.stdout, self._out_q, "stdout"),
            daemon=True,
        )
        err_drain = threading.Thread(
            target=self._drain_stderr,
            args=(proc.stderr,),
            daemon=True,
        )
        out_reader.start()
        err_drain.start()

    @staticmethod
    def _write_worker_temp() -> Path:
        path = Path(tempfile.gettempdir()) / f"veylix_nes2net_worker_{os.getpid()}.py"
        if not path.exists():
            path.write_text(_WORKER_SOURCE, encoding="utf-8")
        return path

    def _wait_ready(self, timeout: Optional[float] = None) -> None:
        if self._proc is None or self._out_q is None:
            raise StartupFailure("sidecar not spawned")
        deadline = time_mod.monotonic() + (timeout or self.startup_timeout_s)
        while True:
            remaining = deadline - time_mod.monotonic()
            if remaining <= 0:
                self._kill_proc()
                raise StartupFailure("sidecar startup timed out")
            try:
                item = self._out_q.get(timeout=remaining)
            except queue.Empty:
                self._kill_proc()
                raise StartupFailure("sidecar startup timed out")
            if item is _EOF:
                self._kill_proc()
                raise StartupFailure("sidecar exited during startup")
            try:
                obj = json.loads(item)
            except Exception:
                continue
            if isinstance(obj, dict) and obj.get("event") == "ready":
                return

    def shutdown(self) -> None:
        """Request a clean shutdown of the child (idempotent, safe)."""
        with self._lock:
            if self._proc is None:
                self._started = False
                self.available = False
                return
            try:
                self._proc.stdin.write(
                    json.dumps({"shutdown": True, "request_id": "shutdown"}) + "\n"
                )
                self._proc.stdin.flush()
            except Exception:
                pass
            time_mod.sleep(0.05)
            self._kill_proc()
            self._proc = None
            self._out_q = None
            self._started = False
            self.available = False

    close = shutdown

    def _kill_proc(self) -> None:
        proc = self._proc
        if proc is None:
            return
        try:
            proc.terminate()
        except Exception:
            pass
        try:
            proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=3)
        except Exception:
            pass
        for stream in ("stdin", "stdout", "stderr"):
            try:
                getattr(proc, stream).close()
            except Exception:
                pass

    def _restart(self) -> None:
        self._kill_proc()
        self.available = False
        self.restart_count += 1
        self._spawn_proc()
        self._wait_ready()
        self.available = True

    # -- worker threads -----------------------------------------------------

    @staticmethod
    def _pipe_to_queue(stream, out_q: queue.Queue, name: str) -> None:
        try:
            for line in stream:
                out_q.put(line.rstrip("\r\n"), block=True)
                # bounded: a full queue backs up the child (no unbounded growth)
        except Exception:
            pass
        finally:
            try:
                out_q.put(_EOF, block=False)
            except Exception:
                pass

    @staticmethod
    def _drain_stderr(stream) -> None:
        try:
            for line in stream:
                if line.strip():
                    print(f"[NES2NET_SIDECAR] {line.rstrip()}", flush=True)
        except Exception:
            pass

    # -- inference ----------------------------------------------------------

    @staticmethod
    def _ensure_alive(proc) -> None:
        if proc is None:
            raise ChildFailure("sidecar not started")
        if proc.poll() is not None:
            raise ChildFailure(f"sidecar exited rc={proc.poll()}")

    def _perform(self, payload: Dict[str, Any], rid: str) -> Dict[str, Any]:
        proc = self._proc
        self._ensure_alive(proc)
        try:
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
        except Exception as exc:
            raise ChildFailure(f"pipe write failed: {exc}") from exc

        try:
            item = self._out_q.get(timeout=self.timeout_s)
        except queue.Empty:
            raise ChildFailure(f"request timeout after {self.timeout_s}s") from None

        if item is _EOF:
            raise ChildFailure("sidecar stream closed before response")
        try:
            obj = json.loads(item)
        except Exception as exc:
            raise MalformedResponse(f"malformed JSON: {item[:120]!r}") from exc
        if not isinstance(obj, dict) or obj.get("request_id") != rid:
            raise MalformedResponse("request_id mismatch or non-object response")
        if not obj.get("ok"):
            raise ChildFailure(f"sidecar error: {obj.get('error')}")
        if "margin" not in obj:
            raise MalformedResponse("response missing margin")
        try:
            margin = float(obj["margin"])
        except (TypeError, ValueError) as exc:
            raise NonFiniteMargin(f"margin not numeric: {obj['margin']!r}") from exc
        if not math.isfinite(margin):
            raise NonFiniteMargin(f"non-finite margin: {margin!r}")
        score = None
        if "score" in obj and obj["score"] is not None:
            try:
                score = float(obj["score"])
            except (TypeError, ValueError) as exc:
                raise NonFiniteMargin(f"score not numeric: {obj['score']!r}") from exc
            if not math.isfinite(score):
                raise NonFiniteMargin(f"non-finite score: {score!r}")
        return {"margin": margin, "score": score, "available": True}

    def infer(
        self,
        audio: Any,
        request_id: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Score one audio window against Nes2Net-X.

        Returns {"margin": float, "score": float|None, "available": True} on
        success, or None (integration MUST treat None as DEGRADED). Never
        raises; all sidecar failures degrade rather than crash the caller.
        """
        if audio is None or len(audio) == 0:
            self.available = False
            self.last_error = "empty_audio"
            return None

        if not self._sem.acquire(timeout=self.timeout_s):
            self.last_error = "queue_full"
            self.available = False
            return None

        try:
            # Ensure the sidecar is running. start() takes self._lock itself,
            # so it must be called OUTSIDE our own lock (Lock is not reentrant).
            if not self._started or self._proc is None or self._proc.poll() is not None:
                try:
                    self.start()
                except Exception as exc:
                    self.last_error = f"start_failed: {exc}"
                    self.available = False
                    return None

            rid = request_id or uuid.uuid4().hex
            payload = {
                "request_id": rid,
                "audio": np.asarray(audio, dtype=np.float32).astype(float).tolist(),
            }

            with self._lock:
                for attempt in (1, 2):
                    try:
                        result = self._perform(payload, rid)
                        self.available = True
                        self.last_error = None
                        return result
                    except Nes2NetSidecarError as exc:
                        self.last_error = f"{type(exc).__name__}: {exc}"
                        self.available = False
                        if attempt < 2:
                            try:
                                self._restart()
                            except Exception as restart_exc:
                                self.last_error = f"restart_failed: {restart_exc}"
                                return None
                return None
        finally:
            self._sem.release()

    def health(self) -> Dict[str, Any]:
        return {
            "started": self._started,
            "alive": self._proc is not None and self._proc.poll() is None,
            "available": self.available,
            "restart_count": self.restart_count,
            "last_error": self.last_error,
            "timeout_s": self.timeout_s,
        }