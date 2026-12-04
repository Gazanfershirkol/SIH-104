#!/usr/bin/env python
"""VoxShield live microphone -> WebSocket terminal demo (client only).

Architecture (strictly enforced):

    Windows microphone
        \\down\\v
    sounddevice            (capture only, no ML)
        \\down\\v
    16 kHz mono float32 PCM
        \\down\\v
    existing WebSocket:  ws://127.0.0.1:8000/ws/stream?context_risk=...
        \\down\\v
    existing VoxShield backend  (speech gate + AASIST + speaker verification
                                 + risk fusion)  -- NOT loaded here
        \\down\\v
    terminal output

This client is lightweight and client-only. It MUST NOT and does NOT:

    - import aasist_detector / speaker_verifier / veylix_risk_engine,
    - import torch / onnxruntime / librosa,
    - load any ML model,
    - start any server.

It communicates ONLY with the already-running backend through the existing
WebSocket message protocol (see tests/test_websocket_stream.py) and reuses
the microphone capture approach of tests/live_microphone_test.py (without any
of its ML logic).

Classification labels shown in the terminal are an INTERPRETATION of the
actual backend output for demo clarity. They do not claim certainty or
accuracy, and no confidence values are invented.

Usage:
    py tests/live_microphone_ws_demo.py [--context-risk 0.0]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import urllib.request
from typing import Optional

import numpy as np
import sounddevice as sd
import websockets

SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 1600  # 0.1 s per chunk
DEFAULT_BASE_URL = "http://127.0.0.1:8000"
WS_PATH = "/ws/stream"

CLASS_THRESHOLD_SPOOF = 55  # mirrors the backend's high-risk-spoof threshold for display


# ------------------------------------------------------------------ helpers
async def check_health(base_url: str) -> Optional[dict]:
    """GET /health on the existing backend. Returns the JSON or None on error."""

    def _do() -> dict:
        with urllib.request.urlopen(
            base_url.rstrip("/") + "/health", timeout=10
        ) as resp:
            data = resp.read().decode("utf-8")
        return json.loads(data)

    try:
        return await asyncio.to_thread(_do)
    except Exception as exc:
        print(f"[health] backend check failed: {type(exc).__name__}: {exc}")
        return None


class _Diagnostics:
    """Opt-in microphone capture statistics.

    Reads numpy stats from each captured block before serialization. This in
    NO WAY alters the audio payload sent to the backend -- the same float32
    samples are transmitted unchanged.
    """

    def __init__(self, every: int = 100):
        self.every = max(1, every)
        self.block = 0
        self.n_samples = 0
        self._min: Optional[float] = None
        self._max: Optional[float] = None
        self._sum = 0.0
        self._sum_sq = 0.0

    def observe(self, chunk: np.ndarray) -> None:
        self.block += 1
        n = int(chunk.size)
        self.n_samples += n
        mn = float(np.min(chunk))
        mx = float(np.max(chunk))
        self._min = mn if self._min is None else min(self._min, mn)
        self._max = mx if self._max is None else max(self._max, mx)
        self._sum += float(np.sum(chunk))
        self._sum_sq += float(np.sum(chunk.astype(np.float64) ** 2))
        if self.block % self.every == 0:
            rms = float(np.sqrt(np.mean(chunk.astype(np.float64) ** 2)))
            print(
                f"[diag] block={self.block} samples={n} dtype={chunk.dtype} "
                f"min={mn:.6f} max={mx:.6f} mean={float(np.mean(chunk)):.6f} "
                f"rms={rms:.6f}",
                flush=True,
            )

    def summary(self) -> str:
        if self.n_samples == 0:
            return "[diag] no blocks observed"
        mean = self._sum / self.n_samples
        rms = float(np.sqrt(self._sum_sq / self.n_samples))
        return (
            f"[diag] total_samples={self.n_samples} blocks={self.block} "
            f"min={self._min:.6f} max={self._max:.6f} "
            f"mean={mean:.6f} rms={rms:.6f}"
        )


def print_analysis(msg: dict) -> None:
    """Print one backend 'analysis' message with actual values only."""
    aasist = msg.get("aasist", {})
    speaker = msg.get("speaker", {})
    risk = msg.get("risk", {})
    ctx = msg.get("context_risk", None)

    spoof_risk = float(aasist.get("spoof_risk", -1.0))
    similarity = float(speaker.get("similarity", -1.0))
    match = bool(speaker.get("match", False))

    print("-" * 60)
    print("ANALYSIS")
    print("-" * 60)
    print(f"  AASIST Spoof Risk         : {spoof_risk:.2f} %")
    print(f"  Speaker Similarity        : {similarity:.4f}")
    print(f"  Speaker Match             : {match}")
    if ctx is not None:
        print(f"  Context Risk              : {float(ctx):.4f}")
    print(f"  Final Risk                : {float(risk.get('score', -1.0)):.2f}")
    print(f"  Risk Level                : {risk.get('level', '?')}")
    print(f"  Recommended Action        : {risk.get('recommended_action', '?')}")
    reasons = risk.get("reasons") or []
    if reasons:
        print("  Reasons                   :")
        for r in reasons:
            print(f"      - {r}")

    # -------- terminal classification (interpretation of backend output) ---
    if spoof_risk >= CLASS_THRESHOLD_SPOOF:
        print()
        print("  >>> 🤖 AI-GENERATED / SPOOF SUSPECTED")
        if match:
            print("  !!! >>>>>> MATCH ≠ SAFE <<<<<<")
            print("  !!! Voice matched the trusted speaker, but significant spoof")
            print("  !!! evidence means identity match alone is NOT sufficient.")
    elif match:
        print()
        print("  >>> 👤 HUMAN / TRUSTED SPEAKER")
    else:
        print()
        print("  >>> 👤 HUMAN / UNKNOWN SPEAKER")
    print()


async def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="VoxShield live microphone -> existing WebSocket backend demo."
    )
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--context-risk", type=float, default=0.0)
    parser.add_argument("--block-size", type=int, default=BLOCK_SIZE)
    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="print captured-block stats (min/max/mean/RMS/dtype/samples); "
        "never changes the audio payload sent to the backend",
    )
    parser.add_argument(
        "--diag-every",
        type=int,
        default=100,
        help="print a diagnostics line every N captured blocks",
    )
    args = parser.parse_args(argv)

    context_risk = max(0.0, min(1.0, args.context_risk))

    # The health check keeps the command-line --base-url unchanged (http/https),
    # but the WebSocket connection needs an explicit ws:// or wss:// scheme.
    base = args.base_url.rstrip("/")
    if base.startswith("https://"):
        base = "wss://" + base[len("https://"):]
    elif base.startswith("http://"):
        base = "ws://" + base[len("http://"):]
    ws_url = base + WS_PATH + f"?context_risk={context_risk}"

    print("=" * 60)
    print("VOXSHIELD LIVE MICROPHONE -> WEBSOCKET DEMO (client only)")
    print("=" * 60)
    print(f"backend endpoint : {ws_url}")
    print(f"capture          : {SAMPLE_RATE} Hz, mono, float32, block={args.block_size}")
    print(
        "note             : classification labels are a terminal interpretation;"
    )
    print("                   no certainty or accuracy is claimed.")
    print("=" * 60)

    # 1. Verify the existing backend is up before touching the microphone.
    health = await check_health(args.base_url)
    if health is None or health.get("status") != "healthy":
        print("ERROR: backend unavailable at", args.base_url)
        print("Exiting cleanly. Start the VoxShield backend, then rerun.")
        return 1
    print(f"[health] backend healthy -> {json.dumps(health)}\n")

    chunk_queue: asyncio.Queue = asyncio.Queue(maxsize=256)
    dropped_chunks = [0]
    diag = _Diagnostics(every=args.diag_every) if args.diagnostics else None

    print()
    print("Speak into the microphone. Press Ctrl+C to stop.")
    print()

    websocket = None
    sender_task = None
    mic: Optional[sd.InputStream] = None

    try:
        async with websockets.connect(ws_url) as websocket:
            # Server sends an initial status message first.
            status_json = await websocket.recv()
            try:
                status = json.loads(status_json)
            except json.JSONDecodeError:
                status = {"raw": status_json}
            print("[ws] session status:", json.dumps(status))
            print()

            async def sender():
                """Serialize binary PCM sends on the single WebSocket connection."""
                while True:
                    item = await chunk_queue.get()
                    if item is None:
                        break
                    try:
                        await websocket.send(item)
                    except websockets.exceptions.ConnectionClosed:
                        break
                    except Exception:
                        break

            sender_task = asyncio.create_task(sender())

            def mic_callback(indata, frames, time_info, status_flag):
                if status_flag:
                    print("[mic] status:", status_flag)
                chunk = np.ascontiguousarray(indata, dtype=np.float32).reshape(-1)
                if diag is not None:
                    diag.observe(chunk)
                try:
                    chunk_queue.put_nowait(chunk.tobytes())
                except asyncio.QueueFull:
                    dropped_chunks[0] += 1

            mic = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=CHANNELS,
                dtype="float32",
                blocksize=args.block_size,
                callback=mic_callback,
            )
            mic.start()

            while True:
                try:
                    raw = await asyncio.wait_for(websocket.recv(), timeout=1.0)
                except asyncio.TimeoutError:
                    continue
                except websockets.exceptions.ConnectionClosed as exc:
                    print(f"\n[ws] connection closed: {exc}")
                    break

                try:
                    msg = json.loads(raw)
                except json.JSONDecodeError:
                    print("[ws] non-JSON message (binary?) length:", len(raw))
                    continue

                msg_type = msg.get("type")
                if msg_type == "no_speech":
                    print("🔇 NO SPEECH")
                elif msg_type == "analysis":
                    print_analysis(msg)
                elif msg_type == "error":
                    print("[ws] error:", msg.get("detail"))
                elif msg_type == "status":
                    print("[ws] status:", json.dumps(msg))
                else:
                    print("[ws] message:", json.dumps(msg))

    except KeyboardInterrupt:
        print("\nStopping live microphone...")
    except asyncio.CancelledError:
        print("\nStopping live microphone...")

    # ---- deterministic cleanup ------------------------------------
    # Microphone first: stop PortAudio callbacks so no new chunks arrive.
    if mic is not None:
        try:
            mic.stop()
            mic.close()
        except Exception as exc:
            print("[mic] close error:", exc)
    print("Microphone stream closed.")

    # Stop the sender task (drain the queue via a sentinel).
    if sender_task is not None and not sender_task.done():
        try:
            chunk_queue.put_nowait(None)
        except asyncio.QueueFull:
            pass
        try:
            await asyncio.wait_for(asyncio.shield(sender_task), timeout=5.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            if not sender_task.done():
                sender_task.cancel()

    # Close the WebSocket (no-op if the server already closed it).
    if websocket is not None:
        try:
            await websocket.close()
        except Exception:
            pass
    print("WebSocket closed.")

    if diag is not None:
        print(diag.summary())
    if dropped_chunks[0]:
        print(f"note: {dropped_chunks[0]} microphone chunks dropped (queue full).")
    print("=" * 60)
    print("Session ended cleanly.")
    print("=" * 60)
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))