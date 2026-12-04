"""
VOXSHIELD WS KEEPALIVE REPRO / INSTRUMENTATION (temporary, for the judge-mic fix).

Reproduces the reported 1011 keepalive ping timeout under sustained
microphone-like load and captures transport evidence:

  * worst-case synthetic voice-like signal at RMS ~0.23 -> EVERY window runs ML
  * realtime client pacing (1600-sample chunk per 100 ms, exact judge path)
  * explicit server ping/pong RTT probe every 5 s
  * per-window receive cadence + backend_inference_ms
  * server-side log tail at the exact moment of disconnect (if any)
  * send rate vs window/eval rate vs in-flight backlog estimate

Usage:
  python tests/ws_repro.py --seconds 75 --audio synth   (fully automatic)
  python tests/ws_repro.py --seconds 45 --audio mic     (speak when prompted)
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time as time_mod
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "tests") not in sys.path:
    sys.path.insert(0, str(REPO / "tests"))
RESULTS = REPO / "tests" / "results"

from canary_live import (  # noqa: E402
    CHUNK,
    PORT,
    RESULTS,
    SR,
    WINDOW,
    VENV_PY,
    REPO,
    rms,
    utcnow,
)


def synth_voice(seconds: float) -> np.ndarray:
    """Voice-like sustained signal: f0 140Hz + formants + noise, RMS ~0.23."""
    n = int(seconds * SR)
    t = np.arange(n, dtype=np.float64) / SR
    sig = (
        0.55 * np.sin(2 * np.pi * 140.0 * t)
        + 0.30 * np.sin(2 * np.pi * 280.0 * t)
        + 0.15 * np.sin(2 * np.pi * 980.0 * t)
        + 0.15 * np.sin(2 * np.pi * 2100.0 * t)
        + 0.22 * np.sin(2 * np.pi * 43.0 * t)
    )
    noise = np.random.default_rng(7).normal(0.0, 0.16, n)
    sig = sig + noise
    sig = sig / max(1e-9, np.sqrt(np.mean(sig ** 2))) * 0.23
    return sig.astype(np.float32)


def capture_mic(seconds: int):
    import sounddevice as sd

    dev = None
    try:
        sd.check_input_settings(device=1, samplerate=SR, channels=1)
        dev = 1
    except Exception:
        for i, d in enumerate(sd.query_devices()):
            if "microphone" in str(d.get("name", "")).lower():
                dev = i
                break
        if dev is None:
            dev = 1
    print(">>> SPEAK NOW (continuous) for %ds. Capture starts." % seconds, flush=True)
    for k in range(seconds):
        chunk = sd.rec(SR, samplerate=SR, channels=1, dtype="float32", device=dev)
        sd.wait()
        if chunk.ndim > 1:
            chunk = chunk[:, 0]
        yield np.asarray(np.nan_to_num(chunk, nan=0.0), dtype=np.float32)


async def probe(ws, results: dict, stop: asyncio.Event):
    """Send explicit ping every 3s; record pong RTT; set stop on ping failure."""
    while not stop.is_set():
        try:
            t0 = time_mod.monotonic()
            pong = await asyncio.wait_for(ws.ping(), timeout=10.0)
            await pong
            rtt = (time_mod.monotonic() - t0) * 1000.0
            results["pings"].append(rtt)
            results["last_ok_pong_t"] = time_mod.monotonic()
        except Exception as exc:
            results["ping_fail"] = repr(exc)
            results["ping_fail_t_after_connect"] = (
                time_mod.monotonic() - results["t_connect"]
            )
            stop.set()
            return
        try:
            await asyncio.wait_for(stop.wait(), timeout=3.0)
        except asyncio.TimeoutError:
            pass


async def main(args):
    log_path = RESULTS / "ws_repro_server.log"
    with open(log_path, "w", encoding="utf-8") as logf:
        from canary_live import start_server

        proc, healthy = start_server(logf)
        if not healthy:
            print("SERVER NOT HEALTHY")
            return 2
        print("server healthy; connecting WS", flush=True)

    ws_url = f"ws://127.0.0.1:{PORT}/ws/stream?context_risk=0.0"
    res = {
        "t_connect": None,
        "last_ok_pong_t": None,
        "pings": [],
        "windows": [],
        "sends": [],
        "error": None,
    }

    import websockets

    async with websockets.connect(ws_url, ping_interval=20, ping_timeout=20) as ws:
        status = json.loads(await ws.recv())
        res["t_connect"] = time_mod.monotonic()
        print("status:", status, flush=True)
        stop = asyncio.Event()
        probe_task = asyncio.create_task(probe(ws, res, stop))

        if args.audio == "synth":
            audio = synth_voice(args.seconds)
        else:
            audio = None

        n_windows = [0]

        async def collector():
            # Mirrors the real judge client (canary_live.run_ws_stream.collect):
            # a dedicated task that continuously awaits recv with a generous
            # timeout so the socket is drained and its WS-level keepalive
            # pongs are processed while the send loop streams at realtime.
            while not stop.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                except asyncio.TimeoutError:
                    continue
                except Exception:
                    return
                try:
                    m = json.loads(raw)
                except Exception:
                    continue
                if m.get("type") == "analysis":
                    n_windows[0] += 1
                    res["windows"].append(
                        {
                            "t": time_mod.monotonic() - res["t_connect"],
                            "seq": m.get("sequence"),
                            "ms": (m.get("timing") or {}).get("backend_inference_ms"),
                            "rms": m.get("rms_energy"),
                        }
                    )

        collector_task = asyncio.create_task(collector())

        t0 = time_mod.monotonic()
        sent = 0
        try:
            if audio is not None:
                for i in range(0, len(audio), CHUNK):
                    seg = audio[i : i + CHUNK]
                    await ws.send(seg.astype(np.float32).tobytes())
                    sent += 1
                    res["sends"].append(time_mod.monotonic() - t0)
                    target = t0 + sent * (CHUNK / SR)
                    now = time_mod.monotonic()
                    if now < target:
                        await asyncio.sleep(target - now)
            else:
                mic = list(capture_mic(int(args.seconds)))
                for seg in mic:
                    for i in range(0, len(seg), CHUNK):
                        await ws.send(seg[i : i + CHUNK].astype(np.float32).tobytes())
                        sent += 1
                        res["sends"].append(time_mod.monotonic() - t0)
            # drain tail
            await asyncio.sleep(2.0)
            stop.set()
        except Exception as exc:
            res["error"] = "%s: %s" % (type(exc).__name__, exc)
            stop.set()
        finally:
            try:
                await asyncio.wait_for(collector_task, timeout=5.0)
            except Exception:
                collector_task.cancel()
            try:
                await asyncio.wait_for(probe_task, timeout=5.0)
            except Exception:
                probe_task.cancel()

        res["t_end"] = time_mod.monotonic()
        res["n_chunks_sent"] = sent
        res["n_windows"] = n_windows[0]

        total = res["t_end"] - res["t_connect"]
        print("=" * 70)
        print("CONNECTED_FOR_S = %.2f" % total)
        print("CHUNKS_SENT     = %d (%.2f chunks/s realtime)" % (sent, sent / total))
        print("WINDOWS_RECEIVED= %d (%.2f win/s)" % (res["n_windows"], res["n_windows"] / total))
        if res["n_windows"]:
            mss = [w["ms"] for w in res["windows"] if w["ms"] is not None]
            print("INFERENCE_MS    = avg %.1f min %.1f max %.1f (n=%d)"
                  % (np.mean(mss), min(mss), max(mss), len(mss)))
            ts = [w["t"] for w in res["windows"]]
            print("WINDOW_CADENCE  = first %.2fs last %.2fs span %.2fs"
                  % (ts[0], ts[-1], ts[-1] - ts[0]))
        if res["pings"]:
            print("PONG_RTT_MS     = avg %.1f max %.2f (n=%d)"
                  % (np.mean(res["pings"]), max(res["pings"]), len(res["pings"])))
        print("ERROR           = %s" % (res["error"] or "none"))
        print("=" * 70)

        # Show the tail of the server log at the same wall-clock instant.
        tail = log_path.read_text(encoding="utf-8", errors="replace")[-4000:]
        print("--- SERVER LOG TAIL -----")
        print(tail)
        print("--- END LOG TAIL -----")

        # cleanup: terminate the launcher stub, then force-kill the whole tree
        # (the .venv shim re-executes under the base Python311 interpreter, so
        # terminating only `proc` leaves the real uvicorn + sidecar orphaned)
        try:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except Exception:
                proc.kill()
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass
        from canary_live import kill_tree

        kill_tree(proc.pid)
        return 0 if not res["error"] else 1


async def websockets_connect(url):
    import websockets

    return websockets.connect(url, ping_interval=20, ping_timeout=20)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=float, default=75.0)
    ap.add_argument("--audio", choices=["synth", "mic"], default="synth")
    args = ap.parse_args()
    sys.exit(asyncio.run(main(args)))