#!/usr/bin/env python
"""VoxShield WS file-replay probe (client only).

Replays audio/genuine_dev/genuine_dev_01.wav through the existing
WebSocket endpoint ws://127.0.0.1:8000/ws/stream using exactly the same
message format as tests/live_microphone_ws_demo.py:

    client -> server : raw little-endian float32 PCM bytes,
                       16000 Hz mono, 1600-sample (0.1 s) chunks
    server -> client : JSON status / no_speech / analysis messages

The WAV samples are transmitted exactly as read by soundfile (float32),
with no normalization, rescaling, or padding.  The file is already
16 kHz mono, so no conversion is applied.  Multiple passes of the 6 s file
are streamed back-to-back (42 s total) only to drive the rolling-window
analyzer continuously, exactly like a continuous live microphone feed.

The probe records every analysis/no_speech response with the backend's
reported window metadata and writes a table to
tests/results/ws_file_replay_probe.txt.

This client does NOT import or load AASIST, the speaker verifier, or the
risk engine.  No production code is modified.
"""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WAV_PATH = PROJECT_ROOT / "audio" / "genuine_dev" / "genuine_dev_01.wav"
WS_URL = "ws://127.0.0.1:8000/ws/stream?context_risk=0.0"
OUT_FILE = PROJECT_ROOT / "tests" / "results" / "ws_file_replay_probe.txt"

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1600        # same block size as the live microphone client
BLOCK_S = CHUNK_SAMPLES / SAMPLE_RATE   # 0.1 s per chunk
PASSES = 7                  # 7 * 6 s = 42 s of audio, mirroring the live run

WINDOW_SAMPLES = 64600
STEP_SAMPLES = 16000


def rms(x: np.ndarray) -> float:
    """RMS exactly as the backend computes it (float32 -> float64)."""
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def format_row(row: dict) -> str:
    kind = row["type"]
    if kind == "analysis":
        aasist = row.get("aasist") or {}
        speaker = row.get("speaker") or {}
        risk = row.get("risk") or {}
        cols = [
            f"seq={row['sequence']}",
            f"[{row['window_start_sample']}-{row['window_end_sample']})",
            f"win={row['window_duration']}s",
            f"audio={row['audio_duration']}s",
            f"spoof={aasist.get('spoof_risk', float('nan')):.2f}%",
            f"margin={aasist.get('margin', float('nan')):.4f}",
            f"sim={speaker.get('similarity', float('nan')):.4f}",
            f"match={speaker.get('match', '?')}",
            f"risk={risk.get('score', float('nan')):.2f}/{risk.get('level', '?')}",
            f"rms_expected={row.get('rms_expected', float('nan')):.6f}",
            f"ms={row.get('backend_ms', float('nan')):.0f}",
        ]
    else:
        cols = [
            f"seq={row['sequence']}",
            f"[{row['window_start_sample']}-{row['window_end_sample']})",
            f"win={row['window_duration']}s",
            f"audio={row['audio_duration']}s",
            "NO_SPEECH",
            f"rms_expected={row.get('rms_expected', float('nan')):.6f}",
            f"rms_backend={row.get('rms_backend', float('nan')):.6f}",
        ]
    return "  ".join(cols)


async def run() -> int:
    wav, sr = sf.read(WAV_PATH, dtype="float32")
    if wav.ndim != 1:
        raise SystemExit(f"expected mono WAV, got shape {wav.shape}")
    if sr != SAMPLE_RATE:
        raise SystemExit(f"expected {SAMPLE_RATE} Hz, got {sr} Hz")
    if wav.size % CHUNK_SAMPLES != 0:
        raise SystemExit(f"wav length {wav.size} not divisible by {CHUNK_SAMPLES}")

    ground = np.tile(wav, PASSES)
    n_chunks = (wav.size * PASSES) // CHUNK_SAMPLES
    msgs: list = []

    async def collect() -> None:
        while True:
            try:
                raw = await asyncio.wait_for(ws.recv(), timeout=1.0)
            except asyncio.TimeoutError:
                continue
            except websockets.exceptions.ConnectionClosed:
                return
            try:
                msgs.append(json.loads(raw))
            except Exception:
                pass

    async with websockets.connect(WS_URL) as ws:
        status = json.loads(await ws.recv())
        print("[status]", json.dumps(status))
        print(f"[source] pass={PASSES} chunks={n_chunks} block_s={BLOCK_S}s "
              f"total_sent_samples={ground.size} dur={ground.size/SAMPLE_RATE:.1f}s")

        recv_task = asyncio.create_task(collect())

        t0 = asyncio.get_running_loop().time()
        for i in range(n_chunks):
            s = i * CHUNK_SAMPLES
            await ws.send(ground[s:s + CHUNK_SAMPLES].tobytes())
            target = t0 + (i + 1) * BLOCK_S
            now = asyncio.get_running_loop().time()
            if now < target:
                await asyncio.sleep(target - now)

        await asyncio.sleep(4.0)
        recv_task.cancel()
        try:
            await recv_task
        except asyncio.CancelledError:
            pass

    rows = []
    for msg in msgs:
        mtype = msg.get("type")
        if mtype not in ("analysis", "no_speech"):
            continue
        start = int(msg.get("window_start_sample", 0))
        end = int(msg.get("window_end_sample", 0))
        row = {
            "type": mtype,
            "sequence": msg.get("sequence"),
            "window_start_sample": start,
            "window_end_sample": end,
            "window_duration": msg.get("window_duration"),
            "audio_duration": msg.get("audio_duration"),
        }
        rms_expected = None
        if end <= ground.size:
            rms_expected = rms(ground[start:end])
        row["rms_expected"] = rms_expected
        if mtype == "no_speech":
            row["rms_backend"] = msg.get("rms_energy")
        else:
            aasist = msg.get("aasist") or {}
            speaker = msg.get("speaker") or {}
            risk = msg.get("risk") or {}
            row["aasist"] = aasist
            row["speaker"] = speaker
            row["risk"] = risk
            row["backend_ms"] = (msg.get("timing") or {}).get("backend_inference_ms")
        rows.append(row)

    rows.sort(key=lambda r: r["window_start_sample"])

    lines = []
    hdr = (
        "seq  window_start  window_end  win_dur  audio_dur  spoof%   margin   "
        "sim     match  risk      rms_exp"
    )
    lines.append("=" * 96)
    lines.append("WS FILE-REPLAY PROBE  --  genuine_dev_01.wav (6.0s) x7 passes")
    lines.append("WS endpoint: " + WS_URL)
    lines.append("chunk: 1600 samples (0.1 s), float32 raw PCM, byte-exact from WAV")
    lines.append("=" * 96)
    lines.append(hdr)
    lines.append("=" * 96)
    for r in rows:
        lines.append(format_row(r))

    lines.append("=" * 96)
    lines.append("SUMMARY")
    lines.append(f"total responses   : {len(rows)}  (analysis={sum(1 for r in rows if r['type']=='analysis')} "
                 f"no_speech={sum(1 for r in rows if r['type']=='no_speech')})")

    analysis = [r for r in rows if r["type"] == "analysis"]
    if analysis:
        spoofs = [r["aasist"]["spoof_risk"] for r in analysis]
        sims = [r["speaker"]["similarity"] for r in analysis]
        matches = [r["speaker"]["match"] for r in analysis]
        risks = [r["risk"]["score"] for r in analysis]
        levels = [r["risk"]["level"] for r in analysis]
        margins = [r["aasist"]["margin"] for r in analysis]
        lines.append(f"spoof_risk sequence ({len(spoofs)}): "
                     + ", ".join(f"{s:.2f}" for s in spoofs))
        lines.append(f"spoof_risk min={min(spoofs):.2f} max={max(spoofs):.2f} "
                     f"mean={sum(spoofs)/len(spoofs):.2f}")
        lines.append(f"margin  min={min(margins):.2f} max={max(margins):.2f}")
        lines.append(f"similarity min={min(sims):.4f} max={max(sims):.4f}")
        lines.append(f"match True count={sum(1 for m in matches if m)} "
                     f"False count={sum(1 for m in matches if not m)}  transitions="
                     f"{sum(1 for a,b in zip(matches, matches[1:]) if a!=b)}")
        lines.append("risk levels: " + json.dumps({lvl: levels.count(lvl) for lvl in sorted(set(levels))}))
        if len(analysis) >= 2:
            deltas = [b["window_start_sample"] - a["window_start_sample"]
                      for a, b in zip(analysis, analysis[1:])]
            lines.append(f"consecutive window_start deltas: "
                         + ", ".join(str(d) for d in deltas[:30])
                         + (" ..." if len(deltas) > 30 else ""))
            lines.append(f"delta min={min(deltas)} max={max(deltas)} "
                         f"(expected {STEP_SAMPLES})")
            widths = sorted({r2["window_end_sample"] - r2["window_start_sample"] for r2 in rows})
            lines.append(f"all window widths: {widths}  (expected {WINDOW_SAMPLES})")
        latency = [r.get("backend_ms") for r in analysis if r.get("backend_ms") is not None]
        if latency:
            lines.append(f"backend_inference_ms  min={min(latency):.0f} max={max(latency):.0f} "
                         f"mean={sum(latency)/len(latency):.0f} (n={len(latency)})")

    ns = [r for r in rows if r["type"] == "no_speech"]
    if ns:
        diffs = []
        for r in ns:
            if r["rms_backend"] is not None and r["rms_expected"] is not None:
                diffs.append(abs(r["rms_backend"] - r["rms_expected"]))
        if diffs:
            lines.append(f"no_speech rms backend-vs-expected diffs: "
                         f"min={min(diffs):.2e} max={max(diffs):.2e} (n={len(diffs)})")
            lines.append("  -> diffs ~0 means the backend windowed the exact samples the client sent")

    lines.append("=" * 96)

    OUT_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))