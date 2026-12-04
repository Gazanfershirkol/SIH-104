#!/usr/bin/env python
"""NATURAL CONTIGUOUS WINDOW SWEEP (read-only experiment).

Sends audio/evaluation/genuine/real_001.wav ONCE through the existing
WebSocket stream with no looping, concatenation, or artificial splice.
Records every analysis response and compares against POST /analyze.

Produces: tests/results/natural_window_sweep.txt
"""

from __future__ import annotations

import asyncio
import io
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import websockets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
WAV_PATH = PROJECT_ROOT / "audio" / "evaluation" / "genuine" / "real_001.wav"
POST_URL = "http://127.0.0.1:8000/analyze?context_risk=0.0"
WS_URL = "ws://127.0.0.1:8000/ws/stream?context_risk=0.0"
OUT_FILE = PROJECT_ROOT / "tests" / "results" / "natural_window_sweep.txt"

SAMPLE_RATE = 16000
CHUNK_SAMPLES = 1600
BLOCK_S = CHUNK_SAMPLES / SAMPLE_RATE
WINDOW_SAMPLES = 64600
STEP_SAMPLES = 16000
SPEECH_RMS_THRESHOLD = 0.01


def rms(x: np.ndarray) -> float:
    return float(np.sqrt(np.mean(x.astype(np.float64) ** 2)))


def peak(x: np.ndarray) -> float:
    return float(np.max(np.abs(x)))


def silence_ratio(x: np.ndarray, threshold: float = 0.005) -> float:
    """Fraction of samples with absolute value below threshold."""
    return float(np.mean(np.abs(x) < threshold))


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
            f"rms_exp={row.get('rms_expected', float('nan')):.6f}",
            f"rms_calc={row.get('rms_calc', float('nan')):.6f}",
            f"peak={row.get('peak_calc', float('nan')):.6f}",
            f"sil={row.get('silence_ratio', float('nan')):.4f}",
            f"ms={row.get('backend_ms', float('nan')):.0f}",
        ]
    else:
        cols = [
            f"seq={row['sequence']}",
            f"[{row['window_start_sample']}-{row['window_end_sample']})",
            f"win={row['window_duration']}s",
            f"audio={row['audio_duration']}s",
            "NO_SPEECH",
            f"rms_exp={row.get('rms_expected', float('nan')):.6f}",
            f"rms_backend={row.get('rms_backend', float('nan')):.6f}",
        ]
    return "  ".join(cols)


async def get_post_baseline() -> dict | None:
    """POST /analyze on real_001.wav at context_risk=0.0."""
    import urllib.request
    try:
        boundary = "----VoxShieldSweepBoundary"
        body = b""
        with open(WAV_PATH, "rb") as f:
            file_data = f.read()
        body += f"--{boundary}\r\n".encode()
        body += b'Content-Disposition: form-data; name="file"; filename="real_001.wav"\r\n'
        body += b"Content-Type: audio/wav\r\n\r\n"
        body += file_data
        body += f"\r\n--{boundary}--\r\n".encode()
        req = urllib.request.Request(
            POST_URL,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
            method="POST",
        )
        resp = urllib.request.urlopen(req, timeout=30)
        return json.loads(resp.read())
    except Exception as e:
        print(f"[WARN] POST /analyze failed: {e}")
        return None


async def run() -> int:
    wav, sr = sf.read(str(WAV_PATH), dtype="float32")
    if wav.ndim != 1:
        print(f"ERROR: expected mono, got shape {wav.shape}")
        return 1
    if sr != SAMPLE_RATE:
        print(f"ERROR: expected {SAMPLE_RATE} Hz, got {sr} Hz")
        return 1

    n_full_chunks = wav.size // CHUNK_SAMPLES
    remainder = wav.size % CHUNK_SAMPLES
    total_chunks = n_full_chunks + (1 if remainder > 0 else 0)

    print(f"[source] file={WAV_PATH.name}")
    print(f"[source] samples={wav.size} sr={sr} dur={wav.size/sr:.4f}s")
    print(f"[source] chunks={total_chunks} (full={n_full_chunks} remainder={remainder})")
    print(f"[source] expected windows: {max(0, (wav.size - WINDOW_SAMPLES) // STEP_SAMPLES + 1)}")
    print()

    # Step 1: POST /analyze baseline
    print("[1/3] Running POST /analyze baseline...")
    post_result = await get_post_baseline()
    if post_result:
        print(f"  POST spoof_risk={post_result['aasist']['spoof_risk']:.2f}% "
              f"margin={post_result['aasist']['margin']:.4f} "
              f"sim={post_result['speaker']['similarity']:.4f} "
              f"match={post_result['speaker']['match']} "
              f"risk={post_result['risk']['score']:.2f}/{post_result['risk']['level']}")
    else:
        print("  POST /analyze unavailable")

    # Step 2: WebSocket sweep
    print("[2/3] Running WebSocket contiguous window sweep...")
    ws_messages = []

    async with websockets.connect(WS_URL) as ws:
        status = json.loads(await ws.recv())
        print(f"  [status] session={status.get('session_id')}")
        print(f"  [status] sr={status.get('sample_rate')} ch={status.get('channels')} fmt={status.get('sample_format')}")

        recv_done = asyncio.Event()

        async def collector():
            while not recv_done.is_set():
                try:
                    raw = await asyncio.wait_for(ws.recv(), timeout=2.0)
                    msg = json.loads(raw)
                    ws_messages.append(msg)
                    if msg.get("type") == "analysis":
                        seq = msg.get("sequence")
                        s = msg.get("aasist", {})
                        print(f"  [analysis] seq={seq} spoof={s.get('spoof_risk',0):.2f}% "
                              f"margin={s.get('margin',0):.4f} "
                              f"window=[{msg.get('window_start_sample')}-{msg.get('window_end_sample')})")
                    elif msg.get("type") == "no_speech":
                        print(f"  [no_speech] seq={msg.get('sequence')} "
                              f"window=[{msg.get('window_start_sample')}-{msg.get('window_end_sample')})")
                except asyncio.TimeoutError:
                    continue
                except websockets.exceptions.ConnectionClosed:
                    return

        recv_task = asyncio.create_task(collector())

        t0 = asyncio.get_running_loop().time()
        for i in range(n_full_chunks):
            s = i * CHUNK_SAMPLES
            chunk = wav[s:s + CHUNK_SAMPLES]
            await ws.send(chunk.tobytes())
            target = t0 + (i + 1) * BLOCK_S
            now = asyncio.get_running_loop().time()
            if now < target:
                await asyncio.sleep(target - now)

        if remainder > 0:
            chunk = wav[n_full_chunks * CHUNK_SAMPLES:]
            await ws.send(chunk.tobytes())

        print("  [send] All chunks sent. Waiting for final responses...")
        await asyncio.sleep(5.0)
        recv_done.set()
        await recv_task

    # Step 3: Process and format results
    print(f"[3/3] Processing {len(ws_messages)} messages...")

    rows = []
    for msg in ws_messages:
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
        if end <= wav.size:
            row["rms_expected"] = rms(wav[start:end])
        else:
            row["rms_expected"] = None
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
            if end <= wav.size:
                window_data = wav[start:end]
                row["rms_calc"] = rms(window_data)
                row["peak_calc"] = peak(window_data)
                row["silence_ratio"] = silence_ratio(window_data)
            else:
                row["rms_calc"] = None
                row["peak_calc"] = None
                row["silence_ratio"] = None
        rows.append(row)

    rows.sort(key=lambda r: r["window_start_sample"])

    analysis_rows = [r for r in rows if r["type"] == "analysis"]

    # Build report
    lines = []
    lines.append("=" * 110)
    lines.append("NATURAL CONTIGUOUS WINDOW SWEEP  --  real_001.wav (single pass, no splice)")
    lines.append("=" * 110)
    lines.append("")
    lines.append("--- FILE VERIFICATION ---")
    lines.append(f"Path           : {WAV_PATH}")
    lines.append(f"Sample rate    : {SAMPLE_RATE} Hz")
    lines.append(f"Samples        : {wav.size}")
    lines.append(f"Duration       : {wav.size / SAMPLE_RATE:.4f} s")
    lines.append(f"Channels       : 1 (mono)")
    lines.append(f"Format         : WAV PCM_16 -> float32")
    lines.append(f"File RMS       : {rms(wav):.6f}")
    lines.append(f"File peak      : {peak(wav):.6f}")
    lines.append(f"Chunks sent    : {total_chunks} x {CHUNK_SAMPLES} samples (last={CHUNK_SAMPLES if remainder==0 else remainder})")
    lines.append(f"Total sent     : {wav.size} samples ({wav.size/SAMPLE_RATE:.4f}s)")
    lines.append(f"Concatenation  : NONE -- single contiguous file, no loop")
    lines.append(f"Splice inserted: NO")
    lines.append("")
    lines.append("--- POST /analyze BASELINE (full file, context_risk=0.0) ---")
    if post_result:
        pa = post_result["aasist"]
        ps = post_result["speaker"]
        pr = post_result["risk"]
        lines.append(f"spoof_risk     : {pa['spoof_risk']:.2f}%")
        lines.append(f"margin         : {pa['margin']:.4f}")
        lines.append(f"spoof_logit    : {pa['spoof_logit']:.4f}")
        lines.append(f"bona_fide_logit: {pa['bona_fide_logit']:.4f}")
        lines.append(f"speaker sim    : {ps['similarity']:.4f}")
        lines.append(f"speaker match  : {ps['match']}")
        lines.append(f"risk score     : {pr['score']:.2f}")
        lines.append(f"risk level     : {pr['level']}")
        timing = post_result.get('timing')
        if timing:
            lines.append(f"timing         : aasist={timing.get('aasist_ms',0):.1f}ms "
                         f"speaker={timing.get('speaker_ms',0):.1f}ms "
                         f"fusion={timing.get('fusion_ms',0):.1f}ms")
        else:
            lines.append(f"timing         : (not included in response schema)")
    else:
        lines.append("(POST /analyze unavailable)")
    lines.append("")
    lines.append("--- WS PROTOCOL ---")
    lines.append(f"Endpoint       : {WS_URL}")
    lines.append(f"Chunk size     : {CHUNK_SAMPLES} samples ({BLOCK_S*1000:.0f}ms)")
    lines.append(f"Window size    : {WINDOW_SAMPLES} samples ({WINDOW_SAMPLES/SAMPLE_RATE:.4f}s)")
    lines.append(f"Step size      : {STEP_SAMPLES} samples ({STEP_SAMPLES/SAMPLE_RATE:.4f}s)")
    lines.append(f"Speech gate    : RMS >= {SPEECH_RMS_THRESHOLD}")
    lines.append(f"Context risk   : 0.0")
    lines.append("")
    lines.append("--- WS WINDOW RESULTS ---")
    lines.append("=" * 110)
    hdr = ("seq  window_start  window_end  win_dur  audio_dur  spoof%   margin   "
           "sim     match  risk      rms_exp      rms_calc     peak       sil      ms")
    lines.append(hdr)
    lines.append("=" * 110)
    for r in rows:
        lines.append(format_row(r))
    lines.append("=" * 110)

    # Window geometry verification
    lines.append("")
    lines.append("--- WINDOW GEOMETRY VERIFICATION ---")
    if len(analysis_rows) >= 2:
        starts = [r["window_start_sample"] for r in analysis_rows]
        deltas = [b - a for a, b in zip(starts, starts[1:])]
        widths = [r["window_end_sample"] - r["window_start_sample"] for r in analysis_rows]
        lines.append(f"window_start deltas: {deltas}")
        lines.append(f"delta min={min(deltas)} max={max(deltas)} (expected {STEP_SAMPLES})")
        lines.append(f"all window widths : {widths} (expected {WINDOW_SAMPLES})")
        all_step_ok = all(d == STEP_SAMPLES for d in deltas)
        all_width_ok = all(w == WINDOW_SAMPLES for w in widths)
        lines.append(f"Step correctness  : {'PASS' if all_step_ok else 'FAIL'}")
        lines.append(f"Width correctness : {'PASS' if all_width_ok else 'FAIL'}")
    elif len(analysis_rows) == 1:
        w = analysis_rows[0]["window_end_sample"] - analysis_rows[0]["window_start_sample"]
        lines.append(f"Single window width: {w} (expected {WINDOW_SAMPLES})")
        lines.append(f"Width correctness  : {'PASS' if w == WINDOW_SAMPLES else 'FAIL'}")
    else:
        lines.append("No analysis windows to verify.")

    # First window vs POST comparison
    lines.append("")
    lines.append("--- FIRST WS WINDOW vs POST /analyze COMPARISON ---")
    if post_result and analysis_rows:
        fw = analysis_rows[0]
        fa = fw["aasist"]
        fs = fw["speaker"]
        fr = fw["risk"]
        pa2 = post_result["aasist"]
        ps2 = post_result["speaker"]
        pr2 = post_result["risk"]
        lines.append(f"{'Metric':<20} {'WS Window 1':>15} {'POST /analyze':>15} {'Match':>8}")
        lines.append("-" * 60)
        lines.append(f"{'spoof_risk':<20} {fa['spoof_risk']:>15.2f} {pa2['spoof_risk']:>15.2f} {'YES' if abs(fa['spoof_risk'] - pa2['spoof_risk']) < 0.01 else 'NO':>8}")
        lines.append(f"{'margin':<20} {fa['margin']:>15.4f} {pa2['margin']:>15.4f} {'YES' if abs(fa['margin'] - pa2['margin']) < 0.01 else 'NO':>8}")
        lines.append(f"{'speaker_sim':<20} {fs['similarity']:>15.4f} {ps2['similarity']:>15.4f} {'YES' if abs(fs['similarity'] - ps2['similarity']) < 0.01 else 'NO':>8}")
        lines.append(f"{'speaker_match':<20} {str(fs['match']):>15} {str(ps2['match']):>15} {'YES' if fs['match'] == ps2['match'] else 'NO':>8}")
        lines.append(f"{'risk_score':<20} {fr['score']:>15.2f} {pr2['score']:>15.2f} {'YES' if abs(fr['score'] - pr2['score']) < 0.01 else 'NO':>8}")
        lines.append(f"{'risk_level':<20} {fr['level']:>15} {pr2['level']:>15} {'YES' if fr['level'] == pr2['level'] else 'NO':>8}")
        exact_match = (
            abs(fa['spoof_risk'] - pa2['spoof_risk']) < 0.01
            and abs(fa['margin'] - pa2['margin']) < 0.01
            and abs(fs['similarity'] - ps2['similarity']) < 0.01
            and fs['match'] == ps2['match']
        )
        lines.append(f"\nFirst WS window MATCHES POST /analyze: {'YES' if exact_match else 'NO'}")
        if not exact_match:
            lines.append("NOTE: POST /analyze loads file via soundfile; WS sends raw float32 chunks.")
            lines.append("Minor differences may arise from WAV header decoding vs raw stream.")
    else:
        lines.append("Cannot compare: missing POST or WS result.")

    # Summary statistics
    lines.append("")
    lines.append("--- SUMMARY ---")
    lines.append(f"Total responses   : {len(rows)}  (analysis={len(analysis_rows)} "
                 f"no_speech={sum(1 for r in rows if r['type'] == 'no_speech')})")

    if analysis_rows:
        spoofs = [r["aasist"]["spoof_risk"] for r in analysis_rows]
        margins = [r["aasist"]["margin"] for r in analysis_rows]
        sims = [r["speaker"]["similarity"] for r in analysis_rows]
        matches = [r["speaker"]["match"] for r in analysis_rows]
        risks = [r["risk"]["score"] for r in analysis_rows]
        levels = [r["risk"]["level"] for r in analysis_rows]

        lines.append(f"spoof_risk sequence ({len(spoofs)}): "
                     + ", ".join(f"{s:.2f}" for s in spoofs))
        lines.append(f"spoof_risk min={min(spoofs):.2f} max={max(spoofs):.2f} "
                     f"mean={sum(spoofs)/len(spoofs):.2f} range={max(spoofs)-min(spoofs):.2f}")
        lines.append(f"margin    min={min(margins):.4f} max={max(margins):.4f} "
                     f"mean={sum(margins)/len(margins):.4f}")
        lines.append(f"similarity min={min(sims):.4f} max={max(sims):.4f}")
        lines.append(f"match True={sum(1 for m in matches if m)} "
                     f"False={sum(1 for m in matches if not m)}  "
                     f"transitions={sum(1 for a, b in zip(matches, matches[1:]) if a != b)}")
        lines.append("risk levels: " + json.dumps({lvl: levels.count(lvl) for lvl in sorted(set(levels))}))

        # Extreme windows
        ge90 = [(i+1, r) for i, r in enumerate(analysis_rows) if r["aasist"]["spoof_risk"] >= 90]
        le10 = [(i+1, r) for i, r in enumerate(analysis_rows) if r["aasist"]["spoof_risk"] <= 10]
        lines.append("")
        lines.append(f"Windows with spoof_risk >= 90%: {len(ge90)}")
        for idx, r in ge90:
            lines.append(f"  seq={r['sequence']} [{r['window_start_sample']}-{r['window_end_sample']}) "
                         f"spoof={r['aasist']['spoof_risk']:.2f}% margin={r['aasist']['margin']:.4f} "
                         f"rms={r.get('rms_calc',0):.6f} peak={r.get('peak_calc',0):.6f} "
                         f"sil={r.get('silence_ratio',0):.4f}")
        lines.append(f"Windows with spoof_risk <= 10%: {len(le10)}")
        for idx, r in le10:
            lines.append(f"  seq={r['sequence']} [{r['window_start_sample']}-{r['window_end_sample']}) "
                         f"spoof={r['aasist']['spoof_risk']:.2f}% margin={r['aasist']['margin']:.4f} "
                         f"rms={r.get('rms_calc',0):.6f} peak={r.get('peak_calc',0):.6f} "
                         f"sil={r.get('silence_ratio',0):.4f}")

        # Swings
        lines.append("")
        lines.append("--- AASIST INSTABILITY ANALYSIS ---")
        swings = []
        for i in range(len(analysis_rows) - 1):
            delta = abs(analysis_rows[i+1]["aasist"]["spoof_risk"] - analysis_rows[i]["aasist"]["spoof_risk"])
            if delta > 20:
                swings.append((analysis_rows[i], analysis_rows[i+1], delta))
        lines.append(f"Large swings (>20% between adjacent windows): {len(swings)}")
        for a, b, d in swings:
            lines.append(f"  seq {a['sequence']}->{b['sequence']}: "
                         f"{a['aasist']['spoof_risk']:.2f}% -> {b['aasist']['spoof_risk']:.2f}% "
                         f"(delta={d:.2f}%)")

        # Acoustic characteristics at boundaries
        lines.append("")
        lines.append("--- ACOUSTIC BOUNDARY ANALYSIS ---")
        lines.append("Comparing consecutive windows for energy/transient changes:")
        for i in range(len(analysis_rows) - 1):
            r1 = analysis_rows[i]
            r2 = analysis_rows[i + 1]
            s1 = r1["window_start_sample"]
            e1 = r1["window_end_sample"]
            s2 = r2["window_start_sample"]
            e2 = r2["window_end_sample"]
            # New audio entering window (the step region)
            step_start = e1 - STEP_SAMPLES
            step_end = e1
            if step_end <= wav.size:
                step_region = wav[step_start:step_end]
                step_rms = rms(step_region)
                step_peak = peak(step_region)
                step_sil = silence_ratio(step_region)
            else:
                step_rms = step_peak = step_sil = float('nan')
            # Old audio leaving window
            leaving_region = wav[s1:s1 + STEP_SAMPLES] if s1 + STEP_SAMPLES <= wav.size else None
            leaving_rms = rms(leaving_region) if leaving_region is not None else float('nan')

            spoof_delta = r2["aasist"]["spoof_risk"] - r1["aasist"]["spoof_risk"]
            lines.append(f"  seq {r1['sequence']}->{r2['sequence']}: "
                         f"spoof {r1['aasist']['spoof_risk']:.2f}->{r2['aasist']['spoof_risk']:.2f} "
                         f"(d={spoof_delta:+.2f})  "
                         f"entering_rms={step_rms:.4f} leaving_rms={leaving_rms:.4f} "
                         f"entering_sil={step_sil:.4f}")

        # Backend latency
        latency = [r.get("backend_ms") for r in analysis_rows if r.get("backend_ms") is not None]
        if latency:
            lines.append("")
            lines.append("--- BACKEND LATENCY ---")
            lines.append(f"min={min(latency):.0f}ms max={max(latency):.0f}ms "
                         f"mean={sum(latency)/len(latency):.0f}ms (n={len(latency)})")

    # No-speech RMS validation
    ns = [r for r in rows if r["type"] == "no_speech"]
    if ns:
        lines.append("")
        lines.append("--- NO_SPEECH WINDOWS ---")
        for r in ns:
            lines.append(f"  seq={r['sequence']} [{r['window_start_sample']}-{r['window_end_sample']}) "
                         f"rms_backend={r['rms_backend']:.8f} rms_expected={r['rms_expected']:.8f}")

    # Classification
    lines.append("")
    lines.append("=" * 110)
    lines.append("CLASSIFICATION")
    lines.append("=" * 110)
    if analysis_rows:
        spoofs = [r["aasist"]["spoof_risk"] for r in analysis_rows]
        extreme_hi = sum(1 for s in spoofs if s >= 90)
        extreme_lo = sum(1 for s in spoofs if s <= 10)
        swings_count = len(swings) if 'swings' in dir() else 0
        has_instability = (max(spoofs) - min(spoofs)) > 20

        lines.append(f"AASIST instability present: {'YES' if has_instability else 'NO'} "
                     f"(range={max(spoofs)-min(spoofs):.2f}%)")
        lines.append(f"Extreme high (>=90%) windows: {extreme_hi}/{len(analysis_rows)}")
        lines.append(f"Extreme low  (<=10%) windows: {extreme_lo}/{len(analysis_rows)}")
        lines.append("")

        if has_instability:
            lines.append("Evidence points to: B. natural window content is sufficient to trigger instability")
            lines.append("")
            lines.append("This file is a single contiguous genuine recording (no artificial splice).")
            lines.append("The AASIST spoof_risk varies dramatically across overlapping windows of")
            lines.append("the same uninterrupted recording. The instability is NOT caused by the")
            lines.append("6-second pass-boundary artifact observed in the replay probe.")
            lines.append("")
            lines.append("Causal attribution: Cause not established from this experiment alone.")
            lines.append("The instability correlates with specific window contents (acoustic")
            lines.append("characteristics of the speech in each 4.04s window), but correlation")
            lines.append("does not establish causation. Further controlled experiments needed.")
        else:
            lines.append("Evidence points to: D. backend transport/preprocessing problem is ruled out")
            lines.append("AASIST results are stable across all windows of this genuine recording.")
            lines.append("Previous instability was caused by the artificial splice (pass boundary).")
    else:
        lines.append("Insufficient evidence: no analysis windows produced.")

    lines.append("")
    lines.append("=" * 110)
    lines.append("END OF NATURAL CONTIGUOUS WINDOW SWEEP")
    lines.append("=" * 110)

    report = "\n".join(lines) + "\n"
    OUT_FILE.write_text(report, encoding="utf-8")
    print(report)
    print(f"\nResults written to: {OUT_FILE}")
    return 0


if __name__ == "__main__":
    sys.exit(asyncio.run(run()))
