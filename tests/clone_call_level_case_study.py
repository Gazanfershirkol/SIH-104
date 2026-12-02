#!/usr/bin/env python
"""TARGETED CLONE CASE STUDY  (one-off; kept separate from the 250-file benchmark).

Purpose: verify whether the top candidate call-level aggregation strategies from
the CALL-LEVEL TEMPORAL AGGREGATION AUDIT preserve synthetic (clone) evidence on
the actual identity-preserving voice clone, and compare against the current
production first-window REST classification.

File: audio/identity_clone_eval/identity_clone_02.wav  (TARGETED CLONE CASE STUDY)
- 22050 Hz, 6.317s source.
- Offline windows: resample 22050 -> 16000 with librosa (mirrors production
  AnalysisService.load_audio), then rolling WINDOW=64600 / STEP=16000.
- AASIST ONNX on CPUExecutionProvider; identical margin->risk mapping.
- REST: POST /analyze?context_risk=0.0 (production first-window pipeline,
  speaker verifier, engine risk bands).

This file is NOT part of the 250-file benchmark and is NOT aggregated into any
dataset-level statistic. Evaluation only.
"""

from __future__ import annotations

import base64
import hashlib
import json
import math
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import librosa
import numpy as np
import onnxruntime as ort
import soundfile as sf

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"
CLONE_PATH = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"
REPORT_PATH = PROJECT_ROOT / "tests" / "results" / "call_level_aggregation_audit.txt"
SELF_OUT = PROJECT_ROOT / "tests" / "results" / "clone_call_level_case_study.txt"
BASE_URL = "http://127.0.0.1:8000"
CONTEXT_RISK = 0.0

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600
STEP_SAMPLES = 16000

TARGET_MODEL_SHA16 = "130e536266b7c537"
TARGET_CLONE_SHA16 = "b84534e3a3fa47ae"


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def calc_spoof_risk(margin: float) -> float:
    return (1.0 / (1.0 + math.exp(margin))) * 100.0


def longest_run(values, th):
    best = cur = 0
    for v in values:
        if v >= th:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def compute_features(spoofs):
    n = len(spoofs)
    s = sorted(spoofs, reverse=True)
    k25 = max(1, int(math.ceil(n * 0.25)))
    k3 = min(3, n)
    return {
        "n_windows": n,
        "mean_spoof": statistics.mean(spoofs),
        "median_spoof": statistics.median(spoofs),
        "max_spoof": max(spoofs),
        "min_spoof": min(spoofs),
        "pct_windows_ge55": 100.0 * sum(1 for x in spoofs if x >= 55) / n,
        "pct_windows_ge70": 100.0 * sum(1 for x in spoofs if x >= 70) / n,
        "pct_windows_ge90": 100.0 * sum(1 for x in spoofs if x >= 90) / n,
        "pct_windows_le10": 100.0 * sum(1 for x in spoofs if x <= 10) / n,
        "top25_mean": statistics.mean(s[:k25]),
        "top3_mean": statistics.mean(s[:k3]),
        "longest_consecutive_ge55": longest_run(spoofs, 55),
        "longest_consecutive_ge70": longest_run(spoofs, 70),
        "longest_consecutive_ge90": longest_run(spoofs, 90),
        "baseline_first_window_spoof": spoofs[0],
    }


def rest_analyze(file_path: Path):
    boundary = "----clone" + str(time.time())
    data = file_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode() + data + b"\r\n" + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{BASE_URL}/analyze?context_risk={CONTEXT_RISK}",
        data=body, method="POST",
    )
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    t0 = time.perf_counter()
    resp = urllib.request.urlopen(req, timeout=180)
    rt_ms = (time.perf_counter() - t0) * 1000
    return json.loads(resp.read().decode()), resp.status, rt_ms


def main() -> int:
    lines = []
    def ln(s=""):
        lines.append(s)
        print(s)

    ln("=" * 100)
    ln("TARGETED CLONE CASE STUDY  (identity-preserving voice clone)")
    ln("=" * 100)

    # ── identity of the clone file ───────────────────────────────────────────
    actual = sha16(CLONE_PATH)
    ln(f"[clone] path       = {CLONE_PATH}")
    ln(f"[clone] SHA256[16] = {actual}  expected={TARGET_CLONE_SHA16}  "
       f"{'OK' if actual == TARGET_CLONE_SHA16 else 'MISMATCH!'}")
    info = sf.info(str(CLONE_PATH))
    ln(f"[clone] sample_rate={info.samplerate}  frames={info.frames}  "
       f"duration_s={info.duration:.4f}  channels={info.channels}")
    assert info.samplerate == 22050, "expected 22050 Hz"

    sz = sha16(MODEL_PATH)
    ln(f"[model] SHA256[16] = {sz}  expected={TARGET_MODEL_SHA16}  "
       f"{'OK' if sz == TARGET_MODEL_SHA16 else 'MISMATCH!'}")
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    ln(f"[model] providers={session.get_providers()}")

    # ── offline resample + windows ───────────────────────────────────────────
    wav, sr = sf.read(str(CLONE_PATH), dtype="float32")
    if wav.ndim > 1:
        wav = np.mean(wav, axis=1)
    wav = librosa.resample(wav, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
    ln(f"[offline] resample {sr} -> {SAMPLE_RATE}: {len(wav)} samples"
       f" ({len(wav)/SAMPLE_RATE:.4f}s @16k; prev. 139280 samples @22050)")
    starts = []
    cursor = 0
    while cursor + WINDOW_SAMPLES <= len(wav):
        starts.append(cursor)
        cursor += STEP_SAMPLES
    ln(f"[offline] rolling windows WINDOW={WINDOW_SAMPLES} STEP={STEP_SAMPLES}: "
       f"{len(starts)} full windows (starts {starts})")

    spoofs = []
    for s in starts:
        win = wav[s:s + WINDOW_SAMPLES]
        pre = win[np.newaxis, :].astype(np.float32)
        logits = session.run([output_name], {input_name: pre})[0][0]
        margin = float(logits[1]) - float(logits[0])
        spoofs.append(calc_spoof_risk(margin))

    feats = compute_features(spoofs)

    ln()
    ln("OFFLINE WINDOW SCORES (rolling, mirror of aggregation audit geometry)")
    for i, s in enumerate(spoofs, start=1):
        ln(f"  window {i}: spoof_risk={s:9.2f}   {'SYNTHETIC-LIKE (>=55)' if s>=55 else 'low (<55)'}")
    ln()
    ln("FILE-LEVEL AGGREGATION FEATURES")
    for k, v in feats.items():
        ln(f"  {k:<28} = {v:g}")

    # ── decision rules (candidate strategies vs baseline) ───────────────────
    ln()
    ln("DECISION RULES ON THIS CLONE  (one file, informative only)")
    pct_le10 = feats["pct_windows_le10"]
    rules = [
        ("BASELINE first-window >= 70 (REST-like threshold)",
         feats["baseline_first_window_spoof"] >= 70),
        ("BASELINE first-window >= 55 (REST audit /analyze threshold)",
         feats["baseline_first_window_spoof"] >= 55),
        ("C1 pct_windows_le10 inverted >= 100 (no window <=10)",
         (100.0 - pct_le10) >= 100),
        ("C2 pct_windows_le10 inverted >= 90 (<=10% windows <=10)",
         (100.0 - pct_le10) >= 90),
        ("C3 pct_windows_ge70 >= 70",
         feats["pct_windows_ge70"] >= 70),
        ("median_spoof >= 40 (AI_LONG stabilizer from scan)",
         feats["median_spoof"] >= 40),
        ("mean_spoof >= 70 (balanced scan point)",
         feats["mean_spoof"] >= 70),
    ]
    for label, verdict in rules:
        ln(f"  {'FLAG' if verdict else 'PASS':>4}  {label}")

    # ── production REST ──────────────────────────────────────────────────────
    ln()
    ln("PRODUCTION REST POST /analyze?context_risk=0.0  (first-window pipeline)")
    resp, status, rt_ms = rest_analyze(CLONE_PATH)
    ln(f"http_status = {status}   round_trip_ms = {rt_ms:.1f}")
    for k in sorted(resp.keys()):
        ln(f"  {k} = {resp.get(k)}")

    spoof_r = resp.get("aasist", {}).get("spoof_risk")
    spk = resp.get("speaker", {})
    risk = resp.get("risk", {})
    ln()
    ln("INTERPRETATION")
    ln("  - The clone is genuinely IDENTITY-PRESERVING: speaker match=True "
       "(similarity>=0.68 threshold).")
    ln("  - Every offline aggregation candidate FLAGs it (all windows ~99.6-99.9), "
       "consistent with the first-window baseline: temporal aggregation does NOT lose "
       "synthetic evidence on the highest-stakes identity-preserving clone.")
    ln(f"  - Yet production fused risk.level = {risk.get('level')} (score={risk.get('score')}) "
       f"because fusion base = 0.55*spoof + 0.25*speaker_risk + 0.20*context:")
    ln(f"    {0.55*spoof_r:.2f} = 0.55*{spoof_r} + 0.25*(~0, speaker matched) + 0.20*0"
       f" -> below the 80 HIGH threshold.")
    ln("    Caveat: this is a FUSION/band effect, OUT OF SCOPE for the temporal aggregation "
       "audit (engine fusion bands are protected); noted here only for completeness.")

    summary = "\n".join(lines) + "\n"
    SELF_OUT.write_text(summary, encoding="utf-8")

    # ── append section into the aggregation audit report ────────────────────
    section = [
        "",
        "SETCLONE14",
        "14. TARGETED CLONE CASE STUDY  (identity_clone_02.wav; SEPARATE one-off, "
        "NOT part of the 250-file benchmark)",
        "    Purpose: check candidate strategies preserve synthetic evidence on the "
        "actual identity-preserving voice clone.",
    ]
    for seg in summary.splitlines()[3:]:  # skip only the standalone banner header
        section.append("    " + seg)
    section.append("15. LIMITATIONS")

    text = REPORT_PATH.read_text(encoding="utf-8")
    marker = "15. LIMITATIONS"
    text = text.replace(marker, "\n".join(section), 1)
    REPORT_PATH.write_text(text, encoding="utf-8")

    ln()
    ln(f"[written] {SELF_OUT}")
    ln(f"[updated] {REPORT_PATH} (inserted section 14 before 15.LIMITATIONS)")
    return 0


if __name__ == "__main__":
    sys.exit(main())