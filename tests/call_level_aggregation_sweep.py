#!/usr/bin/env python
"""CALL-LEVEL TEMPORAL AGGREGATION AUDIT - STAGE 1: WINDOW SWEEP.

Offline AASIST sweep over ALL 250 evaluation_v2 files, computing every
window's spoof risk with the EXACT production geometry (WINDOW=64600,
STEP=16000) and the existing AASIST ONNX model on CPUExecutionProvider
(backend owns the GPU).

- Files >= 64600 samples: all valid rolling windows (NATURAL_WINDOWS).
- Files <  64600 samples: production zero-padding exactly once
                          (PADDED_SINGLE_WINDOW), one window.

Computes the 17 call/file-level aggregation features per file and writes
tests/results/call_level_aggregation_audit.csv (one row per file, 250 rows).

Evaluation only. No production code is modified.
"""

from __future__ import annotations

import csv
import hashlib
import math
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"
EVAL_V2 = PROJECT_ROOT / "audio" / "evaluation_v2"
GENUINE_DIR = EVAL_V2 / "genuine"
SYNTHETIC_DIR = EVAL_V2 / "synthetic"
MANIFEST_PATH = EVAL_V2 / "source_manifest.csv"
OUT_CSV = PROJECT_ROOT / "tests" / "results" / "call_level_aggregation_audit.csv"

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600
STEP_SAMPLES = 16000

TARGET_MODEL_SHA16 = "130e536266b7c537"


def calc_spoof_risk(margin: float) -> float:
    return (1.0 / (1.0 + math.exp(margin))) * 100.0


def prepare_audio(audio: np.ndarray) -> np.ndarray:
    """Replica of AASISTDetector.prepare_audio (identical preprocessing)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if len(audio) < WINDOW_SAMPLES:
        audio = np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))
    else:
        audio = audio[:WINDOW_SAMPLES]
    return audio[np.newaxis, :].astype(np.float32)


def longest_run(values: list[float], th: float) -> int:
    best = cur = 0
    for v in values:
        if v >= th:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def compute_features(spoofs: list[float]) -> dict:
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
        "std_spoof": statistics.pstdev(spoofs),
        "pct_windows_ge55": 100.0 * sum(1 for x in spoofs if x >= 55) / n,
        "pct_windows_ge70": 100.0 * sum(1 for x in spoofs if x >= 70) / n,
        "pct_windows_ge90": 100.0 * sum(1 for x in spoofs if x >= 90) / n,
        "pct_windows_le10": 100.0 * sum(1 for x in spoofs if x <= 10) / n,
        "count_windows_ge55": sum(1 for x in spoofs if x >= 55),
        "count_windows_ge70": sum(1 for x in spoofs if x >= 70),
        "count_windows_ge90": sum(1 for x in spoofs if x >= 90),
        "top25_mean": statistics.mean(s[:k25]),
        "top3_mean": statistics.mean(s[:k3]),
        "longest_consecutive_ge55": longest_run(spoofs, 55),
        "longest_consecutive_ge70": longest_run(spoofs, 70),
        "longest_consecutive_ge90": longest_run(spoofs, 90),
    }


def main() -> int:
    t0 = time.perf_counter()
    print("[model] " + str(MODEL_PATH))
    actual_sha = hashlib.sha256(MODEL_PATH.read_bytes()).hexdigest()[:16]
    print(f"[model] SHA256[16]={actual_sha}  expected={TARGET_MODEL_SHA16}  "
          f"{'OK' if actual_sha == TARGET_MODEL_SHA16 else 'MISMATCH!'}")
    print("[provider] CPUExecutionProvider (backend owns GPU)")

    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    print(f"[load] providers={session.get_providers()}  ({time.perf_counter()-t0:.2f}s)")
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    with open(MANIFEST_PATH, encoding="utf-8-sig") as fh:
        manifest = {r["normalized_filename"]: r for r in csv.DictReader(fh)}

    files = sorted(GENUINE_DIR.glob("*.wav")) + sorted(SYNTHETIC_DIR.glob("*.wav"))
    print(f"[dataset] genuine={len(sorted(GENUINE_DIR.glob('*.wav')))}  "
          f"synthetic={len(sorted(SYNTHETIC_DIR.glob('*.wav')))}  total={len(files)}")
    assert len(files) == 250, "expected 250 benchmark files"

    rows = []
    total_windows = 0
    n_natural = 0
    n_padded = 0

    for idx, fp in enumerate(files, start=1):
        meta = manifest[fp.name]
        wav, sr = sf.read(str(fp), dtype="float32")
        assert sr == SAMPLE_RATE, f"{fp.name}: sr={sr}"

        duration_s = round(wav.size / sr, 4)

        if wav.size >= WINDOW_SAMPLES:
            starts = []
            cursor = 0
            while cursor + WINDOW_SAMPLES <= wav.size:
                starts.append(cursor)
                cursor += STEP_SAMPLES
            window_mode = "NATURAL_WINDOWS"
            n_natural += 1
            windows = [wav[s:s + WINDOW_SAMPLES] for s in starts]
        else:
            window_mode = "PADDED_SINGLE_WINDOW"
            n_padded += 1
            starts = [0]
            windows = [prepare_audio(wav)[0]]

        spoofs = []
        for win in windows:
            pre = win[np.newaxis, :].astype(np.float32) if win.shape[0] == WINDOW_SAMPLES else prepare_audio(win)
            if pre.shape != (1, WINDOW_SAMPLES):
                pre = prepare_audio(win)
            logits = session.run([output_name], {input_name: pre})[0][0]
            margin = float(logits[1]) - float(logits[0])
            spoofs.append(calc_spoof_risk(margin))

        feats = compute_features(spoofs)
        total_windows += feats["n_windows"]

        row = {
            "file": fp.name,
            "class": meta["class"],
            "source_group": meta["source_group"],
            "language": meta["language"],
            "duration_s": duration_s,
            "window_mode": window_mode,
            "n_windows": feats["n_windows"],
            "mean_spoof": round(feats["mean_spoof"], 4),
            "median_spoof": round(feats["median_spoof"], 4),
            "max_spoof": round(feats["max_spoof"], 4),
            "min_spoof": round(feats["min_spoof"], 4),
            "std_spoof": round(feats["std_spoof"], 4),
            "pct_windows_ge55": round(feats["pct_windows_ge55"], 3),
            "pct_windows_ge70": round(feats["pct_windows_ge70"], 3),
            "pct_windows_ge90": round(feats["pct_windows_ge90"], 3),
            "pct_windows_le10": round(feats["pct_windows_le10"], 3),
            "count_windows_ge55": feats["count_windows_ge55"],
            "count_windows_ge70": feats["count_windows_ge70"],
            "count_windows_ge90": feats["count_windows_ge90"],
            "top25_mean": round(feats["top25_mean"], 4),
            "top3_mean": round(feats["top3_mean"], 4),
            "longest_consecutive_ge55": feats["longest_consecutive_ge55"],
            "longest_consecutive_ge70": feats["longest_consecutive_ge70"],
            "longest_consecutive_ge90": feats["longest_consecutive_ge90"],
            "baseline_first_window_spoof": round(spoofs[0], 4),
        }
        rows.append(row)

        if idx % 25 == 0 or idx == len(files):
            print(f"  ...{idx}/250  windows_so_far={total_windows}  "
                  f"nat={n_natural} pad={n_padded}  {time.perf_counter()-t0:.1f}s")

    # deterministic order + write CSV
    rows.sort(key=lambda r: r["file"])
    cols = list(rows[0].keys())
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    print(f"\n[sweep done] files={len(rows)}  total_windows={total_windows}  "
          f"n_natural={n_natural}  n_padded={n_padded}")
    print(f"[written] {OUT_CSV}")
    print(f"[runtime] {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())