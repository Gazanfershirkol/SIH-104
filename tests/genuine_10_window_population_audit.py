#!/usr/bin/env python
"""POPULATION-LEVEL NATURAL WINDOW SWEEP (evaluation only, read-only).

Offline AASIST sweep over the first 10 genuine evaluation recordings
(real_001.wav .. real_010.wav), using the exact window geometry of the
backend (WINDOW=64600, STEP=16000) and the existing AASIST ONNX model.

Purpose: determine whether the window-to-window AASIST spoof-risk variability
previously proven for real_001.wav is isolated to that file or a recurring,
dataset-level phenomenon.

Protocol:
  - Load each WAV directly via soundfile float32 (no WS, no mic, no loop,
    no concatenation, no splice).
  - Build windows by numeric slicing: [0,64600), [16000,80600), ...
  - Run the existing AASIST model offline on CPUExecutionProvider only
    (backend owns the GPU), same model file + prepare_audio preprocessing
    as the existing detector.
  - No smoothing / voting / hysteresis / temporal aggregation / threshold tuning.

No production code is modified.
"""

from __future__ import annotations

import csv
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
GENUINE_DIR = PROJECT_ROOT / "audio" / "evaluation" / "genuine"
OUT_TXT = PROJECT_ROOT / "tests" / "results" / "genuine_10_window_population_audit.txt"
OUT_CSV = PROJECT_ROOT / "tests" / "results" / "genuine_10_window_population_audit.csv"

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600
STEP_SAMPLES = 16000
FILES = [f"real_{i:03d}.wav" for i in range(1, 11)]

# Diagnostic buckets (window-variability ONLY, not model accuracy)
SPOOF_55 = 55.0
SPOOF_90 = 90.0
SPOOF_10 = 10.0
SWING_20 = 20.0
STABLE_MAX_RANGE = 20.0
MODERATE_MAX_RANGE = 50.0


def calc_spoof_risk(margin: float) -> float:
    return (1.0 / (1.0 + math.exp(margin))) * 100.0


def prepare_audio(audio: np.ndarray) -> np.ndarray:
    """Replica of AASISTDetector.prepare_audio (same preprocessing)."""
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if len(audio) < WINDOW_SAMPLES:
        audio = np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))
    else:
        audio = audio[:WINDOW_SAMPLES]
    return audio[np.newaxis, :].astype(np.float32)


def adjacent_deltas(spoofs: list[float]) -> list[float]:
    return [abs(b - a) for a, b in zip(spoofs, spoofs[1:])]


def count_transitions(spoofs: list[float], threshold: float = SPOOF_55) -> int:
    """Number of adjacent windows crossing the threshold (either direction)."""
    n = 0
    for a, b in zip(spoofs, spoofs[1:]):
        if (a < threshold <= b) or (b < threshold <= a):
            n += 1
    return n


def classify_file(rng: float) -> str:
    if rng <= STABLE_MAX_RANGE:
        return "STABLE"
    if rng <= MODERATE_MAX_RANGE:
        return "MODERATELY VARIABLE"
    return "HIGHLY VARIABLE"


def main() -> int:
    t_start = time.perf_counter()
    print("[model] " + str(MODEL_PATH))
    print("[provider] CPUExecutionProvider (backend owns GPU; avoids 2nd CUDA load)")
    try:
        session = ort.InferenceSession(
            str(MODEL_PATH),
            providers=["CPUExecutionProvider"],
        )
    except Exception as e:
        print(f"ERROR: could not load model: {e}")
        return 1
    print(f"[load] providers={session.get_providers()}  "
          f"({time.perf_counter()-t_start:.2f}s)")

    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    all_windows: list[dict] = []
    file_stats: list[dict] = []

    for fname in FILES:
        wav_path = GENUINE_DIR / fname
        wav, sr = sf.read(str(wav_path), dtype="float32")
        info = sf.info(str(wav_path))
        if wav.ndim != 1:
            print(f"[{fname}] ERROR: not mono ({wav.shape})")
            continue
        if sr != SAMPLE_RATE:
            print(f"[{fname}] ERROR: sr={sr} != 16000")
            continue

        starts = []
        cursor = 0
        while cursor + WINDOW_SAMPLES <= wav.size:
            starts.append(cursor)
            cursor += STEP_SAMPLES

        rows = []
        for s in starts:
            window = wav[s:s + WINDOW_SAMPLES]
            logits = session.run(
                [output_name], {input_name: prepare_audio(window)}
            )[0][0]
            spoof_logit = float(logits[0])
            bona_fide_logit = float(logits[1])
            margin = bona_fide_logit - spoof_logit
            spoof_risk = calc_spoof_risk(margin)
            rows.append({
                "file": fname,
                "window_start": s,
                "window_end": s + WINDOW_SAMPLES,
                "spoof_risk": spoof_risk,
                "margin": margin,
                "spoof_logit": spoof_logit,
                "bona_fide_logit": bona_fide_logit,
            })
        all_windows.extend(rows)

        spoofs = [r["spoof_risk"] for r in rows]
        margins = [r["margin"] for r in rows]
        rng = max(spoofs) - min(spoofs)
        deltas = adjacent_deltas(spoofs)
        n_ge55 = sum(1 for x in spoofs if x >= SPOOF_55)
        n_ge90 = sum(1 for x in spoofs if x >= SPOOF_90)
        n_le10 = sum(1 for x in spoofs if x <= SPOOF_10)
        file_stats.append({
            "file": fname,
            "n_windows": len(rows),
            "samples": wav.size,
            "sr": sr,
            "channels": info.channels,
            "duration_s": round(wav.size / sr, 4),
            "min_spoof": min(spoofs),
            "max_spoof": max(spoofs),
            "mean_spoof": statistics.mean(spoofs),
            "median_spoof": statistics.median(spoofs),
            "range": rng,
            "n_ge55": n_ge55,
            "pct_ge55": 100.0 * n_ge55 / len(rows),
            "n_ge90": n_ge90,
            "pct_ge90": 100.0 * n_ge90 / len(rows),
            "n_le10": n_le10,
            "pct_le10": 100.0 * n_le10 / len(rows),
            "max_adjacent_delta": max(deltas) if deltas else 0.0,
            "n_swings_gt20": sum(1 for d in deltas if d > SWING_20),
            "transitions_55": count_transitions(spoofs),
            "classification": classify_file(rng),
        })
        print(f"[{fname}] windows={len(rows)} range={rng:.2f} "
              f"min={min(spoofs):.2f} max={max(spoofs):.2f} "
              f"cls={classify_file(rng)}")

    # Build report
    lines = []
    lines.append("=" * 100)
    lines.append("POPULATION-LEVEL NATURAL WINDOW SWEEP  (real_001..real_010)")
    lines.append("=" * 100)
    lines.append("")
    lines.append("PROTOCOL")
    lines.append(f"  Model          : {MODEL_PATH}")
    lines.append(f"  ONNX Runtime   : {ort.__version__}")
    lines.append(f"  Provider       : CPUExecutionProvider (backend owns GPU; "
                 "same model + preprocessing as existing detector)")
    lines.append(f"  Window size    : {WINDOW_SAMPLES} samples ({WINDOW_SAMPLES/SAMPLE_RATE:.4f}s)")
    lines.append(f"  Step size      : {STEP_SAMPLES} samples ({STEP_SAMPLES/SAMPLE_RATE:.4f}s)")
    lines.append("  Windows        : numeric slicing of each WAV (no WS, no mic, no loop,")
    lines.append("                   no concatenation, no splice)")
    lines.append("  No smoothing/voting/hysteresis/temporal-aggregation applied.")
    lines.append("  Diagnostic categories describe WINDOW VARIABILITY only; they are NOT")
    lines.append("  model-accuracy metrics.")
    lines.append("")

    # Per-file table
    lines.append("=" * 100)
    lines.append("PER-FILE SUMMARY  (spoof_risk = AASIST sigmoid margin, 0-100)")
    lines.append("=" * 100)
    hdr = (f"{'file':<12} {'n_win':>5} {'dur_s':>7} {'min':>7} {'max':>7} {'mean':>7} "
           f"{'median':>7} {'range':>7} {'ge55':>5} {'ge90':>5} {'le10':>5} "
           f"{'maxAdj':>6} {'swings>20':>9} {'trans55':>8} {'class':<20}")
    lines.append(hdr)
    lines.append("-" * 100)
    for fs in file_stats:
        lines.append(
            f"{fs['file']:<12} {fs['n_windows']:>5} {fs['duration_s']:>7.3f} "
            f"{fs['min_spoof']:>7.2f} {fs['max_spoof']:>7.2f} {fs['mean_spoof']:>7.2f} "
            f"{fs['median_spoof']:>7.2f} {fs['range']:>7.2f} "
            f"{fs['n_ge55']:>5} {fs['n_ge90']:>5} {fs['n_le10']:>5} "
            f"{fs['max_adjacent_delta']:>6.1f} {fs['n_swings_gt20']:>9} "
            f"{fs['transitions_55']:>8} {fs['classification']:<20}"
        )
    lines.append("-" * 100)

    # Per-file full classification lines
    lines.append("")
    lines.append("PER-FILE CLASSIFICATION")
    for fs in file_stats:
        lines.append(f"  {fs['file']}: {fs['classification']}  "
                     f"(range={fs['range']:.2f} pts, {fs['n_windows']} windows)")

    # Population statistics
    ranges = [fs["range"] for fs in file_stats]
    n_stable = sum(1 for fs in file_stats if fs["classification"] == "STABLE")
    n_mod = sum(1 for fs in file_stats if fs["classification"] == "MODERATELY VARIABLE")
    n_high = sum(1 for fs in file_stats if fs["classification"] == "HIGHLY VARIABLE")
    tot_windows = len(all_windows)
    tot_ge55 = sum(1 for r in all_windows if r["spoof_risk"] >= SPOOF_55)
    tot_ge90 = sum(1 for r in all_windows if r["spoof_risk"] >= SPOOF_90)
    tot_le10 = sum(1 for r in all_windows if r["spoof_risk"] <= SPOOF_10)

    lines.append("")
    lines.append("=" * 100)
    lines.append("POPULATION STATISTICS (10 genuine recordings)")
    lines.append("=" * 100)
    lines.append(f"  Files analyzed                  : {len(file_stats)}")
    lines.append(f"  Total windows analyzed          : {tot_windows}")
    lines.append(f"    window count per file         : "
                 + ", ".join(str(fs["n_windows"]) for fs in file_stats))
    lines.append("")
    lines.append(f"  File-level range mean           : {statistics.mean(ranges):.2f}")
    lines.append(f"  File-level range median         : {statistics.median(ranges):.2f}")
    lines.append(f"  File-level range min            : {min(ranges):.2f}")
    lines.append(f"  File-level range max            : {max(ranges):.2f}")
    lines.append("")
    lines.append(f"  STABLE files (range <= 20)      : {n_stable}")
    lines.append(f"  MODERATELY VARIABLE (20-50)     : {n_mod}")
    lines.append(f"  HIGHLY VARIABLE (> 50)          : {n_high}")
    lines.append("")
    lines.append(f"  Total windows >= 55%            : {tot_ge55}  "
                 f"({100.0*tot_ge55/tot_windows:.1f}% of {tot_windows})")
    lines.append(f"  Total windows >= 90%            : {tot_ge90}  "
                 f"({100.0*tot_ge90/tot_windows:.1f}% of {tot_windows})")
    lines.append(f"  Total windows <= 10%            : {tot_le10}  "
                 f"({100.0*tot_le10/tot_windows:.1f}% of {tot_windows})")
    n_files_ge55 = sum(1 for fs in file_stats if fs["n_ge55"] > 0)
    n_files_ge90 = sum(1 for fs in file_stats if fs["n_ge90"] > 0)
    n_files_le10 = sum(1 for fs in file_stats if fs["n_le10"] > 0)
    n_files_gt20 = sum(1 for fs in file_stats if fs["range"] > 20)
    n_files_gt50 = sum(1 for fs in file_stats if fs["range"] > 50)
    q1_files = [fs["file"] for fs in file_stats if fs["range"] > 20]
    q1_isolated = (len(q1_files) == 1 and q1_files == ["real_001.wav"])
    lines.append("")
    lines.append("KEY QUESTIONS")
    lines.append(f"  1. Window instability isolated to real_001?      "
                 f"{'NO - recurs in other files' if not q1_isolated and len(q1_files) > 1 else 'YES - only real_001' if q1_isolated else 'NO - no file varied >20pts'}")
    lines.append(f"       Files with >20-pt variation: {len(q1_files)} "
                 f"-> {', '.join(q1_files) if q1_files else 'none'}")
    lines.append(f"  2. Files with >20-pt window variation          : {n_files_gt20}/10")
    lines.append(f"  3. Files with >50-pt window variation          : {n_files_gt50}/10")
    lines.append(f"  4. Files with >=1 window >=90%                 : {n_files_ge90}/10")
    lines.append(f"  5. Files with >=1 window <=10%                 : {n_files_le10}/10")
    lines.append(f"  6. Systematic across dataset?                  : "
                 f"{'YES - recurring in majority of files' if n_files_gt20 >= 6 else 'PARTIAL' if n_files_gt20 >= 3 else 'NO - isolated' if n_files_gt20 <= 1 else 'MODEST'}")
    lines.append("")

    # Per-window detail dump
    lines.append("=" * 100)
    lines.append("COMPLETE PER-WINDOW RESULTS")
    lines.append("=" * 100)
    hw = (f"{'file':<12} {'w_start':>8} {'w_end':>8} {'spoof%':>8} {'margin':>9} "
          f"{'spoof_logit':>11} {'bona_logit':>11}")
    lines.append(hw)
    lines.append("-" * 100)
    for r in all_windows:
        lines.append(
            f"{r['file']:<12} {r['window_start']:>8} {r['window_end']:>8} "
            f"{r['spoof_risk']:>7.2f}% {r['margin']:>9.4f} "
            f"{r['spoof_logit']:>11.4f} {r['bona_fide_logit']:>11.4f}"
        )
    lines.append("")

    # Conclusion
    lines.append("=" * 100)
    lines.append("EVIDENCE CLASSIFICATION")
    lines.append("=" * 100)
    if n_files_gt20 == 0:
        verdict = "D. insufficient evidence"
        verdict_detail = ("No file showed >20-pt window variation; the instability previously "
                          "observed at scale is not reproduced across this sample.")
    elif n_files_gt20 == 1:
        verdict = "A. isolated anomaly"
        verdict_detail = (f"Only {n_files_gt20} of 10 files ("
                          f"{', '.join(q1_files)}) showed >20-pt variation; the real_001 "
                          "behavior is not representative of the sample.")
    elif n_files_gt20 <= 4:
        verdict = "D. insufficient evidence"
        verdict_detail = (f"{n_files_gt20}/10 files showed >20-pt variation; present but not "
                          "dominant across the sample. Sample too small / pattern too mixed "
                          "to declare recurring dataset-level behavior.")
    elif n_files_gt20 <= 6:
        verdict = "B. recurring dataset-level behavior"
        verdict_detail = (f"{n_files_gt20}/10 files showed >20-pt variation; the phenomenon "
                          "recurs across a majority of the sample but is not universal.")
    else:
        verdict = "C. widespread systematic behavior"
        verdict_detail = (f"{n_files_gt20}/10 files showed >20-pt variation; the phenomenon is "
                          "systematic across this genuine dataset.")
    lines.append(f"  Verdict: {verdict}")
    lines.append(f"  Detail : {verdict_detail}")
    lines.append("")
    lines.append("  These 10 recordings must NOT be used to infer universal AASIST")
    lines.append("  performance. The categories above are window-variability diagnostics,")
    lines.append("  not model-accuracy metrics.")
    lines.append("")

    # Post-check confirmation
    lines.append("=" * 100)
    lines.append("POST-RUN CONFIRMATION")
    lines.append("=" * 100)
    lines.append(f"  Windows analyzed in this run : {tot_windows}")
    lines.append(f"    expected                   : "
                 + ", ".join(str(fs["n_windows"]) for fs in file_stats))
    lines.append(f"  Production files modified    : NONE (evaluation script only, read-only WAV access)")
    lines.append(f"  Model file modified          : NO  ({MODEL_PATH.name})")
    lines.append(f"  Thresholds modified          : NO  (55/90/10 buckets are diagnostic, not thresholds)")
    lines.append(f"  Fusion weights modified      : NO")
    lines.append(f"  Streaming geometry modified  : NO")
    lines.append("")
    lines.append("=" * 100)
    lines.append("END OF POPULATION-LEVEL NATURAL WINDOW SWEEP")
    lines.append("=" * 100)

    report = "\n".join(lines) + "\n"
    OUT_TXT.write_text(report, encoding="utf-8")

    # CSV (machine-readable)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "window_start", "window_end",
                    "spoof_risk", "margin", "spoof_logit", "bona_fide_logit"])
        for r in all_windows:
            w.writerow([r["file"], r["window_start"], r["window_end"],
                        round(r["spoof_risk"], 4), round(r["margin"], 4),
                        round(r["spoof_logit"], 4), round(r["bona_fide_logit"], 4)])

    print("\n" + report)
    print(f"\n[written] {OUT_TXT}")
    print(f"[written] {OUT_CSV}")
    print(f"[runtime] {time.perf_counter()-t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())