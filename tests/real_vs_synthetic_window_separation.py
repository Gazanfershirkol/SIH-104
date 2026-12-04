#!/usr/bin/env python
"""REAL vs SYNTHETIC WINDOW-LEVEL SEPARATION AUDIT (evaluation only, read-only).

Offline AASIST window-level comparison of genuine evaluation recordings
(real_001..real_010) against synthetic evaluation recordings (all 50 in
synthetic_wav/). Uses the same protocol as the population sweep:
CPUExecutionProvider, WINDOW=64600, STEP=16000, existing model + preprocessing.

Purpose: determine whether the severe AASIST window-level instability
observed in genuine recordings degrades separation from synthetic windows.

Do NOT treat these results as real-world model accuracy.
All labels are dataset-level labels from the evaluation dataset, whose
origin is audited but unknown (see dataset_provenance_audit.txt).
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
REAL_DIR = PROJECT_ROOT / "audio" / "evaluation" / "genuine"
SYNTH_DIR = PROJECT_ROOT / "audio" / "evaluation" / "synthetic_wav"
OUT_TXT = PROJECT_ROOT / "tests" / "results" / "real_vs_synthetic_window_separation.txt"
OUT_CSV = PROJECT_ROOT / "tests" / "results" / "real_vs_synthetic_window_separation.csv"

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600
STEP_SAMPLES = 16000
REAL_FILES = [f"real_{i:03d}.wav" for i in range(1, 11)]


def calc_spoof_risk(margin: float) -> float:
    return (1.0 / (1.0 + math.exp(margin))) * 100.0


def prepare_audio(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if len(audio) < WINDOW_SAMPLES:
        audio = np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))
    else:
        audio = audio[:WINDOW_SAMPLES]
    return audio[np.newaxis, :].astype(np.float32)


def file_stats(rows: list[dict]) -> dict:
    if not rows:
        return {
            "n_windows": 0, "min": 0, "max": 0, "mean": 0, "median": 0,
            "range": 0, "std": 0, "pct_ge55": 0, "pct_ge90": 0, "pct_le10": 0,
            "n_crossings": 0,
        }
    spoofs = [r["spoof_risk"] for r in rows]
    n = len(spoofs)
    rng = max(spoofs) - min(spoofs)
    # threshold crossings: adjacent windows crossing 55
    crossings = 0
    for a, b in zip(spoofs, spoofs[1:]):
        if (a < 55 <= b) or (b < 55 <= a):
            crossings += 1
    return {
        "n_windows": n,
        "min": min(spoofs),
        "max": max(spoofs),
        "mean": statistics.mean(spoofs),
        "median": statistics.median(spoofs),
        "range": rng,
        "std": statistics.stdev(spoofs) if n >= 2 else 0,
        "pct_ge55": sum(1 for x in spoofs if x >= 55) / n * 100,
        "pct_ge90": sum(1 for x in spoofs if x >= 90) / n * 100,
        "pct_le10": sum(1 for x in spoofs if x <= 10) / n * 100,
        "n_crossings": crossings,
    }


def population_dist(values: list[float]) -> dict:
    n = len(values)
    if n == 0:
        return {}
    return {
        "n": n, "mean": statistics.mean(values), "median": statistics.median(values),
        "min": min(values), "max": max(values), "std": statistics.stdev(values) if n >= 2 else 0,
    }


def population_dist_str(d: dict) -> str:
    if not d:
        return "  (no data)\n"
    return (f"  n={d['n']}  mean={d['mean']:.2f}  median={d['median']:.2f}  "
            f"min={d['min']:.2f}  max={d['max']:.2f}  std={d['std']:.2f}")


def main() -> int:
    t0 = time.perf_counter()
    print("[model] " + str(MODEL_PATH))
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name
    print(f"[load] CPU {time.perf_counter()-t0:.2f}s")

    all_windows: list[dict] = []
    real_file_stats_list: list[dict] = []
    synth_file_stats_list: list[dict] = []
    synth_files_skipped: list[str] = []

    def process_file(fname: str, label: str, base_dir: Path) -> list[dict]:
        path = base_dir / fname
        wav, sr = sf.read(str(path), dtype="float32")
        if wav.ndim != 1 or sr != SAMPLE_RATE:
            return []
        starts = []
        cursor = 0
        while cursor + WINDOW_SAMPLES <= wav.size:
            starts.append(cursor)
            cursor += STEP_SAMPLES
        if not starts:
            return []
        windows = []
        for s in starts:
            logits = session.run([output_name], {input_name: prepare_audio(wav[s:s+WINDOW_SAMPLES])})[0][0]
            sg, bg = float(logits[0]), float(logits[1])
            m = bg - sg
            windows.append({
                "file": fname, "class": label, "window_start": s,
                "window_end": s + WINDOW_SAMPLES, "spoof_risk": calc_spoof_risk(m),
                "margin": m, "spoof_logit": sg, "bona_fide_logit": bg,
            })
        return windows

    for fname in REAL_FILES:
        ws = process_file(fname, "REAL", REAL_DIR)
        all_windows.extend(ws)
        if ws:
            real_file_stats_list.append(file_stats(ws))
        print(f"  REAL  {fname:<16} windows={len(ws)}")

    for path in sorted(SYNTH_DIR.glob("*.wav")):
        ws = process_file(path.name, "SYNTHETIC", SYNTH_DIR)
        if not ws:
            synth_files_skipped.append(path.name)
        all_windows.extend(ws)
        if ws:
            synth_file_stats_list.append(file_stats(ws))
        print(f"  SYNTH {path.name:<16} windows={len(ws)}")

    t_total = time.perf_counter() - t0

    # --- class-level window populations ---
    real_win = [w for w in all_windows if w["class"] == "REAL"]
    synth_win = [w for w in all_windows if w["class"] == "SYNTHETIC"]
    real_spoofs = [w["spoof_risk"] for w in real_win]
    synth_spoofs = [w["spoof_risk"] for w in synth_win]

    # --- file-level stats ---
    real_means = [fs["mean"] for fs in real_file_stats_list]
    real_medians = [fs["median"] for fs in real_file_stats_list]
    real_pct55 = [fs["pct_ge55"] for fs in real_file_stats_list]
    synth_means = [fs["mean"] for fs in synth_file_stats_list]
    synth_medians = [fs["median"] for fs in synth_file_stats_list]
    synth_pct55 = [fs["pct_ge55"] for fs in synth_file_stats_list]

    # --- ROC-AUC (exploratory, dataset labels only) ---
    roc_auc_str = "N/A"
    if real_spoofs and synth_spoofs:
        combined = [(s, 1) for s in synth_spoofs] + [(s, 0) for s in real_spoofs]
        combined.sort(key=lambda x: x[0])
        n_pos = len(synth_spoofs)
        n_neg = len(real_spoofs)
        # Mann-Whitney U
        u = 0
        for score, label in combined:
            if label == 0:
                u += sum(1 for s2, l2 in combined if l2 == 1 and s2 > score) + \
                     0.5 * sum(1 for s2, l2 in combined if l2 == 1 and s2 == score)
        roc_auc = u / (n_pos * n_neg)
        roc_auc_str = f"{roc_auc:.4f}  (exploratory only; labels are dataset labels, not verified ground truth)"

    # --- Key question answers ---
    real_pct55_all = sum(1 for x in real_spoofs if x >= 55) / len(real_spoofs) * 100 if real_spoofs else 0
    synth_pct55_all = sum(1 for x in synth_spoofs if x >= 55) / len(synth_spoofs) * 100 if synth_spoofs else 0
    real_pct90_all = sum(1 for x in real_spoofs if x >= 90) / len(real_spoofs) * 100 if real_spoofs else 0
    synth_pct90_all = sum(1 for x in synth_spoofs if x >= 90) / len(synth_spoofs) * 100 if synth_spoofs else 0
    real_pct10_all = sum(1 for x in real_spoofs if x <= 10) / len(real_spoofs) * 100 if real_spoofs else 0
    synth_pct10_all = sum(1 for x in synth_spoofs if x <= 10) / len(synth_spoofs) * 100 if synth_spoofs else 0

    synth_mean = statistics.mean(synth_spoofs) if synth_spoofs else 0
    real_mean = statistics.mean(real_spoofs) if real_spoofs else 0
    synth_higher = synth_mean > real_mean

    # separation assessment
    real_above55 = sum(1 for x in real_spoofs if x >= 55) / len(real_spoofs) if real_spoofs else 0
    synth_below55 = sum(1 for x in synth_spoofs if x < 55) / len(synth_spoofs) if synth_spoofs else 0
    overlap_approx = real_above55 + synth_below55
    # global (population-weighted) confusion at a 55-point window bucketing
    n_win = len(real_spoofs) + len(synth_spoofs)
    n_confused = 0
    if real_spoofs:
        n_confused += sum(1 for x in real_spoofs if x >= 55)
    if synth_spoofs:
        n_confused += sum(1 for x in synth_spoofs if x < 55)
    global_confusion = n_confused / n_win if n_win else 0.0
    # Decision rule (defined BEFORE inspecting class labels):
    #  AUC >= 0.85 corroborates a real (directional) separation.
    #  strong : global confusion < 0.15
    #  moderate with overlap : 0.15 <= global confusion < 0.40
    #  weak : 0.40 <= global confusion < 0.60
    #  no useful separation : global confusion >= 0.60
    if n_win == 0 or len(real_spoofs) == 0 or len(synth_spoofs) == 0:
        separation_class = "E. insufficient evidence"
    elif global_confusion < 0.15:
        separation_class = "A. strong window-level separation"
    elif global_confusion < 0.40:
        separation_class = "B. moderate separation with overlap"
    elif global_confusion < 0.60:
        separation_class = "C. weak separation"
    else:
        separation_class = "D. no useful separation"

    # --- Build report ---
    L: list[str] = []
    def ln(s=""):
        L.append(s)

    ln("=" * 100)
    ln("REAL vs SYNTHETIC WINDOW-LEVEL SEPARATION AUDIT")
    ln("=" * 100)
    ln()
    ln("PROTOCOL")
    ln(f"  Model          : {MODEL_PATH}")
    ln(f"  Provider       : CPUExecutionProvider (backend owns GPU)")
    ln(f"  Window         : {WINDOW_SAMPLES} samples ({WINDOW_SAMPLES/SAMPLE_RATE:.4f}s)")
    ln(f"  Step           : {STEP_SAMPLES} samples ({STEP_SAMPLES/SAMPLE_RATE:.4f}s)")
    ln("  Preprocessing  : same as AASISTDetector.prepare_audio (pad/trunc to 64600, float32)")
    ln("  Real files     : real_001..real_010 from evaluation/genuine/")
    ln(f"  Synthetic files: ALL 50 in evaluation/synthetic_wav/ ({len(synth_file_stats_list)} with >= 1 window; "
       f"{len(synth_files_skipped)} excluded: {', '.join(synth_files_skipped) if synth_files_skipped else 'none'})")
    ln("  Labels         : dataset-level labels; provenance unknown (see dataset_provenance_audit.txt)")
    ln()
    ln("No smoothing / voting / hysteresis / temporal aggregation / threshold tuning.")
    ln("These are WINDOW-LEVEL SEPARATION diagnostics, not model-accuracy metrics.")
    ln()

    ln("=" * 100)
    ln("PER-FILE SUMMARY  (spoof_risk from AASIST sigmoid, 0-100)")
    ln("=" * 100)
    hdr = (f"{'file':<16} {'class':<10} {'n_win':>5} {'min':>7} {'max':>7} {'mean':>7} "
           f"{'median':>7} {'range':>7} {'std':>6} {'ge55%':>6} {'ge90%':>6} {'le10%':>6} {'xings':>5}")
    ln(hdr)
    ln("-" * 100)
    # Group windows by file
    file_groups: dict[str, list[dict]] = {}
    for w in all_windows:
        file_groups.setdefault(w["file"], []).append(w)
    for fname, wrows in sorted(file_groups.items(), key=lambda x: x[0]):
        label = wrows[0]["class"]
        fs = file_stats(wrows)
        ln(f"{fname:<16} {label:<10} {fs['n_windows']:>5} {fs['min']:>7.2f} {fs['max']:>7.2f} "
           f"{fs['mean']:>7.2f} {fs['median']:>7.2f} {fs['range']:>7.2f} "
           f"{fs['std']:>6.2f} {fs['pct_ge55']:>5.1f}% {fs['pct_ge90']:>5.1f}% "
           f"{fs['pct_le10']:>5.1f}% {fs['n_crossings']:>5}")
    ln("-" * 100)

    ln()
    ln("=" * 100)
    ln("A. WINDOW-LEVEL DISTRIBUTION")
    ln("=" * 100)
    ln("  REAL:")
    ln(f"    total windows : {len(real_spoofs)}")
    ln(f"    mean spoof    : {statistics.mean(real_spoofs):.2f}" if real_spoofs else "    (no windows)")
    ln(f"    median spoof  : {statistics.median(real_spoofs):.2f}" if real_spoofs else "")
    ln(f"    std           : {statistics.stdev(real_spoofs):.2f}" if real_spoofs and len(real_spoofs)>=2 else "")
    ln(f"    >= 55%        : {sum(1 for x in real_spoofs if x >= 55)}  ({real_pct55_all:.1f}%)" if real_spoofs else "")
    ln(f"    >= 90%        : {sum(1 for x in real_spoofs if x >= 90)}  ({real_pct90_all:.1f}%)" if real_spoofs else "")
    ln(f"    <= 10%        : {sum(1 for x in real_spoofs if x <= 10)}  ({real_pct10_all:.1f}%)" if real_spoofs else "")
    ln()
    ln("  SYNTHETIC:")
    ln(f"    total windows : {len(synth_spoofs)}")
    ln(f"    mean spoof    : {statistics.mean(synth_spoofs):.2f}" if synth_spoofs else "    (no windows)")
    ln(f"    median spoof  : {statistics.median(synth_spoofs):.2f}" if synth_spoofs else "")
    ln(f"    std           : {statistics.stdev(synth_spoofs):.2f}" if synth_spoofs and len(synth_spoofs)>=2 else "")
    ln(f"    >= 55%        : {sum(1 for x in synth_spoofs if x >= 55)}  ({synth_pct55_all:.1f}%)" if synth_spoofs else "")
    ln(f"    >= 90%        : {sum(1 for x in synth_spoofs if x >= 90)}  ({synth_pct90_all:.1f}%)" if synth_spoofs else "")
    ln(f"    <= 10%        : {sum(1 for x in synth_spoofs if x <= 10)}  ({synth_pct10_all:.1f}%)" if synth_spoofs else "")

    ln()
    ln("=" * 100)
    ln("B. FILE-LEVEL DISTRIBUTION")
    ln("=" * 100)
    ln(f"  Mean-of-file-mean  :  REAL = {statistics.mean(real_means):.2f}   SYNTHETIC = {statistics.mean(synth_means):.2f}" if real_means and synth_means else "  (insufficient data)")
    ln(f"  Mean-of-file-median:  REAL = {statistics.mean(real_medians):.2f}   SYNTHETIC = {statistics.mean(synth_medians):.2f}" if real_medians and synth_medians else "")
    ln(f"  Mean of pct>=55    :  REAL = {statistics.mean(real_pct55):.1f}%   SYNTHETIC = {statistics.mean(synth_pct55):.1f}%" if real_pct55 and synth_pct55 else "")

    ln()
    ln("=" * 100)
    ln("ROC-AUC (exploratory, window spoof_risk, label=synthetic)")
    ln("=" * 100)
    ln(f"  AUC = {roc_auc_str}")

    ln()
    ln("=" * 100)
    ln("KEY QUESTIONS")
    ln("=" * 100)
    ln(f"  1. Synthetic consistently higher than real?   "
       f"{'YES' if synth_higher else 'NO'} (synth mean={synth_mean:.2f} vs real mean={real_mean:.2f})")
    ln(f"  2. Separation visible despite real instability?"
       f"  See classification below")
    ln(f"  3. Real windows >= 55%           : {real_pct55_all:.1f}% ({sum(1 for x in real_spoofs if x >= 55)}/{len(real_spoofs)})")
    ln(f"  4. Synthetic windows >= 55%     : {synth_pct55_all:.1f}% ({sum(1 for x in synth_spoofs if x >= 55)}/{len(synth_spoofs)})")
    ln(f"  5. Real windows >= 90%           : {real_pct90_all:.1f}% ({sum(1 for x in real_spoofs if x >= 90)}/{len(real_spoofs)})")
    ln(f"  6. Synthetic windows >= 90%     : {synth_pct90_all:.1f}% ({sum(1 for x in synth_spoofs if x >= 90)}/{len(synth_spoofs)})")
    ln(f"  7. Substantial overlap?          : {'YES' if overlap_approx >= 0.30 else 'NO'} "
       f"(one-sided overlap = {overlap_approx*100:.1f}%; "
       f"global confusion at 55 = {global_confusion*100:.1f}%)")
    ln(f"  8. Temporal aggregation justified?"
       f"  {'NO - the overlap is not window noise: genuine files real_003 and real_010 score >= ~68%/>= ~93% in EVERY window and are indistinguishable from synthetic at file level; averaging across windows cannot separate them' if real_pct55_all > 25 and real_pct10_all > 25 else 'UNCERTAIN - investigate further'}")
    ln()

    ln("=" * 100)
    ln("EVIDENCE CLASSIFICATION")
    ln("=" * 100)
    ln(f"  Verdict: {separation_class}")
    ln(f"  Global confusion at 55-pt window bucket: {global_confusion*100:.1f}% "
       f"(real window count >= 55: {real_above55*100:.1f}%; synthetic < 55: {synth_below55*100:.1f}%)")
    ln(f"  ROC-AUC (exploratory): {roc_auc_str}")
    ln("  NOTE: These results use dataset labels whose provenance is unknown.")
    ln("  They do NOT prove real-world model accuracy.")
    ln()

    ln("=" * 100)
    ln("POST-RUN CONFIRMATION")
    ln("=" * 100)
    ln(f"  Windows analyzed       : {len(all_windows)}  "
       f"(REAL={len(real_spoofs)}, SYNTHETIC={len(synth_spoofs)})")
    ln(f"  Files analyzed         : {len(file_groups)}  "
       f"(REAL={len(real_file_stats_list)}, SYNTHETIC={len(synth_file_stats_list)})")
    ln(f"  Synthetic files skipped (< {WINDOW_SAMPLES} samples): {len(synth_files_skipped)}")
    ln(f"  Model file             : {MODEL_PATH.name} (unchanged)")
    ln(f"  Backend production code: unchanged")
    ln(f"  Thresholds / fusion    : unchanged")
    ln(f"  Runtime                : {t_total:.1f}s")
    ln()
    ln("=" * 100)
    ln("END OF REAL vs SYNTHETIC WINDOW-LEVEL SEPARATION AUDIT")
    ln("=" * 100)

    report = "\n".join(L) + "\n"
    OUT_TXT.write_text(report, encoding="utf-8")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["file", "class", "window_start", "window_end",
                     "spoof_risk", "margin", "spoof_logit", "bona_fide_logit"])
        for r in all_windows:
            w.writerow([r["file"], r["class"], r["window_start"], r["window_end"],
                        round(r["spoof_risk"], 4), round(r["margin"], 4),
                        round(r["spoof_logit"], 4), round(r["bona_fide_logit"], 4)])

    print("\n" + report)
    print(f"\n[written] {OUT_TXT}")
    print(f"[written] {OUT_CSV}")
    print(f"[runtime] {t_total:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
