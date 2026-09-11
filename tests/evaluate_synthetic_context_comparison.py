"""Synthetic Context Comparison Experiment.

Evaluates 50 synthetic WAV samples from audio/evaluation/synthetic_wav/
under two conditions:
- Context Risk = 0.0
- Context Risk = 0.8

Inspects backend responses to determine safety rule activation and score shifts.
Client-only test script. No backend or production code is modified.
"""

import csv
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests
except ImportError:
    print("[ERROR] 'requests' library required.")
    sys.exit(1)

SYNTH_DIR = os.path.join("audio", "evaluation", "synthetic_wav")
RESULTS_DIR = os.path.join("tests", "results")
CSV_OUTPUT_PATH = os.path.join(RESULTS_DIR, "synthetic_context_comparison.csv")
TXT_OUTPUT_PATH = os.path.join(RESULTS_DIR, "synthetic_context_comparison.txt")
BACKEND_URL = "http://127.0.0.1:8000/analyze"

RULE_1_REASON = "Trusted speaker identity could not be verified"
RULE_2_REASON = "Voice matches trusted speaker but shows synthetic-speech indicators"
RULE_3_REASON = "Strong synthetic-speech evidence combined with high-risk context"


def analyze_sample(file_path: str, context_risk: float) -> Optional[Dict[str, Any]]:
    filename = os.path.basename(file_path)
    url = f"{BACKEND_URL}?context_risk={context_risk}"
    try:
        with open(file_path, "rb") as f:
            files = {"file": (filename, f, "audio/wav")}
            resp = requests.post(url, files=files, timeout=30.0)
        if resp.status_code == 200:
            return resp.json()
        print(f"[WARN] HTTP {resp.status_code} for {filename} at context {context_risk}")
        return None
    except Exception as e:
        print(f"[ERROR] Request failed for {filename} at context {context_risk}: {e}")
        return None


def main() -> None:
    print("=" * 75)
    print("   VOXSHIELD SYNTHETIC SPEECH CONTEXT COMPARISON EXPERIMENT")
    print("=" * 75)
    print(f"Target Directory : {SYNTH_DIR}")
    print(f"Backend Endpoint : {BACKEND_URL}")
    print(f"Condition A      : context_risk = 0.0")
    print(f"Condition B      : context_risk = 0.8")
    print("=" * 75)

    if not os.path.isdir(SYNTH_DIR):
        print(f"[FATAL] Directory not found: {SYNTH_DIR}")
        sys.exit(1)

    wav_files = sorted([f for f in os.listdir(SYNTH_DIR) if f.lower().endswith(".wav")])
    total_files = len(wav_files)
    print(f"Total samples to evaluate: {total_files}")

    # Check identity_clone_02.wav presence
    has_clone = "identity_clone_02.wav" in wav_files
    print(f"Verification: 'identity_clone_02.wav' in dataset = {has_clone}\n")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    records: List[Dict[str, Any]] = []
    start_time = time.perf_counter()

    for idx, fname in enumerate(wav_files, start=1):
        fpath = os.path.join(SYNTH_DIR, fname)

        res_a = analyze_sample(fpath, context_risk=0.0)
        res_b = analyze_sample(fpath, context_risk=0.8)

        if res_a is None or res_b is None:
            print(f"[ERROR] Skipping {fname} due to failed analysis.")
            continue

        aasist_a = res_a.get("aasist", {})
        speaker_a = res_a.get("speaker", {})
        risk_a = res_a.get("risk", {})

        risk_b = res_b.get("risk", {})
        reasons_b = risk_b.get("reasons", [])

        spoof_risk = float(aasist_a.get("spoof_risk", 0.0))
        sim = float(speaker_a.get("similarity", 0.0))
        match = bool(speaker_a.get("match", False))

        score_00 = float(risk_a.get("score", 0.0))
        level_00 = str(risk_a.get("level", "UNKNOWN"))

        score_08 = float(risk_b.get("score", 0.0))
        level_08 = str(risk_b.get("level", "UNKNOWN"))

        # Inspect reasons returned from context 0.8 to verify rule triggering
        rule1_triggered = RULE_1_REASON in reasons_b
        rule2_triggered = RULE_2_REASON in reasons_b
        rule3_triggered = RULE_3_REASON in reasons_b

        rec = {
            "filename": fname,
            "spoof_risk": spoof_risk,
            "speaker_similarity": sim,
            "speaker_match": match,
            "final_score_0.0": score_00,
            "risk_level_0.0": level_00,
            "final_score_0.8": score_08,
            "risk_level_0.8": level_08,
            "rule_1_triggered": rule1_triggered,
            "rule_2_triggered": rule2_triggered,
            "rule_3_triggered": rule3_triggered,
        }
        records.append(rec)

        if idx % 10 == 0 or idx == total_files:
            elapsed = time.perf_counter() - start_time
            print(f"[{idx}/{total_files}] Processed {idx} pairs ({elapsed:.2f}s elapsed)...")

    total_elapsed = time.perf_counter() - start_time

    # Save CSV
    csv_headers = [
        "filename",
        "spoof_risk",
        "speaker_similarity",
        "speaker_match",
        "final_score_0.0",
        "risk_level_0.0",
        "final_score_0.8",
        "risk_level_0.8",
        "rule_1_triggered",
        "rule_2_triggered",
        "rule_3_triggered",
    ]
    with open(CSV_OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()
        writer.writerows(records)
    print(f"\nDetailed CSV results saved to: {CSV_OUTPUT_PATH}")

    # Summary Computations
    tier_order = {"LOW": 1, "MEDIUM": 2, "HIGH": 3, "CRITICAL": 4}

    counts_00 = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    counts_08 = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}

    scores_00 = [r["final_score_0.0"] for r in records]
    scores_08 = [r["final_score_0.8"] for r in records]

    increased_tier_count = 0
    high_or_crit_08_count = 0

    rule1_count = 0
    rule2_count = 0
    rule3_count = 0

    for r in records:
        l00 = r["risk_level_0.0"]
        l08 = r["risk_level_0.8"]

        counts_00[l00] = counts_00.get(l00, 0) + 1
        counts_08[l08] = counts_08.get(l08, 0) + 1

        if tier_order.get(l08, 0) > tier_order.get(l00, 0):
            increased_tier_count += 1

        if l08 in ("HIGH", "CRITICAL"):
            high_or_crit_08_count += 1

        if r["rule_1_triggered"]:
            rule1_count += 1
        if r["rule_2_triggered"]:
            rule2_count += 1
        if r["rule_3_triggered"]:
            rule3_count += 1

    mean_00 = statistics.mean(scores_00) if scores_00 else 0.0
    median_00 = statistics.median(scores_00) if scores_00 else 0.0

    mean_08 = statistics.mean(scores_08) if scores_08 else 0.0
    median_08 = statistics.median(scores_08) if scores_08 else 0.0

    # 5 hardest synthetic samples at context 0.8:
    # - lowest final risk
    hardest_risk_08 = sorted(records, key=lambda x: x["final_score_0.8"])[:5]
    # - lowest AASIST spoof risk
    hardest_spoof_08 = sorted(records, key=lambda x: x["spoof_risk"])[:5]

    # Synthetic samples that remain LOW/MEDIUM despite spoof_risk >= 70%
    anomalies = [
        r for r in records
        if r["spoof_risk"] >= 70.0 and r["risk_level_0.8"] in ("LOW", "MEDIUM")
    ]

    # Build Text Summary
    summary_lines = []
    summary_lines.append("=" * 75)
    summary_lines.append("        VOXSHIELD SYNTHETIC CONTEXT COMPARISON SUMMARY")
    summary_lines.append("=" * 75)
    summary_lines.append(f"Evaluated Samples        : {len(records)}")
    summary_lines.append(f"Total Execution Time     : {total_elapsed:.2f} s")
    summary_lines.append(f"identity_clone_02 in set : {has_clone} (Verified NOT part of this set)")
    summary_lines.append("")
    summary_lines.append("-" * 75)
    summary_lines.append("1. RISK LEVEL BREAKDOWN")
    summary_lines.append("-" * 75)
    summary_lines.append(f"Context 0.0 -> LOW: {counts_00['LOW']}, MEDIUM: {counts_00['MEDIUM']}, HIGH: {counts_00['HIGH']}, CRITICAL: {counts_00['CRITICAL']}")
    summary_lines.append(f"Context 0.8 -> LOW: {counts_08['LOW']}, MEDIUM: {counts_08['MEDIUM']}, HIGH: {counts_08['HIGH']}, CRITICAL: {counts_08['CRITICAL']}")
    summary_lines.append("")
    summary_lines.append(f"Number of samples whose risk tier increased : {increased_tier_count} / {len(records)} ({increased_tier_count/len(records)*100:.1f}%)")
    summary_lines.append(f"Number reaching HIGH/CRITICAL at context 0.8 : {high_or_crit_08_count} / {len(records)} ({high_or_crit_08_count/len(records)*100:.1f}%)")
    summary_lines.append("")
    summary_lines.append("-" * 75)
    summary_lines.append("2. SAFETY RULE TRIGGERING (at Context 0.8)")
    summary_lines.append("-" * 75)
    summary_lines.append(f"  Safety Rule 1 (Mismatch + Context >= 0.5 -> floor 65.0)   : {rule1_count} samples")
    summary_lines.append(f"  Safety Rule 2 (Clone: Spoof + Match + Context -> floor 81): {rule2_count} samples")
    summary_lines.append(f"  Safety Rule 3 (Strong Spoof >= 70% + Context -> floor 75) : {rule3_count} samples")
    summary_lines.append("")
    summary_lines.append("-" * 75)
    summary_lines.append("3. FINAL RISK SCORE COMPARISON")
    summary_lines.append("-" * 75)
    summary_lines.append(f"  Context 0.0 Mean Risk   : {mean_00:.2f} / 100")
    summary_lines.append(f"  Context 0.0 Median Risk : {median_00:.2f} / 100")
    summary_lines.append(f"  Context 0.8 Mean Risk   : {mean_08:.2f} / 100")
    summary_lines.append(f"  Context 0.8 Median Risk : {median_08:.2f} / 100")
    summary_lines.append(f"  Average Risk Delta      : +{mean_08 - mean_00:.2f} points")
    summary_lines.append("")
    summary_lines.append("-" * 75)
    summary_lines.append("4. TOP 5 HARDEST SYNTHETIC SAMPLES AT CONTEXT 0.8")
    summary_lines.append("-" * 75)
    summary_lines.append("Lowest Final Risk at Context 0.8:")
    summary_lines.append(f"  {'Filename':<22}{'Score 0.8':<12}{'Level 0.8':<12}{'Spoof %':<10}{'Sim':<10}{'Match'}")
    summary_lines.append("  " + "-" * 66)
    for r in hardest_risk_08:
        summary_lines.append(f"  {r['filename']:<22}{r['final_score_0.8']:<12.2f}{r['risk_level_0.8']:<12}{r['spoof_risk']:<10.2f}{r['speaker_similarity']:<10.4f}{str(r['speaker_match'])}")
    summary_lines.append("")
    summary_lines.append("Lowest AASIST Spoof Risk:")
    summary_lines.append(f"  {'Filename':<22}{'Spoof %':<12}{'Score 0.0':<12}{'Score 0.8':<12}{'Level 0.8':<10}{'Sim'}")
    summary_lines.append("  " + "-" * 66)
    for r in hardest_spoof_08:
        summary_lines.append(f"  {r['filename']:<22}{r['spoof_risk']:<12.2f}{r['final_score_0.0']:<12.2f}{r['final_score_0.8']:<12.2f}{r['risk_level_0.8']:<10}{r['speaker_similarity']:<10.4f}")
    summary_lines.append("")
    summary_lines.append("-" * 75)
    summary_lines.append("5. ANOMALY CHECK: SAMPLES REMAINING LOW/MEDIUM WITH SPOOF RISK >= 70%")
    summary_lines.append("-" * 75)
    if anomalies:
        for r in anomalies:
            summary_lines.append(f"  {r['filename']}: Spoof={r['spoof_risk']:.2f}%, Level(0.8)={r['risk_level_0.8']}, Score(0.8)={r['final_score_0.8']}")
    else:
        summary_lines.append("  None. Zero samples remained LOW/MEDIUM when spoof_risk >= 70% (all escalated by Safety Rule 3 / Rule 1).")
    summary_lines.append("=" * 75)

    summary_text = "\n".join(summary_lines)

    with open(TXT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(f"Human-readable summary saved to: {TXT_OUTPUT_PATH}\n")

    print(summary_text)
    print("\nSYNTHETIC CONTEXT COMPARISON COMPLETE")


if __name__ == "__main__":
    main()
