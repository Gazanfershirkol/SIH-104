"""Controlled 90-Sample Evaluation Client for VoxShield.

Evaluates VoxShield's existing backend /analyze endpoint on:
- 40 REAL samples: audio/evaluation/genuine/*.wav
- 50 SYNTHETIC samples: audio/evaluation/synthetic_wav/*.wav
Total: 90 samples with context_risk=0.0.

Client-only script. Does NOT modify backend or model code.
"""

import argparse
import csv
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests
except ImportError:
    print("[ERROR] 'requests' library is required. Please install or run within .venv.")
    sys.exit(1)

REAL_DIR = os.path.join("audio", "evaluation", "genuine")
SYNTH_DIR = os.path.join("audio", "evaluation", "synthetic_wav")
RESULTS_DIR = os.path.join("tests", "results")
CSV_OUTPUT_PATH = os.path.join(RESULTS_DIR, "controlled_90_results.csv")
SUMMARY_OUTPUT_PATH = os.path.join(RESULTS_DIR, "controlled_90_summary.txt")


def analyze_audio_file(base_url: str, file_path: str, context_risk: float = 0.0) -> Tuple[Optional[Dict[str, Any]], Optional[str]]:
    """Send audio file to VoxShield backend POST /analyze."""
    filename = os.path.basename(file_path)
    url = f"{base_url.rstrip('/')}/analyze"
    params = {"context_risk": str(context_risk)}

    try:
        with open(file_path, "rb") as f:
            files = {"file": (filename, f, "audio/wav")}
            resp = requests.post(url, params=params, files=files, timeout=30.0)

        if resp.status_code != 200:
            err_msg = f"HTTP {resp.status_code}: {resp.text[:120]}"
            return None, err_msg

        result = resp.json()
        # Ensure mandatory keys exist
        if "aasist" not in result or "speaker" not in result or "risk" not in result:
            return None, "Malformed response JSON from backend"

        return result, None

    except requests.exceptions.RequestException as e:
        return None, f"Network/Request error: {e}"
    except Exception as e:
        return None, f"Unexpected error: {e}"


def compute_metrics(tp: int, tn: int, fp: int, fn: int) -> Dict[str, float]:
    """Compute standard classification evaluation metrics."""
    total = tp + tn + fp + fn
    accuracy = (tp + tn) / total if total > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0  # Detection rate / Sensitivity
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

    return {
        "accuracy": accuracy,
        "recall": recall,
        "specificity": specificity,
        "precision": precision,
        "f1": f1,
    }


def compute_class_statistics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute descriptive statistics for a subset of records."""
    valid = [r for r in records if r["error"] is None]
    total_count = len(records)
    success_count = len(valid)
    failed_count = total_count - success_count

    if not valid:
        return {
            "total": total_count,
            "success": success_count,
            "failed": failed_count,
            "mean_spoof": 0.0,
            "median_spoof": 0.0,
            "mean_sim": 0.0,
            "median_sim": 0.0,
            "mean_risk": 0.0,
            "median_risk": 0.0,
            "level_counts": {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0},
            "match_counts": {"TRUE": 0, "FALSE": 0},
        }

    spoofs = [r["aasist_spoof_risk"] for r in valid]
    sims = [r["speaker_similarity"] for r in valid]
    risks = [r["risk_score"] for r in valid]

    level_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    for r in valid:
        lvl = r["risk_level"]
        level_counts[lvl] = level_counts.get(lvl, 0) + 1

    match_counts = {"TRUE": 0, "FALSE": 0}
    for r in valid:
        if r["speaker_match"]:
            match_counts["TRUE"] += 1
        else:
            match_counts["FALSE"] += 1

    return {
        "total": total_count,
        "success": success_count,
        "failed": failed_count,
        "mean_spoof": statistics.mean(spoofs),
        "median_spoof": statistics.median(spoofs),
        "mean_sim": statistics.mean(sims),
        "median_sim": statistics.median(sims),
        "mean_risk": statistics.mean(risks),
        "median_risk": statistics.median(risks),
        "level_counts": level_counts,
        "match_counts": match_counts,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate VoxShield on Controlled 90-Sample Dataset")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Backend base URL (default: http://127.0.0.1:8000)")
    parser.add_argument("--pause", type=float, default=0.0, help="Pause in seconds between requests (default: 0.0)")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    pause_sec = max(0.0, args.pause)

    print("=" * 75)
    print("       VOXSHIELD CONTROLLED 90-SAMPLE DATASET EVALUATION")
    print("=" * 75)
    print(f"Backend URL : {base_url}")
    print(f"Real Dir    : {REAL_DIR}")
    print(f"Synth Dir   : {SYNTH_DIR}")
    print(f"Context Risk: 0.0 (baseline standard monitoring context)")
    print("=" * 75)

    # Check directories
    if not os.path.isdir(REAL_DIR):
        print(f"[FATAL] Real audio directory not found: {REAL_DIR}")
        sys.exit(1)
    if not os.path.isdir(SYNTH_DIR):
        print(f"[FATAL] Synthetic audio directory not found: {SYNTH_DIR}")
        sys.exit(1)

    real_files = sorted([f for f in os.listdir(REAL_DIR) if f.lower().endswith(".wav")])
    synth_files = sorted([f for f in os.listdir(SYNTH_DIR) if f.lower().endswith(".wav")])

    print(f"Found {len(real_files)} REAL samples and {len(synth_files)} SYNTHETIC samples.")
    total_samples = len(real_files) + len(synth_files)
    print(f"Total dataset size: {total_samples} samples.\n")

    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Combine tasks: (file_path, class_label)
    task_queue = [(os.path.join(REAL_DIR, f), "REAL", f) for f in real_files] + \
                 [(os.path.join(SYNTH_DIR, f), "SYNTHETIC", f) for f in synth_files]

    all_records: List[Dict[str, Any]] = []
    start_time = time.perf_counter()

    for idx, (fpath, class_label, fname) in enumerate(task_queue, start=1):
        res, err = analyze_audio_file(base_url, fpath, context_risk=0.0)

        if res is not None:
            aasist_data = res.get("aasist", {})
            speaker_data = res.get("speaker", {})
            risk_data = res.get("risk", {})

            rec = {
                "filename": fname,
                "class": class_label,
                "aasist_spoof_risk": float(aasist_data.get("spoof_risk", 0.0)),
                "aasist_margin": float(aasist_data.get("margin", 0.0)),
                "speaker_similarity": float(speaker_data.get("similarity", 0.0)),
                "speaker_match": bool(speaker_data.get("match", False)),
                "risk_score": float(risk_data.get("score", 0.0)),
                "risk_level": str(risk_data.get("level", "UNKNOWN")),
                "recommended_action": str(risk_data.get("recommended_action", "")),
                "error": None,
            }
        else:
            rec = {
                "filename": fname,
                "class": class_label,
                "aasist_spoof_risk": 0.0,
                "aasist_margin": 0.0,
                "speaker_similarity": 0.0,
                "speaker_match": False,
                "risk_score": 0.0,
                "risk_level": "ERROR",
                "recommended_action": "ERROR",
                "error": str(err),
            }

        all_records.append(rec)

        if idx % 10 == 0 or idx == total_samples:
            elapsed = time.perf_counter() - start_time
            rate = idx / elapsed if elapsed > 0 else 0.0
            print(f"[{idx}/{total_samples}] Processed {idx} files ({rate:.2f} files/s)...")

        if pause_sec > 0:
            time.sleep(pause_sec)

    total_elapsed = time.perf_counter() - start_time

    # Save to CSV
    csv_headers = [
        "filename",
        "class",
        "aasist_spoof_risk",
        "aasist_margin",
        "speaker_similarity",
        "speaker_match",
        "risk_score",
        "risk_level",
        "recommended_action",
        "error",
    ]
    with open(CSV_OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()
        writer.writerows(all_records)
    print(f"\nDetailed CSV results saved to: {CSV_OUTPUT_PATH}")

    # Process class stats
    real_records = [r for r in all_records if r["class"] == "REAL"]
    synth_records = [r for r in all_records if r["class"] == "SYNTHETIC"]

    real_stats = compute_class_statistics(real_records)
    synth_stats = compute_class_statistics(synth_records)

    # Confusion matrix using risk level:
    # Threat detected: HIGH or CRITICAL
    # Not detected: LOW or MEDIUM
    # SYNTHETIC is Positive class, REAL is Negative class
    valid_records = [r for r in all_records if r["error"] is None]
    tp = sum(1 for r in valid_records if r["class"] == "SYNTHETIC" and r["risk_level"] in ("HIGH", "CRITICAL"))
    fn = sum(1 for r in valid_records if r["class"] == "SYNTHETIC" and r["risk_level"] in ("LOW", "MEDIUM"))
    fp = sum(1 for r in valid_records if r["class"] == "REAL" and r["risk_level"] in ("HIGH", "CRITICAL"))
    tn = sum(1 for r in valid_records if r["class"] == "REAL" and r["risk_level"] in ("LOW", "MEDIUM"))

    metrics = compute_metrics(tp, tn, fp, fn)

    # Hardest REAL samples (False positives / elevated risk)
    # 1. Highest final risk
    hardest_real_risk = sorted([r for r in real_records if r["error"] is None], key=lambda x: x["risk_score"], reverse=True)[:5]
    # 2. Highest spoof risk
    hardest_real_spoof = sorted([r for r in real_records if r["error"] is None], key=lambda x: x["aasist_spoof_risk"], reverse=True)[:5]

    # Hardest SYNTHETIC samples (Evasion / False negatives)
    # 1. Lowest spoof risk
    hardest_synth_spoof = sorted([r for r in synth_records if r["error"] is None], key=lambda x: x["aasist_spoof_risk"])[:5]
    # 2. Lowest final risk
    hardest_synth_risk = sorted([r for r in synth_records if r["error"] is None], key=lambda x: x["risk_score"])[:5]

    # Samples with speaker_match == TRUE AND spoof_risk >= 55%
    match_and_spoof_samples = [
        r for r in valid_records
        if r["speaker_match"] is True and r["aasist_spoof_risk"] >= 55.0
    ]

    # Generate summary lines
    summary_lines = []
    summary_lines.append("=" * 75)
    summary_lines.append("         VOXSHIELD CONTROLLED 90-SAMPLE DATASET EVALUATION SUMMARY")
    summary_lines.append("=" * 75)
    summary_lines.append(f"Backend URL              : {base_url}")
    summary_lines.append(f"Context Risk Evaluated   : 0.0 (Standard Baseline)")
    summary_lines.append(f"Total Execution Time     : {total_elapsed:.2f} s")
    summary_lines.append(f"Average Time Per Sample  : {total_elapsed / total_samples:.4f} s ({total_samples / total_elapsed:.2f} samples/s)")
    summary_lines.append(f"Total Evaluated Samples  : {total_samples}")
    summary_lines.append(f"  - Real Samples         : {len(real_records)}")
    summary_lines.append(f"  - Synthetic Samples    : {len(synth_records)}")
    summary_lines.append("")
    summary_lines.append("-" * 75)
    summary_lines.append("CLASS 1: REAL SPEECH (audio/evaluation/genuine/*.wav)")
    summary_lines.append("-" * 75)
    summary_lines.append(f"  Sample Count           : {real_stats['total']}")
    summary_lines.append(f"  Successful / Failed    : {real_stats['success']} / {real_stats['failed']}")
    summary_lines.append(f"  Mean AASIST Spoof Risk : {real_stats['mean_spoof']:.2f}%")
    summary_lines.append(f"  Median AASIST Spoof    : {real_stats['median_spoof']:.2f}%")
    summary_lines.append(f"  Mean Speaker Sim       : {real_stats['mean_sim']:.4f}")
    summary_lines.append(f"  Median Speaker Sim     : {real_stats['median_sim']:.4f}")
    summary_lines.append(f"  Mean Final Risk Score  : {real_stats['mean_risk']:.2f} / 100")
    summary_lines.append(f"  Median Final Risk      : {real_stats['median_risk']:.2f} / 100")
    summary_lines.append("  Risk Level Counts      : " +
                         f"LOW: {real_stats['level_counts']['LOW']}, " +
                         f"MEDIUM: {real_stats['level_counts']['MEDIUM']}, " +
                         f"HIGH: {real_stats['level_counts']['HIGH']}, " +
                         f"CRITICAL: {real_stats['level_counts']['CRITICAL']}")
    summary_lines.append("  Speaker Match Counts   : " +
                         f"TRUE: {real_stats['match_counts']['TRUE']}, " +
                         f"FALSE: {real_stats['match_counts']['FALSE']}")
    summary_lines.append("")
    summary_lines.append("-" * 75)
    summary_lines.append("CLASS 2: SYNTHETIC SPEECH (audio/evaluation/synthetic_wav/*.wav)")
    summary_lines.append("-" * 75)
    summary_lines.append(f"  Sample Count           : {synth_stats['total']}")
    summary_lines.append(f"  Successful / Failed    : {synth_stats['success']} / {synth_stats['failed']}")
    summary_lines.append(f"  Mean AASIST Spoof Risk : {synth_stats['mean_spoof']:.2f}%")
    summary_lines.append(f"  Median AASIST Spoof    : {synth_stats['median_spoof']:.2f}%")
    summary_lines.append(f"  Mean Speaker Sim       : {synth_stats['mean_sim']:.4f}")
    summary_lines.append(f"  Median Speaker Sim     : {synth_stats['median_sim']:.4f}")
    summary_lines.append(f"  Mean Final Risk Score  : {synth_stats['mean_risk']:.2f} / 100")
    summary_lines.append(f"  Median Final Risk      : {synth_stats['median_risk']:.2f} / 100")
    summary_lines.append("  Risk Level Counts      : " +
                         f"LOW: {synth_stats['level_counts']['LOW']}, " +
                         f"MEDIUM: {synth_stats['level_counts']['MEDIUM']}, " +
                         f"HIGH: {synth_stats['level_counts']['HIGH']}, " +
                         f"CRITICAL: {synth_stats['level_counts']['CRITICAL']}")
    summary_lines.append("  Speaker Match Counts   : " +
                         f"TRUE: {synth_stats['match_counts']['TRUE']}, " +
                         f"FALSE: {synth_stats['match_counts']['FALSE']}")
    summary_lines.append("")
    summary_lines.append("=" * 75)
    summary_lines.append("CONFUSION MATRIX (Threat Detected = HIGH or CRITICAL; Safe = LOW or MEDIUM)")
    summary_lines.append("=" * 75)
    summary_lines.append(f"  True Positives  (TP) : {tp:<5} (Synthetic speech detected as HIGH/CRITICAL)")
    summary_lines.append(f"  True Negatives  (TN) : {tn:<5} (Real speech categorized as LOW/MEDIUM)")
    summary_lines.append(f"  False Positives (FP) : {fp:<5} (Real speech falsely escalated to HIGH/CRITICAL)")
    summary_lines.append(f"  False Negatives (FN) : {fn:<5} (Synthetic speech categorized as LOW/MEDIUM)")
    summary_lines.append("")
    summary_lines.append("DETECTION METRICS (Controlled 90-Sample Evaluation Dataset Only)")
    summary_lines.append("Note: These metrics describe ONLY this controlled 90-sample evaluation dataset.")
    summary_lines.append("      Do not describe them as universal model accuracy.")
    summary_lines.append("-" * 75)
    summary_lines.append(f"  Detection Rate / Recall: {metrics['recall'] * 100:.2f}%")
    summary_lines.append(f"  Specificity            : {metrics['specificity'] * 100:.2f}%")
    summary_lines.append(f"  Precision              : {metrics['precision'] * 100:.2f}%")
    summary_lines.append(f"  F1 Score               : {metrics['f1']:.4f}")
    summary_lines.append(f"  Accuracy               : {metrics['accuracy'] * 100:.2f}%")
    summary_lines.append("")
    summary_lines.append("=" * 75)
    summary_lines.append("HARDEST REAL SAMPLES (Highest Risk / Highest Spoof Score)")
    summary_lines.append("=" * 75)
    summary_lines.append("Top 5 Real Samples with Highest Final Risk Score:")
    summary_lines.append(f"  {'Filename':<22}{'Risk Score':<12}{'Level':<10}{'Spoof %':<10}{'Sim':<10}{'Match'}")
    summary_lines.append("  " + "-" * 68)
    for r in hardest_real_risk:
        summary_lines.append(f"  {r['filename']:<22}{r['risk_score']:<12.2f}{r['risk_level']:<10}{r['aasist_spoof_risk']:<10.2f}{r['speaker_similarity']:<10.4f}{str(r['speaker_match'])}")
    summary_lines.append("")
    summary_lines.append("Top 5 Real Samples with Highest AASIST Spoof Score:")
    summary_lines.append(f"  {'Filename':<22}{'Spoof %':<12}{'Margin':<10}{'Sim':<10}{'Risk Score':<12}{'Level'}")
    summary_lines.append("  " + "-" * 68)
    for r in hardest_real_spoof:
        summary_lines.append(f"  {r['filename']:<22}{r['aasist_spoof_risk']:<12.2f}{r['aasist_margin']:<10.4f}{r['speaker_similarity']:<10.4f}{r['risk_score']:<12.2f}{r['risk_level']}")
    summary_lines.append("")
    summary_lines.append("=" * 75)
    summary_lines.append("HARDEST SYNTHETIC SAMPLES (Lowest Spoof / Lowest Final Risk)")
    summary_lines.append("=" * 75)
    summary_lines.append("Top 5 Synthetic Samples with Lowest AASIST Spoof Score:")
    summary_lines.append(f"  {'Filename':<22}{'Spoof %':<12}{'Margin':<10}{'Sim':<10}{'Risk Score':<12}{'Level'}")
    summary_lines.append("  " + "-" * 68)
    for r in hardest_synth_spoof:
        summary_lines.append(f"  {r['filename']:<22}{r['aasist_spoof_risk']:<12.2f}{r['aasist_margin']:<10.4f}{r['speaker_similarity']:<10.4f}{r['risk_score']:<12.2f}{r['risk_level']}")
    summary_lines.append("")
    summary_lines.append("Top 5 Synthetic Samples with Lowest Final Risk Score:")
    summary_lines.append(f"  {'Filename':<22}{'Risk Score':<12}{'Level':<10}{'Spoof %':<10}{'Sim':<10}{'Match'}")
    summary_lines.append("  " + "-" * 68)
    for r in hardest_synth_risk:
        summary_lines.append(f"  {r['filename']:<22}{r['risk_score']:<12.2f}{r['risk_level']:<10}{r['aasist_spoof_risk']:<10.2f}{r['speaker_similarity']:<10.4f}{str(r['speaker_match'])}")
    summary_lines.append("")
    summary_lines.append("=" * 75)
    summary_lines.append(f"SAMPLES WITH SPEAKER MATCH == TRUE AND SPOOF RISK >= 55% (Total: {len(match_and_spoof_samples)})")
    summary_lines.append("=" * 75)
    if match_and_spoof_samples:
        summary_lines.append(f"  {'Filename':<22}{'Class':<12}{'Spoof %':<10}{'Sim':<10}{'Risk Score':<12}{'Level'}")
        summary_lines.append("  " + "-" * 68)
        for r in match_and_spoof_samples:
            summary_lines.append(f"  {r['filename']:<22}{r['class']:<12}{r['aasist_spoof_risk']:<10.2f}{r['speaker_similarity']:<10.4f}{r['risk_score']:<12.2f}{r['risk_level']}")
    else:
        summary_lines.append("  None found in this dataset.")
    summary_lines.append("=" * 75)

    summary_text = "\n".join(summary_lines)

    with open(SUMMARY_OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(f"Human-readable summary saved to: {SUMMARY_OUTPUT_PATH}\n")

    # Output to stdout
    print(summary_text)
    print("\nCONTROLLED 90-SAMPLE EVALUATION COMPLETE")


if __name__ == "__main__":
    main()
