"""Evaluate DiffWave Selected Subset against VoxShield Backend.

Client-only script testing all WAV files in audio/external_eval/diffwave_selected
against POST http://127.0.0.1:8000/analyze with context_risk=0.8.
"""

import csv
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

try:
    import requests
except ImportError:
    print("[ERROR] 'requests' library is required. Please install or run within .venv.")
    sys.exit(1)

AUDIO_DIR = os.path.join("audio", "external_eval", "diffwave_selected")
RESULTS_DIR = os.path.join("tests", "results")
CSV_OUTPUT_PATH = os.path.join(RESULTS_DIR, "diffwave_221_results.csv")
SUMMARY_OUTPUT_PATH = os.path.join(RESULTS_DIR, "diffwave_221_summary.txt")
BACKEND_URL = "http://127.0.0.1:8000/analyze"
CONTEXT_RISK = 0.8


def analyze_file(file_path: str, context_risk: float = CONTEXT_RISK) -> Optional[Dict[str, Any]]:
    """Send audio file to VoxShield backend POST /analyze."""
    filename = os.path.basename(file_path)
    try:
        with open(file_path, "rb") as f:
            files = {"file": (filename, f, "audio/wav")}
            data = {"context_risk": str(context_risk)}
            resp = requests.post(BACKEND_URL, files=files, data=data, timeout=30.0)

        if resp.status_code != 200:
            print(f"\n[WARN] File {filename} HTTP {resp.status_code}: {resp.text[:120]}")
            return None

        result = resp.json()
        # Verify essential fields
        if "aasist" not in result or "speaker" not in result or "risk" not in result:
            print(f"\n[WARN] Malformed response for {filename}")
            return None
        return result

    except requests.exceptions.RequestException as e:
        print(f"\n[ERROR] Request failed for {filename}: {e}")
        return None
    except Exception as e:
        print(f"\n[ERROR] Unexpected error analyzing {filename}: {e}")
        return None


def main() -> None:
    print("=" * 70)
    print("      VOXSHIELD EXTERNAL EVALUATION: DIFFWAVE SELECTED SUBSET")
    print("=" * 70)
    print(f"Target Directory : {AUDIO_DIR}")
    print(f"Backend Endpoint : {BACKEND_URL}")
    print(f"Context Risk     : {CONTEXT_RISK}")
    print("=" * 70)

    if not os.path.isdir(AUDIO_DIR):
        print(f"[FATAL] Directory not found: {AUDIO_DIR}")
        sys.exit(1)

    wav_files = sorted([f for f in os.listdir(AUDIO_DIR) if f.lower().endswith(".wav")])
    total_files = len(wav_files)
    print(f"Found {total_files} WAV files to evaluate.\n")

    if total_files == 0:
        print("[FATAL] No WAV files found in target directory.")
        sys.exit(1)

    os.makedirs(RESULTS_DIR, exist_ok=True)

    successful_results: List[Dict[str, Any]] = []
    failed_files: List[str] = []

    start_time = time.perf_counter()

    for idx, fname in enumerate(wav_files, start=1):
        fpath = os.path.join(AUDIO_DIR, fname)
        res = analyze_file(fpath)

        if res is not None:
            aasist_data = res.get("aasist", {})
            speaker_data = res.get("speaker", {})
            risk_data = res.get("risk", {})

            rec = {
                "filename": fname,
                "aasist_spoof_risk": float(aasist_data.get("spoof_risk", 0.0)),
                "aasist_margin": float(aasist_data.get("margin", 0.0)),
                "speaker_similarity": float(speaker_data.get("similarity", 0.0)),
                "speaker_match": bool(speaker_data.get("match", False)),
                "context_risk": float(res.get("context_risk", CONTEXT_RISK)),
                "risk_score": float(risk_data.get("score", 0.0)),
                "risk_level": str(risk_data.get("level", "UNKNOWN")),
                "recommended_action": str(risk_data.get("recommended_action", "")),
            }
            successful_results.append(rec)
        else:
            failed_files.append(fname)

        if idx % 10 == 0 or idx == total_files:
            elapsed = time.perf_counter() - start_time
            rate = idx / elapsed if elapsed > 0 else 0.0
            print(f"[{idx}/{total_files}] Processed {idx} files ({rate:.2f} files/s, {len(failed_files)} failed)...")

    total_elapsed = time.perf_counter() - start_time
    success_count = len(successful_results)
    failed_count = len(failed_files)
    avg_time_per_file = (total_elapsed / success_count) if success_count > 0 else 0.0

    # Risk level distribution
    level_counts = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
    for r in successful_results:
        lvl = r["risk_level"]
        level_counts[lvl] = level_counts.get(lvl, 0) + 1

    # Statistical aggregations
    if success_count > 0:
        spoof_risks = [r["aasist_spoof_risk"] for r in successful_results]
        speaker_sims = [r["speaker_similarity"] for r in successful_results]
        final_risks = [r["risk_score"] for r in successful_results]

        mean_spoof = statistics.mean(spoof_risks)
        median_spoof = statistics.median(spoof_risks)
        mean_sim = statistics.mean(speaker_sims)
        mean_risk = statistics.mean(final_risks)
    else:
        mean_spoof = median_spoof = mean_sim = mean_risk = 0.0

    # 10 lowest AASIST spoof-risk samples
    lowest_10_spoof = sorted(successful_results, key=lambda x: x["aasist_spoof_risk"])[:10]

    # Samples with speaker_match == True AND aasist_spoof_risk >= 55
    match_and_spoof_samples = [
        r for r in successful_results
        if r["speaker_match"] is True and r["aasist_spoof_risk"] >= 55.0
    ]

    # Save to CSV
    csv_headers = [
        "filename",
        "aasist_spoof_risk",
        "aasist_margin",
        "speaker_similarity",
        "speaker_match",
        "context_risk",
        "risk_score",
        "risk_level",
        "recommended_action",
    ]
    with open(CSV_OUTPUT_PATH, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=csv_headers)
        writer.writeheader()
        writer.writerows(successful_results)
    print(f"\nDetailed CSV results saved to: {CSV_OUTPUT_PATH}")

    # Build Summary Text
    summary_lines = []
    summary_lines.append("=" * 70)
    summary_lines.append("      VOXSHIELD DIFFWAVE 221 SUBSET EVALUATION SUMMARY")
    summary_lines.append("=" * 70)
    summary_lines.append(f"Target Directory         : {AUDIO_DIR}")
    summary_lines.append(f"Backend Endpoint         : {BACKEND_URL}")
    summary_lines.append(f"Context Risk Evaluated   : {CONTEXT_RISK:.2f}")
    summary_lines.append(f"Total Execution Time     : {total_elapsed:.2f} s")
    summary_lines.append(f"Average Time Per File    : {avg_time_per_file:.4f} s ({1.0/avg_time_per_file if avg_time_per_file>0 else 0:.2f} files/s)")
    summary_lines.append("")
    summary_lines.append("ANALYSIS COUNTS")
    summary_lines.append(f"  Total Files Found      : {total_files}")
    summary_lines.append(f"  Successful Analyses    : {success_count}")
    summary_lines.append(f"  Failed Analyses        : {failed_count}")
    summary_lines.append("")
    summary_lines.append("DECISION LEVEL BREAKDOWN")
    summary_lines.append(f"  LOW                    : {level_counts.get('LOW', 0)}")
    summary_lines.append(f"  MEDIUM                 : {level_counts.get('MEDIUM', 0)}")
    summary_lines.append(f"  HIGH                   : {level_counts.get('HIGH', 0)}")
    summary_lines.append(f"  CRITICAL               : {level_counts.get('CRITICAL', 0)}")
    summary_lines.append("")
    summary_lines.append("METRIC STATISTICS")
    summary_lines.append(f"  Mean AASIST Spoof Risk : {mean_spoof:.2f}%")
    summary_lines.append(f"  Median AASIST Spoof    : {median_spoof:.2f}%")
    summary_lines.append(f"  Mean Speaker Similarity: {mean_sim:.4f}")
    summary_lines.append(f"  Mean Final Risk Score  : {mean_risk:.2f} / 100")
    summary_lines.append("")
    summary_lines.append("=" * 70)
    summary_lines.append("TOP 10 LOWEST AASIST SPOOF-RISK SAMPLES (Hardest Synthetic Speech)")
    summary_lines.append("=" * 70)
    summary_lines.append(f"{'Filename':<34}{'Spoof %':<10}{'Sim':<10}{'Match':<8}{'Risk':<8}{'Level'}")
    summary_lines.append("-" * 70)
    for r in lowest_10_spoof:
        summary_lines.append(
            f"{r['filename']:<34}{r['aasist_spoof_risk']:<10.2f}{r['speaker_similarity']:<10.4f}{str(r['speaker_match']):<8}{r['risk_score']:<8.1f}{r['risk_level']}"
        )
    summary_lines.append("")
    summary_lines.append("=" * 70)
    summary_lines.append(f"SAMPLES WITH SPEAKER MATCH == TRUE AND AASIST SPOOF RISK >= 55% (Total: {len(match_and_spoof_samples)})")
    summary_lines.append("=" * 70)
    if match_and_spoof_samples:
        summary_lines.append(f"{'Filename':<34}{'Spoof %':<10}{'Sim':<10}{'Match':<8}{'Risk':<8}{'Level'}")
        summary_lines.append("-" * 70)
        for r in match_and_spoof_samples:
            summary_lines.append(
                f"{r['filename']:<34}{r['aasist_spoof_risk']:<10.2f}{r['speaker_similarity']:<10.4f}{str(r['speaker_match']):<8}{r['risk_score']:<8.1f}{r['risk_level']}"
            )
    else:
        summary_lines.append("  None found.")
    summary_lines.append("=" * 70)

    summary_text = "\n".join(summary_lines)

    with open(SUMMARY_OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(summary_text)
    print(f"Human-readable summary saved to: {SUMMARY_OUTPUT_PATH}\n")

    # Print summary to stdout
    print(summary_text)


if __name__ == "__main__":
    main()
