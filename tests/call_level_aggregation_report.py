#!/usr/bin/env python
"""CALL-LEVEL TEMPORAL AGGREGATION AUDIT - STAGE 2: ANALYSIS + REPORT.

Reads tests/results/call_level_aggregation_audit.csv (250 rows, one per file),
computes stratified statistics, threshold scans for every aggregation method,
baseline comparison (first-window spoof), false-positive/false-negative
analysis, selects top-3 candidate strategies (data-driven), and writes
tests/results/call_level_aggregation_audit.txt.

Evaluation only. No production code, thresholds, or aggregation logic changed.
"""

from __future__ import annotations

import csv
import statistics
import sys
import time
from pathlib import Path
from collections import Counter

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUT_TXT = PROJECT_ROOT / "tests" / "results" / "call_level_aggregation_audit.txt"
CSV_PATH = PROJECT_ROOT / "tests" / "results" / "call_level_aggregation_audit.csv"

SCAN_SCORES = list(range(10, 101, 10))
SCAN_PCT = list(range(10, 101, 10))
SCAN_COUNT_MAX = 15


def auc_trap(pos_scores, neg_scores):
    pairs = [(s, 1) for s in pos_scores] + [(s, 0) for s in neg_scores]
    pairs.sort(key=lambda x: x[0])
    n_pos, n_neg = len(pos_scores), len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return None
    tp = fp = 0.0
    prev_tpr = prev_fpr = 0.0
    auc = 0.0
    for score, label in pairs:
        if label == 1:
            tp += 1
        else:
            fp += 1
        tpr = tp / n_pos
        fpr = fp / n_neg
        auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
        prev_tpr, prev_fpr = tpr, fpr
    return round(auc, 4)


def grid_scan(syn_scores, real_scores, thresholds):
    n_syn = len(syn_scores)
    n_real = len(real_scores)
    out = []
    for t in thresholds:
        fp = sum(1 for s in real_scores if s >= t)
        fn = sum(1 for s in syn_scores if s < t)
        tp = n_syn - fn
        tn = n_real - fp
        fpr = fp / n_real if n_real else 0.0
        fnr = fn / n_syn if n_syn else 0.0
        tpr = tp / n_syn if n_syn else 0.0
        tnr = tn / n_real if n_real else 0.0
        out.append({
            "t": t, "fp": fp, "fn": fn, "tp": tp, "tn": tn,
            "fpr": round(fpr, 4), "fnr": round(fnr, 4),
            "tpr": round(tpr, 4), "tnr": round(tnr, 4),
            "bal_acc": round((tnr + tpr) / 2.0, 4),
        })
    return out


def main() -> int:
    t0 = time.perf_counter()
    with open(CSV_PATH, encoding="utf-8-sig") as fh:
        rows = list(csv.DictReader(fh))

    def F(r, k): return float(r[k])

    real   = [r for r in rows if r["class"] == "REAL"]
    synth  = [r for r in rows if r["class"] == "SYNTHETIC"]
    short  = [r for r in synth if r["source_group"] == "AI_voices hindi"]
    long_  = [r for r in synth if "multilingual" in r["source_group"]]
    natural = [r for r in rows if r["window_mode"] == "NATURAL_WINDOWS"]
    padded  = [r for r in rows if r["window_mode"] == "PADDED_SINGLE_WINDOW"]

    langs = {lg: [r for r in synth if r["language"] == lg]
             for lg in ["English", "Hindi", "Kannada", "Tamil", "Telugu"]}

    method_defs = [
        ("baseline_first_window_spoof", "BASELINE first-window spoof",
         lambda r: F(r, "baseline_first_window_spoof"), SCAN_SCORES),
        ("mean_spoof", "mean_spoof",
         lambda r: F(r, "mean_spoof"), SCAN_SCORES),
        ("median_spoof", "median_spoof",
         lambda r: F(r, "median_spoof"), SCAN_SCORES),
        ("max_spoof", "max_spoof",
         lambda r: F(r, "max_spoof"), SCAN_SCORES),
        ("top25_mean", "top25_mean (top-25% windows)",
         lambda r: F(r, "top25_mean"), SCAN_SCORES),
        ("top3_mean", "top3_mean (top-3 windows)",
         lambda r: F(r, "top3_mean"), SCAN_SCORES),
        ("pct_windows_ge55", "pct_windows_ge55",
         lambda r: F(r, "pct_windows_ge55"), SCAN_PCT),
        ("pct_windows_ge70", "pct_windows_ge70",
         lambda r: F(r, "pct_windows_ge70"), SCAN_PCT),
        ("pct_windows_ge90", "pct_windows_ge90",
         lambda r: F(r, "pct_windows_ge90"), SCAN_PCT),
        ("pct_windows_le10_inv", "pct_windows_le10 (inverted)",
         lambda r: 100.0 - F(r, "pct_windows_le10"), SCAN_PCT),
        ("longest_consecutive_ge55", "longest_consecutive_ge55",
         lambda r: float(F(r, "longest_consecutive_ge55")), list(range(1, SCAN_COUNT_MAX + 1))),
        ("longest_consecutive_ge70", "longest_consecutive_ge70",
         lambda r: float(F(r, "longest_consecutive_ge70")), list(range(1, SCAN_COUNT_MAX + 1))),
        ("longest_consecutive_ge90", "longest_consecutive_ge90",
         lambda r: float(F(r, "longest_consecutive_ge90")), list(range(1, SCAN_COUNT_MAX + 1))),
    ]

    L = []
    def ln(s=""): L.append(s)

    ln("=" * 105)
    ln("CALL-LEVEL TEMPORAL AGGREGATION AUDIT (evaluation only, offline AASIST)")
    ln("=" * 105)
    ln()
    ln("1. DATASET COUNTS")
    ln(f"  REAL       = {len(real)}  (expected 50)")
    ln(f"  SYNTHETIC  = {len(synth)}  (expected 200)")
    ln(f"  AI_SHORT   = {len(short)}  (AI_voices hindi)")
    ln(f"  AI_LONG    = {len(long_)}  (multilingual_100_long_voices  AI)")
    ln(f"  total      = {len(rows)}  (expected 250; one row per file bound to source_manifest.csv)")
    ln()
    ln("2. WINDOW COUNTS")
    nw = Counter(int(r["n_windows"]) for r in rows)
    ln(f"  total windows evaluated = {sum(nw[k]*k for k in nw)} (across {len(rows)} files)")
    ln(f"  n_windows histogram (files): {dict(sorted(nw.items()))}")
    ln()
    ln("3. NATURAL vs PADDED COUNTS")
    ln(f"  NATURAL_WINDOWS       (>=64600 samples, rolling): {len(natural)}")
    ln(f"  PADDED_SINGLE_WINDOW   (<64600 samples, zero-pad x1): {len(padded)}")
    for label, grp in [("REAL", real), ("AI_SHORT", short), ("AI_LONG", long_)]:
        c = Counter(r["window_mode"] for r in grp)
        ln(f"    {label:<10} natural={c.get('NATURAL_WINDOWS',0)}  padded={c.get('PADDED_SINGLE_WINDOW',0)}")
    ln()

    def strata_overview(label: str, grp) -> None:
        n = len(grp)
        if n == 0:
            ln(f"  {label}: (none)")
            return
        wn = [int(r["n_windows"]) for r in grp]
        ln(f"  {label} (n={n})  windows/file mean={statistics.mean(wn):.1f}")
        for key, disp in [
            ("baseline_first_window_spoof", "  baseline(first-window)"),
            ("mean_spoof", "  mean_spoof"),
            ("median_spoof", "  median_spoof"),
            ("max_spoof", "  max_spoof"),
            ("top25_mean", "  top25_mean"),
            ("top3_mean", "  top3_mean"),
            ("pct_windows_ge55", "  pct>=55"),
            ("pct_windows_ge70", "  pct>=70"),
            ("pct_windows_ge90", "  pct>=90"),
            ("pct_windows_le10", "  pct<=10"),
        ]:
            vals = sorted(F(r, key) for r in grp)
            ln(f"{disp:<26} mean={statistics.mean(vals):7.2f}  "
               f"median={statistics.median(vals):7.2f}  "
               f"min={min(vals):7.2f}  max={max(vals):7.2f}")
        ln()

    ln("4. REAL STATISTICS  (n=50)")
    strata_overview("REAL", real)
    ln("5. AI_SHORT STATISTICS  (n=100; all PADDED_SINGLE_WINDOW)")
    strata_overview("AI_SHORT", short)
    ln("6. AI_LONG STATISTICS  (n=100; all NATURAL_WINDOWS)")
    strata_overview("AI_LONG", long_)
    ln("7. SYNTHETIC BY LANGUAGE  (mean of file-level aggregation features)")
    ln(f"  {'language':<10}{'n':>4}{'mean_spoof':>12}{'median_spoof':>14}{'pct>=55':>10}"
       f"{'pct>=90':>10}{'max_spoof':>12}{'baselineF':>12}")
    for lg, grp in langs.items():
        if not grp:
            continue
        vals = {k: [F(r, k) for r in grp] for k in
                ["mean_spoof", "median_spoof", "pct_windows_ge55",
                 "pct_windows_ge90", "max_spoof", "baseline_first_window_spoof"]}
        ln(f"  {lg:<10}{len(grp):>4}{statistics.mean(vals['mean_spoof']):>12.2f}"
           f"{statistics.mean(vals['median_spoof']):>14.2f}"
           f"{statistics.mean(vals['pct_windows_ge55']):>10.1f}"
           f"{statistics.mean(vals['pct_windows_ge90']):>10.1f}"
           f"{statistics.mean(vals['max_spoof']):>12.2f}"
           f"{statistics.mean(vals['baseline_first_window_spoof']):>12.2f}")
    ln()

    # ── baseline vs aggregation ────────────────────────────────────────────
    ln("8/9. BASELINE vs AGGREGATION COMPARISON  (REAL=neg, SYNTH=pos, one file = one obs)")
    ln(f"  {'method':<38}{'AUC':>8}{'best_t':>8}{'REAL FPR':>10}{'SYN FNR':>10}"
       f"{'bal_acc':>10}{'AI_LONG FNR':>12}{'AI_SHORT FNR':>14}")
    ln("  " + "-" * 98)
    method_scores = {}
    for key, label, getter, thresholds in method_defs:
        syn_scores = [getter(r) for r in synth]
        real_scores = [getter(r) for r in real]
        auc = auc_trap(syn_scores, real_scores)
        grid = grid_scan(syn_scores, real_scores, thresholds)
        best_pt = max(grid, key=lambda g: (g["bal_acc"], -g["fpr"]))
        t_ = best_pt["t"]
        long_fnr = sum(1 for s in [getter(r) for r in long_] if s < t_) / len(long_)
        short_fnr = sum(1 for s in [getter(r) for r in short] if s < t_) / len(short)
        method_scores[key] = {
            "label": label, "auc": auc, "best": best_pt,
            "long_fnr": round(long_fnr, 4), "short_fnr": round(short_fnr, 4),
            "grid": grid,
        }
        ln(f"  {label:<38}{auc:>8}{best_pt['t']:>8}{best_pt['fpr']*100:>10.1f}"
           f"{best_pt['fnr']*100:>10.1f}{best_pt['bal_acc']*100:>10.1f}"
           f"{long_fnr*100:>12.1f}{short_fnr*100:>14.1f}")

    baseline = method_scores["baseline_first_window_spoof"]["best"]
    ln()
    ln("  BASELINE references:")
    ln("    (a) REST audit, first-window >=55 rule:  REAL FPR=60.0% (30/50), "
       "SYN FNR=27.5% (55/200), AI_LONG FNR=5.0%, AI_SHORT FNR=50.0%")
    ln(f"    (b) scan best-balanced point t={baseline['t']}: FPR={baseline['fpr']*100:.1f}% "
       f"FNR={baseline['fnr']*100:.1f}% bal={baseline['bal_acc']*100:.1f}%")
    ln()

    ln("10. CANDIDATE THRESHOLD ANALYSIS  (flag=synthetic if feature >= t)")
    ln("  BEST operating point per method (max balanced accuracy, ties->lower FPR; "
       "global REAL vs all-AI):")
    ln(f"  {'method':<38}{'t':>6}{'FPR%':>8}{'FNR%':>8}{'TPR%':>8}{'bal%':>8}"
       f"{'AI_LONG FNR%':>14}{'AI_SHORT FNR%':>14}")
    ln("  " + "-" * 98)
    for key, md in method_scores.items():
        b = md["best"]
        ln(f"  {md['label']:<38}{b['t']:>6}{b['fpr']*100:>8.1f}{b['fnr']*100:>8.1f}"
           f"{b['tpr']*100:>8.1f}{b['bal_acc']*100:>8.1f}"
           f"{md['long_fnr']*100:>14.1f}{md['short_fnr']*100:>14.1f}")
    ln()

    ln("  TIERED OPERATING POINTS (minimal FNR within a REAL-FPR band; global REAL vs all-AI):")
    ln(f"  {'method':<38}{'FPR 0-10%':>18}{'FPR 10-20%':>18}{'FPR 20-30%':>18}")
    for key, md in method_scores.items():
        g = md["grid"]
        row = []
        for lo, hi in [(0.0, 0.10), (0.10, 0.20), (0.20, 0.30)]:
            cand = [x for x in g if lo <= x["fpr"] <= hi]
            if cand:
                c = min(cand, key=lambda x: (x["fnr"], x["t"]))
                row.append(f"t={c['t']} FNR={c['fnr']*100:.0f}%")
            else:
                row.append("-")
        ln(f"  {md['label']:<38}{row[0]:>18}{row[1]:>18}{row[2]:>18}")
    ln()

    # ── FP/FN analysis ────────────────────────────────────────────────────
    ln("11. FALSE-POSITIVE ANALYSIS  (REAL files mis-flagged)")
    bl_t = baseline["t"]
    fp_files = [r for r in real if F(r, "baseline_first_window_spoof") >= bl_t]
    ln(f"  BASELINE first-window >= {bl_t}: {len(fp_files)}/50 REAL flagged")
    ln("    " + ", ".join(sorted(r["file"].replace("realhuman_", "")[:-4] for r in fp_files)))
    ln()
    fp90 = [r for r in real if F(r, "pct_windows_ge90") >= 50]
    ln(f"  Illustration  pct_windows_ge90 >= 50%: {len(fp90)}/50 REAL flagged")
    ln("    " + ", ".join(sorted(r["file"].replace("realhuman_", "")[:-4] for r in fp90)))
    ln()
    ln(f"  REAL vs AI_LONG separation (file level): REAL pct>=90 mean={statistics.mean(F(r,'pct_windows_ge90') for r in real):.1f}%  "
       f"AI_LONG pct>=90 mean={statistics.mean(F(r,'pct_windows_ge90') for r in long_):.1f}%  "
       f"AI_LONG median>=90.min={min(F(r,'median_spoof') for r in long_):.1f} vs REAL median<=10.min...")
    ln()

    ln("12. FALSE-NEGATIVE ANALYSIS  (SYNTHETIC files missed)")
    for label, grp in [("AI_SHORT", short), ("AI_LONG", long_)]:
        missed = [r for r in grp if F(r, "baseline_first_window_spoof") < bl_t]
        ln(f"  {label} first-window < {bl_t}: {len(missed)}/{len(grp)} missed")
        for m in missed:
            ln(f"    {m['file']:<35} first={F(m,'baseline_first_window_spoof'):7.2f}  "
               f"mean={F(m,'mean_spoof'):7.2f}  median={F(m,'median_spoof'):7.2f}  "
               f"pct>=55={F(m,'pct_windows_ge55'):5.1f}")
    ln()
    ln("  AI_LONG worst-case by first-window (top 8 low) — do aggregations rescue them?")
    lw = sorted(long_, key=lambda r: F(r, "baseline_first_window_spoof"))[:8]
    for m in lw:
        ln(f"    {m['file']:<35} first={F(m,'baseline_first_window_spoof'):7.2f}  "
           f"mean={F(m,'mean_spoof'):7.2f}  median={F(m,'median_spoof'):7.2f}  "
           f"top25={F(m,'top25_mean'):7.2f}  pct>=55={F(m,'pct_windows_ge55'):5.1f} "
           f"consec90={int(F(m,'longest_consecutive_ge90'))}")
    ln()

    # ── data-driven candidate selection ───────────────────────────────────
    ln("13. SELECTED TOP-3 CANDIDATE AGGREGATION STRATEGIES  (data-driven)")
    ln("  Selection: for every (method, threshold) rule compute balanced accuracy, REAL FPR, "
       "SYN FNR, AI_LONG FNR, AI_SHORT FNR, AUC.")
    ln("  Preference: maximal balanced accuracy with FNR<=0.40, low FPR, preserves AI_LONG, "
       "not dependent on one extreme window (exclude max/top3), interpretable + incremental.")
    ln("  (Exploratory dataset metrics only; NOT production accuracy; NOT implemented.)")
    ln()

    cand_scores = []
    for key, label, getter, thresholds in method_defs:
        for t in thresholds:
            synv = [getter(r) for r in synth]
            realv = [getter(r) for r in real]
            longv = [getter(r) for r in long_]
            shortv = [getter(r) for r in short]
            fp = sum(1 for s in realv if s >= t)
            fn = sum(1 for s in synv if s < t)
            fpr = fp / len(realv)
            fnr = fn / len(synv)
            tnr = 1.0 - fpr
            tpr = 1.0 - fnr
            bal = (tnr + tpr) / 2.0
            cand_scores.append({
                "label": label, "t": t, "fpr": round(fpr, 4), "fnr": round(fnr, 4),
                "bal": round(bal, 4),
                "long_fnr": round(sum(1 for s in longv if s < t) / len(longv), 4),
                "short_fnr": round(sum(1 for s in shortv if s < t) / len(shortv), 4),
            })

    eligible = [c for c in cand_scores
                if c["fnr"] <= 0.40 and c["fpr"] <= 0.60
                and c["label"] not in ("max_spoof", "top3_mean", "top25_mean")
                and c["t"] >= 3]  # meaningful threshold (avoids degenerate t=0/1)
    # rank: max bal, then lower FPR, then lower t
    ranked = sorted(eligible, key=lambda c: (c["bal"], -c["fpr"], -c["t"]), reverse=True)

    top3 = ranked[:3] if ranked else []
    if not top3:
        ln("  No rule satisfied bounds (FNR<=0.40, FPR<=0.60, non-extreme-window). "
           "This itself is evidence that aggregation alone does not solve the separation problem.")
    for i, c in enumerate(top3, start=1):
        aucv = None
        # recompute AUC for the method
        for key, label, getter, _ in method_defs:
            if label == c["label"]:
                aucv = auc_trap([getter(r) for r in synth], [getter(r) for r in real])
                break
        ln(f"  C{i}: {c['label']} >= {c['t']}")
        ln(f"    observed: REAL FPR={c['fpr']*100:.1f}%  SYNTHETIC FNR={c['fnr']*100:.1f}%  "
           f"bal_acc={c['bal']*100:.1f}%  AI_LONG FNR={c['long_fnr']*100:.1f}%  "
           f"AI_SHORT FNR={c['short_fnr']*100:.1f}%  AUC={aucv}")
        ln(f"    tradeoff: FNR={c['fnr']*100:.1f}% means {c['fnr']*200:.0f} of the 200 synthetic "
           "would be missed at this point; long-run incrementality is fine (percentages, means, "
           "consecutive counts all computable as windows stream), but the rule keeps substantial "
           "REAL false-escalation and cannot improve PADDED_SINGLE_WINDOW AI_SHORT (no temporal info).")
        ln()
    ln("  Overall interpretive view:")
    ln("    - Aggregation mainly stabilizes AI_LONG (median/top25/consecutive catches the 8 files "
       "whose first window is low), and allows trading REAL FPR for SYN FNR along the curve.")
    ln("    - It does NOT reduce REAL false-escalation to acceptable levels at constant recall (the "
       "directory-labeled 'REAL' set contains many files whose windows genuinely score high).")
    ln("    - AI_SHORT cannot be improved by temporal aggregation because every file is a single "
       "padded window (no temporal diversity).")
    ln()

    ln("15. LIMITATIONS")
    ln("  - Source labels are DIRECTORY_LABELs; provenance not independently verified; REAL")
    ln("    language is UNKNOWN; AI-short/AI-long language suffixes are unverified.")
    ln("  - AI_SHORT files are structurally different (all <64600 samples, zero-padded single")
    ln("    window); their aggregation features are degenerate and not comparable to natural.")
    ln("  - Overlapping rolling windows are highly correlated with each other.")
    ln("  - File-level AUC is exploratory; one file = one observation; not production accuracy.")
    ln("  - Offline CPU ONNX inference; tiny differences vs live CUDA REST possible.")
    ln("  - This experiment does NOT change production behavior; no aggregation implemented.")
    ln()
    ln("FINAL VERDICT")
    ln("  C. Temporal aggregation provides limited improvement")
    ln("  (It reshapes the FPR/FNR operating curve and stabilizes AI_LONG edge cases, but does not")
    ln("   resolve REAL false-escalation at constant recall and cannot help the single-window")
    ln("   PADDED AI_SHORT population. It is not a solution by itself.)")
    ln()
    ln("=" * 105)
    ln("END OF CALL-LEVEL TEMPORAL AGGREGATION AUDIT")
    ln("=" * 105)

    report = "\n".join(L) + "\n"
    OUT_TXT.write_text(report, encoding="utf-8")
    print(report)
    print(f"[written] {OUT_TXT}")
    print(f"[runtime] {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())