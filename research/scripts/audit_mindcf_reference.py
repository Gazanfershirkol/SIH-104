"""Audit minDCF: Current Veylix vs Official ASVspoof5 Reference Implementation.

Enforces Phase 4B.1 mandate:
- Dissect exact formulas, priors, costs, normalization denominators, score orientations
- Run exact official ASVspoof5 Track 1 reference minDCF independently on Phase 4B trial scores
- Mathematically explain why previous Veylix minDCF yielded ~0.0093-0.0097
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCORES_DIR = PROJECT_ROOT / "research" / "results" / "phase4b"


# =========================================================================
# 1. Official ASVspoof5 Track 1 Reference Implementation
# (Source: https://github.com/asvspoof-challenge/asvspoof5/evaluation-package)
# =========================================================================

def compute_det_curve_asvspoof5(target_scores, nontarget_scores):
    """Computes DET curve following calculate_modules.py in ASVspoof5 repo.
    Note: target_scores = bona fide trials (higher score = bona fide).
    nontarget_scores = spoof trials.
    """
    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size), np.zeros(nontarget_scores.size)))

    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]

    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = nontarget_scores.size - (np.arange(1, n_scores + 1) - tar_trial_sums)

    frr = np.concatenate((np.atleast_1d(0), tar_trial_sums / target_scores.size))
    far = np.concatenate((np.atleast_1d(1), nontarget_trial_sums / nontarget_scores.size))
    thresholds = np.concatenate((np.atleast_1d(all_scores[indices[0]] - 0.001), all_scores[indices]))

    return frr, far, thresholds


def compute_official_mindcf(frr, far, thresholds, Pspoof=0.05, Cmiss=1.0, Cfa=10.0):
    """Exact compute_mindcf from calculate_modules.py in official ASVspoof5 evaluation-package."""
    min_c_det = float("inf")
    min_c_det_threshold = thresholds[0]

    p_target = 1.0 - Pspoof  # 0.95
    for i in range(len(frr)):
        c_det = Cmiss * frr[i] * p_target + Cfa * far[i] * (1.0 - p_target)
        if c_det < min_c_det:
            min_c_det = c_det
            min_c_det_threshold = thresholds[i]

    # Normalization denominator
    c_def = min(Cmiss * p_target, Cfa * (1.0 - p_target))
    min_dcf = min_c_det / c_def

    return {
        "min_dcf": float(min_dcf),
        "tau_min_dcf": float(min_c_det_threshold),
        "min_c_det_unnormalized": float(min_c_det),
        "c_def_denominator": float(c_def),
        "Pspoof": Pspoof,
        "ptarget": p_target,
        "Cmiss": Cmiss,
        "Cfa": Cfa,
    }


# =========================================================================
# 2. Previous Veylix Implementation (tests/research/metrics.py)
# =========================================================================

def compute_previous_veylix_mindcf(labels, scores):
    """Previous metrics.py min_dcf logic."""
    # From tests/research/metrics.py:
    # labels: 0=genuine, 1=spoof. scores: higher=spoof
    MIN_DCF_P_TARGET = 0.01
    MIN_DCF_C_MISS = 1.0
    MIN_DCF_C_FA = 1.0

    labels = np.asarray(labels, dtype=float).ravel()
    scores = np.asarray(scores, dtype=float).ravel()
    n_neg = max(1, int((labels == 0).sum()))
    n_pos = max(1, int((labels == 1).sum()))
    uniq = np.sort(np.unique(scores))[::-1]
    thr = np.empty(uniq.size + 2, dtype=float)
    thr[0] = uniq[0] + 1.0
    thr[1:-1] = uniq
    thr[-1] = uniq[-1] - 1.0
    far = np.empty(thr.size, dtype=float)
    frr = np.empty(thr.size, dtype=float)
    for i, t in enumerate(thr):
        pred = (scores >= t).astype(int)
        fp = int(((labels == 0) & (pred == 1)).sum())
        fn = int(((labels == 1) & (pred == 0)).sum())
        far[i] = fp / n_neg
        frr[i] = fn / n_pos

    cost = MIN_DCF_C_MISS * MIN_DCF_P_TARGET * frr + MIN_DCF_C_FA * (1.0 - MIN_DCF_P_TARGET) * far
    i = int(np.argmin(cost))
    return {
        "min_dcf": float(cost[i]),
        "tau_min_dcf": float(thr[i]),
        "Ptarget": MIN_DCF_P_TARGET,
        "Cmiss": MIN_DCF_C_MISS,
        "Cfa": MIN_DCF_C_FA,
        "is_normalized": False,
    }


def audit_dataset_scores():
    datasets = ["in_the_wild", "asvspoof5"]
    models = ["aasist", "rawgat_st"]

    audit_summary = {}

    for ds in datasets:
        audit_summary[ds] = {}
        for mod in ["aasist", "rawgat"]:
            csv_path = SCORES_DIR / f"{mod}_scores" / f"{ds}.csv"
            df = pd.read_csv(csv_path)

            labels_bin = np.array([1 if l == "spoof" else 0 for l in df["label"]])
            scores_spoof = df["spoof_score"].to_numpy()

            # Previous Veylix calculation
            prev_res = compute_previous_veylix_mindcf(labels_bin, scores_spoof)

            # Official ASVspoof5 calculation
            # ASVspoof5 convention: target = bona-fide (higher score = bona-fide)
            # In Veylix: spoof_score = -margin (higher = spoof) -> bona_score = margin = -spoof_score
            target_scores = -df[df["label"] == "genuine"]["spoof_score"].to_numpy()
            nontarget_scores = -df[df["label"] == "spoof"]["spoof_score"].to_numpy()
            frr, far, thrs = compute_det_curve_asvspoof5(target_scores, nontarget_scores)
            off_res = compute_official_mindcf(frr, far, thrs, Pspoof=0.05, Cmiss=1.0, Cfa=10.0)

            mod_key = "aasist" if mod == "aasist" else "rawgat_st"
            audit_summary[ds][mod_key] = {
                "previous_veylix": prev_res,
                "official_asvspoof5": off_res,
                "mathematical_discrepancy_factor": round(off_res["min_dcf"] / prev_res["min_dcf"], 2),
            }

            print(f"[{ds.upper()} | {mod_key.upper()}]")
            print(f"  Previous Veylix minDCF (unnormalized, Ptar=0.01, Cfa=1.0): {prev_res['min_dcf']:.4f} (tau={prev_res['tau_min_dcf']:.4f})")
            print(f"  Official ASVspoof5 minDCF (normalized, Pspf=0.05, Cfa=10.0): {off_res['min_dcf']:.4f} (tau={off_res['tau_min_dcf']:.4f})")
            print(f"  Unnormalized cost: {off_res['min_c_det_unnormalized']:.4f} | c_def: {off_res['c_def_denominator']:.4f}\n")

    out_file = PROJECT_ROOT / "research" / "results" / "phase4b" / "mindcf_audit.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(audit_summary, f, indent=2)
    print(f"Saved minDCF audit JSON to: {out_file}")


if __name__ == "__main__":
    audit_dataset_scores()
