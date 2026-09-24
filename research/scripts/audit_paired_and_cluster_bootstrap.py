"""Phase 4B.1: Paired Model Comparison, Speaker-Cluster Bootstrap, and Attack Binomial CIs.

Strictly enforces Phase 4B.1 requirements:
1. Paired comparison on identical samples: Delta_EER = RawGAT_EER - AASIST_EER with 95% CI
2. Paired Delta_AUC with 95% CI
3. Speaker-cluster bootstrap (clustering by speaker_id) vs sample-level bootstrap
4. Quarantines test-derived thresholds as STATUS=EXPLORATORY_THRESHOLD-ON-TEST
5. Binomial confidence intervals (Wilson score interval) for all attack recall measurements (N=25)
6. Threshold-free attack metrics: Attack vs Genuine AUC
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT / "tests" / "research") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "tests" / "research"))

from metrics import eer_with_threshold, roc_auc

SCORES_DIR = PROJECT_ROOT / "research" / "results" / "phase4b"
N_BOOT = 2000
SEED = 2026


# =========================================================================
# Official ASVspoof5 minDCF
# =========================================================================

def compute_official_mindcf(target_scores, nontarget_scores, Pspoof=0.05, Cmiss=1.0, Cfa=10.0):
    n_scores = target_scores.size + nontarget_scores.size
    all_scores = np.concatenate((target_scores, nontarget_scores))
    labels = np.concatenate((np.ones(target_scores.size), np.zeros(nontarget_scores.size)))

    indices = np.argsort(all_scores, kind="mergesort")
    labels = labels[indices]

    tar_trial_sums = np.cumsum(labels)
    nontarget_trial_sums = nontarget_scores.size - (np.arange(1, n_scores + 1) - tar_trial_sums)

    frr = np.concatenate((np.atleast_1d(0), tar_trial_sums / max(1, target_scores.size)))
    far = np.concatenate((np.atleast_1d(1), nontarget_trial_sums / max(1, nontarget_scores.size)))
    thresholds = np.concatenate((np.atleast_1d(all_scores[indices[0]] - 0.001), all_scores[indices]))

    p_target = 1.0 - Pspoof
    costs = Cmiss * frr * p_target + Cfa * far * (1.0 - p_target)
    c_def = min(Cmiss * p_target, Cfa * (1.0 - p_target))
    min_dcf = np.min(costs) / c_def
    min_thr = thresholds[np.argmin(costs)]

    return float(min_dcf), float(min_thr)


# =========================================================================
# Wilson Score Binomial Confidence Interval
# =========================================================================

def wilson_score_interval(successes: int, total: int, confidence: float = 0.95) -> tuple[float, float]:
    """Computes Wilson score interval for binomial proportion."""
    if total == 0:
        return 0.0, 0.0
    z = 1.959963984540054  # 95% confidence
    p = successes / total
    denom = 1.0 + z**2 / total
    centre = (p + z**2 / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z**2 / (4.0 * total)) / total)) / denom
    lower = max(0.0, centre - margin)
    upper = min(1.0, centre + margin)
    return float(lower), float(upper)


# =========================================================================
# 1. Paired Model Comparison (Sample-Level Bootstrap)
# =========================================================================

def run_paired_bootstrap(df_aasist: pd.DataFrame, df_rawgat: pd.DataFrame, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)
    n = len(df_aasist)
    labels = np.array([1 if l == "spoof" else 0 for l in df_aasist["label"]])
    gen_idx = np.where(labels == 0)[0]
    sp_idx = np.where(labels == 1)[0]

    n_gen = len(gen_idx)
    n_sp = len(sp_idx)

    delta_eer_list = []
    delta_auc_list = []
    delta_dcf_list = []

    for _ in range(N_BOOT):
        b_gen = rng.choice(gen_idx, size=n_gen, replace=True)
        b_sp = rng.choice(sp_idx, size=n_sp, replace=True)
        b_idx = np.concatenate([b_gen, b_sp])

        b_labels = labels[b_idx]
        b_a_scores = df_aasist["spoof_score"].to_numpy()[b_idx]
        b_r_scores = df_rawgat["spoof_score"].to_numpy()[b_idx]

        # AASIST metrics
        eer_a, _ = eer_with_threshold(b_labels, b_a_scores)
        auc_a = roc_auc(b_labels, b_a_scores)
        dcf_a, _ = compute_official_mindcf(-b_a_scores[b_labels == 0], -b_a_scores[b_labels == 1])

        # RawGAT metrics
        eer_r, _ = eer_with_threshold(b_labels, b_r_scores)
        auc_r = roc_auc(b_labels, b_r_scores)
        dcf_r, _ = compute_official_mindcf(-b_r_scores[b_labels == 0], -b_r_scores[b_labels == 1])

        delta_eer_list.append((eer_r - eer_a) * 100.0)
        delta_auc_list.append(auc_r - auc_a)
        delta_dcf_list.append(dcf_r - dcf_a)

    return {
        "delta_eer_percent_ci95": [
            round(float(np.percentile(delta_eer_list, 2.5)), 4),
            round(float(np.percentile(delta_eer_list, 97.5)), 4),
        ],
        "delta_auc_ci95": [
            round(float(np.percentile(delta_auc_list, 2.5)), 4),
            round(float(np.percentile(delta_auc_list, 97.5)), 4),
        ],
        "delta_dcf_ci95": [
            round(float(np.percentile(delta_dcf_list, 2.5)), 4),
            round(float(np.percentile(delta_dcf_list, 97.5)), 4),
        ],
        "zero_in_eer_ci": bool(np.percentile(delta_eer_list, 2.5) <= 0.0 <= np.percentile(delta_eer_list, 97.5)),
        "zero_in_auc_ci": bool(np.percentile(delta_auc_list, 2.5) <= 0.0 <= np.percentile(delta_auc_list, 97.5)),
    }


# =========================================================================
# 2. Speaker-Cluster Bootstrap
# =========================================================================

def run_speaker_cluster_bootstrap(df_scores: pd.DataFrame, seed: int = SEED) -> dict:
    rng = np.random.default_rng(seed)

    # Separate genuine and spoof speakers
    gen_speakers = df_scores[df_scores["label"] == "genuine"]["speaker_id"].unique()
    sp_speakers = df_scores[df_scores["label"] == "spoof"]["speaker_id"].unique()

    # Pre-index indices per speaker
    spk_to_idx = {spk: df_scores.index[df_scores["speaker_id"] == spk].to_numpy() for spk in df_scores["speaker_id"].unique()}

    scores = df_scores["spoof_score"].to_numpy()
    labels = np.array([1 if l == "spoof" else 0 for l in df_scores["label"]])

    eer_list = []
    auc_list = []
    dcf_list = []

    for _ in range(N_BOOT):
        boot_gen_spks = rng.choice(gen_speakers, size=len(gen_speakers), replace=True)
        boot_sp_spks = rng.choice(sp_speakers, size=len(sp_speakers), replace=True)

        boot_indices_list = []
        for s in boot_gen_spks:
            boot_indices_list.append(spk_to_idx[s])
        for s in boot_sp_spks:
            boot_indices_list.append(spk_to_idx[s])

        b_idx = np.concatenate(boot_indices_list)
        b_labels = labels[b_idx]
        b_scores = scores[b_idx]

        b_eer, _ = eer_with_threshold(b_labels, b_scores)
        b_auc = roc_auc(b_labels, b_scores)
        b_dcf, _ = compute_official_mindcf(-b_scores[b_labels == 0], -b_scores[b_labels == 1])

        if not np.isnan(b_eer):
            eer_list.append(b_eer * 100.0)
        if not np.isnan(b_auc):
            auc_list.append(b_auc)
        if not np.isnan(b_dcf):
            dcf_list.append(b_dcf)

    return {
        "speaker_count": {
            "genuine_speakers": int(len(gen_speakers)),
            "spoof_speakers": int(len(sp_speakers)),
            "total_unique": int(df_scores["speaker_id"].nunique()),
        },
        "eer_ci95_percent": [
            round(float(np.percentile(eer_list, 2.5)), 4),
            round(float(np.percentile(eer_list, 97.5)), 4),
        ],
        "auc_ci95": [
            round(float(np.percentile(auc_list, 2.5)), 4),
            round(float(np.percentile(auc_list, 97.5)), 4),
        ],
        "min_dcf_ci95": [
            round(float(np.percentile(dcf_list, 2.5)), 4),
            round(float(np.percentile(dcf_list, 97.5)), 4),
        ],
    }


# =========================================================================
# 3. Quarantined Attack Breakdown with Binomial CIs
# =========================================================================

def analyze_asvspoof5_attacks(df_aasist: pd.DataFrame, df_rawgat: pd.DataFrame) -> dict:
    gen_a = df_aasist[df_aasist["label"] == "genuine"]["spoof_score"].to_numpy()
    gen_r = df_rawgat[df_rawgat["label"] == "genuine"]["spoof_score"].to_numpy()

    # Test-derived EER thresholds (QUARANTINED)
    labels = np.array([1 if l == "spoof" else 0 for l in df_aasist["label"]])
    _, tau_eer_a = eer_with_threshold(labels, df_aasist["spoof_score"].to_numpy())
    _, tau_eer_r = eer_with_threshold(labels, df_rawgat["spoof_score"].to_numpy())

    # Official ASVspoof5 Track 1 attack descriptions
    ATTACK_DESCRIPTIONS = {
        "A09": "Neural TTS (autoregressive acoustic model + neural vocoder)",
        "A10": "Neural TTS (non-autoregressive acoustic model + neural vocoder)",
        "A11": "Diffusion / Flow-matching based speech synthesis",
        "A12": "Autoregressive language-model based speech synthesis",
        "A13": "Neural voice conversion (spectral mapping / VAE / cycle-consistent)",
        "A14": "Cross-lingual / zero-shot voice conversion",
        "A15": "Neural synthesis with enhanced waveform artifact suppression",
        "A16": "Neural synthesis processed through lossy neural audio codecs",
    }

    attack_results = {}
    for att_code in sorted(ATTACK_DESCRIPTIONS.keys()):
        desc = ATTACK_DESCRIPTIONS[att_code]
        sub_a = df_aasist[df_aasist["attack_family"] == att_code]
        sub_r = df_rawgat[df_rawgat["attack_family"] == att_code]

        n_samples = len(sub_a)
        assert n_samples == 25, f"Expected 25 samples for {att_code}, got {n_samples}"

        scores_a = sub_a["spoof_score"].to_numpy()
        scores_r = sub_r["spoof_score"].to_numpy()

        # Threshold-free metric: Attack vs Genuine AUC
        # Binary task: 0 = genuine (N=200), 1 = this specific attack (N=25)
        att_labels = np.concatenate([np.zeros(len(gen_a)), np.ones(n_samples)])
        auc_a = float(roc_auc(att_labels, np.concatenate([gen_a, scores_a])))
        auc_r = float(roc_auc(att_labels, np.concatenate([gen_r, scores_r])))

        # Quarantined recall @ external tau_EER with Wilson score 95% CI
        hits_a = int((scores_a >= tau_eer_a).sum())
        hits_r = int((scores_r >= tau_eer_r).sum())

        recall_a = hits_a / n_samples
        recall_r = hits_r / n_samples

        ci_a = wilson_score_interval(hits_a, n_samples)
        ci_r = wilson_score_interval(hits_r, n_samples)

        attack_results[att_code] = {
            "official_description": desc,
            "sample_count": n_samples,
            "threshold_free_metrics": {
                "aasist_attack_vs_genuine_auc": round(auc_a, 4),
                "rawgat_attack_vs_genuine_auc": round(auc_r, 4),
                "score_distribution_aasist": {
                    "mean": round(float(np.mean(scores_a)), 4),
                    "median": round(float(np.median(scores_a)), 4),
                    "std": round(float(np.std(scores_a)), 4),
                    "min": round(float(np.min(scores_a)), 4),
                    "max": round(float(np.max(scores_a)), 4),
                },
                "score_distribution_rawgat": {
                    "mean": round(float(np.mean(scores_r)), 4),
                    "median": round(float(np.median(scores_r)), 4),
                    "std": round(float(np.std(scores_r)), 4),
                    "min": round(float(np.min(scores_r)), 4),
                    "max": round(float(np.max(scores_r)), 4),
                },
            },
            "quarantined_threshold_metrics": {
                "status": "STATUS=EXPLORATORY_THRESHOLD-ON-TEST",
                "quarantine_notice": "Threshold tau_EER was calculated on this external subset. NOT VALID for final architecture decision.",
                "aasist": {
                    "tau_eer_used": round(float(tau_eer_a), 4),
                    "correct_detections": hits_a,
                    "misses": n_samples - hits_a,
                    "recall_percent": round(recall_a * 100.0, 2),
                    "recall_wilson_ci95_percent": [round(ci_a[0] * 100.0, 2), round(ci_a[1] * 100.0, 2)],
                },
                "rawgat_st": {
                    "tau_eer_used": round(float(tau_eer_r), 4),
                    "correct_detections": hits_r,
                    "misses": n_samples - hits_r,
                    "recall_percent": round(recall_r * 100.0, 2),
                    "recall_wilson_ci95_percent": [round(ci_r[0] * 100.0, 2), round(ci_r[1] * 100.0, 2)],
                },
            },
        }

    return attack_results


def run_full_statistical_audit():
    print("=== Phase 4B.1 Statistical & Metric Audit ===", flush=True)

    results_out = {}

    for ds in ["in_the_wild", "asvspoof5"]:
        print(f"\n--- Processing {ds.upper()} ---", flush=True)
        df_a = pd.read_csv(SCORES_DIR / "aasist_scores" / f"{ds}.csv")
        df_r = pd.read_csv(SCORES_DIR / "rawgat_scores" / f"{ds}.csv")

        # 1. Paired Bootstrap
        paired_ci = run_paired_bootstrap(df_a, df_r)
        print(f"Paired Delta_EER (RawGAT - AASIST): {paired_ci['delta_eer_percent_ci95']} | Zero in CI: {paired_ci['zero_in_eer_ci']}")
        print(f"Paired Delta_AUC (RawGAT - AASIST): {paired_ci['delta_auc_ci95']} | Zero in CI: {paired_ci['zero_in_auc_ci']}")

        # 2. Speaker-Cluster Bootstrap
        cluster_a = run_speaker_cluster_bootstrap(df_a)
        cluster_r = run_speaker_cluster_bootstrap(df_r)

        results_out[ds] = {
            "paired_comparison": paired_ci,
            "speaker_cluster_bootstrap": {
                "aasist": cluster_a,
                "rawgat_st": cluster_r,
            },
        }

    # 3. ASVspoof5 Attack Taxonomy & Binomial CIs
    print("\n--- Auditing ASVspoof5 Attacks ---", flush=True)
    df_asv_a = pd.read_csv(SCORES_DIR / "aasist_scores" / "asvspoof5.csv")
    df_asv_r = pd.read_csv(SCORES_DIR / "rawgat_scores" / "asvspoof5.csv")
    attack_audit = analyze_asvspoof5_attacks(df_asv_a, df_asv_r)
    results_out["asvspoof5_attack_audit"] = attack_audit

    out_file = SCORES_DIR / "statistical_audit.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results_out, f, indent=2)
    print(f"\nSaved statistical audit results to: {out_file}", flush=True)


if __name__ == "__main__":
    run_full_statistical_audit()
