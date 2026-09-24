"""Phase 4B Real External Audio Evaluation Engine.

Executes side-by-side empirical evaluation:
- Production Authoritative: AASIST (ONNX Runtime / CUDA)
- Research Shadow: RawGAT-ST (PyTorch / CUDA)
Across three materialized HF subsets (1,200 samples total):
1. In-The-Wild (400 samples: 200 genuine, 200 spoof)
2. ASVspoof5 Dev Track 1 (400 samples: 200 genuine, 200 modern attacks across A09-A16)
3. LRLspoof (400 spoof samples across low-resource Indic/global languages and TTS generators)

Enforces:
- Canonical score convention: spoof_score = -margin = spoof_logit - bona_fide_logit
- No modification of production code or calibration thresholds
- Stratified 2,000-iteration bootstrap for 95% Confidence Intervals
- Zero EER calculation on LRLspoof (spoof-only corpus)
- Saves full per-trial scores and consolidated summary.json
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(PROJECT_ROOT / "tests" / "research") not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT / "tests" / "research"))

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import torchaudio

from backend.app.services.aasist_detector import AASISTDetector
from backend.app.services.rawgat_detector import RawGATDetector
from metrics import (
    eer_with_threshold,
    min_dcf,
    roc_auc,
    score_summary,
    latency_summary,
)
SUBSETS_DIR = PROJECT_ROOT / "research" / "data" / "external" / "subsets"
RESULTS_DIR = PROJECT_ROOT / "research" / "results" / "phase4b"
AASIST_DIR = RESULTS_DIR / "aasist_scores"
RAWGAT_DIR = RESULTS_DIR / "rawgat_scores"

AASIST_DIR.mkdir(parents=True, exist_ok=True)
RAWGAT_DIR.mkdir(parents=True, exist_ok=True)

N_BOOTSTRAP = 2000
BOOTSTRAP_SEED = 2026


def load_audio_16k(audio_path: str) -> np.ndarray:
    """Loads audio file, converts to mono, and resamples to 16 kHz if necessary."""
    audio, sr = sf.read(audio_path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != 16000:
        t_in = torch.from_numpy(audio).unsqueeze(0)
        t_16k = torchaudio.functional.resample(t_in, sr, 16000)
        audio = t_16k.squeeze(0).numpy()

    return audio.astype(np.float32)


def compute_bootstrap_ci(
    labels: np.ndarray, scores: np.ndarray, n_boot: int = N_BOOTSTRAP, seed: int = BOOTSTRAP_SEED
) -> dict:
    """Computes 95% confidence intervals via stratified bootstrapping."""
    rng = np.random.default_rng(seed)
    gen_idx = np.where(labels == 0)[0]
    sp_idx = np.where(labels == 1)[0]

    n_gen = len(gen_idx)
    n_sp = len(sp_idx)

    eer_boots = []
    auc_boots = []
    dcf_boots = []

    for _ in range(n_boot):
        sample_gen = rng.choice(gen_idx, size=n_gen, replace=True)
        sample_sp = rng.choice(sp_idx, size=n_sp, replace=True)
        boot_idx = np.concatenate([sample_gen, sample_sp])

        b_labels = labels[boot_idx]
        b_scores = scores[boot_idx]

        b_eer, _ = eer_with_threshold(b_labels, b_scores)
        b_auc = roc_auc(b_labels, b_scores)
        b_dcf, _ = min_dcf(b_labels, b_scores)

        if not np.isnan(b_eer):
            eer_boots.append(b_eer)
        if not np.isnan(b_auc):
            auc_boots.append(b_auc)
        if not np.isnan(b_dcf):
            dcf_boots.append(b_dcf)

    return {
        "eer_ci95": [float(np.percentile(eer_boots, 2.5)), float(np.percentile(eer_boots, 97.5))],
        "auc_ci95": [float(np.percentile(auc_boots, 2.5)), float(np.percentile(auc_boots, 97.5))],
        "min_dcf_ci95": [float(np.percentile(dcf_boots, 2.5)), float(np.percentile(dcf_boots, 97.5))],
    }


def evaluate_dataset(
    name: str,
    manifest_path: Path,
    aasist: AASISTDetector,
    rawgat: RawGATDetector,
) -> dict:
    print(f"\n=======================================================", flush=True)
    print(f"=== Evaluating Dataset: {name.upper()} ===", flush=True)
    print(f"=======================================================", flush=True)

    df_manifest = pd.read_csv(manifest_path)
    total_samples = len(df_manifest)
    print(f"Loaded {total_samples} samples from {manifest_path.name}")

    aasist_records = []
    rawgat_records = []

    for idx, row in df_manifest.iterrows():
        audio_path = row["audio_path"]
        audio_16k = load_audio_16k(audio_path)

        # 1. AASIST inference
        t0 = time.perf_counter()
        aasist_res = aasist.analyze(audio_16k)
        t_aasist = (time.perf_counter() - t0) * 1000.0

        # Canonical score: spoof_score = -margin = spoof_logit - bona_fide_logit
        aasist_margin = float(aasist_res["margin"])
        aasist_score = -aasist_margin

        aasist_records.append({
            "sample_id": row["sample_id"],
            "audio_path": audio_path,
            "label": row["label"],
            "speaker_id": row["speaker_id"],
            "language": row["language"],
            "attack_family": row["attack_family"],
            "generator": row["generator"],
            "spoof_score": aasist_score,
            "margin": aasist_margin,
            "spoof_logit": float(aasist_res["spoof_logit"]),
            "bona_fide_logit": float(aasist_res["bona_fide_logit"]),
            "inference_ms": t_aasist,
        })

        # 2. RawGAT-ST inference
        t0 = time.perf_counter()
        rawgat_ev = rawgat.analyze(audio_16k)
        t_rawgat = (time.perf_counter() - t0) * 1000.0

        rawgat_records.append({
            "sample_id": row["sample_id"],
            "audio_path": audio_path,
            "label": row["label"],
            "speaker_id": row["speaker_id"],
            "language": row["language"],
            "attack_family": row["attack_family"],
            "generator": row["generator"],
            "spoof_score": float(rawgat_ev.spoof_score),
            "margin": float(rawgat_ev.margin),
            "spoof_logit": float(rawgat_ev.spoof_logit),
            "bona_fide_logit": float(rawgat_ev.bona_fide_logit),
            "inference_ms": t_rawgat,
        })

        if (idx + 1) % 100 == 0 or (idx + 1) == total_samples:
            print(f"  Processed {idx + 1}/{total_samples} samples...", flush=True)

    df_aasist = pd.DataFrame(aasist_records)
    df_rawgat = pd.DataFrame(rawgat_records)

    # Save per-trial raw scores
    aasist_csv = AASIST_DIR / f"{name}.csv"
    rawgat_csv = RAWGAT_DIR / f"{name}.csv"
    df_aasist.to_csv(aasist_csv, index=False)
    df_rawgat.to_csv(rawgat_csv, index=False)
    print(f"Saved AASIST trial scores to: {aasist_csv.name}")
    print(f"Saved RawGAT trial scores to: {rawgat_csv.name}")

    results = {
        "dataset": name,
        "n_samples": total_samples,
        "genuine_count": int((df_aasist["label"] == "genuine").sum()),
        "spoof_count": int((df_aasist["label"] == "spoof").sum()),
    }

    is_spoof_only = results["genuine_count"] == 0

    # Model Evaluation Metrics
    for model_name, df_scores in [("aasist", df_aasist), ("rawgat_st", df_rawgat)]:
        scores = df_scores["spoof_score"].to_numpy()
        latencies = df_scores["inference_ms"].to_numpy()

        m_summary = {
            "score_distribution": score_summary(scores),
            "latency": latency_summary(latencies),
        }

        if not is_spoof_only:
            labels = np.array([1 if l == "spoof" else 0 for l in df_scores["label"]])
            eer_val, tau_eer = eer_with_threshold(labels, scores)
            auc_val = roc_auc(labels, scores)
            dcf_val, tau_dcf = min_dcf(labels, scores)

            ci_dict = compute_bootstrap_ci(labels, scores)

            m_summary.update({
                "eer_percent": round(float(eer_val) * 100.0, 4),
                "tau_eer": round(float(tau_eer), 4),
                "roc_auc": round(float(auc_val), 4),
                "min_dcf": round(float(dcf_val), 4),
                "tau_min_dcf": round(float(tau_dcf), 4),
                "eer_ci95_percent": [round(x * 100.0, 4) for x in ci_dict["eer_ci95"]],
                "auc_ci95": [round(x, 4) for x in ci_dict["auc_ci95"]],
                "min_dcf_ci95": [round(x, 4) for x in ci_dict["min_dcf_ci95"]],
            })

            # Subgroup breakdowns
            if name == "asvspoof5":
                subgroup_attacks = {}
                for att in [f"A{i:02d}" for i in range(9, 17)]:
                    att_sub = df_scores[df_scores["attack_family"] == att]
                    # Recall at tau_eer
                    att_scores = att_sub["spoof_score"].to_numpy()
                    det_rate = float((att_scores >= tau_eer).mean()) if len(att_scores) > 0 else float("nan")
                    subgroup_attacks[att] = {
                        "count": len(att_sub),
                        "mean_score": round(float(np.mean(att_scores)), 4),
                        "detection_rate_at_eer_threshold": round(det_rate * 100.0, 2),
                    }
                m_summary["subgroup_breakdown"] = subgroup_attacks

            elif name == "in_the_wild":
                speaker_groups = {}
                for spk, spk_df in df_scores.groupby("speaker_id"):
                    s_gen = (spk_df["label"] == "genuine").sum()
                    s_spoof = (spk_df["label"] == "spoof").sum()
                    speaker_groups[spk] = {
                        "total": len(spk_df),
                        "genuine": int(s_gen),
                        "spoof": int(s_spoof),
                        "mean_genuine_score": round(float(spk_df[spk_df["label"]=="genuine"]["spoof_score"].mean()), 4) if s_gen > 0 else None,
                        "mean_spoof_score": round(float(spk_df[spk_df["label"]=="spoof"]["spoof_score"].mean()), 4) if s_spoof > 0 else None,
                    }
                m_summary["subgroup_breakdown"] = speaker_groups

        else:
            # Spoof-only corpus (LRLspoof): EER is explicitly not applicable
            m_summary.update({
                "eer_percent": "N/A (SPOOF_ONLY_CORPUS)",
                "tau_eer": "N/A",
                "roc_auc": "N/A",
                "min_dcf": "N/A",
                "quantiles": {
                    "p05": round(float(np.percentile(scores, 5)), 4),
                    "p25": round(float(np.percentile(scores, 25)), 4),
                    "median": round(float(np.median(scores)), 4),
                    "p75": round(float(np.percentile(scores, 75)), 4),
                    "p95": round(float(np.percentile(scores, 95)), 4),
                },
            })

            # Subgroup breakdowns by language and generator
            lang_breakdown = {}
            for lang, l_df in df_scores.groupby("language"):
                l_scores = l_df["spoof_score"].to_numpy()
                lang_breakdown[lang] = {
                    "count": len(l_df),
                    "mean_score": round(float(np.mean(l_scores)), 4),
                    "median_score": round(float(np.median(l_scores)), 4),
                    "std_score": round(float(np.std(l_scores)), 4),
                }

            gen_breakdown = {}
            for gen, g_df in df_scores.groupby("generator"):
                g_scores = g_df["spoof_score"].to_numpy()
                gen_breakdown[gen] = {
                    "count": len(g_df),
                    "mean_score": round(float(np.mean(g_scores)), 4),
                    "median_score": round(float(np.median(g_scores)), 4),
                    "std_score": round(float(np.std(g_scores)), 4),
                }

            m_summary["language_breakdown"] = lang_breakdown
            m_summary["generator_breakdown"] = gen_breakdown

        results[model_name] = m_summary

    return results


def run_all_evaluations():
    print("=== Initializing Models for Phase 4B External Evaluation ===", flush=True)
    aasist = AASISTDetector()
    rawgat = RawGATDetector()
    print("Models initialized successfully.", flush=True)

    datasets = [
        ("in_the_wild", SUBSETS_DIR / "in_the_wild_400_manifest.csv"),
        ("asvspoof5", SUBSETS_DIR / "asvspoof5_a09_a16_400_manifest.csv"),
        ("lrlspoof", SUBSETS_DIR / "lrlspoof_400_manifest.csv"),
    ]

    all_results = {}
    for name, path in datasets:
        all_results[name] = evaluate_dataset(name, path, aasist, rawgat)

    # Save consolidated summary
    summary_path = RESULTS_DIR / "summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved consolidated evaluation summary to: {summary_path.resolve()}", flush=True)


if __name__ == "__main__":
    run_all_evaluations()
