"""PHASE 1 — RESEARCH-GRADE AASIST BASELINE EVALUATOR (runner).

Builds the research manifest, validates splits/leakage, scores every sample with
the EXISTING production AASIST via the research adapter, then computes summary
metrics (EER primary) overall and per condition subset, plus latency and the
existing codec-pair robustness comparison. Writes:

  tests/results/model_selection_aasist_manifest.csv          (TASK 2 output)
  tests/results/model_selection_aasist_scores.csv            (per-sample scores)
  tests/results/model_selection_aasist_baseline.txt          (TASK 9 report)
  tests/results/model_selection_aasist_baseline.csv          (TASK 9 metrics)

Research-only: reads production code, never imports it into a running service,
never modifies backend/app/ or frontend/, never retrains/duplicates the model.
Run with the project venv + base-site-packages PYTHONPATH (see repo README for
the test environment bootstrap).
"""

from __future__ import annotations

import csv
import time
import traceback
from collections import defaultdict
from pathlib import Path

import numpy as np

from research.metrics import (
    eer_with_threshold, roc_auc, min_dcf, far_frr, confusion_matrix,
    score_summary, latency_summary,
)
from research.manifest import build_rows, leakage_report, write_manifest
from research.adapter import AASISTAdapter, RPT_MODEL_SHA16, load_mono_16k

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "tests" / "results"
OUT_TXT = RESULTS / "model_selection_aasist_baseline.txt"
OUT_CSV = RESULTS / "model_selection_aasist_baseline.csv"
OUT_SCORES = RESULTS / "model_selection_aasist_scores.csv"
OUT_MANIFEST = RESULTS / "model_selection_aasist_manifest.csv"

SCORE_COLS = ["path", "source", "label", "speaker_id", "language",
              "attack_type", "generator_type", "codec", "noise_type", "split",
              "sex", "duration_s", "sha256", "source_set",
              "spoof_logit", "bona_fide_logit", "margin", "spoof_score",
              "infer_ms", "decode_ms", "success", "error"]


def pickevaluation_pool(rows):
    """Construct the primary evaluation pool with leakage-aware dedup.

    Strategy (reported, not silently mutated):
      * genuine: all real-600 + real-908 rows ('genuine'), plus genuine rows in
        the attack manifest (they are evaluation genuine/mic/dev rows) — but
        deduplicated by sha256 (16 known collisions 600<->908).
      * spoof: all attack-677 rows labeled spoof.
      * A sample whose sha256 is shared with a genuine sample is excluded from
        the spoof pool and reported as a cross-label hash collision.
    """
    by_sha = defaultdict(list)
    for r in rows:
        if r["sha256"]:
            by_sha[r["sha256"]].append(r)

    genuine_sha = {r["sha256"] for r in rows if r["label"] == "genuine" and r["sha256"]}

    pool = []
    seen_sha = set()
    cross_collisions = []
    for r in rows:
        sha = r["sha256"]
        dup_key = sha if sha else ("path", r["path"])
        if dup_key in seen_sha:
            continue
        if r["label"] == "spoof" and sha and sha in genuine_sha:
            cross_collisions.append(r["path"])
            continue
        seen_sha.add(dup_key)
        pool.append(r)

    return pool, cross_collisions


def conditions_of(r):
    conds = []
    if r["noise_type"]:
        conds.append(f"noise:{r['noise_type']}")
    if r["language"]:
        conds.append(f"lang:{r['language']}")
    if r["label"] == "spoof" and r["attack_type"]:
        conds.append(f"attack:{r['attack_type']}")
    if not conds:
        conds.append("(no condition metadata)")
    return conds


def compute(det_metrics, sub_rows, sub_name):
    """Compute the metric dict for a subset (labels 1=spoof, score = -margin)."""
    labels = np.array([1 if r["label"] == "spoof" else 0 for r in sub_rows])
    scores = np.array([float(r["score"]) for r in sub_rows])
    ms = np.array([float(r.get("_infer_ms")) for r in sub_rows
                   if r.get("_infer_ms") is not None
                   and str(r.get("_infer_ms")) not in ("", "nan", "None")],
                  dtype=float)
    ms = ms[~np.isnan(ms)]
    n_gen = int((labels == 0).sum())
    n_sps = int((labels == 1).sum())
    both = n_gen >= 1 and n_sps >= 1
    auc = roc_auc(labels, scores) if both else float("nan")
    dcf = tau = float("nan")
    if both:
        dcf, tau = min_dcf(labels, scores)
    e = tau_e = None
    if both:
        e, tau_e = eer_with_threshold(labels, scores)
    far_e = frr_e = float("nan")
    if both:
        far_e, frr_e = far_frr(labels, scores, tau_e)
    cm = confusion_matrix(labels, scores, tau_e) if both else np.array([[0, 0], [0, 0]], dtype=int)
    g_sum = score_summary(scores[labels == 0])
    s_sum = score_summary(scores[labels == 1])
    lat = latency_summary(ms)
    return {
        "subset": sub_name,
        "n": len(sub_rows),
        "genuine": n_gen,
        "spoof": n_sps,
        "eer_pct": "NA" if e is None else round(100.0 * e, 4),
        "eer_tau": "NA" if e is None else round(float(tau_e), 4),
        "roc_auc": round(float(auc), 6),
        "min_dcf": round(float(dcf), 6),
        "dcf_tau": round(float(tau), 4),
        "far_at_eer": round(100.0 * far_e, 4) if n_gen and e is not None else "NA",
        "frr_at_eer": round(100.0 * frr_e, 4) if n_sps and e is not None else "NA",
        "tn": int(cm[0, 0]), "fp": int(cm[0, 1]),
        "fn": int(cm[1, 0]), "tp": int(cm[1, 1]),
        "gen_score_mean": round(g_sum["mean"], 4),
        "gen_score_median": round(g_sum["median"], 4),
        "spf_score_mean": round(s_sum["mean"], 4),
        "spf_score_median": round(s_sum["median"], 4),
        "lat_median_ms": round(lat["median"], 2),
        "lat_p95_ms": round(lat["p95"], 2),
        "lat_p99_ms": round(lat["p99"], 2),
        "lat_mean_ms": round(lat["mean"], 2),
        "infer_n": lat["n"],
    }


def main(reuse_scores=True):
    t_start = time.time()

    def ln(msg=""):
        print(msg)

    # ---------------- TASK 2 / TASK 6 manifest ----------------
    ln("Building research manifest ...")
    rows = build_rows()
    leak = leakage_report(rows)
    write_manifest(rows, OUT_MANIFEST)
    ln(f"  rows={leak['n_rows']}  unique_sha={leak['n_unique_sha']}  "
       f"dup_sha_groups={leak['n_dup_sha_groups']}  "
       f"dup_path_samples={leak['n_dup_path_samples']}")
    ln(f"  genuine speakers with meta={leak['genuine_speakers_with_meta']}  "
       f"speaker_overlap_gen_spf={leak['speaker_overlap_genuine_spoof']}")

    pool, cross = pickevaluation_pool(rows)
    ln(f"  evaluation pool: genuine={sum(1 for r in pool if r['label']=='genuine')}  "
       f"spoof={sum(1 for r in pool if r['label']=='spoof')}  "
       f"cross_label_hash_collisions={len(cross)}")

    # ---------------- TASK 3 / TASK 7 scoring ----------------
    adapter = AASISTAdapter().load()
    ln(f"AASIST adapter: model={adapter.model_path}")
    ln(f"  providers={adapter.device}  sha16={adapter.version}")

    score_map = {}
    if reuse_scores and OUT_SCORES.exists():
        with open(OUT_SCORES, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                score_map[r["path"]] = r
        ln(f"reusing {len(score_map)} cached scores from {OUT_SCORES.name}")

    results = []
    for i, r in enumerate(pool, start=1):
        p = r["path"]
        if p in score_map:
            cached = dict(score_map[p])
            cached.update({k: r[k] for k in
                            ("path", "source", "label", "speaker_id", "language",
                             "attack_type", "generator_type", "codec", "noise_type",
                             "split", "sex", "duration_s", "sha256", "source_set")})
            results.append(cached)
            continue
        out = adapter.predict_file(p)
        # higher score = more spoof => -margin; consistent with metrics docstring.
        margin = out.get("margin")
        results.append({
            "path": p,
            "source": r["source"],
            "label": r["label"],
            "speaker_id": r["speaker_id"] or "",
            "language": r["language"] or "",
            "attack_type": r["attack_type"] or "",
            "generator_type": r["generator_type"] or "",
            "codec": r["codec"] or "",
            "noise_type": r["noise_type"] or "",
            "split": r["split"] or "",
            "sex": r["sex"] or "",
            "duration_s": r["duration_s"] or "",
            "sha256": r["sha256"] or "",
            "source_set": r["source_set"] or "",
            "spoof_logit": "" if out.get("spoof_logit") is None else round(float(out["spoof_logit"]), 6),
            "bona_fide_logit": "" if out.get("bona_fide_logit") is None else round(float(out["bona_fide_logit"]), 6),
            "margin": "" if margin is None else round(float(margin), 6),
            "spoof_score": "" if margin is None else round(-float(margin), 6),
            "infer_ms": "" if out.get("infer_ms") is None else round(float(out["infer_ms"]), 3),
            "decode_ms": "" if out.get("decode_ms") is None else round(float(out["decode_ms"]), 3),
            "success": 0 if margin is None else 1,
            "error": out.get("error", ""),
        })
        if i % 50 == 0:
            ln(f"  scored {i}/{len(pool)}")

    with open(OUT_SCORES, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCORE_COLS)
        writer.writeheader()
        writer.writerows(results)
    ln(f"scored {len(results)} samples -> {OUT_SCORES.name}")

    # ---------------- TASK 4 metrics (overall) ----------------
    for r in results:
        # CSV round-trip makes these strings; normalise back to numeric.
        succ = r["success"]
        r["success"] = int(succ) if str(succ) not in ("", "0", "False") else 0
        sc = r.get("spoof_score")
        if r["success"] and sc not in (None, ""):
            r["score"] = float(sc)
            r["_infer_ms"] = float(r["infer_ms"]) if r.get("infer_ms") not in (None, "") else np.nan
        else:
            r["score"] = None
            r["_infer_ms"] = np.nan
    ok = [r for r in results if r["score"] is not None]
    failed = [r for r in results if r["success"] == 0 or r["score"] is None]
    ln(f"  scored OK={len(ok)}  failed={len(failed)}")

    metric_rows = [compute(None, ok, "overall")]

    # ---------------- TASK 5 condition subsets ----------------
    by_cond = defaultdict(list)
    for r in ok:
        for c in conditions_of(r):
            by_cond[c].append(r)
    for name in sorted(by_cond):
        sub = by_cond[name]
        if len(sub) < 2:
            continue
        metric_rows.append(compute(None, sub, name))

    # ---------------- TASK 8 robustness (existing codec pair) ----------------
    mp3 = [r for r in ok if r["codec"] == "mp3"]
    wav = [r for r in ok if r["codec"] == "wav"]
    robustness = {
        "mp3_vs_wav_pool_genuine": {
            "mp3": score_summary([float(r["score"]) for r in mp3 if r["label"] == "genuine"]),
            "wav": score_summary([float(r["score"]) for r in wav if r["label"] == "genuine"]),
        },
        "mp3_vs_wav_pool_spoof": {
            "mp3": score_summary([float(r["score"]) for r in mp3 if r["label"] == "spoof"]),
            "wav": score_summary([float(r["score"]) for r in wav if r["label"] == "spoof"]),
        },
    }
    # matched basename pair inside evaluation/synthetic vs synthetic_wav
    pair = {}
    mp3_ok = {Path(r["path"]).stem: r for r in ok if r["codec"] == "mp3" and r["spoof_score"] != ""}
    wav_ok = {Path(r["path"]).stem: r for r in ok if r["codec"] == "wav" and r["spoof_score"] != ""}
    for base in sorted(set(mp3_ok) & set(wav_ok)):
        pair[base] = (float(mp3_ok[base]["score"]), float(wav_ok[base]["score"]))
    robustness["matched_synthetic_pair_n"] = len(pair)
    if pair:
        ms = np.array([a for a, _ in pair.values()])
        ws = np.array([b for _, b in pair.values()])
        robustness["matched_synthetic_pair_abs_delta"] = round(
            float(np.mean(np.abs(ms - ws))), 4)
        robustness["matched_synthetic_pair_mean_delta"] = round(
            float(np.mean(ms - ws)), 4)

    # ---------------- TASK 9 write baseline report ----------------
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        w = fh.write
        w("=" * 100 + "\n")
        w("VOXSHIELD — PHASE 1: AASIST BASELINE EVALUATION\n")
        w("research/single-detector-selection / research-only (no production impact)\n")
        w("=" * 100 + "\n")
        w("\n[MODEL / INFERENCE]\n" + "-" * 80 + "\n")
        w(f"  model path      : {adapter.model_path}\n")
        w(f"  model sha16     : {adapter.version}   (reference {RPT_MODEL_SHA16})\n")
        w(f"  providers       : {adapter.device}\n")
        w(f"  input           : wav [1,64600] f32 16 kHz mono (production prep)\n")
        w(f"  output          : logits [1,2] (0=spoof, 1=bona_fide)\n")
        w(f"  score used      : spoof_score = -margin = -(bona_fide_logit - spoof_logit); higher = more spoof\n")
        w(f"\n[METRIC DEFINITIONS]\n" + "-" * 80 + "\n")
        w("  EER   proportional equal error rate (FAR==FRR crossing, interpolated)\n")
        w("  minDCF min ASVspoof-style C_det (P_target=0.01, C_miss=1, C_fa=1)\n")
        w("  ROC-AUC exact area (Mann-Whitney U statistic, tie-corrected); confusion matrix at EER threshold\n")
        w(f"\n[DATASET COUNT / SPLIT / LEAKAGE]\n" + "-" * 80 + "\n")
        w(f"  manifest rows            : {leak['n_rows']}\n")
        w(f"  unique sha256            : {leak['n_unique_sha']}\n")
        w(f"  duplicate sha256 groups  : {leak['n_dup_sha_groups']}\n")
        w(f"  duplicate sha256 samples : {leak['n_dup_sha_samples']}\n")
        w(f"  duplicate path samples   : {leak['n_dup_path_samples']}\n")
        w(f"  per-source dup groups    : {leak['source_dup_groups']}\n")
        w(f"  speaker overlap gen<->spf: {leak['speaker_overlap_genuine_spoof']} (of genuine metas {leak['genuine_speakers_with_meta']})\n")
        w(f"  cross-label hash collisions removed from spoof: {len(cross)}\n")
        w(f"  evaluation pool genuine  : {sum(1 for r in pool if r['label']=='genuine')}\n")
        w(f"  evaluation pool spoof    : {sum(1 for r in pool if r['label']=='spoof')}\n")
        w(f"  scored OK / failed       : {len(ok)} / {len(failed)}\n")
        if failed:
            w("  first failures :\n")
            for f_ in failed[:10]:
                w(f"    {f_['path']}  <- {f_.get('error','')}\n")
        w(f"\n[OVERALL METRICS]\n" + "-" * 80 + "\n")
        for m in metric_rows:
            if m["subset"] == "overall":
                w("  " + ", ".join(f"{k}={v}" for k, v in m.items()) + "\n")
        w(f"\n[CONDITION SUBSETS]\n" + "-" * 80 + "\n")
        for m in metric_rows:
            if m["subset"] == "overall":
                continue
            w("  " + ", ".join(f"{k}={v}" for k, v in m.items()) + "\n")
        w(f"\n[LATENCY (model infer_ms per file)]\n" + "-" * 80 + "\n")
        all_ms = [r["_infer_ms"] for r in ok if r.get("_infer_ms") == r.get("_infer_ms")]
        lm = latency_summary(all_ms) if all_ms else {}
        w(f"  {lm}\n")
        w(f"\n[ROBUSTNESS (existing transforms only)]\n" + "-" * 80 + "\n")
        w(f"  codec pools (mp3 vs wav): {robustness}\n")
        w(f"  matched synthetic mp3/wav pair n={robustness.get('matched_synthetic_pair_n', 0)} "
          f"mean_abs_score_delta={robustness.get('matched_synthetic_pair_abs_delta', 'NA')}\n")
        w("\n[CONSTRAINTS]\n" + "-" * 80 + "\n")
        w("  No production file, model, threshold, or API was modified by this run.\n")
        w("  Model not trained/fine-tuned; single existing checkpoint at models/aasist.\n")
        w(f"  Duration of this run: {time.time()-t_start:.1f}s\n")
    # metrics CSV
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)

    ln(f"\nWROTE {OUT_TXT.name} and {OUT_CSV.name}")
    return metric_rows, leak, robustness, ok


if __name__ == "__main__":
    try:
        main(reuse_scores=True)
    except Exception:
        traceback.print_exc()
        raise