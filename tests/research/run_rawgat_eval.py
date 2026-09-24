"""PHASE 2A - RAWGAT-ST CANDIDATE EVALUATION RUNNER (research-only).

Mirrors run_baseline.py exactly for the RawGAT-ST candidate so that the
identical 2050-pool evaluation is performed (same manifest, same pool
selection, same metric definitions, same latency capture), but scoring with
the RawGATAdapter instead of AASISTAdapter.

Outputs (all under tests/results):
  model_selection_rawgat_manifest.csv
  model_selection_rawgat_scores.csv
  model_selection_rawgat_baseline.txt       (report incl. condition subsets)
  model_selection_rawgat_baseline.csv       (metrics rows)
  model_selection_aasist_vs_rawgat.csv      (paired identical-sample)
  rawgat_failure_analysis.txt               (worst failures + condition focus)

Invocation:
  $env:PYTHONPATH = "<base site-packages>;E:\\Voice detection SIH;E:\\Voice detection SIH\\tests"
  python tests/research/run_rawgat_eval.py [--no-resume]
"""

from __future__ import annotations

import argparse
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
from research.rawgat_st_adapter import RawGATAdapter

PROJECT_ROOT = Path(r"E:\Voice detection SIH")
RESULTS = PROJECT_ROOT / "tests" / "results"
OUT_TXT = RESULTS / "model_selection_rawgat_baseline.txt"
OUT_CSV = RESULTS / "model_selection_rawgat_baseline.csv"
OUT_SCORES = RESULTS / "model_selection_rawgat_scores.csv"
OUT_MANIFEST = RESULTS / "model_selection_rawgat_manifest.csv"
OUT_COMPARE = RESULTS / "model_selection_aasist_vs_rawgat.csv"
OUT_FAILURE = RESULTS / "rawgat_failure_analysis.txt"

AASIST_SCORES = RESULTS / "model_selection_aasist_scores.csv"

SCORE_COLS = ["path", "source", "label", "speaker_id", "language",
              "attack_type", "generator_type", "codec", "noise_type", "split",
              "sex", "duration_s", "sha256", "source_set",
              "spoof_logit", "bona_fide_logit", "margin", "spoof_score",
              "infer_ms", "decode_ms", "success", "error"]


def pickevaluation_pool(rows):
    """Construct the primary evaluation pool (identical to run_baseline)."""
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
    """Metric dict for a subset; labels 1=spoof, high score = spoof."""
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


def main(resume=True):
    t_start = time.time()

    def ln(msg=""):
        print(msg)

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

    adapter = RawGATAdapter().load()
    ln(f"RawGAT-ST adapter: model={adapter.model_path}")
    ln(f"  device={adapter.device}  sha16={adapter.version}")

    score_map = {}
    if resume and OUT_SCORES.exists():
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
        ss = out.get("spoof_score")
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
            "margin": "" if out.get("margin") is None else round(float(out["margin"]), 6),
            "spoof_score": "" if ss is None else round(float(ss), 6),
            "infer_ms": "" if out.get("infer_ms") is None else round(float(out["infer_ms"]), 3),
            "decode_ms": "" if out.get("decode_ms") is None else round(float(out["decode_ms"]), 3),
            "success": 0 if ss is None else 1,
            "error": out.get("error", ""),
        })
        if i % 50 == 0:
            ln(f"  scored {i}/{len(pool)}")

    with open(OUT_SCORES, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=SCORE_COLS)
        writer.writeheader()
        writer.writerows(results)
    ln(f"scored {len(results)} samples -> {OUT_SCORES.name}")

    for r in results:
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

    by_cond = defaultdict(list)
    for r in ok:
        for c in conditions_of(r):
            by_cond[c].append(r)
    for name in sorted(by_cond):
        sub = by_cond[name]
        if len(sub) < 2:
            continue
        metric_rows.append(compute(None, sub, name))

    all_ms = [r["_infer_ms"] for r in ok if r.get("_infer_ms") == r.get("_infer_ms")]
    lm = latency_summary(all_ms) if all_ms else {}

    # ---------------- baseline report ----------------
    n_params = sum(p.numel() for p in adapter._model.parameters()) if adapter._model else None
    with open(OUT_TXT, "w", encoding="utf-8") as fh:
        w = fh.write
        w("=" * 100 + "\n")
        w("VOXSHIELD - PHASE 2A: RAWGAT-ST CANDIDATE EVALUATION\n")
        w("research/single-detector-selection / research-only (no production impact)\n")
        w("=" * 100 + "\n")
        w("\n[MODEL / INFERENCE]\n" + "-" * 80 + "\n")
        w(f"  model path      : {adapter.model_path}\n")
        w(f"  model sha16     : {adapter.version}\n")
        w(f"  device          : {adapter.device}\n")
        w(f"  architecture    : RawGAT_ST, {n_params:,} parameters\n")
        w(f"  input           : wav [1,64600] f32 16 kHz mono (pad/truncate, ~4.04 s)\n")
        w(f"  output          : logits [1,2] (0=spoof, 1=bona_fide)\n")
        w(f"  score used      : spoof_score = spoof_logit - bona_fide_logit; higher = more spoof\n")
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
        w(f"  {lm}\n")
        w("\n[CONSTRAINTS]\n" + "-" * 80 + "\n")
        w("  No production file, model, threshold, or API was modified by this run.\n")
        w("  Candidate checkpoint: E:\\VoxShieldResearch\\models\\rawgat_st\\Best_epoch.pth\n")
        w(f"  Duration of this run: {time.time()-t_start:.1f}s\n")

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)
    ln(f"\nWROTE {OUT_TXT.name} and {OUT_CSV.name}")

    # ---------------- paired comparison + failure analysis ----------------
    compare_rows = build_comparison(ok)
    build_failure_analysis(ok, failed, compare_rows)

    return metric_rows, leak, ok, failed


def build_comparison(ok):
    """Paired identical-sample AASIST vs RawGAT-ST. Both scores high = spoof.

    Writes model_selection_aasist_vs_rawgat.csv with per-sample columns and
    returns rows for downstream failure analysis.
    """
    aasist_rows = {}
    if AASIST_SCORES.exists():
        with open(AASIST_SCORES, encoding="utf-8-sig") as fh:
            for r in csv.DictReader(fh):
                aasist_rows[r["path"]] = r

    rows = []
    n_joined = 0
    n_missing = 0
    for r in ok:
        p = r["path"]
        a = aasist_rows.get(p)
        if a is None:
            n_missing += 1
            continue
        a_score = a.get("spoof_score")
        try:
            a_score_f = float(a_score)
        except (TypeError, ValueError):
            n_missing += 1
            continue
        r_score_f = float(r["spoof_score"])
        n_joined += 1
        # classifier call at score 0 (natural spoof/genuine separation):
        a_pred = "spoof" if a_score_f >= 0 else "genuine"
        r_pred = "spoof" if r_score_f >= 0 else "genuine"
        label = r["label"]
        a_corr = (a_pred == label)
        r_corr = (r_pred == label)
        if r_pred == a_pred:
            agree = "agree"
        else:
            agree = "disagree"
        rows.append({
            "path": p,
            "label": label,
            "source": r["source"],
            "attack_type": r["attack_type"],
            "codec": r["codec"],
            "noise_type": r["noise_type"],
            "aasist_spoof_score": round(a_score_f, 6),
            "rawgat_spoof_score": round(r_score_f, 6),
            "aasist_pred@0": a_pred,
            "rawgat_pred@0": r_pred,
            "aasist_correct@0": int(a_corr),
            "rawgat_correct@0": int(r_corr),
            "agreement": agree,
        })

    with open(OUT_COMPARE, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()) if rows else [])
        if rows:
            w.writeheader()
            w.writerows(rows)
    print(f"  comparison: joined {n_joined} samples, aasist-scores missing {n_missing} -> {OUT_COMPARE.name}")
    return rows


def build_failure_analysis(ok, failed, compare_rows):
    """Worst failures (by |score|-distance or by abs(spoof_score - label||0))
    plus agreement analysis vs AASIST, and condition emphasis."""
    lines = []
    lines.append("VOXSHIELD PHASE 2A - RAWGAT-ST FAILURE ANALYSIS")
    lines.append("=" * 80)
    lines.append(f"scored OK={len(ok)}  failed={len(failed)}")

    if failed:
        lines.append("\n[FAILED DECODES/INFERENCE]")
        for f_ in failed[:20]:
            lines.append(f"  {f_['path']}  <- {f_.get('error','')}")

    # threshold-0 errors (natural threshold)
    t0_spoof_err = [r for r in ok if r["label"] == "spoof" and r["score"] < 0.0]
    t0_gen_err = [r for r in ok if r["label"] == "genuine" and r["score"] >= 0.0]
    lines.append(f"\n[THRESHOLD-0 ERRORS]  spoof mis-flagged as genuine: {len(t0_spoof_err)}  "
                 f"genuine mis-flagged as spoof: {len(t0_gen_err)}")

    # worst abs-margin errors (confidence in the wrong direction)
    def conf(r):
        return abs(r["score"])
    errs = [(conf(r), r) for r in ok if
            (r["label"] == "spoof" and r["score"] < 0) or
            (r["label"] == "genuine" and r["score"] >= 0)]
    errs.sort(key=lambda t: -t[0])
    lines.append(f"\n[WORST CONFIDENT ERRORS (top 15 by |score| at threshold 0)]")
    for c, r in errs[:15]:
        lines.append(f"  {r['path']}\n      label={r['label']} score={r['score']:+.4f} "
                     f"src={r['source']} attack={r['attack_type']} codec={r['codec']} noise={r['noise_type']}")

    # agreement analysis vs AASIST
    if compare_rows:
        n = len(compare_rows)
        agree = sum(1 for x in compare_rows if x["agreement"] == "agree")
        both_correct = sum(1 for x in compare_rows if x["aasist_correct@0"] and x["rawgat_correct@0"])
        aasist_only = sum(1 for x in compare_rows if x["aasist_correct@0"] and not x["rawgat_correct@0"])
        rawgat_only = sum(1 for x in compare_rows if x["rawgat_correct@0"] and not x["aasist_correct@0"])
        both_wrong = sum(1 for x in compare_rows if not x["aasist_correct@0"] and not x["rawgat_correct@0"])
        lines.append("\n[AASIST vs RAWGAT AGREEMENT REPORT (threshold at score 0)]")
        lines.append(f"  compared samples : {n}")
        lines.append(f"  agreement        : {agree} ({100.0*agree/n:.1f}%)")
        lines.append(f"  both correct     : {both_correct} ({100.0*both_correct/n:.1f}%)")
        lines.append(f"  aasist correct only : {aasist_only} ({100.0*aasist_only/n:.1f}%)")
        lines.append(f"  rawgat correct only : {rawgat_only} ({100.0*rawgat_only/n:.1f}%)")
        lines.append(f"  both wrong       : {both_wrong} ({100.0*both_wrong/n:.1f}%)")
        lines.append(f"  net rawgat wins vs aasist: {rawgat_only - aasist_only:+d}")

        # condition emphasis on disagreements
        dis = [x for x in compare_rows if x["agreement"] == "disagree"]
        if dis:
            lines.append(f"\n[DISAGREEMENTS BY CONDITION (n={len(dis)})]")
            by_cond = defaultdict(lambda: {"n": 0, "rawgat_correct": 0})
            for x in dis:
                c = x["attack_type"] or x["codec"] or x["noise_type"] or x["source"] or "unknown"
                by_cond[c]["n"] += 1
                by_cond[c]["rawgat_correct"] += x["rawgat_correct@0"]
            for c, d in sorted(by_cond.items(), key=lambda kv: -kv[1]["n"]):
                lines.append(f"    {c}: n={d['n']}  rawgat_correct={d['rawgat_correct']}")

    with open(OUT_FAILURE, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    print(f"  failure analysis -> {OUT_FAILURE.name}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-resume", action="store_true", help="score all samples fresh")
    args = ap.parse_args()
    try:
        main(resume=not args.no_resume)
    except Exception:
        traceback.print_exc()
        raise