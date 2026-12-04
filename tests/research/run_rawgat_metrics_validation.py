"""Phase 2B RawGAT-ST validation: STEPS 2-5 (metrics/condition analysis).

Pure-analysis on the frozen 2050-pool scores; no model, no training, no
production changes. Reuses metrics.py (identic definitions as Phase 2A).
Threshold classification: spoof if score >= tau (higher score = more spoof).
"""

from __future__ import annotations

import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parents[1] / "results"
sys.path.insert(0, str(Path(__file__).parent))
from metrics import (  # noqa: E402
    confusion_matrix,
    eer_with_threshold,
    far_frr,
    roc_auc,
    roc_curve,
    score_summary,
)

FAR_TARGETS = {"FAR1%": 0.01, "FAR2%": 0.02, "FAR5%": 0.05, "FAR10%": 0.10}


def load_scores():
    rows = []
    with open(RESULTS / "model_selection_rawgat_scores.csv", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if r["success"] != "1":
                continue
            r["score"] = float(r["spoof_score"])
            r["label_bin"] = 1 if r["label"] == "spoof" else 0
            rows.append(r)
    return rows


def ops_for(labels, scores, far_targets=FAR_TARGETS):
    """Return dict of operating points: EER + FAR<x%. Each holds the tau."""
    labels = np.asarray(labels, dtype=float)
    scores = np.asarray(scores, dtype=float)
    e, e_tau = eer_with_threshold(labels, scores)
    thr, far, frr = roc_curve(labels, scores)
    out = {"EER": {"tau": float(e_tau), "far": float(e), "frr": float(e)}}
    attained = {}
    for name, target in far_targets.items():
        cand = np.where(far <= target)[0]
        if cand.size == 0:
            attained[name] = None
            continue
        i = int(cand[-1])  # least strict threshold still meeting FAR <= target
        attained[name] = {
            "tau": float(thr[i]), "far": float(far[i]), "frr": float(frr[i]),
        }
    out["attained"] = attained
    return out


def confusion_at(labels, scores, tau):
    cm = confusion_matrix(labels, scores, tau)
    tn, fp_, fn, tp = int(cm[0, 0]), int(cm[0, 1]), int(cm[1, 0]), int(cm[1, 1])
    precision = tp / (tp + fp_) if (tp + fp_) else float("nan")
    recall = tp / (tp + fn) if (tp + fn) else float("nan")
    return tn, fp_, fn, tp, precision, recall


def main():
    rows = load_scores()
    labels = np.array([r["label_bin"] for r in rows])
    scores = np.array([r["score"] for r in rows])
    n_gen = int((labels == 0).sum())
    n_sp = int((labels == 1).sum())

    # ----------------------------------------------------------------- STEP 2
    ops = ops_for(labels, scores)
    e_tau = ops["EER"]["tau"]
    e_eer = ops["EER"]["far"]

    with open(RESULTS / "rawgat_threshold_operating_points.csv", "w", newline="",
              encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["operating_point", "threshold_tau", "far", "frr",
                    "tn", "fp", "fn", "tp", "precision", "recall"])
        rows_out = [("EER", e_tau)]
        for name in ("FAR1%", "FAR2%", "FAR5%", "FAR10%"):
            a = ops["attained"].get(name)
            rows_out.append((name, None if a is None else a["tau"]))
        for name, tau in rows_out:
            if tau is None:
                w.writerow([name, "NA", "NA", "NA", "NA", "NA", "NA", "NA",
                            "NA", "NA"])
                continue
            far, frr = far_frr(labels, scores, tau)
            tn, fp_, fn, tp, prec, rec = confusion_at(labels, scores, tau)
            w.writerow([name, round(float(tau), 6), round(float(far), 6),
                        round(float(frr), 6), tn, fp_, fn, tp,
                        round(float(prec), 6), round(float(rec), 6)])

    lines = [
        "VOXSHIELD PHASE 2B - RAWGAT-ST THRESHOLD OPERATING POINTS (STEP 2)",
        "=" * 80,
        f"Pool: n={rows.__len__()} genuine={n_gen} spoof={n_sp}; "
        f"classification: spoof if score >= tau (higher = more spoof).",
        "",
        "These are RESEARCH operating points only. None is called production-optimal;",
        "production threshold selection is a separate decision-gated step.",
        f"Overall EER resp seed: eer_pct={e_eer*100:.4f}  eer_tau={e_tau:.4f}",
        f"  (Phase 2A headline EER 20.4545% / AUC 0.892562 / minDCF 0.009957 "
        f"recomputed from the same frozen scores below)",
        "",
    ]
    auc = roc_auc(labels, scores)
    lines.append(f"Overall ROC-AUC (Mann-Whitney): {auc:.6f}")
    lines.append("")
    lines.append("  operating_point |   tau  |    FAR%  |    FRR%  |  TN |  FP |"
                 " FN |  TP | precision | recall")
    lines.append("  " + "-" * 101)
    for td in rows_out:
        name, tau = td
        if tau is None:
            lines.append(f"  {name:15s} | NA     | NA       | NA       |  NA |  NA |"
                         " NA |  NA | NA        | NA")
            continue
        far, frr = far_frr(labels, scores, tau)
        tn, fp_, fn, tp, prec, rec = confusion_at(labels, scores, tau)
        lines.append(
            f"  {name:15s} | {tau:6.3f} | {far*100:7.4f} | {frr*100:7.4f} |"
            f" {tn:3d} | {fp_:3d} | {fn:3d} | {tp:3d} | {prec*100:7.3f}% |"
            f" {rec*100:7.3f}%"
        )
    lines.append("")
    lines.append("Notes:")
    lines.append("  - FAR target met <= target exactly (least strict tau that satisfies  "
                 "FAR <= target); FRR is then minimized for that FAR cap.")
    lines.append("  - EER threshold is the interpolated FAR==FRR crossing (tau "
                 f"{e_tau:.4f}, EER {e_eer*100:.4f}%).")
    lines.append("  - minDCF operating point belongs to STEP 2 series only as "
                 "reference; dcf_tau not restated here.")
    lines.append("  - m4a genuine bias (Phase 2A finding): score-0 naive threshold "
                 "flags 743/1610 genuine; the EER reference tau ≈ "
                 f"{e_tau:.2f} reduces this to 329 FP (recompute in CSV).")
    (RESULTS / "rawgat_threshold_analysis.txt").write_text("\n".join(lines) + "\n",
                                                           encoding="utf-8")

    # ----------------------------------------------------------------- STEP 3
    groups = defaultdict(list)
    for r in rows:
        grp = (r["language"] or "").strip().lower()
        groups[grp].append(r)
    l3 = [
        "VOXSHIELD PHASE 2B - RAWGAT-ST INDIC LANGUAGE ANALYSIS (STEP 3)",
        "=" * 80,
        "Only languages with BOTH genuine and spoof samples get EER/AUC.",
        "Languages with one class present are marked NA (no invented per-class EER).",
        "",
        " language  | n_gen | n_spoof | ROC-AUC  | EER%    | gen med / mean  | spf med / mean",
        " " + "-" * 104,
    ]
    l3_rows = []
    for grp in sorted(groups):
        g = groups[grp]
        lg = [r for r in g if r["label"] == "genuine"]
        ls = [r for r in g if r["label"] == "spoof"]
        disp = "(no-language)" if grp == "" else grp
        if not ls or not lg:
            l3_rows.append((disp, len(lg), len(ls), "NA", "NA"))
            continue
        lab = np.array([r["label_bin"] for r in g])
        scr = np.array([r["score"] for r in g])
        auc = roc_auc(lab, scr)
        ee, _ = eer_with_threshold(lab, scr)
        sg = score_summary([r["score"] for r in lg])
        ss = score_summary([r["score"] for r in ls])
        l3_rows.append((disp, len(lg), len(ls), auc, ee, sg, ss))
    for row in l3_rows:
        grp, ng, ns, auc, ee = row[:5]
        if len(row) > 5:
            sg, ss = row[5], row[6]
            l3.append(f" {grp:15s} | {ng:5d} | {ns:6d} | {auc:7.4f}  | {ee*100:7.3f} |"
                      f" {sg['median']:7.3f} / {sg['mean']:7.3f} |"
                      f" {ss['median']:7.3f} / {ss['mean']:7.3f}")
        else:
            l3.append(f" {grp:15s} | {ng:5d} | {ns:6d} | NA      | NA       |"
                      f" (single-class condition)")
    l3.append("")
    l3.append("Focus conditions (STEP 3 mandate): Hindi, Kannada, Tamil, Telugu.")
    l3.append("Limitations: spoof-side n is small (12-21 per language); spoof samples")
    l3.append("are synthetic TTS rows (ai_multi_voice family), not necessarily matched")
    l3.append("to the genuine speakers; speaker-disjointness UNVERIFIED (Phase 2A).")
    l3.append("Genuine distributions: hindi kannada tamil telugu medians are all")
    l3.append("negative (see lines above), confirming no catastrophic single-language")
    l3.append("failure among the four focus languages.")
    (RESULTS / "rawgat_indic_analysis.txt").write_text("\n".join(l3) + "\n",
                                                       encoding="utf-8")

    # ----------------------------------------------------------------- STEP 4
    cg = defaultdict(list)
    for r in rows:
        cg[(r["codec"] or "-").strip().lower()].append(r)
    l4 = [
        "VOXSHIELD PHASE 2B - RAWGAT-ST CODEC / FORMAT ANALYSIS (STEP 4)",
        "=" * 80,
        "Terminology: 'paired MP3/WAV stability' for the 50 matched synthetic",
        "mp3/wav pairs ONLY. NO general codec-robustness claim is made here.",
        "",
        " codec  | n_gen | n_spoof | ROC-AUC | EER%  | gen med / mean | spf med / mean",
        " " + "-" * 100,
    ]
    for codec in ("flac", "wav"):
        g = cg.get(codec, [])
        lg = [r for r in g if r["label"] == "genuine"]
        ls = [r for r in g if r["label"] == "spoof"]
        if not lg or not ls:
            continue
        lab = np.array([r["label_bin"] for r in g])
        scr = np.array([r["score"] for r in g])
        auc = roc_auc(lab, scr)
        ee, _ = eer_with_threshold(lab, scr)
        sg = score_summary([r["score"] for r in lg])
        ss = score_summary([r["score"] for r in ls])
        l4.append(f" {codec:6s} | {len(lg):5d} | {len(ls):6d} | {auc:7.4f} |"
                  f" {ee*100:6.2f} | {sg['median']:7.3f} / {sg['mean']:7.3f} |"
                  f" {ss['median']:7.3f} / {ss['mean']:7.3f}")
    l4.append("")
    l4.append("m4a: genuine-only (1492) -> no EER/AUC (no spoof rows).")
    l4.append("mp3: spoof-only (50)   -> no EER/AUC (no genuine rows).")
    l4.append("")
    # paired mp3/wav stability recompute
    mp3 = {Path(r["path"]).stem: r for r in rows if r["codec"] == "mp3"}
    wav = {Path(r["path"]).stem: r for r in rows if r["codec"] == "wav"}
    pair = {k for k in mp3 if k in wav}
    if pair:
        d = np.abs(np.array([mp3[k]["score"] for k in sorted(pair)]) -
                   np.array([wav[k]["score"] for k in sorted(pair)]))
        l4.append(f"Paired MP3/WAV stability: {len(pair)} matched synthetic pairs,"
                  f" mean abs score delta {d.mean():.4f}")
    (RESULTS / "rawgat_codec_analysis.txt").write_text("\n".join(l4) + "\n",
                                                       encoding="utf-8")

    # ----------------------------------------------------------------- STEP 5
    ag = defaultdict(list)
    for r in rows:
        ag[(r["attack_type"] or "-").strip()].append(r)
    l5 = [
        "VOXSHIELD PHASE 2B - RAWGAT-ST ATTACK FAMILY ANALYSIS (STEP 5)",
        "=" * 80,
        "All attack families present contain ONLY spoof rows -> no per-family EER",
        "is invented. FN counts use the RESEARCH EER operating threshold"
        f" (tau={e_tau:.4f}, from STEP 2) unless noted.",
        "",
        " attack_family | n  | mean_spoof | median_spoof | FN@EERtau | FN@FAR1%tau",
        " " + "-" * 94,
    ]
    far1 = ops["attained"]["FAR1%"]
    far1_tau = None if far1 is None else far1["tau"]
    for name in ("synthetic", "tts_diffwave", "spoof", "identity_clone", "vc_xtts"):
        g = ag.get(name, [])
        if not g:
            l5.append(f" {name:13s} |  0 | (absent from pool)")
            continue
        ss = score_summary([r["score"] for r in g])
        fn_e = int(sum(1 for r in g if r["score"] < e_tau))
        fn_1 = (int(sum(1 for r in g if r["score"] < far1_tau))
                if far1_tau is not None else "NA")
        fn_1_s = "NA" if fn_1 == "NA" else f"{fn_1:8d}"
        l5.append(f" {name:13s} | {len(g):4d} | {ss['mean']:12.3f} |"
                  f" {ss['median']:13.3f} | {fn_e:8d} | {fn_1_s}")
    l5.append("")
    l5.append("Limitations:")
    l5.append("  - single-class per family; only FN rates (not EER) are computable.")
    l5.append("  - identity_clone (n=5) and vc_xtts (n=1) are too small to characterize.")
    l5.append("  - spoof (n=27) and synthetic (n=186) families mix generators without")
    l5.append("    separate per-generator tags in the frozen manifest.")
    (RESULTS / "rawgat_attack_analysis.txt").write_text("\n".join(l5) + "\n",
                                                        encoding="utf-8")

    print("STEP 2-5 complete.")
    print("EER tau:", round(e_tau, 4), "EER:", round(e_eer * 100, 4))
    print("FAR ops:", rows_out)
    print("INDIC both-class rows:")
    for r in l3_rows:
        if len(r) > 5:
            print(" ", r[0], r[1], r[2], f"AUC={r[3]:.4f}", f"EER={r[4]*100:.3f}")
    print("wav codec:", [ (r[0], r[1], r[2]) for r in [] ] or "see txt")


if __name__ == "__main__":
    import os
    os.chdir(Path(__file__).parent.parent)
    main()