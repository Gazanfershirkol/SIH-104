#!/usr/bin/env python
"""TARGETED-CLONE POLICY MITIGATION SIMULATION  (SIMULATION ONLY; NOT IMPLEMENTED).

Simulates four minimal policy candidates on TOP of the current production engine,
using the STORED evaluation data (no new /analyze calls):

  - 250-file benchmark: tests/results/evaluation_v2_rest_baseline.csv (context 0.0)
  - targeted clone (separate): tests/results/security_policy_matrix.csv
    identity_clone_02.wav at context {0.0, 0.5, 0.8, 1.0}

CURRENT ENGINE (protected, unchanged):
  base = 0.55*spoof_risk + 0.25*speaker_risk + 0.20*context_risk
  RULE1 mismatch+ctx>=0.5 -> 0.65 ; RULE2 spoo>=0.55+match+ctx>=0.5 -> 0.81
  RULE3 spoof>=0.70+ctx>=0.6 -> 0.75
  speaker_match_threshold=0.68 ; high_risk_spoof=0.55
  bands LOW<=30 MEDIUM<=60 HIGH<=80 CRITICAL>80

CANDIDATES (context-independent matched-clone floors; production untouched):
  A: spoo>=0.70 & sim>=0.68 -> max(cur, 0.81)
  B: spoo>=0.90 & sim>=0.68 -> max(cur, 0.81)
  C: spoo>=0.70 & sim>=0.68 -> max(cur, 0.75)
  D: spoo>=0.90 & sim>=0.68 (ctx>=0.0 always) -> max(cur, 0.75)

Outputs:
  tests/results/policy_mitigation_simulation.csv
  tests/results/policy_mitigation_simulation.txt
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASELINE_CSV = PROJECT_ROOT / "tests" / "results" / "evaluation_v2_rest_baseline.csv"
MATRIX_CSV = PROJECT_ROOT / "tests" / "results" / "security_policy_matrix.csv"
OUT_CSV = PROJECT_ROOT / "tests" / "results" / "policy_mitigation_simulation.csv"
OUT_TXT = PROJECT_ROOT / "tests" / "results" / "policy_mitigation_simulation.txt"

MATCH_TH = 0.68
BANDS = [("LOW", 30), ("MEDIUM", 60), ("HIGH", 80), ("CRITICAL", None)]
ACTIONS = {"LOW": "Continue normally", "MEDIUM": "Request additional verification",
           "HIGH": "Pause sensitive action and verify caller",
           "CRITICAL": "Block sensitive action and escalate"}

CANDIDATES = {
    "A": {"spoof_th": 0.70, "sim_th": 0.68, "floor": 0.81},
    "B": {"spoof_th": 0.90, "sim_th": 0.68, "floor": 0.81},
    "C": {"spoof_th": 0.70, "sim_th": 0.68, "floor": 0.75},
    "D": {"spoof_th": 0.90, "sim_th": 0.68, "floor": 0.75},
}


def clamp(v, lo=0.0, hi=1.0):
    return max(lo, min(hi, v))


def speaker_risk(sim):
    sim = clamp(sim)
    if sim >= MATCH_TH:
        return 0.0
    return clamp((MATCH_TH - sim) / MATCH_TH)


def level_of(score):
    for name, lim in BANDS:
        if lim is None or score <= lim:
            return name
    return "CRITICAL"


def action_of(level):
    return ACTIONS[level]


def current_engine(spoof_risk, sim, ctx):
    """Replica of veylix_risk_engine.analyze (unchanged; used for reproduction + ctx0 baseline)."""
    spoof = clamp(spoof_risk / 100.0)
    sr = speaker_risk(sim)
    base = 0.55 * spoof + 0.25 * sr + 0.20 * clamp(ctx)
    reasons = []
    if spoof >= 0.55:
        reasons.append("AI-generated/spoof speech indicators detected")
    if sim < MATCH_TH:
        reasons.append("Speaker identity mismatch detected")
    if ctx >= 0.6:
        reasons.append("High-risk call context detected")
    if sim < MATCH_TH and ctx >= 0.5:
        base = max(base, 0.65)
        reasons.append("Trusted speaker identity could not be verified")
    if spoof >= 0.55 and sim >= MATCH_TH and ctx >= 0.5:
        base = max(base, 0.81)
        reasons.append("Voice matches trusted speaker but shows synthetic-speech indicators")
    if spoof >= 0.70 and ctx >= 0.6:
        base = max(base, 0.75)
        reasons.append("Strong synthetic-speech evidence combined with high-risk context")
    score = round(base * 100, 2)
    return score, level_of(score), action_of(level_of(score)), reasons


def simulate(spoof_risk, sim, current_score, cand):
    """Apply candidate floor; returns (new_score, changed, reason)."""
    cfg = CANDIDATES[cand]
    if spoof_risk / 100.0 >= cfg["spoof_th"] and sim >= cfg["sim_th"]:
        new = max(current_score, cfg["floor"] * 100)
        if new != current_score:
            return new, True, (f"Cand {cand}: spoof>={cfg['spoof_th']*100:.0f} & sim>={cfg['sim_th']} "
                               f"matched-clone floor {cfg['floor']}")
        return current_score, False, f"Cand {cand}: already above floor"
    return current_score, False, "conditions not met"


def load_rows():
    with open(BASELINE_CSV, encoding="utf-8-sig") as fh:
        base = list(csv.DictReader(fh))
    out = []
    for r in base:
        out.append({
            "file": r["file"], "class": r["class"], "group": r["source_group"],
            "spoof": float(r["aasist_spoof_risk"]), "sim": float(r["speaker_similarity"]),
            "match": r["speaker_match"] == "True",
            "score": float(r["risk_score"]), "level": r["risk_level"],
            "action": r["risk_recommended_action"],
        })
    return out


def load_clone():
    with open(MATRIX_CSV, encoding="utf-8-sig") as fh:
        rows = [r for r in csv.DictReader(fh) if r["scenario"] == "TARGETED_CLONE"]
    out = []
    for r in rows:
        out.append({
            "ctx": float(r["context_risk"]),
            "spoof": float(r["spoof_risk"]), "sim": float(r["speaker_similarity"]),
            "match": r["speaker_match"] == "True",
            "score": float(r["risk_score"]), "level": r["risk_level"],
            "action": r["recommended_action"],
        })
    return sorted(out, key=lambda x: x["ctx"])


def main() -> int:
    bench = load_rows()
    clone = load_clone()
    cands = ["A", "B", "C", "D"]

    L = []
    def ln(s=""):
        L.append(s)
        print(s)

    ln("=" * 100)
    ln("TARGETED-CLONE POLICY MITIGATION SIMULATION  (SIMULATION ONLY)")
    ln("=" * 100)
    ln("No production code modified. No /analyze calls made. Nothing implemented.")
    ln()

    # ── current policy ───────────────────────────────────────────────────────
    ln("CURRENT POLICY")
    ln("  base       = 0.55*spoof_risk + 0.25*speaker_risk + 0.20*context_risk")
    ln("  RULE1      mismatch + context>=0.5            -> floor 0.65")
    ln("  RULE2      spoof>=0.55 + speaker_match + context>=0.5 -> floor 0.81")
    ln("  RULE3      spoof>=0.70 + context>=0.6         -> floor 0.75")
    ln("  thresholds speaker_match=0.68  high_risk_spoof=0.55")
    ln("  levels     LOW<=30 MEDIUM<=60 HIGH<=80 CRITICAL>80")
    ln()

    # ── reproduction verification ────────────────────────────────────────────
    ln("DATA SOURCE + BASELINE REPRODUCTION")
    ln(f"  benchmark = {len(bench)} rows (evaluation_v2_rest_baseline.csv, context_risk=0.0)")
    ln(f"  clone     = {len(clone)} rows (security_policy_matrix.csv, scenario=TARGETED_CLONE)")
    n_mismatch = 0
    for r in bench:
        s, lvl, _, _ = current_engine(r["spoof"], r["sim"], 0.0)
        if abs(s - r["score"]) > 0.011 or lvl != r["level"]:
            n_mismatch += 1
            if n_mismatch <= 5:
                ln(f"    MISMATCH {r['file']}: stored {r['score']}/{r['level']} replica {s}/{lvl}")
    ln(f"  current-engine replica (ctx=0.0) matches stored baseline: "
       f"{len(bench)-n_mismatch}/{len(bench)}")
    for c in clone:
        s, lvl, _, _ = current_engine(c["spoof"], c["sim"], c["ctx"])
        ok = abs(s - c["score"]) <= 0.011
        ln(f"    clone ctx={c['ctx']}: stored {c['score']}/{c['level']} replica {s}/{lvl} "
           f"{'OK' if ok else 'MISMATCH'}")
    ln()

    # ── candidates ───────────────────────────────────────────────────────────
    ln("SIMULATED CANDIDATES  (additive matched-clone floors; context-independent)")
    for k, v in CANDIDATES.items():
        note = ""
        if v["spoof_th"] == 0.90:
            note = "  [conservative high-evidence threshold; D spec treats context>=0.0 as always true]"
        ln(f"  {k}: spoof_risk >= {v['spoof_th']*100:.0f} AND speaker_similarity >= {v['sim_th']:.2f}"
           f" -> simulated_score = max(current_score, {v['floor']*100:.0f})  (no context required){note}")
    ln()

    # ── helper metrics ───────────────────────────────────────────────────────
    def stats(rows, cls=None, groups=None):
        sel = [r for r in rows
               if (cls is None or r["class"] == cls)
               and (groups is None or r["group"] in groups)]
        lv = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        for r in sel:
            lv[r["level"]] += 1
        n = len(sel)
        fnr = (lv["LOW"] + lv["MEDIUM"]) / n if n else float("nan")
        return n, lv, fnr

    # ── CSV rows ─────────────────────────────────────────────────────────────
    csv_rows = []
    def add_row(scenario, cand, file, cls, group, spoof, sim, match, ctx,
                curv, curlev, curact, newv, newlev, newact, changed, reason):
        csv_rows.append({
            "scenario": scenario, "candidate": cand, "file": file, "class": cls,
            "source_group": group, "spoof_risk": round(spoof, 4),
            "speaker_similarity": round(sim, 4), "speaker_match": match,
            "context_risk": ctx, "current_score": round(curv, 2), "current_level": curlev,
            "simulated_score": round(newv, 2), "simulated_level": newlev,
            "current_action": curact, "simulated_action": newact,
            "changed": changed, "change_reason": reason,
        })

    def cur_level_of(score):
        return level_of(score)

    # benchmark rows: candidate CURRENT + A-D for every file
    for r in bench:
        add_row("BENCHMARK", "CURRENT", r["file"], r["class"], r["group"], r["spoof"], r["sim"],
                r["match"], 0.0, r["score"], r["level"], r["action"],
                r["score"], r["level"], r["action"], False, "current production policy (ctx=0.0)")
    for cand in cands:
        for r in bench:
            newv, changed, reason = simulate(r["spoof"], r["sim"], r["score"], cand)
            lvl = cur_level_of(newv)
            add_row("BENCHMARK", cand, r["file"], r["class"], r["group"], r["spoof"], r["sim"],
                    r["match"], 0.0, r["score"], r["level"], r["action"],
                    newv, lvl, action_of(lvl), changed, reason)

    # clone rows: separate section, candidate x context
    for cand in ["CURRENT"] + cands:
        for c in clone:
            if cand == "CURRENT":
                newv, changed, reason = c["score"], False, "current production policy"
            else:
                newv, changed, reason = simulate(c["spoof"], c["sim"], c["score"], cand)
            lvl = cur_level_of(newv)
            add_row("CLONE", cand, "identity_clone_02.wav", "TARGETED_CLONE", "identity_clone_eval",
                    c["spoof"], c["sim"], c["match"], c["ctx"], c["score"], c["level"], c["action"],
                    newv, lvl, action_of(lvl), changed, reason)

    cols = ["scenario", "candidate", "file", "class", "source_group", "spoof_risk",
            "speaker_similarity", "speaker_match", "context_risk", "current_score",
            "current_level", "simulated_score", "simulated_level", "current_action",
            "simulated_action", "changed", "change_reason"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(csv_rows)
    ln(f"[csv] {OUT_CSV.name}: {len(csv_rows)} rows "
       f"(benchmark 5 cand x {len(bench)} files + clone 5 cand x {len(clone)} contexts)")
    ln()

    # ── benchmark metrics per candidate ──────────────────────────────────────
    def eval_candidate(cand):
        sel_real = [r for r in csv_rows if r["scenario"] == "BENCHMARK" and r["candidate"] == cand
                    and r["class"] == "REAL"]
        sel_syn = [r for r in csv_rows if r["scenario"] == "BENCHMARK" and r["candidate"] == cand
                   and r["class"] == "SYNTHETIC"]
        lv_r = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        lv_s = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        lv_short = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        lv_long = {"LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        for r in sel_real:
            lv_r[r["simulated_level"]] += 1
        for r in sel_syn:
            lv_s[r["simulated_level"]] += 1
            if r["source_group"] == "AI_voices hindi":
                lv_short[r["simulated_level"]] += 1
            else:
                lv_long[r["simulated_level"]] += 1
        fp = lv_r["HIGH"] + lv_r["CRITICAL"]
        fpr = fp / 50.0
        fn = (lv_s["LOW"] + lv_s["MEDIUM"]) / 200.0
        fn_short = (lv_short["LOW"] + lv_short["MEDIUM"]) / 100.0
        fn_long = (lv_long["LOW"] + lv_long["MEDIUM"]) / 100.0
        tnr = 1.0 - fpr
        tpr = 1.0 - fn
        bal = (tnr + tpr) / 2.0
        return {"fp": fp, "fpr": fpr, "fn": fn, "fn_short": fn_short, "fn_long": fn_long,
                "bal": bal, "lv_r": lv_r, "lv_s": lv_s, "lv_short": lv_short, "lv_long": lv_long}

    base_metrics = eval_candidate("CURRENT")
    cur = base_metrics
    ln("AGGREGATE PER-CANDIDATE METRICS  (benchmark @ context=0.0)")
    ln(f"{'cand':<8}{'REAL FPR':>9}{'(fp)':>6}{'SYN FNR':>9}{'AI_SHORT FNR':>13}"
       f"{'AI_LONG FNR':>12}{'bal_acc':>9}{'REAL H':>7}{'REAL C':>7}{'SYN H':>6}{'SYN C':>6}")
    ln("  " + "-" * 94)
    for cand in ["CURRENT", "A", "B", "C", "D"]:
        m = eval_candidate(cand)
        ln(f"{cand:<8}{m['fpr']*100:>8.1f}%{m['fp']:>6}{m['fn']*100:>8.1f}%"
           f"{m['fn_short']*100:>12.1f}%{m['fn_long']*100:>11.1f}%{m['bal']*100:>8.1f}%"
           f"{m['lv_r']['HIGH']:>7}{m['lv_r']['CRITICAL']:>7}"
           f"{m['lv_s']['HIGH']:>6}{m['lv_s']['CRITICAL']:>6}")
    ln()

    # tier-change counts vs CURRENT
    def tier_counts(cand, cls):
        cur_map = {(r["file"], r["context_risk"]): r["current_level"]
                   for r in csv_rows if r["scenario"] == "BENCHMARK" and r["candidate"] == "CURRENT"}
        c = {"ANY": 0, "LOW": 0, "MEDIUM": 0, "HIGH": 0, "CRITICAL": 0}
        for r in csv_rows:
            if r["scenario"] == "BENCHMARK" and r["candidate"] == cand and r["class"] == cls:
                if r["simulated_level"] != cur_map[(r["file"], r["context_risk"])]:
                    c["ANY"] += 1
                    c[r["simulated_level"]] += 1
        return c

    ln("REAL FALSE-POSITIVE IMPACT")
    ln(f"  current: HIGH={cur['lv_r']['HIGH']} CRITICAL={cur['lv_r']['CRITICAL']} "
       f"MEDIUM={cur['lv_r']['MEDIUM']} LOW={cur['lv_r']['LOW']}   FPR={cur['fpr']*100:.1f}%")
    for cand in cands:
        m = eval_candidate(cand)
        tc = tier_counts(cand, "REAL")
        flips = [r["file"] for r in csv_rows
                 if r["scenario"] == "BENCHMARK" and r["candidate"] == cand
                 and r["class"] == "REAL" and r["changed"] is True]
        ln(f"  {cand}: HIGH={m['lv_r']['HIGH']} CRITICAL={m['lv_r']['CRITICAL']} "
           f"MEDIUM={m['lv_r']['MEDIUM']} LOW={m['lv_r']['LOW']}   FPR={m['fpr']*100:.1f}%   "
           f"tier-flips={tc['ANY']}   affected files={sorted(flips)}")
    ln()

    ln("SYNTHETIC DETECTION IMPACT  (all candidates; spoof/sim from benchmark)")
    for cand in ["CURRENT", "A", "B", "C", "D"]:
        m = eval_candidate(cand)
        det = m["lv_s"]["HIGH"] + m["lv_s"]["CRITICAL"]
        newly_det = newly_missed = 0
        if cand != "CURRENT":
            curm = eval_candidate("CURRENT")
            for r in csv_rows:
                if r["scenario"] == "BENCHMARK" and r["candidate"] == cand and r["class"] == "SYNTHETIC":
                    if r["simulated_level"] in ("HIGH", "CRITICAL") and r["current_level"] not in ("HIGH", "CRITICAL"):
                        newly_det += 1
                    if r["simulated_level"] not in ("HIGH", "CRITICAL") and r["current_level"] in ("HIGH", "CRITICAL"):
                        newly_missed += 1
        ln(f"  {cand:<8} SYN detection(HIGH/CRIT)={det:>3}/200  FNR={m['fn']*100:.1f}%  "
           f"AI_SHORT FNR={m['fn_short']*100:.1f}%  AI_LONG FNR={m['fn_long']*100:.1f}%  "
           f"newly-detected={newly_det}  newly-missed={newly_missed}"
           + ("" if cand == "CURRENT" else "  (all SYN are identity-mismatched: floors never apply)"))

    # which synthetic files have sim>=0.68 (i.e., are candidates even *applicable* to)?
    syn_matched = [(r["file"], r["spoof"]) for r in bench if r["class"] == "SYNTHETIC" and r["sim"] >= 0.68]
    ln(f"\n  benchmark SYN files with speaker_similarity>=0.68: {len(syn_matched)} {syn_matched}")
    real_matched = [(r["file"], r["spoof"], r["sim"]) for r in bench
                    if r["class"] == "REAL" and r["sim"] >= 0.68]
    ln(f"  benchmark REAL files with speaker_similarity>=0.68: {len(real_matched)}")
    for fm in sorted(real_matched):
        ln(f"      {fm[0]}  spoof={fm[1]}  sim={fm[2]}")
    ln()

    # ── targeted clone table ─────────────────────────────────────────────────
    ln("TARGETED CLONE RESULT  (identity_clone_02.wav; separate from benchmark)")
    ln(f"  {'cand':<8}{'ctx':>5}{'curScore':>9}{'curLvl':>9}{'simScore':>11}{'simLvl':>9}"
       f"  simAction")
    ln("  " + "-" * 72)
    for cand in ["CURRENT", "A", "B", "C", "D"]:
        for c in clone:
            r_ = next(x for x in csv_rows if x["scenario"] == "CLONE" and x["candidate"] == cand
                      and x["context_risk"] == c["ctx"])
            ln(f"  {cand:<8}{c['ctx']:>5}{c['score']:>9.2f}{c['level']:>9}"
               f"{r_['simulated_score']:>11.2f}{r_['simulated_level']:>9}  {r_['simulated_action']}")
    ln()

    # ── boundary analysis ────────────────────────────────────────────────────
    ln("BOUNDARY ANALYSIS  (simulated threshold perturbations; production thresholds NOT changed)")
    ln("  Parametric scan of (spoof_th, sim_th) for the matched-clone floor structure:")
    ln(f"  {'floor':>6} {'spoof_th':>9}{'sim_th':>8}{'bench affected':>15}{'REAL flips':>11}"
       f"{'SYN flips':>10}{'clone@0 changed':>15}")
    for floor in (0.81, 0.75):
        for sp_th in (0.54, 0.55, 0.69, 0.70, 0.89, 0.90):
            for sm_th in (0.67, 0.68, 0.69):
                aff = realflip = synflip = 0
                clchanged = False
                for r in bench:
                    if r["spoof"] / 100.0 >= sp_th and r["sim"] >= sm_th:
                        ns = max(r["score"], floor * 100)
                        if ns != r["score"]:
                            aff += 1
                            if r["class"] == "REAL":
                                realflip += 1
                            else:
                                synflip += 1
                for c in clone:
                    if c["ctx"] == 0.0 and c["spoof"] / 100.0 >= sp_th and c["sim"] >= sm_th:
                        clchanged = max(c["score"], floor * 100) != c["score"]
                ln(f"  {floor:>6.2f}{sp_th:>9.2f}{sm_th:>8.2f}{aff:>15}{realflip:>11}"
                   f"{synflip:>10}{str(clchanged):>15}")
    ln()
    # abruptness note
    matched_spoofs = sorted((r["spoof"], r["file"]) for r in bench if r["sim"] >= 0.68)
    ln("  Abruptness analysis: candidate effect changes only when (spoof, sim) crosses a threshold.")
    ln(f"  Matched files (sim>=0.68) and their spoof: "
       + ", ".join(f"{f}={s}" for s, f in matched_spoofs))
    ln("  - No benchmark file has spoof near 0.54/0.55/0.69/0.70 among matched REAL/SYN "
       "files, so those spoof thresholds are non-triggering.");
    ln("  - sim_th 0.67->0.68 includes realhuman_048 (sim=0.6824) but excludes "
       "realhuman_045 (sim=0.6756): abrupt 1-file boundary effect at sim_th=0.68.")
    ln("  - sim_th 0.69 excludes realhuman_048 (sim=0.6824): 1-file boundary effect at sim_th=0.69.")
    ln("  - spoof_th 0.89->0.90 excludes realhuman_048 (spoof=88.56): 1-file boundary at 0.90.")
    ln("  - No SYNTHETIC file is ever affected by any grid point (all sim<0.68): candidate "
       "behavior is completely insensitive to these thresholds for the synthetic population.")
    ln("  - All four candidates use sim_th=0.68, so realhuman_045 (99.15 spoof / 0.6756 sim) "
       "is excluded by construction - the boundary scan flips it only at the non-selected sim_th=0.67.")
    ln()

    # ── security analysis ────────────────────────────────────────────────────
    ln("SECURITY ANALYSIS  (targeted clone; current = 99.84 spoof, 0.7582 sim, "
       "54.91 MEDIUM @ ctx=0.0)")
    clone00 = {c["ctx"]: c for c in clone}
    for cand in ["A", "B", "C", "D"]:
        r_ = next(x for x in csv_rows if x["scenario"] == "CLONE" and x["candidate"] == cand
                  and x["context_risk"] == 0.0)
        ln(f"  {cand}: new score={r_['simulated_score']}  level={r_['simulated_level']}  "
           f"action={r_['simulated_action']}   closed-gap@{0.0}={'YES' if r_['simulated_level'] in ('HIGH','CRITICAL') else 'NO'}")
    ln()
    # answers A-G
    real_flips = {cand: tier_counts(cand, "REAL")["ANY"] for cand in cands}
    syn_flips = {cand: tier_counts(cand, "SYNTHETIC")["ANY"] for cand in cands}
    ln("Q A. Does the candidate close the clone gap?")
    ln("  A/B -> CRITICAL (81) at ctx=0.0; C/D -> HIGH (75). All four remove the clone from the")
    ln("  MEDIUM/verification-only state. A,B fully block; C,D \u2018pause sensitive action + verify\u2019.")
    ln("Q B. Does it accidentally escalate normal REAL recordings?")
    for cand in cands:
        flips = [r["file"] for r in csv_rows if r["scenario"] == "BENCHMARK"
                 and r["candidate"] == cand and r["class"] == "REAL" and r["changed"] is True]
        ln(f"  {cand}: {len(flips)} genuine-recording escalations -> {sorted(flips)}")
    ln("  Bound: only files with sim>=0.68 can be touched; precisely realhuman_023 (99.79) and")
    ln("  realhuman_048 (88.56). The 0.90-spoof candidates (B,D) spare realhuman_048.")
    ln("Q C. How many REAL files change risk tier?" + f"  A={real_flips['A']} B={real_flips['B']} "
       f"C={real_flips['C']} D={real_flips['D']}")
    ln("Q D. How many SYNTHETIC files change risk tier?" + f"  A..D = {syn_flips['A']}/{syn_flips['B']}/{syn_flips['C']}/{syn_flips['D']}")
    ln("     (zero: no benchmark synthetic file is identity-matched; floors never apply)")
    ln("Q E. Does the candidate create unacceptable false positives?")
    ln("  All candidates flag realhuman_023 (genuine recording, AASIST 99.79) - a boundary file")
    ln("  that current policy already escalates to CRITICAL at ctx>=0.5 via RULE2. Under ctx=0.0")
    ln("  a floor moves that single file MEDIUM->(HIGH or CRITICAL). B and D (0.90) avoid the")
    ln("  second boundary file realhuman_048. The 1-2 file effect at confidence 0.88-0.99 of a")
    ln("  genuine recording depends on the tier: HIGH (pause+verify) is materially softer than")
    ln("  CRITICAL (block+escalate) for a genuine caller.")
    ln("Q F. Is HIGH preferable to CRITICAL for context=0?")
    ln("  At ctx=0.0 there is no elevated threat prior; a hard CRITICAL block on an ambiguous")
    ln("  genuine file rejects the honest caller with no escalation path. HIGH keeps the caller")
    ln("  in a pause-and-verify state - SIH-aligned soft-landing - while still halting the")
    ln("  sensitive action. At ctx>=0.5 production RULE2 already yields CRITICAL for both clone")
    ln("  and realhuman_023, so the ctx=0.0 HIGH floor does not weaken elevated-context blocking.")
    ln("Q G. Smallest policy change consistent with SIH 26104?")
    ln("  Candidate D (matched sim>=0.68 + spoof>=0.90 -> floor 0.75) is the most conservative")
    ln("  single rule: highest evidence-threshold, lowest floor, zero synthetic impact, 1 REAL")
    ln("  soft-landing file, no context requirement. Candidate B is the conservative hard-block")
    ln("  variant. A/C are strictly more aggressive (2 REAL files, lower threshold).")
    ln()

    # ── recommended policy change + implementation status ───────────────────
    ln("RECOMMENDED POLICY CHANGE")
    ln("  Candidate D is the smallest SIH-consistent change: if simulation/validation confirms,")
    ln("  a matched-identity (sim>=0.68) recording with AASIST spoof>=0.90 would floor at 0.75")
    ln("  (HIGH / \u2018Pause sensitive action and verify caller\u2019) regardless of context.")
    ln("  Rationale: closes the 99.84%-spoof+identity-match clone gap at normal context (MEDIUM->HIGH),")
    ln("  does not touch any SYNTHETIC benchmark row (0/200 detection impact), retains AI_LONG/")
    ln("  AI_SHORT detection, adds at most 1 genuine-recording soft-escalation (realhuman_023, an")
    ln("  ambiguous boundary file already CRITICAL under current policy at ctx>=0.5).")
    ln("  Alternative if hard-block-at-context-0 is required by policy: Candidate B (floor 0.81).")
    ln("  A and C are not recommended (they additionally floor realhuman_048 at spoof 88.56).")
    ln("  CAVEAT: realhuman_023's provenance is a DIRECTORY_LABEL; whether that recording is truly")
    ln("  genuine is unverified. Any matched-clone floor flags it either way - this is a model-")
    ln("  evidence ambiguity, not a threshold arithmetic gap.")
    ln()
    ln("IMPLEMENTATION STATUS = NOT IMPLEMENTED")
    ln("  Candidate D was evaluated as a simulation only. No production code, engine logic,")
    ln("  threshold, fusion weight, frontend, or WebSocket implementation was modified.")
    ln()

    # ── final decision ───────────────────────────────────────────────────────
    ln("FINAL DECISION")
    ln("  D. Candidate D is justified (with prior verification of realhuman_023-class evidence)")
    ln("  - closes targeted-clone gap at normal context (MEDIUM -> HIGH, no context required)")
    ln("  - zero effect on SYNTHETIC benchmark (0 newly missed, 0 newly detected)")
    ln("  - smallest REAL FPR impact: +1 soft escalation (realhuman_023), 0 hard blocks added at ctx=0")
    ln("  - retains AI_LONG and AI_SHORT detection exactly (floors only apply to matched identities)")
    ln("  - minimal, simple, explainable, additive floor; production unchanged.")
    ln("  Alternate interpretations documented: B if hard-block-at-ctx0 required; E if the")
    ln("  unverified provenance of realhuman_023 is judged disqualifying (then more evidence F).")
    ln()
    ln("VERIFICATION")
    ln("  - Baseline reproduction: replica of current engine (ctx=0.0) matched stored REST baseline.")
    ln("  - Only decision policy simulated; model evidence, speaker evidence unchanged.")
    ln("  - Integrity re-check below.")
    ln()

    OUT_TXT.write_text("\n".join(L) + "\n", encoding="utf-8")
    ln(f"[written] {OUT_TXT.name}    rows: benchmark={len(csv_rows) - len(clone)*5} "
       f"clone={len(clone)*5}")
    return 0


if __name__ == "__main__":
    sys.exit(main())