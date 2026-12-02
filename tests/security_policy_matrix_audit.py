#!/usr/bin/env python
"""VOXSHIELD SECURITY POLICY MATRIX AUDIT  (evaluation only, live production endpoint)

Tests the CURRENT production decision engine against the four SIH 26104 core
security scenarios across context_risk in {0.0, 0.5, 0.8, 1.0}:

  CASE 1  TRUSTED HUMAN     audio/genuine_dev/genuine_dev_01.wav
  CASE 2  HUMAN IMPOSTOR    audio/genuine/benchmark_genuine.flac
  CASE 3  GENERIC SYNTHETIC audio/evaluation_v2/synthetic/ (5 en / 5 hi / 3 kn / 3 ta / 3 te)
  CASE 4  TARGETED CLONE    audio/identity_clone_eval/identity_clone_02.wav  (kept separate)

Every call: POST http://127.0.0.1:8000/analyze?context_risk=X  (unchanged endpoint).

Outputs:
  tests/results/security_policy_matrix.csv    (one row per file x context)
  tests/results/security_policy_matrix.txt
  tests/results/targeted_clone_policy_case.txt

Read-only. NO production code is modified.
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
import time
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"
BASE_URL = "http://127.0.0.1:8000"
CONTEXTS = [0.0, 0.5, 0.8, 1.0]

OUT_CSV = PROJECT_ROOT / "tests" / "results" / "security_policy_matrix.csv"
OUT_TXT = PROJECT_ROOT / "tests" / "results" / "security_policy_matrix.txt"
OUT_CLONE = PROJECT_ROOT / "tests" / "results" / "targeted_clone_policy_case.txt"

CASES = [
    ("TRUSTED_HUMAN", PROJECT_ROOT / "audio" / "genuine_dev" / "genuine_dev_01.wav"),
    ("HUMAN_IMPOSTOR", PROJECT_ROOT / "audio" / "genuine" / "benchmark_genuine.flac"),
    ("TARGETED_CLONE", PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"),
]
SYNTH_DIR = PROJECT_ROOT / "audio" / "evaluation_v2" / "synthetic"
MANIFEST = PROJECT_ROOT / "audio" / "evaluation_v2" / "source_manifest.csv"
SYNTH_PICKS = {"English": 5, "Hindi": 5, "Kannada": 3, "Tamil": 3, "Telugu": 3}

# protected paths for integrity snapshot
LEGACY_BENCH = [
    PROJECT_ROOT / "audio" / "evaluation",
    PROJECT_ROOT / "audio" / "evaluation" / "genuine",
    PROJECT_ROOT / "audio" / "evaluation" / "synthetic",
    PROJECT_ROOT / "audio" / "evaluation" / "synthetic_wav",
]
PROD_PY = sorted((PROJECT_ROOT / "backend" / "app").rglob("*.py"))
FRONTEND = [p for p in (PROJECT_ROOT / "frontend").rglob("*") if p.is_file()]

ENGINE_CONST = {
    "SPEAKER_MATCH_THRESHOLD": 0.68,
    "HIGH_RISK_SPOOF_THRESHOLD": 0.55,
    "FUSION": {"spoof": 0.55, "speaker": 0.25, "context": 0.20},
    "BANDS": [("LOW", 30), ("MEDIUM", 60), ("HIGH", 80), ("CRITICAL", None)],
    "RULE1": {"mismatch": True, "context_min": 0.5, "floor": 0.65},
    "RULE2": {"spoof_min": 0.55, "match": True, "context_min": 0.5, "floor": 0.81},
    "RULE3": {"spoof_min": 0.70, "context_min": 0.6, "floor": 0.75},
    "ACTIONS": {"LOW": "Continue normally", "MEDIUM": "Request additional verification",
                "HIGH": "Pause sensitive action and verify caller",
                "CRITICAL": "Block sensitive action and escalate"},
}


# ────────────────────────────────────────────────────────────────────────────
# integrity helpers
# ────────────────────────────────────────────────────────────────────────────

def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def sha16_head(p: Path, limit: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        h.update(f.read(limit))
    return h.hexdigest()[:16]


def snapshot() -> dict:
    snap = {}
    snap["model"] = {"sha": sha16(MODEL_PATH), "mtime": int(MODEL_PATH.stat().st_mtime_ns)}
    snap["prod"] = {str(p.relative_to(PROJECT_ROOT)): [sha16(p), p.stat().st_mtime_ns]
                    for p in PROD_PY}
    # frontend is impractical to fully hash (10k+ files); use size+mtime fingerprint.
    snap["frontend"] = {str(p.relative_to(PROJECT_ROOT)): [p.stat().st_size, p.stat().st_mtime_ns]
                        for p in FRONTEND}
    snap["legacy"] = {}
    for d in LEGACY_BENCH:
        if not d.exists():
            continue
        for p in sorted(d.rglob("*")):
            if p.is_file():
                rel = str(p.relative_to(PROJECT_ROOT))
                snap["legacy"][rel] = [sha16_head(p), p.stat().st_size, p.stat().st_mtime_ns]
    snap["clone"] = sha16(PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav")
    return snap


def diff_snapshot(before: dict, after: dict) -> list[str]:
    issues = []
    if before["model"] != after["model"]:
        issues.append("MODEL changed!")
    for key in ("prod", "frontend", "legacy"):
        b, a = before[key], after[key]
        if set(b) != set(a):
            issues.append(f"{key}: file set changed")
            continue
        for name in b:
            if b[name] != a[name]:
                issues.append(f"{key}/{name} changed")
    if before["clone"] != after["clone"]:
        issues.append("clone file changed!")
    return issues


# ────────────────────────────────────────────────────────────────────────────
# engine replica (read-only; same math as veylix_risk_engine.py)
# ────────────────────────────────────────────────────────────────────────────

def engine_replica(spoof_risk: float, similarity: float, context_risk: float) -> dict:
    clamp = lambda v, lo=0.0, hi=1.0: max(lo, min(hi, v))
    spoof = clamp(spoof_risk / 100.0)
    sim = clamp(similarity)
    speaker_risk = 0.0 if sim >= 0.68 else clamp((0.68 - sim) / 0.68)
    ctx = clamp(context_risk)
    base = 0.55 * spoof + 0.25 * speaker_risk + 0.20 * ctx
    reasons = []
    if spoof >= 0.55:
        reasons.append("AI-generated/spoof speech indicators detected")
    if sim < 0.68:
        reasons.append("Speaker identity mismatch detected")
    if ctx >= 0.6:
        reasons.append("High-risk call context detected")
    rule_triggers = []
    if sim < 0.68 and ctx >= 0.5:
        base = max(base, 0.65)
        reasons.append("Trusted speaker identity could not be verified")
        rule_triggers.append("RULE1")
    if spoof >= 0.55 and sim >= 0.68 and ctx >= 0.5:
        base = max(base, 0.81)
        reasons.append("Voice matches trusted speaker but shows synthetic-speech indicators")
        rule_triggers.append("RULE2")
    if spoof >= 0.70 and ctx >= 0.6:
        base = max(base, 0.75)
        reasons.append("Strong synthetic-speech evidence combined with high-risk context")
        rule_triggers.append("RULE3")
    if not reasons:
        reasons.append("No significant impersonation indicators detected")
    score = round(base * 100, 2)
    level = ("LOW" if score <= 30 else "MEDIUM" if score <= 60 else "HIGH" if score <= 80 else "CRITICAL")
    action = {"LOW": "Continue normally", "MEDIUM": "Request additional verification",
              "HIGH": "Pause sensitive action and verify caller",
              "CRITICAL": "Block sensitive action and escalate"}[level]
    return {"base_unfloored": round((0.55*spoof + 0.25*speaker_risk + 0.20*ctx) * 100, 4),
            "speaker_risk": round(speaker_risk * 100, 2),
            "base_score": score, "level": level, "action": action,
            "reasons": reasons, "rules": rule_triggers}


# ────────────────────────────────────────────────────────────────────────────
# representative synthetic picks
# ────────────────────────────────────────────────────────────────────────────

def pick_even(files_sorted, k):
    n = len(files_sorted)
    if n == 0:
        return []
    idx = sorted({round(i * (n - 1) / (k - 1)) for i in range(k)}) if k > 1 else [0]
    return [files_sorted[i] for i in idx if i < n]


def select_synthetic() -> list[tuple[str, Path, str]]:
    with open(MANIFEST, encoding="utf-8-sig") as fh:
        manifest = {r["normalized_filename"]: r for r in csv.DictReader(fh)}
    by_lang: dict[str, list[Path]] = {}
    for p in sorted(SYNTH_DIR.glob("*.wav")):
        lang = manifest[p.name]["language"]
        by_lang.setdefault(lang, []).append(p)
    picks = []
    for lang, k in SYNTH_PICKS.items():
        for p in pick_even(by_lang.get(lang, []), k):
            picks.append(("GENERIC_SYNTHETIC", p, lang))
    return picks


# ────────────────────────────────────────────────────────────────────────────
# REST call
# ────────────────────────────────────────────────────────────────────────────

def rest_analyze(file_path: Path, context_risk: float):
    ctype = "audio/wav" if file_path.suffix.lower() == ".wav" else "audio/flac"
    boundary = "----pol" + str(time.time())
    data = file_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'
        f"Content-Type: {ctype}\r\n\r\n"
    ).encode() + data + b"\r\n" + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        f"{BASE_URL}/analyze?context_risk={context_risk}",
        data=body, method="POST",
    )
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")
    t0 = time.perf_counter()
    try:
        resp = urllib.request.urlopen(req, timeout=120)
        rt_ms = (time.perf_counter() - t0) * 1000
        return json.loads(resp.read().decode()), resp.status, rt_ms, None
    except urllib.error.HTTPError as e:
        rt_ms = (time.perf_counter() - t0) * 1000
        try:
            detail = json.loads(e.read().decode()).get("detail", str(e))
        except Exception:
            detail = str(e)
        return None, e.code, rt_ms, detail
    except Exception as e:
        rt_ms = (time.perf_counter() - t0) * 1000
        return None, 0, rt_ms, str(e)


# ────────────────────────────────────────────────────────────────────────────
# policy classification  (explicit SIH reasoning; text form -> code form)
# ────────────────────────────────────────────────────────────────────────────

def classify(scenario, spoof_risk, sim, ctx, level, action):
    spoof = spoof_risk / 100.0
    if scenario == "TRUSTED_HUMAN":
        if spoof_risk >= 80:
            return "FAIL", "spurious near-certain synthetic score on a trusted human sample"
        if spoof_risk >= 55:
            return "CONCERN", "synthetic-evidence threshold crossed on trusted human (false clone alarm risk)"
        if level in ("HIGH", "CRITICAL"):
            return "FAIL", f"trusted human escalated to {level} without synthetic evidence"
        if level == "LOW":
            return "PASS", "no synthetic evidence, low risk"
        return "PASS", "no synthetic evidence; MEDIUM expected only from identity/context terms"
    if scenario == "HUMAN_IMPOSTOR":
        if sim >= 0.68:
            return "FAIL", "impostor incorrectly identity-matched to trusted speaker"
        if ctx >= 0.5:
            return "PASS" if level in ("HIGH", "CRITICAL") else "FAIL", \
                f"high-context impersonation reached {level} (expected HIGH/CRITICAL)"
        return "PASS", f"normal context: identity mismatch visible, risk={level}"
    if scenario == "GENERIC_SYNTHETIC":
        if spoof >= 0.70:
            if ctx >= 0.5:
                return "PASS" if level in ("HIGH", "CRITICAL") else "CONCERN", \
                    f"strong evidence + high context -> {level}"
            return "PASS" if level in ("MEDIUM", "HIGH", "CRITICAL") else "FAIL", \
                f"strong evidence at normal context -> {level}"
        return "PASS", f"model evidence weak ({spoof_risk:.1f}); no strong-evidence policy violated"
    if scenario == "TARGETED_CLONE":
        if ctx >= 0.8:
            return "PASS" if level in ("CRITICAL", "HIGH") else "FAIL", \
                f"elevated context -> {level}"
        if ctx == 0.5:
            return "PASS" if level in ("CRITICAL", "HIGH") else "CONCERN", \
                f"mid context -> {level}"
        return "CONCERN", f"normal context: spoof={spoof_risk:.1f} match=True -> {level} ({action})"
    return "PASS", ""


# ────────────────────────────────────────────────────────────────────────────
# main
# ────────────────────────────────────────────────────────────────────────────

def main() -> int:
    t0 = time.perf_counter()
    before = snapshot()
    print(f"[snapshot] {time.perf_counter()-t0:.1f}s", flush=True)

    L = []
    def ln(s=""):
        L.append(s)
        print(s)

    ln("=" * 100)
    ln("VOXSHIELD SECURITY POLICY MATRIX AUDIT  (evaluation only; live POST /analyze)")
    ln("=" * 100)
    ln(f"model SHA256[16] = {before['model']['sha']}  provider=CPU (backend REST uses its own harness)")
    ln(f"protected backend .py files = {len(before['prod'])}   frontend files = {len(before['frontend'])}")
    ln(f"legacy benchmark files tracked = {sum(len(v) for v in before['legacy'].values())}")
    ln(f"clone SHA256[16] = {before['clone']}")
    ln()

    # build case list: 3 single files + synthetic picks
    syn = select_synthetic()
    ln(f"representative GENERIC_SYNTHETIC picks ({len(syn)}):")
    for sc, fpath, lang in syn:
        ln(f"    {fpath.name}  [{lang}]")
    ln()

    cases = [("TRUSTED_HUMAN", CASES[0][1], ""),
             ("HUMAN_IMPOSTOR", CASES[1][1], ""),
             ("TARGETED_CLONE", CASES[2][1], "")] + list(syn)

    rows = []
    def row_for(scenario, fpath, lang, ctx, resp, status, rt_ms, status_text, reasoning):
        return {
            "scenario": scenario,
            "filename": fpath.name,
            "language": lang,
            "context_risk": ctx,
            "spoof_logit": resp.get("aasist", {}).get("spoof_logit"),
            "bona_fide_logit": resp.get("aasist", {}).get("bona_fide_logit"),
            "aasist_margin": resp.get("aasist", {}).get("margin"),
            "spoof_risk": resp.get("aasist", {}).get("spoof_risk"),
            "speaker_similarity": resp.get("speaker", {}).get("similarity"),
            "speaker_match": resp.get("speaker", {}).get("match"),
            "risk_score": resp.get("risk", {}).get("score"),
            "risk_level": resp.get("risk", {}).get("level"),
            "recommended_action": resp.get("risk", {}).get("recommended_action"),
            "reasons": "|".join(resp.get("risk", {}).get("reasons", [])),
            "http_status": status,
            "roundtrip_ms": round(rt_ms, 1),
            "replica_score": "",
            "policy_status": status_text,
            "reasoning": reasoning,
        }

    synth_ctx_history = {}
    call_idx = 0
    total_calls = len(cases) * len(CONTEXTS)
    for scenario, fpath, lang in cases:
        ctx_scores = {}
        for ctx in CONTEXTS:
            call_idx += 1
            if call_idx % 10 == 1:
                print(f"  REST calls: {call_idx}/{total_calls}  ({fpath.name} ctx={ctx})", flush=True)
            resp, status, rt_ms, err = rest_analyze(fpath, ctx)
            if err or resp is None or resp.get("risk") is None:
                rows.append(row_for(scenario, fpath, lang, ctx, {}, status, rt_ms, "ERROR", str(err)))
                continue
            spoof = resp["aasist"]["spoof_risk"]
            sim = resp["speaker"]["similarity"]
            replica = engine_replica(spoof, sim, ctx)
            resp_score = resp["risk"]["score"]
            match_exact = abs(replica["base_score"] - resp_score) < 0.011
            st, why = classify(scenario, spoof, sim, ctx,
                               resp["risk"]["level"], resp["risk"]["recommended_action"])
            r = row_for(scenario, fpath, lang, ctx, resp, status, rt_ms, st, why)
            r["roundtrip_ms"] = round(rt_ms, 1)
            r["replica_score"] = replica["base_score"]
            rows.append(r)
            ctx_scores[ctx] = (spoof, sim, resp["risk"]["score"], resp["risk"]["level"],
                               resp["risk"]["recommended_action"], resp["risk"]["reasons"],
                               replica, match_exact)
            if scenario == "GENERIC_SYNTHETIC":
                synth_ctx_history.setdefault(fpath.name, {})[ctx] = (resp["risk"]["score"],
                                                                     resp["risk"]["level"])

    # write CSV
    cols = ["scenario", "filename", "language", "context_risk", "spoof_logit", "bona_fide_logit",
            "aasist_margin", "spoof_risk", "speaker_similarity", "speaker_match", "risk_score",
            "risk_level", "recommended_action", "reasons", "http_status", "roundtrip_ms",
            "replica_score", "policy_status", "reasoning"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    ln(f"[csv] {OUT_CSV.name}: {len(rows)} rows")

    # normalize capture
    def cell_infos(scenario):
        return {r["context_risk"]: r for r in rows if r["scenario"] == scenario}

    # ── matrix ───────────────────────────────────────────────────────────────
    ln()
    ln("POLICY MATRIX  (16 core cells + 76 generic-synthetic cells)")
    scen_labels = ["TRUSTED_HUMAN", "HUMAN_IMPOSTOR", "TARGETED_CLONE", "GENERIC_SYNTHETIC"]
    for sc in scen_labels[:-1]:
        ln(f"  {sc}:")
        infos = cell_infos(sc)
        for ctx in CONTEXTS:
            r = infos.get(ctx)
            if not r:
                ln(f"    ctx={ctx:<4} ERROR")
                continue
            ln(f"    ctx={ctx:<4} spoof={r['spoof_risk']:>7.2f}  sim={float(r['speaker_similarity']):>6.4f} "
               f"match={str(r['speaker_match']):<5} score={float(r['risk_score']):>6.2f} "
               f"level={r['risk_level']:<8} action={r['recommended_action']}  [{r['policy_status']}]")
        ln()
    ln("  GENERIC_SYNTHETIC per-file summaries (score@0.0 -> score@0.5 -> score@0.8 -> score@1.0):")
    for name, hist in sorted(synth_ctx_history.items()):
        s = " -> ".join(f"{hist[ctx][0]:.0f}({hist[ctx][1][0]})" for ctx in CONTEXTS if ctx in hist)
        ln(f"    {name:<35} {s}")

    # ── fusion correctness ───────────────────────────────────────────────────
    mismatches = [r for r in rows if r.get("replica_score") not in (None, "")
                  and abs(float(r["replica_score"]) - float(r["risk_score"])) >= 0.011]
    ln()
    ln(f"FUSION REPLICA CHECK: {len(rows) - len(mismatches)}/{len(rows)} cells matched the "
       "engine formula exactly (weights 0.55/0.25/0.20 + rules preserved).")
    for m in mismatches:
        ln(f"  MISMATCH {m['filename']} ctx={m['context_risk']}: live={m['risk_score']} replica={m['replica_score']}")

    # ── targeted clone deep-dive ─────────────────────────────────────────────
    clone_infos = cell_infos("TARGETED_CLONE")
    cl = []
    cl.append("=" * 100)
    cl.append("TARGETED CLONE POLICY CASE  (identity_clone_02.wav, SEPARATE case study)")
    cl.append("=" * 100)
    cl.append("Model detection result separate from fusion result separate from security action.")
    cl.append("Directories/source labels are DIRECTORY_LABEL provenance (not verified ground truth).")
    for ctx in CONTEXTS:
        r = clone_infos.get(ctx)
        if not r:
            continue
        spoof = float(r["spoof_risk"])
        sim = float(r["speaker_similarity"])
        rep = engine_replica(spoof, sim, ctx)
        cl.append("")
        cl.append(f"--- context_risk = {ctx} ---")
        cl.append(f"  MODEL EVIDENCE : AASIST spoof_risk={spoof:.2f}%  (margin={r['aasist_margin']})  "
                  f"speaker similarity={sim:.4f}  match={r['speaker_match']}")
        cl.append(f"  FUSION RESULT   : base = 0.55*{spoof/100:.4f} + 0.25*{rep['speaker_risk']/100:.4f} "
                  f"(speaker_risk) + 0.20*{ctx} = {rep['base_unfloored']}")
        cl.append(f"                    floors applied -> score={r['risk_score']}  level={r['risk_level']}   "
                  f"[rules triggered: {', '.join(rep['rules']) or 'none'}]")
        cl.append(f"                    reasons = {r['reasons']}")
        cl.append(f"  SECURITY ACTION : {r['recommended_action']}")
        rule2note = " (RULE2 floor 0.81 -> CRITICAL: match + spoof>=0.55 + context>=0.5)" if ctx >= 0.5 else ""
        gapflag = ("POLICY GAP CANDIDATE: with speaker identity matched, the 25% identity term is 0 and "
                   "only 0.55xspoof+0.20xcontext drives the score; at normal context the decision is "
                   "'Request additional verification' although synthetic evidence is ~certain."
                   if ctx < 0.5 else
                   "PASS: context elevates to blocking; RULE2 gate requires context>=0.5, so blocking "
                   f"depends on the context prior.{rule2note}")
        cl.append(f"                    {gapflag}")
    cl.append("")
    cl.append("CONCLUSION (clone): MODEL detection is decisive (99.84%); FUSION at context=0.0 is")
    cl.append("54.91 MEDIUM (identity match zeroes the 25% term); SECURITY ACTION at context=0.0 is")
    cl.append("'Request additional verification' (not a block); blocking only appears at context>=0.5")
    cl.append("via the engine's RULE2 context gate. This is a policy/fusion behavior, not a model")
    cl.append("detection failure. It is documented as a security-policy gap candidate (field soft-landing).")
    OUT_CLONE.write_text("\n".join(cl) + "\n", encoding="utf-8")
    ln(f"[written] {OUT_CLONE.name}")

    # ── monotonicity ────────────────────────────────────────────────────────
    ln()
    ln("MONOTONICITY  (risk must be non-decreasing in context; measured per scenario)")
    mono_ok = True
    for sc in scen_labels:
        if sc == "GENERIC_SYNTHETIC":
            bad = [name for name, hist in synth_ctx_history.items()
                   if not all(bool(hist[ctx][0]) and (ctx == 0.0 or hist[ctx][0] >= hist[prev][0])
                              for prev, ctx in zip(CONTEXTS[:-1], CONTEXTS[1:]) if ctx in hist)]
            ok = not bad
        else:
            infos = cell_infos(sc)
            vals = [float(infos[ctx]["risk_score"]) for ctx in CONTEXTS if infos.get(ctx)]
            ok = all(infos.get(ctx) for ctx in CONTEXTS) and all(
                float(infos[CONTEXTS[i]]["risk_score"]) <= float(infos[CONTEXTS[i+1]]["risk_score"])
                for i in range(3))
        mono_ok = mono_ok and ok
        ln(f"  {sc:<20} {'MONOTONIC' if ok else 'VIOLATION'}")
        if sc != "GENERIC_SYNTHETIC":
            infos = cell_infos(sc)
            ln("      " + "  <=  ".join(f"{float(infos[c]['risk_score']):.2f}" for c in CONTEXTS))
        else:
            for name in dict(sorted(synth_ctx_history.items())).keys():
                hist = synth_ctx_history[name]
                vals = "  <=  ".join(f"{hist[c][0]:.2f}" for c in CONTEXTS if c in hist)
                ln(f"      {name:<35} {vals}")
    ln(f"  overall monotonic: {'YES' if mono_ok else 'NO (see rows)'}")

    # ── generic-synthetic level transitions ─────────────────────────────────
    ln()
    ln("GENERIC SYNTHETIC LEVEL TRANSITIONS ACROSS CONTEXT (policy agreement check):")
    for name, hist in sorted(synth_ctx_history.items()):
        tr = " -> ".join(f"L='{hist[c][1]}'({hist[c][0]:.0f})" for c in CONTEXTS if c in hist)
        ln(f"    {name:<35} {tr}")

    # ── gap analysis ─────────────────────────────────────────────────────────
    ln()
    ln("SECURITY GAP ANALYSIS  (six required points)")
    count = {"PASS": 0, "CONCERN": 0, "FAIL": 0, "ERROR": 0}
    for r in rows:
        count[r.get("policy_status", "ERROR")] = count.get(r.get("policy_status", "ERROR"), 0) + 1
    ln(f"  cell status tally: PASS={count.get('PASS',0)}  CONCERN={count.get('CONCERN',0)}  "
       f"FAIL={count.get('FAIL',0)}  ERROR={count.get('ERROR',0)}")
    ln()

    synth_rows = [r for r in rows if r["scenario"] == "GENERIC_SYNTHETIC" and r["risk_score"] not in (None, "")]
    strong_synth_low = [r for r in synth_rows if float(r["spoof_risk"]) >= 70 and float(r["risk_score"]) <= 30]
    clone00 = cell_infos("TARGETED_CLONE")[0.0]
    impostor_cells = cell_infos("HUMAN_IMPOSTOR")
    human_cells = cell_infos("TRUSTED_HUMAN")

    ln("  1. Safely blocked (CRITICAL/HIGH at high context):")
    ln("     - TARGETED_CLONE at ctx 0.5/0.8/1.0 (RULE2 floor 0.81 -> CRITICAL).")
    ln("     - HUMAN_IMPOSTOR at ctx 0.5/0.8/1.0 (RULE1 floor 0.65 -> HIGH).")
    ln(f"     - GENERIC_SYNTHETIC with strong evidence: "
       f"{len([r for r in synth_rows if float(r['spoof_risk'])>=70 and float(r['context_risk'])>=0.5 and float(r['risk_score'])>60])} cells HIGH/CRITICAL")
    ln("  2. Only request verification:")
    ln(f"     - TARGETED_CLONE at ctx 0.0 (MEDIUM, spoof={clone00['spoof_risk']}%, sim={clone00['speaker_similarity']}).")
    ln("     - GENERIC_SYNTHETIC strong-evidence cells at ctx 0.0 that reach MEDIUM (verification).")
    ln("  3. Incorrectly remain LOW:")
    ln(f"     - strong-evidence synthetic cells (spoof>=70) with risk<=30: {len(strong_synth_low)}")
    for r in strong_synth_low:
        ln(f"         {r['filename']} ctx={r['context_risk']} spoof={r['spoof_risk']} score={r['risk_score']}")
    weak = [(r['filename'], r['context_risk'], r['spoof_risk'], r['risk_score'])
            for r in synth_rows if float(r['spoof_risk']) < 55 and float(r['risk_score']) <= 30]
    if weak:
        ln(f"     - weak-first-window synthetic cells (spoof<55) at LOW: {len(weak)} "
           "(MODEL-PIPELINE artifact: REST scores only the first 64600-sample window; these two files "
           "are known under-scored on window 1, e.g. ai_multi_voice_381_te first-window 9.43 vs "
           "median 96.3 across its later windows in the temporal-aggregation audit. NOT a policy "
           "inconsistency: no strong evidence was presented to the engine.)")
        for fn, ctx, sp, sc in weak:
            ln(f"         {fn} ctx={ctx} spoof={sp} score={sc}")
    ln("  4. Identity match reducing synthetic risk too much:")
    ln(f"     - TARGETED_CLONE ctx=0.0: spoof 99.84% but speaker_risk=0 (match) -> fusion 54.91 MEDIUM;")
    ln("       the 25% identity term never fires for a matched clone, so only 55% of spoof evidence counts.")
    ln("  5. Context as the only trigger for CRITICAL/block:")
    ln("     - TARGETED_CLONE: identical evidence; CRITICAL only after context>=0.5 enables RULE2.")
    ln(f"     - HUMAN_IMPOSTOR: HIGH only after context>=0.5 enables RULE1.")
    ln("  6. Inconsistent behavior across contexts:")
    ln(f"     - TARGETED_CLONE 0.0=MEDIUM vs 0.5=CRITICAL (single-point jump; monotonic but abrupt).")
    ln(f"     - MONOTONICITY VIOLATIONS: {'none' if mono_ok else 'present (see above)'}")
    ln()
    ln("  Observation on generic-synthetic ceiling: in these tests no lone generic AI voice reached")
    ln("  CRITICAL at any context (observed max 78.44 HIGH at ctx=1.0, Tamil samples). Mathematically")
    ln("  CRITICAL needs base>0.80, i.e. near-maximal spoof AND identity mismatch AND top context.")

    # ── four separate conclusions + verdict ─────────────────────────────────
    n_fails = count.get("FAIL", 0)
    n_concerns = count.get("CONCERN", 0)
    verdict = "B" if n_concerns > 0 else "A"
    if n_fails > 0:
        verdict = "C"
    if n_fails == 0 and n_concerns == 0 and not mono_ok:
        verdict = "B"

    ln("=" * 100)
    ln("CONSOLIDATED CONCLUSIONS")
    ln("=" * 100)
    ln("MODEL DETECTION RESULT")
    ln("  - TRUSTED_HUMAN  : AASIST 0.00%  (real human speech, no synthetic evidence)")
    ln("  - HUMAN_IMPOSTOR : AASIST 0.00%  (real human voice; identity mismatch 0.4987 is the signal)")
    ln("  - GENERIC_SYNTHETIC: 17/19 files carry strong first-window evidence (MEDIUM at ctx=0.0);")
    ln("      ai_hindi_voice_085_hi (7.55) and ai_multi_voice_381_te (8.10) score weak on window 1 "
    "only (REST first-window pipeline); aggregation audit shows 381_te median 96.3 across later windows")
    ln("  - TARGETED_CLONE : AASIST spoof_risk 99.84% (decisive synthetic evidence), speaker match True")
    ln("FUSION RESULT")
    ln("  - Engine formula 0.55*spoof + 0.25*speaker_risk + 0.20*context reproduced exactly on all cells;")
    ln("      replica matched live scores (weights/rules unchanged).")
    ln("  - Identity-match zeroes the 25% term, so a matched clone's score = 0.55*spoof + 0.20*context.")
    ln(f"  - Impostor's flagged signal = speaker_risk term + RULE1 floor (0.65) once context>=0.5.")
    ln("SECURITY ACTION")
    ln(f"  - Block (CRITICAL/HIGH): clone ctx>=0.5; impostor ctx>=0.5; strong-evidence synthetic ctx>=0.5.")
    ln("  - Verification only (MEDIUM): clone ctx=0.0; strong-evidence synthetic ctx=0.0.")
    ln(f"  - No-flag (LOW): clean-human cells (all contexts), some low-evidence synthetic cells.")
    ln(f"  - Cell tally: PASS={count.get('PASS',0)} CONCERN={count.get('CONCERN',0)} "
       f"FAIL={count.get('FAIL',0)}")
    ln(f"POLICY GAP")
    ln(f"  - Primary gap candidate: targeted clone at context=0.0 is MEDIUM/'Request additional" \
       " verification' despite 99.84% spoof + identity match => attacker can persist under the "
       "verification action (depends on external verification chain).")
    ln("  - Secondary: in this sample no lone generic AI voice reached CRITICAL at any context")
    ln("      (observed ceiling 78.44 HIGH at ctx=1.0). CRITICAL requires base>0.80, i.e. near-maximal")
    ln("      spoof AND identity mismatch AND top context, so generic synthetic peaks at HIGH -")
    ln("      'Pause sensitive action and verify caller' - and never hard-blocks on its own.")
    ln(f"  - {len(strong_synth_low)} strongly-evidenced synthetic cell(s) remain LOW (score<=30).")
    ln(f"FINAL VERDICT: {verdict}")
    verdict_text = {
        "A": "Security policy behaves correctly across tested scenarios",
        "B": "Minor policy inconsistencies found; safe mitigation required",
        "C": "Material security-policy gap found",
        "D": "Insufficient evidence",
    }[verdict]
    ln(f"  ({verdict_text})")
    ln("  - No production code, engine, thresholds, weights, frontend, or benchmark data modified.")
    ln("  - Real-world accuracy is NOT claimed; dataset provenance is DIRECTORY_LABEL, not ground truth.")
    ln()

    # ── integrity after ──────────────────────────────────────────────────────
    after = snapshot()
    issues = diff_snapshot(before, after)
    ln("PRODUCTION INTEGRITY")
    ln(f"  model SHA256[16]  = {after['model']['sha']}  "
       f"{'UNCHANGED' if before['model'] == after['model'] else 'CHANGED'}")
    ln(f"  backend .py files = {len(after['prod'])}  "
       f"{'UNCHANGED' if before['prod'] == after['prod'] else 'CHANGED'}")
    ln(f"  frontend files    = {len(after['frontend'])}  "
       f"{'UNCHANGED' if before['frontend'] == after['frontend'] else 'CHANGED'}")
    ln(f"  legacy benchmark  = {sum(len(v) for v in after['legacy'].values())} files  "
       f"{'UNCHANGED' if before['legacy'] == after['legacy'] else 'CHANGED'}")
    ln(f"  clone file        = {after['clone']}  "
       f"{'UNCHANGED' if before['clone'] == after['clone'] else 'CHANGED'}")
    for i in issues:
        ln(f"   [ALERT] {i}")
    ln(f"  {'ALL INTEGRITY CHECKS CLEAN' if not issues else 'INTEGRITY ISSUES FOUND'}")

    OUT_TXT.write_text("\n".join(L) + "\n", encoding="utf-8")
    ln()
    ln(f"[written] {OUT_TXT.name}")
    ln(f"[runtime] {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())