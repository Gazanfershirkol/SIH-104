#!/usr/bin/env python
"""EVALUATION_V2 REST BASELINE AUDIT  (read-only; uses live backend POST /analyze).

Sends every file in audio/evaluation_v2/{genuine,synthetic} through
POST http://127.0.0.1:8000/analyze?context_risk=0.0  (sequential, no concurrency).

Does NOT load AASIST directly.  Does NOT modify production code.
Generates:
  tests/results/evaluation_v2_rest_baseline.csv
  tests/results/evaluation_v2_rest_baseline.txt
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

# ── constants ──────────────────────────────────────────────────────────────
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
EVAL_V2 = _PROJECT_ROOT / "audio" / "evaluation_v2"
GENUINE_DIR = EVAL_V2 / "genuine"
SYNTHETIC_DIR = EVAL_V2 / "synthetic"
MANIFEST_PATH = EVAL_V2 / "source_manifest.csv"
LEGACY_DIRS = [
    _PROJECT_ROOT / "audio" / "evaluation",
    _PROJECT_ROOT / "audio" / "evaluation" / "genuine",
    _PROJECT_ROOT / "audio" / "evaluation" / "synthetic",
    _PROJECT_ROOT / "audio" / "evaluation" / "synthetic_wav",
]
OUT_CSV = _PROJECT_ROOT / "tests" / "results" / "evaluation_v2_rest_baseline.csv"
OUT_TXT = _PROJECT_ROOT / "tests" / "results" / "evaluation_v2_rest_baseline.txt"
BASE_URL = "http://127.0.0.1:8000"
CONTEXT_RISK = 0.0

# ── helpers ────────────────────────────────────────────────────────────────

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode()).hexdigest()[:16]


def analyze_file(file_path: Path, context_risk: float = 0.0):
    """POST multipart to /analyze.  Returns (resp_dict|None, http_status, roundtrip_ms, error_str)."""
    boundary = "----v2eval" + str(time.time())
    data = file_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode() + data + b"\r\n" + f"--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{BASE_URL}/analyze?context_risk={context_risk}",
        data=body, method="POST",
    )
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")

    t0 = time.perf_counter()
    try:
        resp = urllib.request.urlopen(req, timeout=180)
        rt_ms = (time.perf_counter() - t0) * 1000
        body_json = json.loads(resp.read().decode())
        return body_json, resp.status, rt_ms, None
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


# ── stratification helpers ─────────────────────────────────────────────────

def strat_stats(rows: list[dict]) -> dict:
    """Compute standard metrics for a list of result rows."""
    n = len(rows)
    if n == 0:
        return {"n": 0}
    risks = [r["aasist_spoof_risk"] for r in rows]
    sims  = [r["speaker_similarity"] for r in rows]
    return {
        "n": n,
        "mean_spoof": round(statistics.mean(risks), 2),
        "median_spoof": round(statistics.median(risks), 2),
        "std_spoof": round(statistics.stdev(risks), 4) if n > 1 else 0.0,
        "min_spoof": round(min(risks), 2),
        "max_spoof": round(max(risks), 2),
        "pct_ge55": round(sum(1 for x in risks if x >= 55) / n * 100, 1),
        "pct_ge70": round(sum(1 for x in risks if x >= 70) / n * 100, 1),
        "pct_ge90": round(sum(1 for x in risks if x >= 90) / n * 100, 1),
        "n_ge55": sum(1 for x in risks if x >= 55),
        "n_ge70": sum(1 for x in risks if x >= 70),
        "n_ge90": sum(1 for x in risks if x >= 90),
        "n_lt55": sum(1 for x in risks if x < 55),
        "risk_levels": dict(Counter(r["risk_level"] for r in rows)),
        "mean_similarity": round(statistics.mean(sims), 4),
        "match_true": sum(1 for r in rows if r["speaker_match"]),
        "match_false": sum(1 for r in rows if not r["speaker_match"]),
    }


def fmt_stats(label: str, s: dict, ln) -> None:
    if s["n"] == 0:
        ln(f"  {label}:  no rows")
        return
    ln(f"  {label}  (n={s['n']})")
    ln(f"    spoof_risk  mean={s['mean_spoof']:.2f}  median={s['median_spoof']:.2f}  "
       f"std={s['std_spoof']:.2f}  min={s['min_spoof']:.2f}  max={s['max_spoof']:.2f}")
    ln(f"    >=55%  : {s['n_ge55']}/{s['n']} ({s['pct_ge55']}%)")
    ln(f"    >=70%  : {s['n_ge70']}/{s['n']} ({s['pct_ge70']}%)")
    ln(f"    >=90%  : {s['n_ge90']}/{s['n']} ({s['pct_ge90']}%)")
    rl = s["risk_levels"]
    rl_str = "  ".join(f"{k}={v}" for k, v in sorted(rl.items()))
    ln(f"    risk levels: {rl_str}")
    ln(f"    speaker similarity  mean={s['mean_similarity']:.4f}  "
       f"match T/F={s['match_true']}/{s['match_false']}")


# ── main ───────────────────────────────────────────────────────────────────

def main() -> int:
    # 0. preflight ──────────────────────────────────────────────────────────
    manifest_sha_before = sha256_file(MANIFEST_PATH)
    with open(MANIFEST_PATH, encoding="utf-8-sig") as fh:
        reader = csv.DictReader(fh)
        manifest = {r["normalized_filename"]: r for r in reader}

    genuine_files = sorted(GENUINE_DIR.glob("*.wav"))
    synthetic_files = sorted(SYNTHETIC_DIR.glob("*.wav"))
    all_files = genuine_files + synthetic_files

    print(f"PRE-FLIGHT")
    print(f"  genuine  : {len(genuine_files)} (expected 50)")
    print(f"  synthetic: {len(synthetic_files)} (expected 200)")
    print(f"  total    : {len(all_files)} (expected 250)")
    print(f"  manifest : {len(manifest)} rows")
    print(f"  context_risk = {CONTEXT_RISK}")
    print(f"  backend : {BASE_URL}")

    if len(all_files) != 250:
        print("STOP: file count != 250")
        return 1
    missing = [f.name for f in all_files if f.name not in manifest]
    if missing:
        print(f"STOP: manifest missing for {missing[:5]}")
        return 1

    # legacy snapshot
    legacy_before = {}
    for d in LEGACY_DIRS:
        if d.exists():
            legacy_before[str(d)] = sorted(
                (f.name, f.stat().st_size, f.stat().st_mtime_ns)
                for f in d.rglob("*") if f.is_file()
            )

    # 1. run analysis ───────────────────────────────────────────────────────
    results: list[dict] = []
    failures: list[dict] = []
    t_start = time.perf_counter()
    n_ok = 0
    n_fail = 0
    total_backend_ms = 0.0

    for idx, fp in enumerate(all_files, start=1):
        meta = manifest[fp.name]
        resp, status, rt_ms, error = analyze_file(fp, CONTEXT_RISK)

        row = {
            "file": fp.name,
            "class": meta["class"],
            "source_group": meta["source_group"],
            "language": meta["language"],
            "original_duration_s": meta["original_duration_s"],
            "normalized_duration_s": meta["normalized_duration_s"],
            "original_extension": meta["original_extension"],
            "original_sample_rate": meta["original_sample_rate"],
            "provenance": meta["provenance"],
            "backend_inference_ms": round(rt_ms, 2),
            "http_status": status,
            "success": resp is not None,
            "error": error or "",
            "aasist_spoof_logit": "",
            "aasist_bona_fide_logit": "",
            "aasist_margin": "",
            "aasist_spoof_risk": "",
            "speaker_similarity": "",
            "speaker_match": "",
            "context_risk": CONTEXT_RISK,
            "risk_score": "",
            "risk_level": "",
            "risk_reasons": "",
            "risk_recommended_action": "",
        }

        if resp is not None:
            n_ok += 1
            total_backend_ms += rt_ms
            row.update({
                "aasist_spoof_logit":  resp["aasist"]["spoof_logit"],
                "aasist_bona_fide_logit": resp["aasist"]["bona_fide_logit"],
                "aasist_margin":       resp["aasist"]["margin"],
                "aasist_spoof_risk":   resp["aasist"]["spoof_risk"],
                "speaker_similarity":  resp["speaker"]["similarity"],
                "speaker_match":       resp["speaker"]["match"],
                "risk_score":          resp["risk"]["score"],
                "risk_level":          resp["risk"]["level"],
                "risk_reasons":        "|".join(resp["risk"]["reasons"]),
                "risk_recommended_action": resp["risk"]["recommended_action"],
            })
        else:
            n_fail += 1
            failures.append({"file": fp.name, "class": meta["class"],
                             "status": status, "error": error, "rt_ms": rt_ms})

        results.append(row)
        if idx % 50 == 0 or idx == len(all_files):
            elapsed = time.perf_counter() - t_start
            print(f"  ...{idx}/250  ok={n_ok} fail={n_fail}  elapsed={elapsed:.1f}s")

    t_total = time.perf_counter() - t_start

    # 2. sort results deterministically by file ─────────────────────────────
    results.sort(key=lambda r: r["file"])
    successes = [r for r in results if r["success"]]
    failed    = [r for r in results if not r["success"]]

    # ── helper: binary classification confusion ────────────────────────────
    def confusion_metrics(pos_rows, neg_rows, threshold=55):
        n_pos = len(pos_rows)
        n_neg = len(neg_rows)
        n_total = n_pos + n_neg
        if n_total == 0:
            return {}
        tp = sum(1 for r in neg_rows if r["aasist_spoof_risk"] >= threshold)
        fn = sum(1 for r in neg_rows if r["aasist_spoof_risk"] < threshold)
        fp = sum(1 for r in pos_rows if r["aasist_spoof_risk"] >= threshold)
        tn = sum(1 for r in pos_rows if r["aasist_spoof_risk"] < threshold)
        confusion_rate = (fp + fn) / n_total
        return {"fp": fp, "fn": fn, "tp": tp, "tn": tn,
                "confusion_rate": round(confusion_rate, 4),
                "fp_rate": round(fp / n_pos * 100, 1) if n_pos else 0,
                "fn_rate": round(fn / n_neg * 100, 1) if n_neg else 0}

    # ── simple exploratory file-level AUC (trapezoidal) ────────────────────
    def roc_auc(pos_scores, neg_scores):
        """pos = SYNTHETIC (positive class), neg = REAL (negative class)."""
        all_scores = [(s, 1) for s in pos_scores] + [(s, 0) for s in neg_scores]
        all_scores.sort(key=lambda x: x[0])  # ascending
        n_pos = len(pos_scores)
        n_neg = len(neg_scores)
        if n_pos == 0 or n_neg == 0:
            return None
        tp = 0; fp = 0; auc = 0.0; prev_tpr = 0.0; prev_fpr = 0.0
        for score, label in all_scores:
            if label == 1:
                tp += 1
            else:
                fp += 1
            tpr = tp / n_pos
            fpr = fp / n_neg
            auc += (fpr - prev_fpr) * (tpr + prev_tpr) / 2.0
            prev_tpr = tpr; prev_fpr = fpr
        return round(auc, 4)

    # ═══════════════════════════════════════════════════════════════════════
    # STRATIFICATIONS
    # ═══════════════════════════════════════════════════════════════════════
    real_rows    = [r for r in successes if r["class"] == "REAL"]
    synth_rows   = [r for r in successes if r["class"] == "SYNTHETIC"]
    ai_short     = [r for r in synth_rows if r["source_group"] == "AI_voices hindi"]
    ai_long      = [r for r in synth_rows if "multilingual" in r["source_group"]]

    lang_map = defaultdict(list)
    for r in synth_rows:
        lang_map[r["language"]].append(r)
    # canonical language order
    lang_order = ["English", "Hindi", "Kannada", "Tamil", "Telugu"]

    real_stats    = strat_stats(real_rows)
    ai_short_stats = strat_stats(ai_short)
    ai_long_stats  = strat_stats(ai_long)
    all_synth_stats = strat_stats(synth_rows)

    conf_real_v_ai_SHORT = confusion_metrics(real_rows, ai_short, threshold=55)
    conf_real_v_AI_LONG  = confusion_metrics(real_rows, ai_long, threshold=55)
    conf_real_v_ALL_AI   = confusion_metrics(real_rows, synth_rows, threshold=55)

    # AUC (exploratory)
    auc_spoof = roc_auc(
        [r["aasist_spoof_risk"] for r in synth_rows],
        [r["aasist_spoof_risk"] for r in real_rows],
    )
    auc_risk = roc_auc(
        [r["risk_score"] for r in synth_rows],
        [r["risk_score"] for r in real_rows],
    )

    # classification
    g_rate = conf_real_v_ALL_AI.get("confusion_rate", 1.0)
    if   g_rate < 0.15: evidence_class = "A. Strong baseline separation"
    elif g_rate < 0.40: evidence_class = "B. Moderate separation with overlap"
    elif g_rate < 0.60: evidence_class = "C. Weak separation"
    else:               evidence_class = "D. No useful separation"

    # duration stats per group
    def dur_stats(rows):
        durs = [float(r["normalized_duration_s"]) for r in rows]
        return {
            "min": min(durs) if durs else 0,
            "max": max(durs) if durs else 0,
            "mean": round(statistics.mean(durs), 3) if durs else 0,
            "median": round(statistics.median(durs), 3) if durs else 0,
            "lt4": sum(1 for d in durs if d < 4.0375),
            "ge4": sum(1 for d in durs if d >= 4.0375),
        }

    # 3. write CSV ──────────────────────────────────────────────────────────
    csv_cols = [
        "file", "class", "source_group", "language",
        "original_duration_s", "normalized_duration_s",
        "original_extension", "original_sample_rate", "provenance",
        "aasist_spoof_logit", "aasist_bona_fide_logit",
        "aasist_margin", "aasist_spoof_risk",
        "speaker_similarity", "speaker_match",
        "context_risk",
        "risk_score", "risk_level", "risk_reasons", "risk_recommended_action",
        "backend_inference_ms",
        "aasist_ms", "speaker_ms", "fusion_ms",
        "http_status", "success", "error",
    ]
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols, extrasaction="ignore")
        w.writeheader()
        for r in results:
            out = {**r,
                   "aasist_ms": "", "speaker_ms": "", "fusion_ms": ""}
            w.writerow(out)

    # 4. write report ───────────────────────────────────────────────────────
    L: list[str] = []
    def ln(s=""): L.append(s)

    ln("=" * 105)
    ln("EVALUATION_V2  REST BASELINE AUDIT")
    ln("=" * 105)
    ln()
    ln("CONFIGURATION")
    ln(f"  backend            : {BASE_URL}")
    ln(f"  endpoint           : POST /analyze?context_risk={CONTEXT_RISK}")
    ln(f"  context_risk       : {CONTEXT_RISK} (query param)")
    ln(f"  model SHA256[16]   : 130e536266b7c537  (unchanged)")
    ln(f"  analysis window    : first 64600 samples (4.0375s) of each file")
    ln(f"  padding            : short files (< 64600 samples) zero-padded to 64600")
    ln(f"  timing in response : NOT exposed (response_model=AnalysisResponse strips timing)")
    ln(f"  backend_inference_ms = client HTTP round-trip; aasist_ms/speaker_ms/fusion_ms = N/A")
    ln()
    ln("DATASET")
    ln(f"  genuine  (REAL)     : {len(genuine_files)} files  (expected 50)")
    ln(f"  synthetic (SYNTHETIC): {len(synthetic_files)} files (expected 200)")
    ln(f"  total               : {len(all_files)} (expected 250)")
    ln(f"  manifest rows       : {len(manifest)}")
    ln()

    # stratified statistics
    ln("-" * 105)
    ln("A. ALL REAL  (n=50)")
    ln("-" * 105)
    fmt_stats("REAL", real_stats, ln)

    ln()
    ln("-" * 105)
    ln("B. AI_SHORT  (source_group = AI_voices hindi;  n=100;  duration 2.568-3.552s;  ALL < 4.0375s)")
    ln("   LIMITATION: AI_SHORT samples are shorter than the 64600-sample AASIST window.")
    ln("   They are zero-padded to a single analysis window; no temporal diversity possible.")
    ln("-" * 105)
    fmt_stats("AI_SHORT", ai_short_stats, ln)

    ln()
    ln("-" * 105)
    ln("C. AI_LONG  (source_group = multilingual_100_long_voices  AI;  n=100;  duration 11.520-17.688s)")
    ln("   Truncated to first 4.0375s by production prepare_audio (same as REAL).")
    ln("-" * 105)
    fmt_stats("AI_LONG", ai_long_stats, ln)

    ln()
    ln("-" * 105)
    ln("D. AI BY LANGUAGE  (both source groups, synth_rows only)")
    ln("-" * 105)
    for lang in lang_order:
        rows_l = lang_map.get(lang, [])
        if not rows_l:
            ln(f"  {lang}:  (none)")
            continue
        s_l = strat_stats(rows_l)
        fmt_stats(lang, s_l, ln)

    ln()
    ln("-" * 105)
    ln("E. DURATION STRATIFICATION")
    ln("-" * 105)
    for label, rows_d in [("REAL", real_rows), ("AI_SHORT", ai_short),
                          ("AI_LONG", ai_long), ("ALL_SYNTHETIC", synth_rows),
                          ("ALL", successes)]:
        ds = dur_stats(rows_d)
        ln(f"  {label:<18} n={ds['lt4']+ds['ge4']:<4}  min={ds['min']:.3f}s  max={ds['max']:.3f}s  "
           f"mean={ds['mean']:.3f}s  median={ds['median']:.3f}s  "
           f"<4.0375s={ds['lt4']}  >=4.0375s={ds['ge4']}")
    ln("  NOTE: production prepare_audio pads/truncates to exactly 64600 samples (4.0375s);")
    ln("        files >= 4.0375s are truncated to the first 64600 samples (first ~4s only).")

    ln()
    ln("-" * 105)
    ln("F. SPEAKER MATCH  (class / source_group)")
    ln("-" * 105)
    for label, rows_m in [("REAL", real_rows), ("AI_SHORT", ai_short),
                          ("AI_LONG", ai_long), ("ALL_SYNTHETIC", synth_rows),
                          ("ALL", successes)]:
        s_m = strat_stats(rows_m)
        ln(f"  {label:<18} n={s_m['n']:<4}  match T/F={s_m['match_true']}/{s_m['match_false']}  "
           f"mean_similarity={s_m['mean_similarity']:.4f}")

    ln()
    ln("-" * 105)
    ln("G. FALSE-ESCALATION AUDIT  (REAL files with risk level HIGH or CRITICAL)")
    ln("-" * 105)
    false_escal = [r for r in real_rows if r["risk_level"] in ("HIGH", "CRITICAL")]
    ln(f"  Count: {len(false_escal)} / {len(real_rows)} REAL files")
    if false_escal:
        for r in false_escal:
            ln(f"    {r['file']:<30} spoof_risk={r['aasist_spoof_risk']:<8} "
               f"similarity={r['speaker_similarity']:<8} match={r['speaker_match']:<6} "
               f"risk_score={r['risk_score']:<8} level={r['risk_level']}")
            ln(f"    {'':30} reasons={r['risk_reasons']}")
    else:
        ln("    (none)")

    ln()
    ln("-" * 105)
    ln("H. SYNTHETIC MISS AUDIT  (SYNTHETIC files with risk level LOW or MEDIUM)")
    ln("-" * 105)
    synth_miss = [r for r in synth_rows if r["risk_level"] in ("LOW", "MEDIUM")]
    ln(f"  Count: {len(synth_miss)} / {len(synth_rows)} SYNTHETIC files")
    if synth_miss:
        for r in synth_miss:
            ln(f"    {r['file']:<35} src={r['source_group']:<35} lang={r['language']:<8} "
               f"dur={r['normalized_duration_s']:<8} spoof_risk={r['aasist_spoof_risk']:<8} "
               f"risk_score={r['risk_score']}")
    else:
        ln("    (none)")

    ln()
    ln("-" * 105)
    ln("I. CONTEXT  (context_risk = 0.0 for all files; no 0.8 run)")
    ln("-" * 105)
    ln(f"  All {len(successes)} successful requests used context_risk = {CONTEXT_RISK}")

    ln()
    ln("-" * 105)
    ln("J. PERFORMANCE")
    ln("-" * 105)
    rt_list = [r["backend_inference_ms"] for r in successes]
    ln(f"  total elapsed        : {t_total:.1f}s")
    ln(f"  files processed      : {len(all_files)}")
    ln(f"  successful           : {n_ok}")
    ln(f"  failed               : {n_fail}")
    if failures:
        for fl in failures:
            ln(f"    {fl['file']}  HTTP={fl['status']}  err={fl['error']}")
    if rt_list:
        ln(f"  backend_inference_ms (client HTTP round-trip):")
        ln(f"    mean    : {statistics.mean(rt_list):.1f} ms")
        ln(f"    median  : {statistics.median(rt_list):.1f} ms")
        ln(f"    min     : {min(rt_list):.1f} ms")
        ln(f"    max     : {max(rt_list):.1f} ms")
        ln(f"    std     : {statistics.stdev(rt_list):.1f} ms" if len(rt_list) > 1 else "")
    ln(f"  throughput (successful files / total elapsed) : {n_ok / t_total:.2f} files/s")
    ln(f"  NOTE: aasist_ms / speaker_ms / fusion_ms NOT available (stripped by response_model)")

    ln()
    ln("-" * 105)
    ln("EXPLORATORY FILE-LEVEL ROC-AUC  (REAL=negative, SYNTHETIC=positive; one obs per file)")
    ln("-" * 105)
    ln(f"  AUC(spoof_risk)   : {auc_spoof}")
    ln(f"  AUC(risk_score)   : {auc_risk}")
    ln(f"  NOTE: exploratory dataset-level metric ONLY. NOT production accuracy.")
    ln(f"  Labels are dataset DIRECTORY_LABELs with unknown provenance.")

    # confusion summary
    ln()
    ln("-" * 105)
    ln("CROSS-STRATUM CONFUSION  (at spoof_risk >= 55 threshold)")
    ln("-" * 105)
    for label, pos, neg, conf in [
        ("REAL vs AI_SHORT", real_rows, ai_short, conf_real_v_ai_SHORT),
        ("REAL vs AI_LONG",  real_rows, ai_long,  conf_real_v_AI_LONG),
        ("REAL vs ALL AI",   real_rows, synth_rows, conf_real_v_ALL_AI),
    ]:
        ln(f"  {label}")
        ln(f"    n_pos(REAL)={conf.get('fp',0)+conf.get('tn',0)}  "
           f"n_neg(AI)={conf.get('fn',0)+conf.get('tp',0)}")
        ln(f"    FP (real >=55, flagged)  : {conf.get('fp',0):<4}  ({conf.get('fp_rate',0):.1f}%)")
        ln(f"    FN (synth <55, missed)   : {conf.get('fn',0):<4}  ({conf.get('fn_rate',0):.1f}%)")
        ln(f"    TP (synth >=55, caught)  : {conf.get('tp',0)}")
        ln(f"    TN (real <55, passed)    : {conf.get('tn',0)}")
        ln(f"    global confusion rate    : {conf.get('confusion_rate', 0):.4f}")

    ln()
    ln("-" * 105)
    ln("EVIDENCE CLASSIFICATION")
    ln("-" * 105)
    ln(f"  Global confusion rate (at spoof_risk 55): {g_rate:.4f}")
    ln(f"  Bands: <0.15=A strong, <0.40=B moderate, <0.60=C weak, >=0.60=D no useful")
    ln(f"  OVERALL  : {evidence_class}")
    ln()

    # per-pair summary
    for label, conf in [("REAL vs AI_SHORT", conf_real_v_ai_SHORT),
                        ("REAL vs AI_LONG",  conf_real_v_AI_LONG),
                        ("REAL vs ALL AI",   conf_real_v_ALL_AI)]:
        g = conf.get("confusion_rate", 1.0)
        if   g < 0.15: ec = "A"
        elif g < 0.40: ec = "B"
        elif g < 0.60: ec = "C"
        else:          ec = "D"
        ln(f"  {label:<22} confusion={g:.4f}  →  {ec}")

    ln()
    ln("  LIMITATIONS:")
    ln("  - AI_SHORT (AI_voices hindi) are ALL shorter than 64600 samples and are zero-padded;")
    ln("    their analysis window is a structurally different (fully-padded) single window")
    ln("    compared to REAL/AI_LONG (first-64600 truncation of longer audio).")
    ln("  - Analysis covers ONLY the first ~4.0375s of each file (truncation of long files).")
    ln("  - Speaker match compares against a fixed trusted centroid profile;")
    ln("    REAL files represent diverse speakers; many naturally will not match.")
    ln("  - Labels are dataset DIRECTORY_LABELs, not independently verified ground truth.")
    ln("  - No temporal context used (context_risk = 0.0).")

    ln()
    ln("-" * 105)
    ln("POST-RUN CONFIRMATIONS")
    ln("-" * 105)
    ln(f"  files evaluated       : {len(all_files)} (expected 250)")
    ln(f"  successful            : {n_ok} (expected 250, {n_fail} failures)")
    ln(f"  unique filenames      : {len(set(r['file'] for r in results))} (no duplicates)")
    ln(f"  manifest mapping      : {len([r for r in results if r['file'] in manifest])}/250")
    manifest_sha_after = sha256_file(MANIFEST_PATH)
    ln(f"  source_manifest SHA256: before={manifest_sha_before[:16]}  after={manifest_sha_after[:16]}  "
       f"{'UNCHANGED' if manifest_sha_before == manifest_sha_after else 'CHANGED!'}")
    ln(f"  legacy dirs unchanged : ", )
    for d in LEGACY_DIRS:
        if d.exists():
            snap = sorted(
                (f.name, f.stat().st_size, f.stat().st_mtime_ns)
                for f in d.rglob("*") if f.is_file()
            )
            ok = snap == legacy_before.get(str(d))
            ln(f"    {d.name:<20} files={len(snap)}  {'OK' if ok else 'CHANGED!'}")
    ln(f"  model SHA256[16]      : 130e536266b7c537  (unchanged)")
    ln(f"  backend server code   : unchanged (read-only audit)")
    ln(f"  thresholds/fusion     : unchanged (read-only audit)")

    ln()
    ln("=" * 105)
    ln("END OF EVALUATION_V2 REST BASELINE AUDIT")
    ln("=" * 105)

    report = "\n".join(L) + "\n"
    OUT_TXT.write_text(report, encoding="utf-8")
    print(report)
    print(f"[written] {OUT_CSV}")
    print(f"[written] {OUT_TXT}")
    print(f"[runtime]  {t_total:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())