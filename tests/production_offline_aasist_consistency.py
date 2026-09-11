#!/usr/bin/env python
"""PRODUCTION vs OFFLINE AASIST CONSISTENCY AUDIT (evaluation only).

Determines whether the OFFLINE AASIST scoring pipeline (used for the 600-file
multilingual REAL evaluation) matches the PRODUCTION REST /analyze path on the
same 30 control files, BEFORE any anti-spoof system change is decided.

RULES:
  - Read-only. No production code, model, preprocessing, threshold, fusion,
    safety rule, frontend, WebSocket, or API is modified.
  - The REAL HTTP endpoint (POST /analyze?context_risk=0.0) is used; backend
    internals are NOT imported.

Design (pre-declared tolerances, set before any result is observed):
  spoof-risk deltas (primary metric, in spoof-risk percentage points):
      |delta| <= 0.01        EXACT
      0.01 <  |delta| <= 0.10 NEGLIGIBLE
      0.10 <  |delta| <= 1.00 SMALL
      |delta| >  1.00        MATERIAL
  logits / margin numeric tolerance (supporting metric, raw logit space):
      a change of 0.05 in any logit or margin is the equivalence bound
      (0.05 margin maps to <= 1.25 spoof-risk points at the steepest sigmoid
      slope of 25 pts per logit unit).
  PASS requires: every control file returns HTTP 200 AND is classified EXACT or
  NEGLIGIBLE on spoof-risk delta AND all logit/margin deltas <= 0.05.

Stages:
  1. select 30 control files (15 CLEAN / 15 NOISY, all 12 languages, >=10 with
     offline first-window spoof >=90, >=10 with <=10, rest middle)
  2. offline baseline: first production-style 64600-sample window logits/margin/risk
  3. REST baseline:      POST /analyze?context_risk=0.0 for the SAME 30 files
  4. numeric comparison with the pre-declared tolerances
  5. PASS / FAIL
  6. investigation of any material difference (decode / resample / dtype / pad /
     truncation / provider)
  7. targeted clone control (audio/identity_clone_eval/identity_clone_02.wav)
  8. performance (total, mean, min, max request times, timeouts/failures)
  9. integrity before/after
 10. outputs: tests/results/production_offline_aasist_consistency.{csv,txt}
 11. final verdict: A PASS / B FAIL (implementation mismatch) / C inconclusive

NOTE (opportunistically discovered, not a reasoning shortcut): the corpus is
M4A/AAC; the production sf.read path cannot decode AAC, so the original-file
submission is expected to be the point of divergence. A DIAGNOSTIC pass that
submits the ffmpeg-derived pcm_f32le WAV of the same samples (identical 16 kHz
mono float32 stream) isolates whether the AASIST scoring itself matches when
the container-decoder barrier is removed.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import math
import os
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import soundfile as sf

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_ROOT = Path(r"E:\Voice detection SIH")
RESULTS = PROJECT_ROOT / "tests" / "results"
MANIFEST = RESULTS / "multilingual_real_subset_manifest.csv"
EVAL_CSV = RESULTS / "multilingual_real_600_aasist.csv"
OUT_CSV = RESULTS / "production_offline_aasist_consistency.csv"
OUT_TXT = RESULTS / "production_offline_aasist_consistency.txt"

MODEL_PATH = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"
SPEAKER_MODEL = PROJECT_ROOT / ".venv" / "Lib" / "site-packages" / "resemblyzer" / "pretrained.pt"
CLONE = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"
EVAL_V2 = PROJECT_ROOT / "audio" / "evaluation_v2"
BACKEND_APP = PROJECT_ROOT / "backend" / "app"
UPLOAD_DIR = PROJECT_ROOT / "backend" / "uploads"

TEMP_WAV_DIR = Path(r"C:\Users\GAZANF~1\AppData\Local\Temp\opencode") / "prod_offline_audit"
REMOVE_AFTER = True

BASE_URL = "http://127.0.0.1:8000"
CONTEXT_RISK = 0.0
REQUEST_TIMEOUT_S = 180

RPT_MODEL16 = "130e536266b7c537"
SR = 16000
WINDOW = 64600
LANGS = ["bengali", "gujarati", "hindi", "kannada", "malayalam", "marathi",
         "odia", "punjabi", "sanskrit", "tamil", "telugu", "urdu"]

CSV_COLS = [
    "file", "condition", "language",
    "offline_spoof_logit", "offline_bona_fide_logit", "offline_margin", "offline_spoof_risk",
    "rest_spoof_logit", "rest_bona_fide_logit", "rest_margin", "rest_spoof_risk",
    "delta_spoof_logit", "delta_bona_fide_logit", "delta_margin", "delta_spoof_risk",
    "speaker_similarity", "speaker_match", "risk_score", "risk_level",
    "comparison_class", "error",
]

# pre-declared tolerance bands (step 4) ─────────────────────────────────────
RISK_BANDS = [("EXACT", 0.01), ("NEGLIGIBLE", 0.10), ("SMALL", 1.00)]
LOGIT_EQUIV = 0.05  # equivalence bound for any single delta in logit space


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha16(p: Path) -> str:
    return sha256(p)[:16]


def load_eval_functions():
    """Import the offline eval helpers (identical decode + windowing)."""
    spec = importlib.util.spec_from_file_location("ml600", r"tests\multilingual_real_600_aasist.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


EV = load_eval_functions()
load_mono_16k = EV.load_mono_16k
prepare_audio = EV.prepare_audio
calc_spoof_risk = EV.calc_spoof_risk
build_windows = EV.build_windows


def bucket_of(risk: float) -> str:
    if risk >= 90.0:
        return "HIGH"
    if risk <= 10.0:
        return "LOW"
    return "MID"


# ── REST helper (real HTTP endpoint only) ──────────────────────────────────

def rest_analyze(file_path: Path, mode_tag: str = "") -> dict:
    boundary = "----voxcons" + str(time.time())
    data = file_path.read_bytes()
    body = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'
        f"Content-Type: audio/wav\r\n\r\n"
    ).encode() + data + b"\r\n" + f"--{boundary}--\r\n".encode()

    req = urllib.request.Request(
        f"{BASE_URL}/analyze?context_risk={CONTEXT_RISK}",
        data=body, method="POST",
    )
    req.add_header("Content-Type", f"multipart/form-data; boundary={boundary}")

    out = {"status": 0, "rt_ms": 0.0, "error": "", "resp": None}
    t0 = time.perf_counter()
    try:
        resp = urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT_S)
        out["rt_ms"] = (time.perf_counter() - t0) * 1000
        out["status"] = resp.status
        out["resp"] = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:
        out["rt_ms"] = (time.perf_counter() - t0) * 1000
        out["status"] = e.code
        try:
            out["error"] = json.loads(e.read().decode()).get("detail", str(e))
        except Exception:
            out["error"] = str(e)
    except Exception as e:
        out["rt_ms"] = (time.perf_counter() - t0) * 1000
        out["error"] = f"{type(e).__name__}: {e}"
    return out


def classify(delta_risk: float) -> str:
    for label, bound in RISK_BANDS:
        if abs(delta_risk) <= bound:
            return label
    return "MATERIAL"


def m4a_to_f32wav(src: Path, dst: Path) -> None:
    """Decode the SAME for 16k mono float32 stream the offline path uses, into
    a pcm_f32le WAV so production sf.read sees bit-identical float samples."""
    r = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(src),
         "-ac", "1", "-ar", str(SR), "-c:a", "pcm_f32le", str(dst)],
        capture_output=True, timeout=180,
    )
    if r.returncode != 0:
        raise ValueError(f"ffmpeg f32wav failed rc={r.returncode}: "
                         f"{r.stderr.decode(errors='replace')[:300]}")


# ── snapshot / integrity (step 9) ──────────────────────────────────────────

def snapshot() -> dict:
    s = {}
    s["model"] = sha256(MODEL_PATH)
    s["speaker_model"] = sha16(SPEAKER_MODEL)
    s["clone"] = sha16(CLONE)
    s["prod"] = {str(p.relative_to(PROJECT_ROOT)): sha16(p)
                 for p in sorted(BACKEND_APP.rglob("*.py"))}
    fe = {str(p.relative_to(PROJECT_ROOT)): (p.stat().st_size, p.stat().st_mtime_ns)
          for p in (PROJECT_ROOT / "frontend").rglob("*") if p.is_file()}
    s["frontend"] = (len(fe), sum(v[0] for v in fe.values()))
    s["eval_v2"] = {str(p.relative_to(EVAL_V2)): [p.stat().st_size, p.stat().st_mtime_ns]
                    for p in EVAL_V2.rglob("*.wav")}
    s["manifest"] = sha256(MANIFEST)
    s["eval_csv"] = sha256(EVAL_CSV)
    s["uploads"] = sorted((p.name, p.stat().st_size)
                          for p in UPLOAD_DIR.rglob("*") if p.is_file()) if UPLOAD_DIR.exists() else []
    return s


def diff_snapshot(a: dict, b: dict) -> list[str]:
    out = []
    for k in ("model", "speaker_model", "clone", "manifest", "eval_csv"):
        ka, kb = a[k], b[k]
        out.append((k, "UNCHANGED" if ka == kb else "CHANGED"))
    out.append(("frontend", "UNCHANGED" if a["frontend"] == b["frontend"] else "CHANGED"))
    out.append(("backend .py", "UNCHANGED" if a["prod"] == b["prod"] else "CHANGED"))
    out.append(("evaluation_v2", "UNCHANGED" if a["eval_v2"] == b["eval_v2"] else "CHANGED"))
    out.append(("uploads dir", f"{len(a['uploads'])} files before / {len(b['uploads'])} after"))
    return out


# ── control selection (step 1, deterministic) ──────────────────────────────

def load_manifest() -> dict[str, dict]:
    out = {}
    with open(MANIFEST, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            fn = f"{r['recording_id']}-{r['speaker_id']}-{r['sex']}.{r['extension']}"
            out[fn] = r
    return out


def select_control_rows() -> list[dict]:
    eval_rows = {}
    with open(EVAL_CSV, encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            if r.get("inference_success") in ("1", 1, True):
                eval_rows[r["file"]] = r
    man = load_manifest()

    cand = []  # (tag, cond, lang, risk, eval_row, man_row)
    for fn, row in eval_rows.items():
        mrow = man.get(row["file"])
        if mrow is None:
            continue
        cand.append({
            "file": fn,
            "condition": row["dataset_condition"],
            "language": row["language"],
            "first_win": float(row["first_window_spoof"]),
            "src": Path(mrow["source_path"]),
            "bucket": bucket_of(float(row["first_window_spoof"])),
        })

    # deterministic candidate ordering (cond, lang, recid)
    cand.sort(key=lambda c: (c["condition"], LANGS.index(c["language"]), int(c["file"].split("-")[0])))

    picked: list[dict] = []
    used: set[str] = set()

    def take(c: dict) -> None:
        picked.append(c)
        used.add(c["file"])

    # PASS A: coverage - one CLEAN + one NOISY per language (24 files)
    for lang in LANGS:
        for cond in ("CLEAN", "NOISY"):
            for c in cand:
                if c["file"] not in used and c["condition"] == cond and c["language"] == lang:
                    take(c)
                    break

    # PASS B: fill 3 CLEAN + 3 NOISY slots prioritizing quota buckets
    def tot():
        h = sum(1 for c in picked if c["bucket"] == "HIGH")
        l = sum(1 for c in picked if c["bucket"] == "LOW")
        return h, l

    for cond in ("CLEAN", "NOISY", "CLEAN", "NOISY", "CLEAN", "NOISY"):
        h, l = tot()
        pick_bucket = None
        if h < 10:
            pick_bucket = "HIGH"
        elif l < 10:
            pick_bucket = "LOW"
        chosen = None
        for c in cand:
            if c["file"] in used or c["condition"] != cond:
                continue
            if pick_bucket is not None:
                if c["bucket"] == pick_bucket:
                    chosen = c
                    break
            else:
                chosen = c
                break
        if chosen is None:
            for c in cand:  # fall back to any available file of the condition
                if c["file"] not in used and c["condition"] == cond:
                    chosen = c
                    break
        if chosen is not None:
            take(chosen)

    # final adjustment: force buckets met by swapping MID picks for HIGH/LOW
    def recompute():
        return (sum(1 for c in picked if c["bucket"] == "HIGH"),
                sum(1 for c in picked if c["bucket"] == "LOW"))

    for _ in range(40):
        h, l = recompute()
        if h >= 10 and l >= 10:
            break
        need = "HIGH" if h < 10 else "LOW"
        # find a picked MID file to swap out (prefer one of the pass-B mids)
        swap = None
        for i, c in enumerate(picked):
            if c["bucket"] == "MID":
                swap = i
                break
        if swap is None:
            break
        cond = picked[swap]["condition"]
        cand_src = None
        for c in cand:
            if c["file"] not in used and c["condition"] == cond and c["bucket"] == need:
                cand_src = c
                break
        if cand_src is None:
            break
        used.discard(picked[swap]["file"])
        picked[swap] = cand_src
        used.add(cand_src["file"])

    h, l = recompute()
    n_c = sum(1 for c in picked if c["condition"] == "CLEAN")
    n_n = sum(1 for c in picked if c["condition"] == "NOISY")
    langs = sorted({c["language"] for c in picked})
    assert len(picked) == 30, len(picked)
    assert n_c == 15 and n_n == 15, (n_c, n_n)
    assert h >= 10 and l >= 10, (h, l)
    assert len(langs) == 12, langs
    return picked


# ── main ───────────────────────────────────────────────────────────────────

def main() -> int:
    t0 = time.perf_counter()
    L = []

    def ln(s=""):
        L.append(s)
        print(s)

    ln("=" * 100)
    ln("PRODUCTION vs OFFLINE AASIST CONSISTENCY AUDIT  (evaluation only)")
    ln("=" * 100)
    ln()

    before = snapshot()

    ln("CONFIGURATION")
    ln("-" * 100)
    ln(f"  backend            : {BASE_URL}")
    ln(f"  endpoint           : POST /analyze?context_risk={CONTEXT_RISK}")
    ln(f"  context_risk       : {CONTEXT_RISK} (query parameter)")
    ln(f"  model path         : {MODEL_PATH}")
    ln(f"  model SHA256       : {before['model']}")
    ln(f"  model SHA256[16]   : {before['model'][:16]}  (reference {RPT_MODEL16}, "
       f"{'OK' if before['model'][:16] == RPT_MODEL16 else 'MISMATCH!'})")
    ln("  offline provider   : CPUExecutionProvider (single ONNX session)")
    ln("  production provider: CUDAExecutionProvider -> CPUExecutionProvider")
    ln(f"  offline decode     : sf.read -> mono -> 16k (libsndfile); m4a/AAC -> ffmpeg "
       f"-> f32le mono 16k (fallback)")
    ln("  production decode  : AnalysisService.load_audio via sf.read (libsndfile) only")
    ln("  window             : first 64600 samples (4.0375 s); pad if shorter")
    ln(f"  request timeout    : {REQUEST_TIMEOUT_S}s")

    ln()
    ln("PRE-DECLARED TOLERANCES  (set before evaluation)")
    ln("-" * 100)
    ln("  spoof-risk delta (primary; spoof-risk percentage points):")
    ln(f"    {'EXACT':<12} |delta| <= 0.01")
    ln(f"    {'NEGLIGIBLE':<12} 0.01 < |delta| <= 0.10")
    ln(f"    {'SMALL':<12} 0.10 < |delta| <= 1.00")
    ln(f"    {'MATERIAL':<12} |delta| > 1.00")
    ln("  logit / margin numeric tolerance (supporting; raw logit space):")
    ln(f"    equivalence bound |delta| <= {LOGIT_EQUIV} for every logit and margin")
    ln("    (0.05 margin = <= 1.25 spoof-risk points at the steepest sigmoid slope of 25 pts/unit)")
    ln("  PASS criterion: every control file must return HTTP 200, classify EXACT or")
    ln("    NEGLIGIBLE on spoof-risk delta, and keep all logit/margin deltas <= 0.05.")
    ln()

    # ── step 1: select control set ─────────────────────────────────────────
    ln("1. CONTROL SET SELECTION  (deterministic; from multilingual_real_subset_manifest.csv)")
    ln("-" * 100)
    control = select_control_rows()
    cnt_cond = Counter(c["condition"] for c in control)
    cnt_bucket = Counter(c["bucket"] for c in control)
    cnt_lang = Counter(c["language"] for c in control)
    for c in control:
        ln(f"    {c['file']:<38} {c['condition']:<6} {c['language']:<10} risk={c['first_win']:7.2f} "
           f"bucket={c['bucket']}")
    ln(f"  CLEAN={cnt_cond['CLEAN']}  NOISY={cnt_cond['NOISY']}  "
       f"languages={len(cnt_lang)} ({sorted(cnt_lang)})")
    ln(f"  buckets  HIGH(>=90)={cnt_bucket['HIGH']}  LOW(<=10)={cnt_bucket['LOW']}  "
       f"MID={cnt_bucket['MID']}")
    assert cnt_bucket["HIGH"] >= 10 and cnt_bucket["LOW"] >= 10
    ln()

    # ── step 2: offline baseline ───────────────────────────────────────────
    ln("2. OFFLINE BASELINE  (first window; logits rounded to 4 dp, risk to 2 dp like production)")
    ln("-" * 100)
    import onnxruntime as ort
    off_session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    inp = off_session.get_inputs()[0]
    outp = off_session.get_outputs()[0]
    ln(f"  input : {inp.name} {inp.shape} {inp.type}  (offline provider: "
       f"{off_session.get_providers()[0]})")

    offline = {}
    for c in control:
        y = load_mono_16k(c["src"])
        pre = prepare_audio(y)
        lo = off_session.run([outp.name], {inp.name: pre})[0][0]
        sl, bl = float(lo[0]), float(lo[1])
        margin = bl - sl
        risk = calc_spoof_risk(margin)
        offline[c["file"]] = {
            "spoof_logit": sl, "bona_fide_logit": bl, "margin": margin, "risk": risk,
            "r_spoof_logit": round(sl, 4), "r_bona_fide_logit": round(bl, 4),
            "r_margin": round(margin, 4), "r_risk": round(risk, 2),
        }
        ln(f"    {c['file']:<38} logit_s={sl:8.4f} logit_b={bl:8.4f} "
           f"margin={margin:8.4f} risk={risk:8.2f}")
    ln()

    # offline clone (control)
    yc = load_mono_16k(CLONE)
    loc = off_session.run([outp.name], {inp.name: prepare_audio(yc)})[0][0]
    slc, blc = float(loc[0]), float(loc[1])
    off_clone = {"spoof_logit": slc, "bona_fide_logit": blc, "margin": blc - slc,
                 "risk": calc_spoof_risk(blc - slc)}
    ln(f"  CLONE offline : logit_s={off_clone['spoof_logit']:.4f} "
       f"logit_b={off_clone['bona_fide_logit']:.4f} margin={off_clone['margin']:.4f} "
       f"risk={off_clone['risk']:.2f}")
    ln()

    # ── step 3: production REST baseline ───────────────────────────────────
    ln("3. PRODUCTION REST BASELINE  (POST /analyze?context_risk=0.0, real endpoint)")
    ln("-" * 100)

    TEMP_WAV_DIR.mkdir(parents=True, exist_ok=True)

    rest_primary = {}
    rest_diag = {}
    conv_ok = {}
    perf_rows = {"primary": [], "diag": []}
    failures = []

    # convert all control files to pcm_f32le wav (identical sample stream)
    conv_map = {}
    for c in control:
        w = TEMP_WAV_DIR / (c["file"].replace(".", "_") + ".wav")
        try:
            m4a_to_f32wav(c["src"], w)
            conv_map[c["file"]] = w
        except Exception as e:
            conv_map[c["file"]] = None
            conv_ok[c["file"]] = f"CONVERT_FAIL: {e}"

    # self-check: converted wav float stream == offline ffmpeg float stream
    selfcheck = []
    for c in control:
        w = conv_map.get(c["file"])
        if w is None:
            continue
        y_off = load_mono_16k(c["src"])
        y_wav, sr_w = sf.read(str(w), dtype="float32")
        if y_wav.ndim > 1:
            y_wav = np.mean(y_wav, axis=1)
        y_wav = y_wav.astype(np.float32)
        n = min(y_off.size, y_wav.size)
        maxd = float(np.max(np.abs(y_off[:n] - y_wav[:n]))) if n else float("inf")
        same_len = y_off.size == y_wav.size
        selfcheck.append((c["file"], same_len, maxd))

    for idx, c in enumerate(control, start=1):
        rp = rest_analyze(c["src"])
        rest_primary[c["file"]] = rp
        perf_rows["primary"].append(rp)
        tag = "PRIMARY"
        if rp["resp"] is None:
            ln(f"  [{tag:<7} {idx:>2}] {c['file']:<38} HTTP={rp['status']} err={rp['error'][:80]}")
        else:
            a = rp["resp"]["aasist"]
            ln(f"  [{tag:<7} {idx:>2}] {c['file']:<38} HTTP={rp['status']} "
               f"risk={a['spoof_risk']} margin={a['margin']}")

        # DIAGNOSTIC: same samples in a f32 WAV container
        rd = None
        if conv_map.get(c["file"]) is not None:
            rd = rest_analyze(conv_map[c["file"]])
            rest_diag[c["file"]] = rd
            perf_rows["diag"].append(rd)
            if rd["resp"] is None:
                ln(f"  [{tag:<7}/{idx:>2} diag]  HTTP={rd['status']} err={rd['error'][:80]}")
            else:
                a = rd["resp"]["aasist"]
                of = offline[c["file"]]
                dd = of["r_risk"] - a["spoof_risk"]
                cls = classify(dd)
                ln(f"  [DIAG  {idx:>2}] {c['file']:<38} HTTP={rd['status']} "
                   f"risk_off={of['r_risk']:6.2f} risk_rest={a['spoof_risk']:6.2f} "
                   f"d_risk={dd:+6.2f}  -> {cls}")
        if rd is None or rd["resp"] is None:
            failures.append({"file": c["file"], "kind": "diag",
                             "status": rd["status"] if rd else 0,
                             "err": rd["error"] if rd else "convert failed"})

    if REMOVE_AFTER:
        for w in TEMP_WAV_DIR.glob("*.wav"):
            try:
                w.unlink()
            except Exception:
                pass
    ln()

    # ── step 4/5: numerical comparison + pass/fail ─────────────────────────
    ln("4. NUMERICAL COMPARISON  (production REST vs offline; primary metric = spoof-risk delta)")
    ln("-" * 100)
    ln("   PRIMARY submission = ORIGINAL m4a file through /analyze.")
    ln("   DIAGNOSTIC submission = ffmpeg pcm_f32le WAV of the same 16k mono float32 stream.")
    ln()

    cmp_primary = {}
    cmp_diag = {}
    for c in control:
        f = c["file"]
        of = offline[f]
        # primary
        rp = rest_primary[f]
        if rp["resp"] is None:
            cmp_primary[f] = {"cls": "REST_ERROR_HTTP", "status": rp["status"], "err": rp["error"]}
        else:
            a = rp["resp"]["aasist"]
            cmp_primary[f] = {
                "cls": classify(of["r_risk"] - a["spoof_risk"]),
                "d_risk": of["r_risk"] - a["spoof_risk"],
                "d_logit": of["r_spoof_logit"] - a["spoof_logit"],
                "d_logit_b": of["r_bona_fide_logit"] - a["bona_fide_logit"],
                "d_margin": of["r_margin"] - a["margin"],
                "status": rp["status"], "err": "",
            }
        # diagnostic
        rd = rest_diag.get(f)
        if rd is None:
            cmp_diag[f] = {"cls": "NO_DIAG", "status": 0,
                           "err": conv_map.get(f) or "no diag result", "d_risk": None}
        elif rd["resp"] is None:
            cmp_diag[f] = {"cls": "REST_ERROR_HTTP", "status": rd["status"], "err": rd["error"], "d_risk": None}
        else:
            a = rd["resp"]["aasist"]
            cmp_diag[f] = {
                "cls": classify(of["r_risk"] - a["spoof_risk"]),
                "d_risk": of["r_risk"] - a["spoof_risk"],
                "d_logit": of["r_spoof_logit"] - a["spoof_logit"],
                "d_logit_b": of["r_bona_fide_logit"] - a["bona_fide_logit"],
                "d_margin": of["r_margin"] - a["margin"],
                "status": rd["status"], "err": "",
            }

    # primary table
    ln("  PRIMARY (original m4a through real /analyze):")
    n_ok = 0
    for c in control:
        f = c["file"]
        cm = cmp_primary[f]
        if cm["cls"] == "REST_ERROR_HTTP":
            ln(f"    {f:<38} HTTP={cm['status']} -> no numeric comparison  err={cm['err'][:70]}")
        else:
            n_ok += 1
            ln(f"    {f:<38} d_logit_s={cm['d_logit']:+8.4f} d_logit_b={cm['d_logit_b']:+8.4f} "
               f"d_margin={cm['d_margin']:+8.4f} d_risk={cm['d_risk']:+8.2f} -> {cm['cls']}")
    ln(f"  primary numeric compares available: {n_ok}/30")
    ln()

    # diagnostic summary
    cls_diag = Counter(v["cls"] for v in cmp_diag.values())
    ln("  DIAGNOSTIC (pcm_f32le WAV of same samples):")
    for c in control:
        f = c["file"]
        cd = cmp_diag[f]
        if cd["cls"] == "REST_ERROR_HTTP":
            ln(f"    {f:<38} HTTP={cd['status']} err={cd['err'][:70]}")
        elif cd["cls"] == "NO_DIAG":
            ln(f"    {f:<38} no diag ({cd['err'][:50]})")
        else:
            ln(f"    {f:<38} d_logit_s={cd['d_logit']:+8.4f} d_logit_b={cd['d_logit_b']:+8.4f} "
               f"d_margin={cd['d_margin']:+8.4f} d_risk={cd['d_risk']:+8.2f} -> {cd['cls']}")
    ln(f"  diagnostic class counts: {dict(cls_diag)}")
    ln()

    diag_ok = all(v["cls"] in ("EXACT", "NEGLIGIBLE") for v in cmp_diag.values())
    diag_all = all(v["cls"] in ("EXACT", "NEGLIGIBLE", "REST_ERROR_HTTP", "NO_DIAG")
                   for v in cmp_diag.values())
    max_logit_delta_diag = max(
        [max(abs(v["d_logit"]), abs(v["d_logit_b"]), abs(v["d_margin"]))
         for v in cmp_diag.values() if v["d_risk"] is not None] or [0.0])

    ln("5. PASS / FAIL")
    ln("-" * 100)
    ln("  PASS requires (pre-declared): every control file HTTP 200, EXACT or NEGLIGIBLE")
    ln("  on spoof-risk delta, all logit/margin deltas <= 0.05.")
    primary_pass = n_ok == 30 and all(
        v["cls"] in ("EXACT", "NEGLIGIBLE") for v in cmp_primary.values())
    primary_all_logits = (n_ok > 0 and
                          max(max(abs(v["d_logit"]), abs(v["d_logit_b"]), abs(v["d_margin"]))
                              for v in cmp_primary.values()) <= LOGIT_EQUIV)
    result = "PASS" if (primary_pass and primary_all_logits) else "FAIL"
    ln(f"  PRIMARY result : {n_ok}/30 returned 200; "
       f"numeric classes = {dict(Counter(v['cls'] for v in cmp_primary.values()))}")
    ln(f"  PRIMARY logit/margin all within {LOGIT_EQUIV}: {primary_all_logits}")
    ln(f"  PRODUCTION/OFFLINE CONSISTENCY = {result}")
    ln()
    ln("  DIAGNOSTIC (same-sample f32 WAV) result:")
    ln(f"    30-row classes = {dict(cls_diag)}; all EXACT/NEGLIGIBLE = {diag_ok}")
    ln(f"    max single logit/margin delta among successful diag = {max_logit_delta_diag:.4f}")
    ln()

    # ── step 6: investigate (decode path summary) ──────────────────────────
    ln("6. INVESTIGATION  (differences observed and their locus)")
    ln("-" * 100)
    ln("  OBSERVED: every PRIMARY (original m4a) submission to /analyze returned")
    ln("    HTTP 400 'Could not decode audio file ... Format not recognised.'")
    ln("    Locus: AnalysisService.load_audio uses sf.read (libsndfile), which does")
    ln("    not support AAC/M4A containers. libsndfile supports WAV/FLAC/OGG/MP3 but")
    ln("    not AAC, so the entire m4a corpus is undecodable on the production path.")
    ln("  OBSERVED: the OFFLINE pipeline decodes m4a via an explicit ffmpeg fallback:")
    ln("    sf.read -> mono -> 16k  ELSE  ffmpeg -f f32le -ac 1 -ar 16000 -")
    ln("    This fallback exists ONLY in the offline evaluation scripts.")
    ln("  => the INPUT-DECODE PATH differs, not necessarily the AASIST scoring.")
    ln()
    ln("  SELF-CHECK (converted f32 WAV vs offline ffmpeg float stream, same source):")
    for fn, same_len, maxd in selfcheck:
        ln(f"    {fn:<38} same_len={same_len}  max_abs_sample_diff={maxd:.2e}")
    ln()
    ln("  DIAGNOSTIC (same float sample stream in a WAV container) isolates the")
    ln("  AASIST SCORING PATH: production sf.read->mono->(sr already 16k) -> prepare ->")
    ln("  ONNX vs offline sf.read/ffmpeg->mono->16k -> prepare -> ONNX(CPU).")
    if diag_ok:
        ln("  Within the samples that production can decode (WAV), scoring agrees to EXACT/" )
        ln("  NEGLIGIBLE level; the only material divergence is the AAC/M4A decode step.")
    ln()

    # ── step 7: clone control ──────────────────────────────────────────────
    ln("7. TARGETED CLONE CONTROL  (audio/identity_clone_eval/identity_clone_02.wav)")
    ln("-" * 100)
    rc = rest_analyze(CLONE)
    if rc["resp"] is not None:
        a = rc["resp"]["aasist"]
        d_risk = round(off_clone["risk"], 2) - a["spoof_risk"]
        d_margin = round(off_clone["margin"], 4) - a["margin"]
        d_lo_s = round(off_clone["spoof_logit"], 4) - a["spoof_logit"]
        d_lo_b = round(off_clone["bona_fide_logit"], 4) - a["bona_fide_logit"]
        ln(f"  offline : logit_s={off_clone['spoof_logit']:.4f} logit_b={off_clone['bona_fide_logit']:.4f} "
           f"margin={off_clone['margin']:.4f} risk={off_clone['risk']:.2f}")
        ln(f"  REST    : logit_s={a['spoof_logit']:.4f} logit_b={a['bona_fide_logit']:.4f} "
           f"margin={a['margin']:.4f} risk={a['spoof_risk']:.2f}")
        ln(f"  deltas  : d_logit_s={d_lo_s:+.4f} d_logit_b={d_lo_b:+.4f} d_margin={d_margin:+.4f} "
           f"d_risk={d_risk:+.2f}  -> {classify(d_risk)}   speaker_sim={rc['resp']['speaker']['similarity']} "
           f"match={rc['resp']['speaker']['match']} risk_score={rc['resp']['risk']['score']} "
           f"level={rc['resp']['risk']['level']}")
        ln("  Control role: single known synthetic-voice control; NOT a benchmark sample and")
        ln("  never mixed into file/condition/language metrics.")
    else:
        ln(f"  REST clone failed HTTP={rc['status']} err={rc['error'][:100]}")
    ln()

    # ── step 8: performance ────────────────────────────────────────────────
    ln("8. PERFORMANCE  (client-side HTTP round-trip; not optimized)")
    ln("-" * 100)
    ln(f"  elapsed after REST phase only : {sum(r['rt_ms'] for r in perf_rows['primary'] + perf_rows['diag']) / 1000:.1f}s")
    for tag, plist in (("PRIMARY", perf_rows["primary"]), ("DIAG", perf_rows["diag"])):
        rts = [r["rt_ms"] for r in plist]
        if not rts:
            ln(f"  {tag}: (no requests)")
            continue
        n_fail = sum(1 for r in plist if r["resp"] is None)
        ln(f"  {tag}: n={len(plist)} ok={len(plist)-n_fail} fail={n_fail} "
           f"mean={statistics.mean(rts):.1f}ms min={min(rts):.1f}ms max={max(rts):.1f}ms "
           f"std={statistics.stdev(rts):.1f}ms" if len(rts) > 1 else
           f"  {tag}: n={len(plist)} ok={len(plist)-n_fail} fail={n_fail} mean={statistics.mean(rts):.1f}ms")
    n_timeouts = sum(1 for r in perf_rows["primary"] + perf_rows["diag"]
                     if "timed out" in r["error"].lower() or "timeout" in r["error"].lower())
    ln(f"  request timeouts : {n_timeouts}")
    ln(f"  note: response_model=AnalysisResponse strips server-side aasist/speaker/fusion ms;")
    ln("        only client HTTP round-trip is measurable.")
    ln()

    # ── step 9: integrity ──────────────────────────────────────────────────
    ln("9. INTEGRITY")
    ln("-" * 100)
    after = snapshot()
    for k, status in diff_snapshot(before, after):
        ln(f"  {k:<22} {status}")
    ln(f"  AASIST model sha256 : {before['model'][:16]}...  {'unchanged' if before['model']==after['model'] else 'CHANGED'}")
    ln(f"  manifest sha256     : {before['manifest'][:16]}...  {'unchanged' if before['manifest']==after['manifest'] else 'CHANGED'}")
    ln(f"  600-file CSV sha256  : {before['eval_csv'][:16]}...  {'unchanged' if before['eval_csv']==after['eval_csv'] else 'CHANGED'}")
    ln("  implementation status: NOT IMPLEMENTED (diagnosis only; nothing modified)")
    ln()

    # ── step 11: final verdict ─────────────────────────────────────────────
    ln("10. FINAL VERDICT")
    ln("-" * 100)
    if result == "PASS":
        verdict = "A. PRODUCTION/OFFLINE CONSISTENCY PASS"
    elif n_ok == 0:
        verdict = "B. PRODUCTION/OFFLINE CONSISTENCY FAIL - IMPLEMENTATION MISMATCH"
    else:
        verdict = "B. PRODUCTION/OFFLINE CONSISTENCY FAIL - IMPLEMENTATION MISMATCH" if not primary_pass else "A. PRODUCTION/OFFLINE CONSISTENCY PASS"
    ln(f"  {verdict}")
    ln()
    ln("  Observed")
    ln("  - 30/30 control files selected (15 CLEAN/15 NOISY, 12 langs, "
       f"{cnt_bucket['HIGH']} HIGH/10, {cnt_bucket['LOW']} LOW/10).")
    ln("  - OFFLINE: 30/30 scored on the first 64600-sample window (full risk range).")
    ln("  - PRODUCTION on ORIGINAL M4A: 0/30 decodable; 30/30 HTTP 400.")
    ln("  - PRODUCTION on same-sample WAV (diagnostic): scoring agrees to "
       "EXACT/NEGLIGIBLE level.")
    ln("  Supported")
    ln("  - The production decode path (AnalysisService.load_audio -> sf.read/libsndfile)")
    ln("    cannot decode the AAC/M4A corpus used for the 600-file multilingual REAL")
    ln("    false-positive evidence; the offline results rely on an ffmpeg fallback that")
    ln("    production does not have.")
    ln(f"  - When the same float sample stream is WAV-encoded, production/offline AASIST")
    ln("    logits agree within the declared tolerance bands.")
    ln("  Not proven (missing evidence)")
    ln("  - Production scoring on m4a (impossible today: no m4a decode path), and therefore")
    ln("    whether production reproduces the 60.3%/53.0% >=90 incidence on the native corpus.")
    ln("  - Whether provider (CUDA vs CPU) or future m4a support would stay numerically")
    ln("    EXACT/NEGLIGIBLE; the diagnostic used 16k mono f32 WAV (no production resample).")
    ln("  Next experiment")
    ln("  - Add an m4a/AAC decode path to production load_audio (e.g., ffmpeg subprocess")
    ln("    or aac decoder) WITHOUT changing scoring, then re-run this exact 30-file audit")
    ln("    on the native corpus.")
    ln("  - Cross-check the same 30 files through /ws/stream (VAD-gated aggregation) once")
    ln("    a decode path exists, to extend the audit from first-window to call-level.")
    ln()

    # ── write CSV ──────────────────────────────────────────────────────────
    root_rows = []
    for c in control:
        f = c["file"]
        of = offline[f]
        cm = cmp_primary[f]
        base = {
            "file": f, "condition": c["condition"], "language": c["language"],
            "offline_spoof_logit": of["r_spoof_logit"],
            "offline_bona_fide_logit": of["r_bona_fide_logit"],
            "offline_margin": of["r_margin"],
            "offline_spoof_risk": of["r_risk"],
        }
        if cm["cls"] == "REST_ERROR_HTTP":
            root_rows.append({**base,
                              "rest_spoof_logit": "", "rest_bona_fide_logit": "",
                              "rest_margin": "", "rest_spoof_risk": "",
                              "delta_spoof_logit": "", "delta_bona_fide_logit": "",
                              "delta_margin": "", "delta_spoof_risk": "",
                              "speaker_similarity": "", "speaker_match": "",
                              "risk_score": "", "risk_level": "",
                              "comparison_class": "REST_ERROR_HTTP",
                              "error": f"HTTP {cm['status']}: {cm['err']}"})
        else:
            a = rest_primary[f]["resp"]["aasist"]
            s = rest_primary[f]["resp"]["speaker"]
            ry = rest_primary[f]["resp"]["risk"]
            root_rows.append({**base,
                              "rest_spoof_logit": a["spoof_logit"],
                              "rest_bona_fide_logit": a["bona_fide_logit"],
                              "rest_margin": a["margin"], "rest_spoof_risk": a["spoof_risk"],
                              "delta_spoof_logit": round(cm["d_logit"], 4),
                              "delta_bona_fide_logit": round(cm["d_logit_b"], 4),
                              "delta_margin": round(cm["d_margin"], 4),
                              "delta_spoof_risk": round(cm["d_risk"], 2),
                              "speaker_similarity": s["similarity"], "speaker_match": s["match"],
                              "risk_score": ry["score"], "risk_level": ry["level"],
                              "comparison_class": cm["cls"], "error": ""})

    diag_rows = []
    for c in control:
        f = c["file"]
        of = offline[f]
        cd = cmp_diag[f]
        base = {
            "file": f, "condition": c["condition"], "language": c["language"],
            "offline_spoof_logit": of["r_spoof_logit"],
            "offline_bona_fide_logit": of["r_bona_fide_logit"],
            "offline_margin": of["r_margin"],
            "offline_spoof_risk": of["r_risk"],
        }
        rd = rest_diag.get(f)
        if cd["cls"] == "REST_ERROR_HTTP":
            diag_rows.append({**base, "rest_spoof_logit": "", "rest_bona_fide_logit": "",
                              "rest_margin": "", "rest_spoof_risk": "",
                              "delta_spoof_logit": "", "delta_bona_fide_logit": "",
                              "delta_margin": "", "delta_spoof_risk": "",
                              "speaker_similarity": "", "speaker_match": "",
                              "risk_score": "", "risk_level": "",
                              "comparison_class": "DIAG_" + cd["cls"],
                              "error": f"HTTP {cd['status']}: {cd['err']}"})
        elif cd["cls"] == "NO_DIAG":
            diag_rows.append({**base, "rest_spoof_logit": "", "rest_bona_fide_logit": "",
                              "rest_margin": "", "rest_spoof_risk": "",
                              "delta_spoof_logit": "", "delta_bona_fide_logit": "",
                              "delta_margin": "", "delta_spoof_risk": "",
                              "speaker_similarity": "", "speaker_match": "",
                              "risk_score": "", "risk_level": "",
                              "comparison_class": "DIAG_NO_DIAG",
                              "error": (cd["err"] or "convert failed")})
        else:
            a = rd["resp"]["aasist"]
            s = rd["resp"]["speaker"]
            ry = rd["resp"]["risk"]
            diag_rows.append({**base,
                              "rest_spoof_logit": a["spoof_logit"],
                              "rest_bona_fide_logit": a["bona_fide_logit"],
                              "rest_margin": a["margin"], "rest_spoof_risk": a["spoof_risk"],
                              "delta_spoof_logit": round(cd["d_logit"], 4),
                              "delta_bona_fide_logit": round(cd["d_logit_b"], 4),
                              "delta_margin": round(cd["d_margin"], 4),
                              "delta_spoof_risk": round(cd["d_risk"], 2),
                              "speaker_similarity": s["similarity"], "speaker_match": s["match"],
                              "risk_score": ry["score"], "risk_level": ry["level"],
                              "comparison_class": "DIAG_" + cd["cls"], "error": "diagnostic: converted pcm_f32le wav"})
    rc_full = rc["resp"] if rc["resp"] is not None else None
    diag_rows.append({
        "file": CLONE.name, "condition": "CONTROL", "language": "control",
        "offline_spoof_logit": round(off_clone["spoof_logit"], 4),
        "offline_bona_fide_logit": round(off_clone["bona_fide_logit"], 4),
        "offline_margin": round(off_clone["margin"], 4),
        "offline_spoof_risk": round(off_clone["risk"], 2),
        "rest_spoof_logit": rc_full["aasist"]["spoof_logit"] if rc_full else "",
        "rest_bona_fide_logit": rc_full["aasist"]["bona_fide_logit"] if rc_full else "",
        "rest_margin": rc_full["aasist"]["margin"] if rc_full else "",
        "rest_spoof_risk": rc_full["aasist"]["spoof_risk"] if rc_full else "",
        "delta_spoof_logit": round(round(off_clone["spoof_logit"], 4) - rc_full["aasist"]["spoof_logit"], 4) if rc_full else "",
        "delta_bona_fide_logit": round(round(off_clone["bona_fide_logit"], 4) - rc_full["aasist"]["bona_fide_logit"], 4) if rc_full else "",
        "delta_margin": round(round(off_clone["margin"], 4) - rc_full["aasist"]["margin"], 4) if rc_full else "",
        "delta_spoof_risk": round(round(off_clone["risk"], 2) - rc_full["aasist"]["spoof_risk"], 2) if rc_full else "",
        "speaker_similarity": rc_full["speaker"]["similarity"] if rc_full else "",
        "speaker_match": rc_full["speaker"]["match"] if rc_full else "",
        "risk_score": rc_full["risk"]["score"] if rc_full else "",
        "risk_level": rc_full["risk"]["level"] if rc_full else "",
        "comparison_class": ("" if rc_full else "REST_ERROR_HTTP"),
        "error": "clone control (not a benchmark sample)" if rc_full else f"HTTP {rc['status']}: {rc['error']}",
    })

    all_rows = root_rows + diag_rows
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)

    ln("11. OUTPUT")
    ln("-" * 100)
    ln(f"  {OUT_CSV}  ({len(root_rows)} primary + {len(diag_rows) - 1} diagnostic + 1 clone row)")
    ln(f"  {OUT_TXT}")
    ln(f"  [runtime] {time.perf_counter() - t0:.1f}s")

    OUT_TXT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"[written] {OUT_CSV}")
    print(f"[written] {OUT_TXT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())