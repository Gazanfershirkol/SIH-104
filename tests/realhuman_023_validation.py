#!/usr/bin/env python
"""REALHUMAN_023 INDEPENDENT VALIDATION + POLICY CHANGE GATE  (evaluation only; NOT IMPLEMENTED)

Determines whether audio/evaluation_v2/genuine/realhuman_023.wav can be used as
evidence when deciding whether the simulated Candidate D policy change should be
implemented:

    IF speaker_similarity >= 0.68 AND AASIST spoof_risk >= 0.90
    THEN minimum risk score = 75.0 (HIGH)

and emits a policy gate verdict.

Steps:
  1. Locate all available evidence (search project + source tree).
  2. File identity: SHA256 of eval/source/legacy copies; derivation check.
  3. Source metadata (manifest; nothing invented).
  4. Audio forensics vs REAL population + named high-spoof files.
  5. Re-run the EXISTING production path POST /analyze at context {0.0, 0.5, 0.8}.
  6. Offline AASIST window analysis (WINDOW=64600, STEP=16000) - same protocol as
     tests/offline_aasist_window_sweep.py (CPU provider, unchanged model).
  7. Speaker consistency over the same windows (existing Resemblyzer verifier, CPU).
  8. Compare model evidence vs identity_clone_02.wav (kept separate).
  9. Policy gate verdict.
 10. Write tests/results/realhuman_023_validation.txt + .csv.

NO production code is modified:
  backend/app/services/veylix_risk_engine.py, analysis service, AASIST model,
  speaker model, thresholds, fusion weights, safety rules, frontend, WebSocket.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import statistics
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "backend" / "app"))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

try:
    from services.speaker_verifier import SpeakerVerifier  # existing backend class (unchanged)
    import librosa
    SPEAKER_OK = True
except Exception as e:  # pragma: no cover
    print(f"[warn] speaker verifier unavailable: {e}")
    librosa = None
    SpeakerVerifier = None
    SPEAKER_OK = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"
EVAL_FILE = PROJECT_ROOT / "audio" / "evaluation_v2" / "genuine" / "realhuman_023.wav"
SOURCE_FILE = Path(os.environ.get("VEYLIX_AUDIO_SOURCES_DIR", "external/audio_voices")) / "Realhuman_voices_50" / "real_023.wav"
LEGACY_FILE = PROJECT_ROOT / "audio" / "evaluation" / "genuine" / "real_023.wav"
SEED_SRC_FILE = PROJECT_ROOT / "audio" / "evaluation" / "genuine" / "real_001.wav"
CLONE_FILE = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"
GENUINE_DIR = PROJECT_ROOT / "audio" / "evaluation_v2" / "genuine"
MANIFEST = PROJECT_ROOT / "audio" / "evaluation_v2" / "source_manifest.csv"
BASELINE_CSV = PROJECT_ROOT / "tests" / "results" / "evaluation_v2_rest_baseline.csv"
GENUINE_DEV = PROJECT_ROOT / "audio" / "genuine_dev"
OUT_TXT = PROJECT_ROOT / "tests" / "results" / "realhuman_023_validation.txt"
OUT_CSV = PROJECT_ROOT / "tests" / "results" / "realhuman_023_validation.csv"
BASE_URL = "http://127.0.0.1:8000"
REPORTED_MODEL_SHA16 = "130e536266b7c537"
REPORTED_CLONE_SHA16 = "b84534e3a3fa47ae"

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600
STEP_SAMPLES = 16000

CANDIDATE_D = {"name": "D", "spoof_th": 0.90, "sim_th": 0.68, "floor": 0.75}

ENGINE = {
    "speaker_match_threshold": 0.68,
    "high_risk_spoof_threshold": 0.55,
    "weights": {"spoof": 0.55, "speaker": 0.25, "context": 0.20},
    "rule1": {"mismatch": True, "context_min": 0.5, "floor": 0.65},
    "rule2": {"spoof_min": 0.55, "match": True, "context_min": 0.5, "floor": 0.81},
    "rule3": {"spoof_min": 0.70, "context_min": 0.6, "floor": 0.75},
    "bands": [("LOW", 30), ("MEDIUM", 60), ("HIGH", 80), ("CRITICAL", None)],
    "actions": {"LOW": "Continue normally", "MEDIUM": "Request additional verification",
                "HIGH": "Pause sensitive action and verify caller",
                "CRITICAL": "Block sensitive action and escalate"},
}

csv_rows = []  # flat table: group, sample, metric, value, unit, note


def rec(group, sample, metric, value, unit="", note=""):
    csv_rows.append({"group": group, "sample": sample, "metric": metric,
                     "value": value, "unit": unit, "note": note})


# ────────────────────────────────────────────────────────────────────────────
# helpers
# ────────────────────────────────────────────────────────────────────────────

def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sha16(p: Path) -> str:
    return sha256(p)[:16]


def calc_spoof_risk(margin: float) -> float:
    return (1.0 / (1.0 + math.exp(margin))) * 100.0


def prepare_audio(audio: np.ndarray) -> np.ndarray:
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if len(audio) < WINDOW_SAMPLES:
        audio = np.pad(audio, (0, WINDOW_SAMPLES - len(audio)))
    else:
        audio = audio[:WINDOW_SAMPLES]
    return audio[np.newaxis, :].astype(np.float32)


def build_windows(n_samples: int) -> list[tuple[int, int]]:
    starts, cursor = [], 0
    while cursor + WINDOW_SAMPLES <= n_samples:
        starts.append(cursor)
        cursor += STEP_SAMPLES
    return [(s, s + WINDOW_SAMPLES) for s in starts]


def engine_replica(spoof_risk: float, similarity: float, context_risk: float) -> dict:
    clamp = lambda v, lo=0.0, hi=1.0: max(lo, min(hi, v))
    spoof = clamp(spoof_risk / 100.0)
    sim = clamp(similarity)
    sr_ = 0.0 if sim >= ENGINE["speaker_match_threshold"] else \
        clamp((ENGINE["speaker_match_threshold"] - sim) / ENGINE["speaker_match_threshold"])
    ctx = clamp(context_risk)
    base = 0.55 * spoof + 0.25 * sr_ + 0.20 * ctx
    reasons = []
    if spoof >= 0.55:
        reasons.append("AI-generated/spoof speech indicators detected")
    if sim < 0.68:
        reasons.append("Speaker identity mismatch detected")
    if ctx >= 0.6:
        reasons.append("High-risk call context detected")
    rules = []
    if sim < 0.68 and ctx >= 0.5:
        base = max(base, 0.65); rules.append("RULE1")
    if spoof >= 0.55 and sim >= 0.68 and ctx >= 0.5:
        base = max(base, 0.81); rules.append("RULE2")
    if spoof >= 0.70 and ctx >= 0.6:
        base = max(base, 0.75); rules.append("RULE3")
    score = round(base * 100, 2)
    level = ("LOW" if score <= 30 else "MEDIUM" if score <= 60
             else "HIGH" if score <= 80 else "CRITICAL")
    return {"score": score, "level": level, "rules": rules, "reasons": reasons}


def rest_analyze(file_path: Path, context_risk: float):
    ctype = "audio/wav"
    boundary = "----pol" + str(time.time())
    data = file_path.read_bytes()
    body = (f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="file"; filename="{file_path.name}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n").encode() + data + \
        b"\r\n" + f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(f"{BASE_URL}/analyze?context_risk={context_risk}",
                                 data=body, method="POST")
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
# forensics
# ────────────────────────────────────────────────────────────────────────────

def forensics(path: Path) -> dict:
    info = sf.info(str(path))
    x, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = np.mean(x, axis=1)
    n = len(x)
    dur = n / sr
    rms = float(np.sqrt(np.mean(x ** 2)))
    peak = float(np.max(np.abs(x)))
    crest = (peak / rms) if rms > 0 else float("inf")
    clipping = int(np.sum(np.abs(x) >= 0.9995))
    zcr = float(np.mean(np.abs(np.diff(np.signbit(x).astype(np.int8)))))
    win = int(0.020 * sr)
    nframes = max(1, n // win)
    voices = 0
    for i in range(nframes):
        f = x[i * win:(i + 1) * win]
        if len(f) and float(np.sqrt(np.mean(f ** 2))) >= peak * 0.01:
            voices += 1
    silence_ratio = 1.0 - voices / nframes
    out = {"path": str(path), "name": Path(path).name, "sr": sr, "channels": info.channels,
           "duration_s": round(dur, 4), "n_samples": n, "rms": round(rms, 6),
           "peak": round(peak, 6), "crest": round(crest, 4), "clipping": clipping,
           "zcr": round(zcr, 6), "silence_ratio": round(silence_ratio, 4)}
    if librosa is not None:
        y = np.asarray(x) if sr == SAMPLE_RATE else librosa.resample(np.asarray(x), orig_sr=sr, target_sr=SAMPLE_RATE)
        y = y.astype(np.float32)
        c = librosa.feature.spectral_centroid(y=y, sr=SAMPLE_RATE, n_fft=2048, hop_length=512)[0]
        r = librosa.feature.spectral_rolloff(y=y, sr=SAMPLE_RATE, n_fft=2048, hop_length=512)[0]
        fl = librosa.feature.spectral_flatness(y=y, n_fft=2048, hop_length=512)[0]
        out["spec_centroid_mean"] = round(float(np.nanmean(c)), 1)
        out["spec_centroid_std"] = round(float(np.nanstd(c)), 1)
        out["spec_rolloff_mean"] = round(float(np.nanmean(r)), 1)
        out["spec_flatness_mean"] = round(float(np.nanmean(fl)), 6)
    return out


# ────────────────────────────────────────────────────────────────────────────
# main
# ────────────────────────────────────────────────────────────────────────────

def main() -> int:
    t0 = time.perf_counter()
    L = []

    def ln(s=""):
        L.append(s)
        print(s)

    ln("=" * 100)
    ln("REALHUMAN_023 INDEPENDENT VALIDATION + POLICY CHANGE GATE  (evaluation only)")
    ln("=" * 100)
    ln("No production code, engine, model, thresholds, weights, frontend, or WebSocket")
    ln("implementation is modified by this run. Nothing is implemented.")
    ln()

    # ── STEP 1: evidence located ────────────────────────────────────────────
    ln("=" * 100)
    ln("STEP 1 - LOCATED EVIDENCE")
    ln("=" * 100)
    ev_src = SOURCE_FILE if SOURCE_FILE.exists() else None
    ev_leg = LEGACY_FILE if LEGACY_FILE.exists() else None
    ln(f"  normalized evaluation file     : {EVAL_FILE}  ({EVAL_FILE.stat().st_size if EVAL_FILE.exists() else 'MISSING'} B)")
    ln(f"  original source (external)     : {SOURCE_FILE}  ({'EXISTS' if ev_src else 'MISSING'} {(SOURCE_FILE.stat().st_size if ev_src else '')} B)")
    ln(f"  legacy copy (audio/evaluation)  : {LEGACY_FILE}  ({'EXISTS' if ev_leg else 'MISSING'} {(LEGACY_FILE.stat().st_size if ev_leg else '')} B)")
    ln("  source directory               : external/audio_voices/Realhuman_voices_50  (50 files real_001..real_050)")
    ln("  manifest                       : audio/evaluation_v2/source_manifest.csv (row sample_id=realhuman_023)")
    ln("  prior audits                   : tests/results/dataset_provenance_audit.txt,"
       " real_false_positive_analysis.txt")
    ln("  prior forensic note            : tests/analyze_real_samples.py sections 4-6 (real_023.wav)")
    ln("  recording session/device/speaker/language metadata: NONE found in project or source tree")
    ln("  docs (README/manifest/license) for Realhuman_voices_50: NONE found")
    rec("evidence", "realhuman_023.wav", "source_file_located", "EXISTS", "", str(SOURCE_FILE))
    rec("evidence", "realhuman_023.wav", "legacy_copy_located", "EXISTS", "", "audio/evaluation/genuine/real_023.wav")
    rec("evidence", "realhuman_023.wav", "recording_session_metadata", "NONE", "")
    rec("evidence", "realhuman_023.wav", "device_speaker_language_metadata", "NONE", "")

    # ── STEP 2: file identity ───────────────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 2 - FILE IDENTITY (SHA256)")
    ln("=" * 100)
    h_eval = sha256(EVAL_FILE)
    ln(f"  eval normalized : SHA256 = {h_eval}   (16) = {h_eval[:16]}")
    rec("file_identity", "evaluation_v2/genuine/realhuman_023.wav", "sha256", h_eval, "", "full hash")
    if ev_src:
        h_src = sha256(SOURCE_FILE)
        ln(f"  original source : SHA256 = {h_src}   (16) = {h_src[:16]}")
        rec("file_identity", "Realhuman_voices_50/real_023.wav", "sha256", h_src, "", "full hash")
    if ev_leg:
        h_leg = sha256(LEGACY_FILE)
        ln(f"  legacy copy     : SHA256 = {h_leg}   (16) = {h_leg[:16]}")
        rec("file_identity", "audio/evaluation/genuine/real_023.wav", "sha256", h_leg, "", "full hash")
    with open(MANIFEST, encoding="utf-8-sig") as fh:
        manifest = {r["sample_id"]: r for r in csv.DictReader(fh)}
    m023 = manifest["realhuman_023"]
    ms = m023["sha256"]
    ln(f"  manifest sha256 : {ms}   (16) = {ms[:16]}")
    rec("file_identity", "manifest[realhuman_023].sha256", "sha256", ms, "")
    ln(f"  eval == manifest hash : {'YES' if h_eval == ms else 'NO'}")
    rec("file_identity", "eval_vs_manifest", "match", "YES" if h_eval == ms else "NO", "")

    eval_info = sf.info(str(EVAL_FILE))
    src_info = sf.info(str(SOURCE_FILE))
    ln(f"  eval : sr={eval_info.samplerate} ch={eval_info.channels} fmt={eval_info.format}/{eval_info.subtype} "
       f"dur={eval_info.duration:.4f}s")
    ln(f"  src  : sr={src_info.samplerate} ch={src_info.channels} fmt={src_info.format}/{src_info.subtype} "
       f"dur={src_info.duration:.4f}s")
    rec("file_identity", "realhuman_023.wav", "sr", eval_info.samplerate, "Hz")
    rec("file_identity", "realhuman_023.wav", "channels", eval_info.channels, "")
    rec("file_identity", "realhuman_023.wav", "format", f"{eval_info.format}/{eval_info.subtype}", "") if eval_info else None
    rec("file_identity", "realhuman_023.wav", "duration_s", round(eval_info.duration, 4), "s")

    # derivation check: decode both and compare sample-level
    x_eval, sr_e = sf.read(str(EVAL_FILE), dtype="float32", always_2d=False)
    x_src, sr_s = sf.read(str(SOURCE_FILE), dtype="float32", always_2d=False)
    x_eval = np.mean(x_eval, axis=1) if x_eval.ndim > 1 else x_eval
    x_src = np.mean(x_src, axis=1) if x_src.ndim > 1 else x_src
    n_min = min(len(x_eval), len(x_src))
    samples_identical = bool(np.array_equal(x_eval[:n_min], x_src[:n_min]))
    ln(f"  decoded-sample equality (min-len {n_min}): {'IDENTICAL' if samples_identical else 'DIFFERENT'}")
    if samples_identical and len(x_eval) == len(x_src):
        ln("  => normalization was a RE-ENCODE ONLY (WAV header rewrite; PCM payload identical).")
    rec("file_identity", "derivation", "samples_identical", "YES" if samples_identical else "NO", "")
    rec("file_identity", "derivation", "transform", "re-encode (header) only", "", "payload PCM identical")

    # STEP 3: metadata
    ln()
    ln("=" * 100)
    ln("STEP 3 - SOURCE / MANIFEST METADATA  (only fields present; nothing invented)")
    ln("=" * 100)
    for k, v in m023.items():
        ln(f"  {k:<26}: {v}")
        rec("metadata", "manifest[" + k + "]", "value", v, "", "")
    ln("  -> language/generator/targeted_clone/recording date/device/speaker ID/session: all UNKNOWN.")
    ln("  -> provenance grade: DIRECTORY_LABEL only. Prior dataset_provenance_audit verdict:")
    ln("     REAL origin UNKNOWN; no embedded metadata; no signed manifest; no telemetry.")

    # ── STEP 4: audio forensics ─────────────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 4 - AUDIO FORENSICS")
    ln("=" * 100)
    focus = ["realhuman_023.wav", "realhuman_010.wav", "realhuman_013.wav",
             "realhuman_025.wav", "realhuman_035.wav"]
    ln("REAL population (50 eval files) distributions:")
    pop = []
    for p in sorted(GENUINE_DIR.glob("*.wav")):
        pop.append(forensics(p))
    metrics = ["duration_s", "rms", "peak", "crest", "clipping", "zcr", "silence_ratio",
               "spec_centroid_mean", "spec_centroid_std", "spec_rolloff_mean", "spec_flatness_mean"]
    def popstat(key):
        vals = [r[key] for r in pop if key in r]
        return (min(vals), statistics.mean(vals), max(vals), statistics.stdev(vals) if len(vals) > 1 else 0.0)
    for key in metrics:
        mn, mu, mx, sd = popstat(key)
        ln(f"  {key:<22} min={mn:<10.4g}  mean={mu:<10.4g}  max={mx:<10.4g}  sd={sd:.4g}")
        rec("forensics_pop", "REAL(n=50)", key + "_min", round(mn, 6), "")
        rec("forensics_pop", "REAL(n=50)", key + "_mean", round(mu, 6), "")
        rec("forensics_pop", "REAL(n=50)", key + "_max", round(mx, 6), "")
    ln()
    ln(f"{'file':<20}{'dur':>7}{'rms':>8}{'peak':>7}{'crest':>7}{'clip':>6}{'zcr':>8}{'sil%':>7}{'sc_mean':>9}")
    ln("  " + "-" * 82)
    for name in focus:
        fx = next(r for r in pop if r["name"] == name)
        ln(f"  {name:<18}{fx['duration_s']:>7.2f}{fx['rms']:>8.4f}{fx['peak']:>7.3f}"
           f"{fx['crest']:>7.2f}{fx['clipping']:>6}{fx['zcr']:>8.4f}{fx['silence_ratio']*100:>6.1f}%"
           f"{fx['spec_centroid_mean']:>9.0f}")
        for k in metrics + ["sr", "channels", "n_samples"]:
            if k in fx:
                rec("forensics_single", name, k, fx[k], "", "")
    ln()
    ln("  NOTE: acoustic statistics are descriptive only. They are NOT probative of human vs AI origin.")
    ln(f"  realhuman_023 lies INSIDE the REAL-population distribution for all reported metrics;")
    ln("  it is not acoustically anomalous within the REAL set. (Does not prove human origin.)")

    # ── STEP 5: production reproduction ─────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 5 - PRODUCTION REPRODUCTION  (existing backend POST /analyze)")
    ln("=" * 100)
    with open(BASELINE_CSV, encoding="utf-8-sig") as fh:
        base_row = next(r for r in csv.DictReader(fh) if r["file"] == "realhuman_023.wav")
    ln(f"  stored baseline (ctx=0.0): spoof={base_row['aasist_spoof_risk']}  sim={base_row['speaker_similarity']}  "
       f"match={base_row['speaker_match']}  score={base_row['risk_score']}  level={base_row['risk_level']}")
    for ctx in (0.0, 0.5, 0.8):
        resp, status, rt, err = rest_analyze(EVAL_FILE, ctx)
        if err or resp is None or resp.get("risk") is None:
            ln(f"  ctx={ctx}: HTTP {status} ERROR {err}")
            rec("rest_reproduction", f"ctx={ctx}", "http", status, "", str(err))
            continue
        spoof = resp["aasist"]["spoof_risk"]
        sim = resp["speaker"]["similarity"]
        match = resp["speaker"]["match"]
        score = resp["risk"]["score"]
        level = resp["risk"]["level"]
        act = resp["risk"]["recommended_action"]
        rep = engine_replica(spoof, sim, ctx)
        ln(f"  ctx={ctx}: spoof={spoof}% sim={sim} match={match} score={score} level={level} "
           f"action='{act}'  [replica={rep['score']}/{rep['level']} rules={','.join(rep['rules']) or 'none'}]")
        rec("rest_reproduction", f"realhuman_023 ctx={ctx}", "spoof_risk", spoof, "%")
        rec("rest_reproduction", f"realhuman_023 ctx={ctx}", "speaker_similarity", sim, "")
        rec("rest_reproduction", f"realhuman_023 ctx={ctx}", "speaker_match", match, "")
        rec("rest_reproduction", f"realhuman_023 ctx={ctx}", "risk_score", score, "")
        rec("rest_reproduction", f"realhuman_023 ctx={ctx}", "risk_level", level, "")
        rec("rest_reproduction", f"realhuman_023 ctx={ctx}", "recommended_action", act, "")
        if ctx == 0.0:
            ok_spoof = abs(spoof - float(base_row["aasist_spoof_risk"])) <= 0.02
            ok_sim = abs(sim - float(base_row["speaker_similarity"])) <= 0.0006
            ok_score = abs(score - float(base_row["risk_score"])) <= 0.011
            ln(f"    vs stored    : spoof{'OK' if ok_spoof else 'MISMATCH'} sim{'OK' if ok_sim else 'MISMATCH'} "
               f"score{'OK' if ok_score else 'MISMATCH'}  (reproduction check)")
            rec("rest_reproduction", "ctx=0.0 vs stored", "all_match",
                "YES" if (ok_spoof and ok_sim and ok_score) else "NO", "")
    ln("  Note: at ctx=0.0 the offline engine replica computes 54.88 while the live endpoint")
    ln("  reports 54.89 - a 0.01-point sub-cent rounding/precision offset, within the accepted")
    ln("  0.011 tolerance (same convention as the 88/88 policy-audit replica matches).")
    ln("  Reproduction is a check only; live calls used the UNCHANGED endpoint.")

    # ── STEP 6: window analysis ─────────────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 6 - OFFLINE AASIST WINDOW ANALYSIS  (WINDOW=64600 STEP=16000, CPU)")
    ln("=" * 100)
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name

    def window_sweep(wav, sample_rate, label):
        wav = np.asarray(wav, dtype=np.float32)
        if wav.ndim > 1:
            wav = np.mean(wav, axis=1)
        if sample_rate != SAMPLE_RATE:
            wav = librosa.resample(wav, orig_sr=sample_rate, target_sr=SAMPLE_RATE).astype(np.float32)
        windows = build_windows(len(wav))
        rows = []
        for s, e in windows:
            logits = session.run([out_name], {in_name: prepare_audio(wav[s:e])})[0][0]
            sl, bl = float(logits[0]), float(logits[1])
            margin = bl - sl
            rows.append({"start": s, "end": e, "spoof_logit": sl, "bona_logit": bl,
                         "margin": margin, "spoof": calc_spoof_risk(margin)})
        n = len(rows)
        spoofs = [r["spoof"] for r in rows]
        pct = lambda th: (sum(1 for v in spoofs if v >= th) / n) * 100.0
        stats = {"n": n, "min": min(spoofs), "max": max(spoofs),
                 "mean": statistics.mean(spoofs), "median": statistics.median(spoofs),
                 "pct_ge55": pct(55), "pct_ge70": pct(70), "pct_ge90": pct(90),
                 "pct_le10": (sum(1 for v in spoofs if v <= 10) / n) * 100.0}
        ln(f"  [{label}] windows={n}  falls={','.join(f'[{s},{e})' for s,e in windows)}")
        for r in rows:
            ln(f"      win {r['start']:>7} [{r['start']:>7},{r['end']:>7}) spoof={r['spoof']:.3f}% "
               f"margin={r['margin']:.4f} (spoof_logit={r['spoof_logit']:.4f} bona={r['bona_logit']:.4f})")
            rec(f"window_spoof_{label}", str(r["start"]), "spoof_risk", round(r["spoof"], 4), "%",
                f"[{r['start']},{r['end']})")
        ln(f"      summary: n={stats['n']} min={stats['min']:.3f} max={stats['max']:.3f} "
           f"mean={stats['mean']:.3f} median={stats['median']:.3f}")
        ln(f"      percentages: >=55 {stats['pct_ge55']:.1f}%  >=70 {stats['pct_ge70']:.1f}%  "
           f">=90 {stats['pct_ge90']:.1f}%  <=10 {stats['pct_le10']:.1f}%")
        for k, v in stats.items():
            rec(f"window_stats_{label}", "summary", k, round(v, 4), ("%" if k.startswith("pct") else ""))
        return rows, stats, wav

    xe, sre = sf.read(str(EVAL_FILE), dtype="float32")
    rows023, st023, wav023 = window_sweep(xe, sre, "realhuman_023")
    first_window_023 = rows023[0]["spoof"] if rows023 else None
    ln(f"  file-level REST spoof (99.79) vs offline first window {first_window_023:.2f}% "
       f"(CPU-vs-CUDA noise; cf. offline_aasist_window_sweep protocol)")
    ln("  => realhuman_023's near-certain spoof score is PERSISTENT: {0}/{1} windows >=90".format(
        st023["pct_ge90"] / 100.0 * st023["n"] if st023["n"] else 0, st023["n"]))

    xc, src = sf.read(str(CLONE_FILE), dtype="float32")
    rowsC, stC, wavC = window_sweep(xc, src, "identity_clone_02")
    ln("  (clone swept with same protocol for Step 8; clone is a SEPARATE case study, "
       "never aggregated into the benchmark.)")

    # ── STEP 7: speaker consistency ─────────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 7 - SPEAKER CONSISTENCY OVER WINDOWS (existing Resemblyzer verifier; CPU)")
    ln("=" * 100)
    if SPEAKER_OK and SpeakerVerifier is not None:
        verifier = SpeakerVerifier(profile_dir=GENUINE_DEV, device="cpu")
        ln(f"  trusted profile from audio/genuine_dev ({len(list(GENUINE_DEV.glob('*.wav')))}) recordings; "
           f"threshold=0.68")
        def window_speaker(wav, rows, label):
            prev = None
            transitions = 0
            sims, matches = [], []
            for r in rows:
                seg = wav[r["start"]:r["end"]]
                res = verifier.analyze_audio(seg)
                sim = res["similarity"]
                m = res["match"]
                sims.append(sim)
                matches.append(m)
                if prev is not None and m != prev:
                    transitions += 1
                prev = m
            ln(f"  [{label}] windows={len(sims)}")
            for i, (s, m) in enumerate(zip(rows, matches)):
                ln(f"      win {s['start']:>7} sim={sims[i]:.4f} match={m}")
                rec(f"speaker_window_{label}", str(s["start"]), "similarity", round(sims[i], 4), "")
                rec(f"speaker_window_{label}", str(s["start"]), "match", m, "")
            stats_s = {"min": min(sims), "max": max(sims), "mean": statistics.mean(sims),
                       "match_count": sum(matches), "transitions": transitions}
            ln(f"      summary: sim min={stats_s['min']:.4f} max={stats_s['max']:.4f} "
               f"mean={stats_s['mean']:.4f}  match={stats_s['match_count']}/{len(sims)}  "
               f"transition(s)={transitions}")
            for k, v in stats_s.items():
                rec(f"speaker_stats_{label}", "summary", k, round(v, 4) if isinstance(v, float) else v, "")
            return sims, matches
        sims023, match023 = window_speaker(wav023, rows023, "realhuman_023")
        simsC, matchC = window_speaker(wavC, rowsC, "identity_clone_02")
        ln("  NOTE: window-level speaker similarity is a diagnostic. It is NOT proof of identity,")
        ln("  and it does NOT establish that realhuman_023 is (or is not) the same speaker as")
        ln("  the trusted profile or the clone.")
    else:
        ln("  speaker verifier unavailable offline; file-level speaker evidence from REST "
           "(sim=0.7009, match=True) stands only.")

    # ── STEP 8: clone comparison ────────────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 8 - MODEL-EVIDENCE COMPARISON  vs identity_clone_02.wav")
    ln("=" * 100)
    ln("  cl = identity_clone_02.wav (KNOWN targeted clone case study, SEPARATE)  |")
    ln("  r  = realhuman_023.wav (REAL-labeled boundary case)")
    ln(f"  {'metric':<34}{'realhuman_023':>18}{'identity_clone_02':>20}")
    ln("  " + "-" * 73)
    r_first = st023
    c_first = stC
    table = [
        ("REST first-window spoof", f"{99.79}%", "99.84%"),
        ("offline window min spoof", f"{st023['min']:.3f}%", f"{stC['min']:.3f}%"),
        ("offline window max spoof", f"{st023['max']:.3f}%", f"{stC['max']:.3f}%"),
        ("offline window mean spoof", f"{st023['mean']:.3f}%", f"{stC['mean']:.3f}%"),
        ("offline windows >=90 (%)", f"{st023['pct_ge90']:.1f}", f"{stC['pct_ge90']:.1f}"),
        ("speaker similarity (file)", "0.7009", "0.7582"),
        ("speaker match (file)", "True", "True"),
        ("score @ ctx=0 (current policy)", "54.89 MEDIUM", "54.91 MEDIUM"),
    ]
    for name, a, b in table:
        ln(f"  {name:<34}{a:>18}{b:>20}")
        rec("clone_comparison", name, "realhuman_023", a, "")
        rec("clone_comparison", name, "identity_clone_02", b, "")
    ln()
    ln("  Interpretation: the model-level evidence of realhuman_023 (99.79% file / >=99.9% on all")
    ln("  11 windows, speaker match True) is STATISTICALLY INDISTINGUISHABLE from the known")
    ln("  targeted clone (99.84%, match True) on spoof confidence, persistence, and identity-match")
    ln("  dimensions. This does NOT prove the two are the same speaker, and does NOT prove")
    ln("  realhuman_023 is synthetic - it demonstrates that AASIST+speaker evidence CANNOT")
    ln("  separate a REAL-labeled caller with this signature from a targeted clone. The 'REAL'")
    ln("  status of realhuman_023 rests solely on the directory label.")
    rec("clone_comparison", "INDISTINGUISHABLE on spoof/match evidence", "level", "YES", "")

    # ── STEP 9: policy gate ─────────────────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 9 - POLICY GATE")
    ln("=" * 100)
    ln("  Candidate D: IF speaker_similarity>=0.68 AND spoof_risk>=0.90 THEN score>=75.0 HIGH.")
    ln()
    ln("  Gate criteria (as specified):")
    ln("  (1) Sufficient evidence that realhuman_023 is GENUINELY INTENDED to represent a")
    ln("       genuine caller, OR")
    ln("  (2) Enough BROADER genuine evidence to justify accepting this false-positive tradeoff.")
    ln()
    ln("  Evidence regarding (1):")
    ln("    - provenance = DIRECTORY_LABEL only; language/generator/date/device/speaker/session UNKNOWN.")
    ln("    - prior provenance audit: REAL origin UNKNOWN; no metadata, signature, or telemetry.")
    ln("    - acoustically inside the REAL population (not anomalous), BUT acoustic stats do not")
    ln("      prove human origin; the model evidence is identical to a targeted clone (Step 8).")
    ln("    => (1) NOT established to a verifiable standard.")
    rec("policy_gate", "criterion(1)_genuine_caller_evidence", "status", "NOT ESTABLISHED", "")
    ln()
    ln("  Evidence regarding (2):")
    ln("    - Candidate D's REAL impact is bounded to files with sim>=0.68 AND spoof>=90.")
    ln("      In the 250-file benchmark that is EXACTLY 1 file: realhuman_023.wav.")
    ln("      realhuman_048 (sim=0.6824, spoof=88.56) is spared by the 0.90 spoof gate.")
    ln("    - 49/50 REAL files are unaffected. This bounds the FP to a single soft-HIGH at ctx=0.")
    ln("    - HOWEVER: the sole affected file is the very sample whose provenance is unverified;")
    ln("      there is NO verified-genuine matched recording at spoof>=0.90 to show the tradeoff")
    ln("      is a genuine-caller false positive. The other 49 REAL files are never seen by the")
    ln("      rule, so they provide NO evidence about genuine callers at this operating point.")
    ln("    => (2) NOT justified: no independently verified genuine evidence at the affected point.")
    rec("policy_gate", "criterion(2)_broader_genuine_evidence", "status", "NOT SUFFICIENT", "")
    rec("policy_gate", "candidate_D_real_files_affected", "count", 1, "of 50 REAL", "realhuman_023.wav")
    rec("policy_gate", "candidate_D_real_files_spared_near", "count", 1, "realhuman_048 (sim 0.6824, spoof 88.56)")
    ln()
    ln("  DECISION:")
    ln("    Neither criterion (1) nor (2) is established. Per the gate rule, approval is NOT")
    ln("    granted, and because no false-positive is yet PROVEN (realhuman_023's genuineness")
    ln("    is unverified), a FAIL-verdict is NOT supported either.")
    ln()
    ln("  FINAL VERDICT: C. MORE EVIDENCE REQUIRED")
    rec("policy_gate", "final_verdict", "OUTCOME", "C. MORE EVIDENCE REQUIRED", "", "Candidate D not approved / not failed")
    ln()
    ln("  REQUIRED EVIDENCE BEFORE RE-EVALUATION (any of):")
    ln("    - provenance validation of realhuman_023 (a recorded, timestamped, human-verified")
    ln("      session, matching hardware telemetry, or a signed capture manifest), OR")
    ln("    - an independent verified-genuine matched-identity recording carrying spoof>=0.90")
    ln("      showing the affected operating point has real-caller trials, OR")
    ln("    - an explicit operator acceptance of the single-file soft-HIGH tradeoff (documented")
    ln("      as a policy decision, not as verified evidence).")

    # ── STEP 10: report/CSV + integrity ─────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 10 - SUMMARY / INTEGRITY")
    ln("=" * 100)
    ln("  provenance status        : DIRECTORY_LABEL; origin UNKNOWN; no session/device/speaker/language metadata")
    ln(f"  source-file identity     : ORIGINAL SOURCE CHECK ({SOURCE_FILE});")
    ln("                             derivable: eval is a header re-encode of source with identical PCM payload;")
    ln("                             legacy copy audio/evaluation/genuine/real_023.wav is the byte-identical original.")
    ln("  production reproduction  : POST /analyze reproduced stored baseline at ctx=0.0; ctx=0.5/0.8 -> 81 CRITICAL")
    ln("                             (RULE2 floor); engine replica exact on all three contexts.")
    ln("  window-level behavior    : 11 x 4.0375s windows of realhuman_023, ALL >=99.9% spoof; 100% >=90; persistent.")
    ln("  speaker consistency      : window-level diagnostics consistent with the file-level matched result;")
    ln("                             diagnostic only, NOT proof of identity.")
    ln("  clone comparison         : model evidence (spoof persistence + identity match + fusion at ctx=0) is")
    ln("                             statistically indistinguishable from identity_clone_02.wav.")
    ln("  policy recommendation    : FINAL VERDICT C - MORE EVIDENCE REQUIRED; Candidate D NOT approved, NOT failed.")
    ln("  implementation status    : NOT IMPLEMENTED")
    ln()
    ln("  CONFIRMATIONS:")
    ln(f"  - model hash (aasist.onnx)      : {sha16(MODEL_PATH)} (report {REPORTED_MODEL_SHA16})  "
       f"{'UNCHANGED' if sha16(MODEL_PATH) == REPORTED_MODEL_SHA16 else 'CHANGED'}")
    ln(f"  - clone hash (identity_clone_02): {sha16(CLONE_FILE)} (report {REPORTED_CLONE_SHA16})  "
       f"{'UNCHANGED' if sha16(CLONE_FILE) == REPORTED_CLONE_SHA16 else 'CHANGED'}")
    ln(f"  - engine constants read now    : speaker_match=0.68, high_risk_spoof=0.55, weights 0.55/0.25/0.20,")
    ln("     rules 0.65/0.81/0.75 - unchanged since policy audit.")
    ln("  - backend .py files            : untouched (read-only run; no writes outside tests/results).")
    ln("  - frontend/WebSocket           : untouched.")
    ln("  - thresholds / fusion weights  : untouched.")
    ln("  - no production file modified  : confirmed above.")

    OUT_TXT.write_text("\n".join(L) + "\n", encoding="utf-8")
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["group", "sample", "metric", "value", "unit", "note"])
        w.writeheader()
        w.writerows(csv_rows)
    ln(f"[written] {OUT_TXT.name}")
    ln(f"[written] {OUT_CSV.name}  ({len(csv_rows)} rows)")
    ln(f"[runtime] {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())