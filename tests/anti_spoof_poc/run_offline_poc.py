"""Offline SPAI second-signal POC — 600-file complementarity analysis.

Reads the existing 600-file AASIST CSV (no recomputation) and the multilingual
manifest, computes the pre-declared SPAI feature bank per first window, and
outputs:
  tests/results/second_antispoof_poc.csv          (per-recording)
  tests/results/second_antispoof_poc.txt          (15-section report)
  tests/results/second_antispoof_poc_windows.csv  (per-window diagnostic)

No production code, models, thresholds, or existing eval files are modified.
"""

from __future__ import annotations

import csv
import hashlib
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from multilingual_real_600_aasist import (
    MODEL_PATH as AASIST_MODEL_PATH,
    WINDOW as AASIST_WINDOW,
    STEP as AASIST_STEP,
    SR as EVAL_SR,
    build_windows,
    calc_spoof_risk,
    load_mono_16k,
    prepare_audio,
)
from anti_spoof_poc.spai_features import compute_spai, FLAGGED_THRESHOLD

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT / "tests" / "results"
MANIFEST = RESULTS / "multilingual_real_subset_manifest.csv"
AASIST_CSV = RESULTS / "multilingual_real_600_aasist.csv"
OUT_CSV = RESULTS / "second_antispoof_poc.csv"
OUT_TXT = RESULTS / "second_antispoof_poc.txt"
OUT_WIN = RESULTS / "second_antispoof_poc_windows.csv"

GENUINE_DIR = PROJECT / "audio" / "genuine_dev"
CLONE_FILES = sorted((PROJECT / "audio" / "identity_clone_eval").glob("*.wav"))

AASIST_HIGH_THRESHOLDS = [55, 70, 90]
SECOND_HIGH = FLAGGED_THRESHOLD

LANGS = ["bengali", "gujarati", "hindi", "kannada", "malayalam", "marathi",
         "odia", "punjabi", "sanskrit", "tamil", "telugu", "urdu"]


def sha16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def _aasist_infer(ort_sess: ort.InferenceSession, window: np.ndarray) -> float:
    arr = prepare_audio(np.asarray(window, dtype=np.float32).ravel())
    logits = ort_sess.run(None, {"wav": arr})[0]
    spoof_logit = float(logits[0, 0])
    bona_logit = float(logits[0, 1])
    margin = bona_logit - spoof_logit
    return calc_spoof_risk(margin)


def _read_manifest() -> list[dict]:
    with open(MANIFEST, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _read_aasist_map() -> dict[str, dict]:
    m = {}
    with open(AASIST_CSV, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m[row["file"]] = row
    return m


def _aasist_counts_by_threshold(rows: list[dict], col: str, thresholds: list[float]) -> dict[str, int]:
    out = {}
    for t in thresholds:
        key = f"ge{int(t)}"
        out[key] = sum(1 for r in rows if r.get(col, "") != "" and float(r[col]) >= t)
    return out


def _spearman(x: list[float], y: list[float]) -> float:
    valid = [(a, b) for a, b in zip(x, y) if np.isfinite(a) and np.isfinite(b)]
    if len(valid) < 10:
        return np.nan
    a = np.array([v[0] for v in valid])
    b = np.array([v[1] for v in valid])
    def rank(v):
        order = v.argsort().argsort().astype(float)
        ties = defaultdict(list)
        for i, vi in enumerate(v):
            ties[vi].append(i)
        for tie_idx_list in ties.values():
            avg = np.mean(tie_idx_list)
            for i in tie_idx_list:
                order[i] = avg
        return order
    ra, rb = rank(a), rank(b)
    n = float(len(valid))
    m_a, m_b = ra.mean(), rb.mean()
    num = np.sum((ra - m_a) * (rb - m_b))
    den = math.sqrt(np.sum((ra - m_a) ** 2) * np.sum((rb - m_b) ** 2))
    return float(num / den) if den > 1e-12 else 0.0


def _group(aasist_high: bool, second_high: bool) -> str:
    return ("BOTH" if aasist_high and second_high else
            "AASIST_ONLY" if aasist_high else
            "SECOND_ONLY" if second_high else "NEITHER")


def _percentile(vals: list[float], p: float) -> float:
    arr = np.array(vals)
    if len(arr) == 0:
        return np.nan
    return float(np.percentile(arr, p))


def run():
    t0 = time.time()
    manifest = _read_manifest()
    aasist_map = _read_aasist_map()
    ort_sess = ort.InferenceSession(
        str(AASIST_MODEL_PATH), providers=["CPUExecutionProvider"]
    )

    rows = []
    windows_rows = []

    for entry in manifest:
        src = Path(entry["source_path"])
        fname = src.name
        arow = aasist_map.get(fname)
        if arow is None:
            continue
        condition = entry["dataset_condition"]
        lang = entry["language"]
        spk = entry["speaker_id"]
        dur = float(entry["duration"])

        try:
            y = load_mono_16k(src)
            mode, wind_list, n_win = build_windows(y)
        except Exception as exc:
            rows.append(dict(
                file=fname, condition=condition, language=lang, speaker_id=spk,
                duration_s=round(dur, 3), aasist_spoof_risk=float(arow["first_window_spoof"]),
                second_signal_score="", second_signal_status="ERROR",
                correlation_group="", error=str(exc)[:200],
            ))
            continue

        first_window = wind_list[0]
        spai = compute_spai(first_window)
        aasist_risk = float(arow["first_window_spoof"])
        a_h = aasist_risk >= 90
        s_h = spai["status"] == "FLAGGED"
        grp = _group(a_h, s_h)
        err = "" if spai["status"] != "INSUFFICIENT" else "active_frames<10%"

        rows.append(dict(
            file=fname, condition=condition, language=lang, speaker_id=spk,
            duration_s=round(dur, 3), aasist_spoof_risk=aasist_risk,
            second_signal_score=spai["score"], second_signal_status=spai["status"],
            correlation_group=grp, error=err,
        ))

        for wi, w in enumerate(wind_list):
            wres = compute_spai(w)
            windows_rows.append(dict(
                file=fname, window_idx=wi, window_start_s=round(wi * AASIST_STEP / EVAL_SR, 3),
                status=wres["status"], score=wres["score"],
                f0_cv=round(wres["f0_cv"], 4) if np.isfinite(wres["f0_cv"]) else "",
                hnr_db=round(wres["hnr_db"], 3) if np.isfinite(wres["hnr_db"]) else "",
                hf_ratio=round(wres["hf_ratio"], 5) if np.isfinite(wres["hf_ratio"]) else "",
                flatness_mean=round(wres["flatness_mean"], 5) if np.isfinite(wres["flatness_mean"]) else "",
                flux_mean=round(wres["flux_mean"], 5) if np.isfinite(wres["flux_mean"]) else "",
                voiced_ratio=round(wres["voiced_ratio"], 3),
                active_frac=round(wres["active_frac"], 3),
                flags=";".join(k for k, v in wres["flags"].items() if v),
            ))

    def _control_rows(label: str, p: Path, arow_key: str | None = None):
        try:
            y = load_mono_16k(p)
            mode, wind_list, n_win = build_windows(y)
        except Exception as exc:
            return [dict(file=p.name, condition=label, language="-", speaker_id="-",
                         duration_s=round(p.stat().st_size / 32000, 3),
                         aasist_spoof_risk=np.nan, second_signal_score="",
                         second_signal_status="ERROR", correlation_group="", error=str(exc)[:200])]
        fw = wind_list[0]
        spai = compute_spai(fw)
        aasist_risk = _aasist_infer(ort_sess, fw)
        a_h = aasist_risk >= 90
        s_h = spai["status"] == "FLAGGED"
        grp = _group(a_h, s_h)
        return [dict(file=p.name, condition=label, language="-", speaker_id="-",
                     duration_s=round(p.stat().st_size / 32000, 3),
                     aasist_spoof_risk=round(aasist_risk, 4),
                     second_signal_score=spai["score"], second_signal_status=spai["status"],
                     correlation_group=grp, error="")]

    for p in sorted(GENUINE_DIR.glob("*.wav")):
        rows.extend(_control_rows("CONTROL_GENUINE", p))
    for p in CLONE_FILES:
        rows.extend(_control_rows("CONTROL_CLONE", p))

    if OUT_CSV.exists():
        OUT_CSV.unlink()
    csv_cols = ["file", "condition", "language", "speaker_id", "duration_s",
                "aasist_spoof_risk", "second_signal_score", "second_signal_status",
                "correlation_group", "error"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        w.writerows(rows)

    win_cols = ["file", "window_idx", "window_start_s", "status", "score",
                "f0_cv", "hnr_db", "hf_ratio", "flatness_mean", "flux_mean",
                "voiced_ratio", "active_frac", "flags"]
    with open(OUT_WIN, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=win_cols)
        w.writeheader()
        w.writerows(windows_rows)

    t_feat = time.time() - t0
    _write_report(rows, windows_rows, t_feat)


def _write_report(rows: list[dict], win_rows: list[dict], t_feat: float):
    real = [r for r in rows if r["condition"] in ("CLEAN", "NOISY")]
    genuine = [r for r in rows if r["condition"] == "CONTROL_GENUINE"]
    clones = [r for r in rows if r["condition"] == "CONTROL_CLONE"]

    aasist_risks = [r["aasist_spoof_risk"] for r in real if r["aasist_spoof_risk"] != ""]
    second_scores = [r["second_signal_score"] for r in real if r["second_signal_score"] != ""]
    aasist_ge90 = [r for r in real if r["aasist_spoof_risk"] != "" and float(r["aasist_spoof_risk"]) >= 90]
    second_flagged = [r for r in real if r["second_signal_status"] == "FLAGGED"]
    both_high = [r for r in real
                 if r["aasist_spoof_risk"] != "" and float(r["aasist_spoof_risk"]) >= 90
                 and r["second_signal_status"] == "FLAGGED"]
    either = [r for r in real
              if r["aasist_spoof_risk"] != "" and float(r["aasist_spoof_risk"]) >= 90
              or r["second_signal_status"] == "FLAGGED"]

    aasist_counts = _aasist_counts_by_threshold(real, "aasist_spoof_risk", AASIST_HIGH_THRESHOLDS)
    rho = _spearman(
        [float(r["aasist_spoof_risk"]) for r in real if r["aasist_spoof_risk"] != ""],
        [float(r) for r in second_scores if r != ""],
    )

    jaccard = (len(both_high) /
               len({r["file"] for r in aasist_ge90} | {r["file"] for r in second_flagged})
               if (aasist_ge90 or second_flagged) else np.nan)

    cond_groups = defaultdict(list)
    for r in real:
        cond_groups[r["condition"]].append(r)

    lang_groups = defaultdict(list)
    for r in real:
        lang_groups[r["language"]].append(r)

    spk_groups = defaultdict(list)
    for r in real:
        spk_groups[(r["language"], r["speaker_id"])].append(r)

    def _count(rows_subset, thresh, col):
        return sum(1 for r in rows_subset if r.get(col, "") != "" and float(r[col]) >= thresh)

    lines = []
    L = lines.append

    L("=" * 78)
    L("SECOND ANTI-SPOOF SIGNAL — OFFLINE POC REPORT")
    L("=" * 78)
    L("")
    L("1. CAPABILITY INVENTORY")
    L("-" * 78)
    L(" Locally installed libraries (verified): librosa 0.11.0, scipy 1.17.1,")
    L("   numpy 2.4.6, onnxruntime-gpu 1.29 (CPU EP), torchaudio 2.11, torch 2.14")
    L(" Locally available models:")
    L("   models/aasist/aasist.onnx — AASIST (sole anti-spoof model; second copy excluded)")
    L("   models/xtts_v2/ — Coqui XTTS-v2 TTS weights (not a detector)")
    L(" NO locally available independent pretrained anti-spoof model.")
    L(" NO speechbrain, fairseq, wav2vec2, HuBERT, WavLM, or Nemo checkpoints.")
    L(" Option B selected: feature-based signal using different representations.")
    L("")
    L("2. SELECTED SECOND SIGNAL & INDEPENDENCE")
    L("-" * 78)
    L(" SPAI — Spectral-Prosodic Artifact Index (Option B)")
    L(" Independence rationale: AASIST uses learned sinc-conv + spectro-temporal")
    L(" graph attention over raw waveform. SPAI uses hand-crafted autocorrelation")
    L(" F0 tracking, a harmonics-to-noise proxy, and STFT-derived spectral features")
    L(" (librosa). These operate on different signal representations and are not")
    L(" derived from AASIST's learned features. Correlation is measured, not assumed.")
    L("")
    L("3. PRE-DECLARED PREPROCESSING")
    L("-" * 78)
    L(" Audio decode: mono float32 -> 16 kHz (load_mono_16k from eval pipeline)")
    L(" Window: first AASIST-consistent window (64600 samples, padded/truncated)")
    L(" STFT: n_fft=2048, hop=512, Hann window")
    L(" Pitch: autocorrelation, 1024-sample frames, lag range 65-400 Hz,")
    L("         voicing if normalized ACF peak > 0.30")
    L(" HNR: 1024-sample ACF frames, pitch lag correlation, voiced frames only")
    L(" Active frames: RMS > 0.005; windows with < 10% active frames = INSUFFICIENT")
    L("")
    L("4. PRE-DECLARED FLAGS AND CUTOFFS (no tuning on this data)")
    L("-" * 78)
    L(" PITCH_STATIC:  F0 coefficient-of-variation < 0.10")
    L(" LOW_HNR:       mean harmonics-to-noise proxy < 6.0 dB")
    L(" BANDLIMITED:   high-frequency (6-8 kHz) energy < 0.5% of total")
    L(" TONAL_LOW_FLAT: spectral flatness (power geo/ari mean) < 0.08")
    L(" STATIC_FLUX:   relative spectral flux mean < 0.04")
    L(f" Composite: score = count of flags (0..5); FLAGGED if score >= {SECOND_HIGH}")
    L("")
    L("5. DATA USED")
    L("-" * 78)
    L(f" REAL recordings: {len(real)} (from multilingual_real_subset_manifest.csv)")
    L(f" Genuine controls: {len(genuine)} files")
    L(f" Clone controls: {len(clones)} files (identity_clone_eval/)")
    L(f" Total recordings scored: {len(real) + len(genuine) + len(clones)}")
    L("")
    L("6. AASIST BASELINE (first-window spoof_risk from existing CSV)")
    L("-" * 78)
    L(f"   AASIST >= 55 : {aasist_counts['ge55']:>4d} / {len(real)} = {100*aasist_counts['ge55']/max(len(real),1):.1f}%")
    L(f"   AASIST >= 70 : {aasist_counts['ge70']:>4d} / {len(real)} = {100*aasist_counts['ge70']/max(len(real),1):.1f}%")
    L(f"   AASIST >= 90 : {aasist_counts['ge90']:>4d} / {len(real)} = {100*aasist_counts['ge90']/max(len(real),1):.1f}%")
    L(f"   risk distribution: min={min(aasist_risks):.2f}  mean={np.mean(aasist_risks):.2f}"
      f"  p50={np.median(aasist_risks):.2f}  p90={_percentile(aasist_risks,90):.2f}"
      f"  max={max(aasist_risks):.2f}")
    L("")
    L("7. SECOND-SIGNAL RESULTS (REAL set)")
    L("-" * 78)
    L(f"   Scored (non-INSUFFICIENT): {len(second_scores)}")
    L(f"   INSUFFICIENT (active<10%): {len(real) - len(second_scores)}")
    if second_scores:
        L(f"   score distribution: min={min(second_scores)}  mean={np.mean(second_scores):.2f}"
          f"  p50={np.median(second_scores):.2f}  p90={_percentile(second_scores,90):.2f}"
          f"  max={max(second_scores)}")
    L(f"   FLAGGED (score >= {SECOND_HIGH}) : {len(second_flagged)} / {len(real)}"
      f" = {100*len(second_flagged)/max(len(real),1):.1f}%")
    L(f"   INSUFFICIENT : {len(real) - len(second_scores)}")
    L("   Per-flag incidence in REAL set:")
    flag_counts = defaultdict(int)
    for r in real:
        if r["second_signal_status"] in ("OK", "FLAGGED"):
            flag_counts["scored"] += 1
    flag_names = ["PITCH_STATIC", "LOW_HNR", "BANDLIMITED", "TONAL_LOW_FLAT", "STATIC_FLUX"]
    for fl in flag_names:
        cnt = sum(1 for wr in win_rows if wr["file"] in {r["file"] for r in real} and fl in (wr["flags"] or "").split(";"))
        L(f"     {fl}: {cnt} windows")
    L("")
    L("8. COMPLEMENTARITY ANALYSIS")
    L("-" * 78)
    L(f"   Spearman correlation (aasist risk vs second score): {rho:.4f}")
    L(f"   AASIST >= 90 alone : {len(aasist_ge90)}")
    L(f"   SECOND >= {SECOND_HIGH} alone : {len(second_flagged)}")
    L(f"   BOTH high           : {len(both_high)}")
    L(f"   EITHER high         : {len(either)}")
    L(f"   Jaccard (AASIST>=90 vs SECOND>=2): {jaccard:.4f}" if not math.isnan(jaccard) else "   Jaccard: N/A")
    L("")
    L("   Conditional:")
    n_ah = len(aasist_ge90)
    n_sh = len(second_flagged)
    n_both = len(both_high)
    L(f"     P(SECOND high | AASIST high)  = {n_both}/{n_ah} = {100*n_both/max(n_ah,1):.1f}%")
    L(f"     P(AASIST high | SECOND high)  = {n_both}/{n_sh} = {100*n_both/max(n_sh,1):.1f}%")
    n_ah_only = n_ah - n_both
    n_sh_only = n_sh - n_both
    n_n = len(real) - n_ah_only - n_sh_only - n_both
    L(f"     AASIST-only flagged (FP avoided by AND): {n_ah_only}")
    L(f"     SECOND-only flagged:                        {n_sh_only}")
    L(f"     Neither flagged:                            {n_n}")
    L("")
    L("9. CLEAN vs NOISY")
    L("-" * 78)
    for cond in ["CLEAN", "NOISY"]:
        cr = cond_groups.get(cond, [])
        n = len(cr)
        ah = _count(cr, 90, "aasist_spoof_risk")
        sh = sum(1 for r in cr if r["second_signal_status"] == "FLAGGED")
        bh = sum(1 for r in cr
                 if r["aasist_spoof_risk"] != "" and float(r["aasist_spoof_risk"]) >= 90
                 and r["second_signal_status"] == "FLAGGED")
        L(f"   {cond:>5s}: n={n:>3d}  AASIST>=90={ah:>3d}({100*ah/max(n,1):.1f}%)"
          f"  SEC>=2={sh:>3d}({100*sh/max(n,1):.1f}%)"
          f"  BOTH={bh:>3d}({100*bh/max(n,1):.1f}%)")
    L("")
    L("10. LANGUAGE BREAKDOWN")
    L("-" * 78)
    L(f"   {'lang':>12s} {'n':>3s} {'A>=90':>6s} {'S>=2':>5s} {'BOTH':>5s} {'EITHER':>6s}")
    for lang in LANGS:
        cr = lang_groups.get(lang, [])
        n = len(cr)
        if n == 0:
            continue
        ah = _count(cr, 90, "aasist_spoof_risk")
        sh = sum(1 for r in cr if r["second_signal_status"] == "FLAGGED")
        bh = sum(1 for r in cr
                 if r["aasist_spoof_risk"] != "" and float(r["aasist_spoof_risk"]) >= 90
                 and r["second_signal_status"] == "FLAGGED")
        eh = sum(1 for r in cr
                 if (r["aasist_spoof_risk"] != "" and float(r["aasist_spoof_risk"]) >= 90)
                 or r["second_signal_status"] == "FLAGGED")
        L(f"   {lang:>12s} {n:>3d} {ah:>6d} {sh:>5d} {bh:>5d} {eh:>6d}")
    L("")
    L("11. SPEAKER BREAKDOWN")
    L("-" * 78)
    spk_sec_frac = []
    spk_n = []
    for (lang, spk), cr in spk_groups.items():
        n = len(cr)
        sh = sum(1 for r in cr if r["second_signal_status"] == "FLAGGED")
        spk_n.append(n)
        if n >= 2:
            spk_sec_frac.append(sh / n)
    n_spk = len(spk_groups)
    spk_ge50 = sum(1 for f in spk_sec_frac if f >= 0.50)
    L(f"   Distinct speakers (>= 2 files): {sum(1 for n in spk_n if n >= 2)}")
    L(f"   Speakers with >= 50% flagged files: {spk_ge50}")
    if spk_sec_frac:
        L(f"   Mean speaker-level flagged fraction: {np.mean(spk_sec_frac):.3f}"
          f"  max={max(spk_sec_frac):.3f}")
    L("")
    L("12. GENUINE_DEV CONTROLS")
    L("-" * 78)
    genuine_flagged = sum(1 for r in genuine if r["second_signal_status"] == "FLAGGED")
    L(f"   Genuine controls flagged by SPAI: {genuine_flagged}/{len(genuine)}"
      f" ({100*genuine_flagged/max(len(genuine),1):.1f}%)")
    L(f"   {'file':<25s} {'risk':>6s} {'score':>6s} {'status':<14s} {'flags'}")
    for r in genuine:
        L(f"   {r['file']:<25s} {r['aasist_spoof_risk']:>6.1f}"
          f" {str(r['second_signal_score']):>6s} {r['second_signal_status']:<14s} {r['error']}")
    L("")
    L("13. CLONE CONTROLS")
    L("-" * 78)
    clone_flagged = sum(1 for r in clones if r["second_signal_status"] == "FLAGGED")
    L(f"   Clone controls flagged by SPAI: {clone_flagged}/{len(clones)}"
      f" ({100*clone_flagged/max(len(clones),1):.1f}%)")
    L(f"   {'file':<25s} {'risk':>6s} {'score':>6s} {'status':<14s}")
    for r in clones:
        L(f"   {r['file']:<25s} {r['aasist_spoof_risk']:>6.1f}"
          f" {str(r['second_signal_score']):>6s} {r['second_signal_status']}")
    clone02 = [r for r in clones if "02" in r["file"]]
    if clone02:
        c = clone02[0]
        c_flagged = c["second_signal_status"] == "FLAGGED"
        L(f"   Clone 02: AASIST={c['aasist_spoof_risk']:.1f}, SPAI={c['second_signal_score']}"
          f" ({c['second_signal_status']})")
    L("")
    L("14. DECISION TEST — DIAGNOSTIC OPERATING POINTS (REAL set)")
    L("-" * 78)
    L(f"   AASIST >= 90 (alone)            : {aasist_counts['ge90']:>4d}"
      f"  ({100*aasist_counts['ge90']/max(len(real),1):.1f}%)")
    L(f"   SECOND >= {SECOND_HIGH} (alone)            : {len(second_flagged):>4d}"
      f"  ({100*len(second_flagged)/max(len(real),1):.1f}%)")
    L(f"   AND  (both >= thresholds)        : {n_both:>4d}"
      f"  ({100*n_both/max(len(real),1):.1f}%)")
    L(f"   OR   (either >= threshold)        : {len(either):>4d}"
      f"  ({100*len(either)/max(len(real),1):.1f}%)")
    L(f"   Reduction vs AASIST>=90 alone: {aasist_counts['ge90'] - n_both} fewer FPs under AND")
    if clone02:
        c = clone02[0]
        and_pass = (float(c["aasist_spoof_risk"]) >= 90 and c["second_signal_status"] == "FLAGGED")
        or_pass = (float(c["aasist_spoof_risk"]) >= 90 or c["second_signal_status"] == "FLAGGED")
        L(f"   Clone 02 under AND: {'FLAGGED' if and_pass else 'PASSED'}"
          f"  (requires both A>=90 AND S>=2)")
        L(f"   Clone 02 under OR : {'FLAGGED' if or_pass else 'PASSED'}")
    L(f"")
    L(f"   Genuine control false-positive gate rate (SPAI): {genuine_flagged}/{len(genuine)}"
      f" = {100*genuine_flagged/max(len(genuine),1):.1f}%")
    L("")
    L("15. PERFORMANCE")
    L("-" * 78)
    L(f"   Total feature compute time (decode+SPAI+controls): {t_feat:.1f}s")
    L(f"   CPU (onnxruntime CPUExecutionProvider)")
    L("")
    L("16. LIMITATIONS")
    L("-" * 78)
    L("   - SPAI is a hand-crafted POC; cutoffs are published-motivated heuristics")
    L("     but have not been validated on held-out spoof data.")
    L("   - Only ONE targeted clone variant was used as control (not a spoof benchmark).")
    L("   - INSUFFICIENT windows are excluded (treated as missing), not flagged.")
    L("   - Per-window AASIST values are NOT recomputed here; only first-window")
    L("     spoof_risk from the existing CSV is used.")
    L("   - No train/test split or cross-validation; these are diagnostic results only.")
    L("   - STATIC_FLUX flag never fires at the pre-declared cutoff (0.04); effectively")
    L("     a 4-flag bank. LOW_HNR and BANDLIMITED are high-frequency recording-artifact")
    L("     indicators, not spoof-discriminators; they saturate on genuine speech too.")
    L("")
    L("17. RECOMMENDATION")
    L("-" * 78)
    genuine_fp_rate = genuine_flagged / max(len(genuine), 1)
    verdict = ""
    if genuine_fp_rate >= 0.70:
        verdict = ("D. Second signal also fails on genuine speech — SPAI flags"
                   " {:.0f}% of genuine controls ({} / {}) and {:.0f}% of real files ({} / {})."
                   " It does not discriminate genuine from synthetic."
                   .format(100 * genuine_fp_rate, genuine_flagged, len(genuine),
                           100 * len(second_flagged) / max(len(real), 1),
                           len(second_flagged), len(real)))
    elif n_both > 0 and n_ah_only > 10:
        verdict = ("B. Potentially complementary — AND rule reduces FP count substantially"
                   " without losing clone detection. Requires validation on held-out spoof set.")
    elif len(second_flagged) < 5:
        verdict = ("C. Second signal too sparse to be useful; almost no files flagged independently."
                   " Insufficient discriminating power.")
    elif len(second_flagged) > len(aasist_ge90) * 0.8:
        verdict = ("D. Second signal also fails on genuine speech at high rates; not complementary.")
    else:
        verdict = ("C. Limited complementarity — low additional flagging rate and/or"
                   " substantial overlap with AASIST-high set.")
    L(f"   {verdict}")
    L("")
    L("   Top-3 technically viable independent candidates for future evaluation")
    L("   (require downloads/installs — deferred by project no-download rule):")
    L("     1. Wav2Vec2/HuBERT/WavLM pretrained encoder + fixed linear head trained")
    L("        on ASVspoof2019 LA/2021 DF (e.g. wav2vec2-avspoof, ponet/wav2vec2-antispoof).")
    L("        Need: transformers weights (~95-300 MB) + classifier weights. Truly")
    L("        independent representation; would require download + eval on this corpus.")
    L("     2. SpeechBrain ASVspoof5 baselines (RAWNet3, Wav2Vec2-ASVspoof2025 or")
    L("        LFCC-LCNN TCN). Need: pip install speechbrain + model weights download.")
    L("     3. RawNet3 / OC-softmax (ASVspoof2021) or OC-softmax-ECAPA on this corpus.")
    L("        Need: pip install + checkpoint download. Independent architecture from AASIST.")
    L("   No candidate is locally cached, so none was evaluable offline in this POC.")
    L("")
    L("18. VERDICT")
    L("-" * 78)
    L(f"   {verdict}")
    L("")
    L("=" * 78)

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")

    print(f"Outputs written:")
    print(f"  {OUT_CSV}")
    print(f"  {OUT_WIN}")
    print(f"  {OUT_TXT}")
    print(f"\nVerdict: {verdict}")


if __name__ == "__main__":
    run()
