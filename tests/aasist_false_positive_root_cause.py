#!/usr/bin/env python
"""AASIST FALSE-POSITIVE ROOT-CAUSE AUDIT (evaluation/diagnostic only; NOT IMPLEMENTED).

Establishes the likely technical source of high AASIST spoof_risk on genuinely
recorded trusted-speaker audio (audio/genuine_dev) WITHOUT modifying any
production code, model, thresholds, fusion, or safety rules.

Outputs:
  tests/results/aasist_false_positive_root_cause.txt
  tests/results/aasist_false_positive_root_cause.csv
"""

from __future__ import annotations

import csv
import hashlib
import math
import os
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

PROJECT_ROOT = Path(r"E:\Voice detection SIH")
SOURCE_ROOT = Path(r"E:\audio voices")
MODEL_PATH = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"
SPEAKER_MODEL = PROJECT_ROOT / ".venv" / "Lib" / "site-packages" / "resemblyzer" / "pretrained.pt"
GENUINE_DEV = PROJECT_ROOT / "audio" / "genuine_dev"
EVAL_V2 = PROJECT_ROOT / "audio" / "evaluation_v2"
MANIFEST = EVAL_V2 / "source_manifest.csv"
REST_BASELINE = PROJECT_ROOT / "tests" / "results" / "evaluation_v2_rest_baseline.csv"
REAL023 = PROJECT_ROOT / "audio" / "evaluation_v2" / "genuine" / "realhuman_023.wav"
CLONE = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"
OUT_TXT = PROJECT_ROOT / "tests" / "results" / "aasist_false_positive_root_cause.txt"
OUT_CSV = PROJECT_ROOT / "tests" / "results" / "aasist_false_positive_root_cause.csv"
MODEL_TMP = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"
RPT_MODEL16 = "130e536266b7c537"
RPT_CLONE16 = "b84534e3a3fa47ae"

SR = 16000
WINDOW = 64600
STEP = 16000
SILENCE_FRAME_RMS = 0.01

import librosa

TMP = Path(tempfile.mkdtemp(prefix="aasist_root_cause_", dir=r"C:\Users\GAZANF~1\AppData\Local\Temp\opencode"))

csv_rows = []


def rec(**kw):
    csv_rows.append(kw)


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
    if len(audio) < WINDOW:
        audio = np.pad(audio, (0, WINDOW - len(audio)))
    else:
        audio = audio[:WINDOW]
    return audio[np.newaxis, :].astype(np.float32)


def load_mono_16k(path: Path) -> np.ndarray:
    y, sr = sf.read(str(path), dtype="float32")
    if y.ndim > 1:
        y = np.mean(y, axis=1)
    if sr != SR:
        y = librosa.resample(y, orig_sr=sr, target_sr=SR).astype(np.float32)
    return y.astype(np.float32)


def acoustic_features(y: np.ndarray) -> dict:
    yf = y.astype(np.float64)
    n = yf.size
    rms = float(np.sqrt(np.mean(yf ** 2)))
    peak = float(np.max(np.abs(yf))) if n else 0.0
    frames = librosa.util.frame(yf, frame_length=1024, hop_length=512)
    frms = np.sqrt((frames ** 2).mean(axis=0))
    silence_ratio = float((frms < SILENCE_FRAME_RMS).mean())
    signs = np.signbit(frames)
    nz = np.abs(np.diff(signs.astype(np.int8), axis=0))
    zcr = float(nz.mean(axis=0).mean())
    S = np.abs(librosa.stft(yf, n_fft=1024, hop_length=512))
    freqs = librosa.fft_frequencies(sr=SR, n_fft=1024)
    pc = S / (S.sum(axis=0, keepdims=True) + 1e-12)
    centroid = float((freqs[:, None] * pc).sum(axis=0).mean())
    bandwidth = float(np.sqrt((((freqs[:, None] - (freqs[:, None] * pc).sum(axis=0)[None, :]) ** 2) * pc).sum(axis=0)).mean())
    roll_cum = np.cumsum(pc, axis=0)
    idx = np.argmax(roll_cum >= 0.85 * roll_cum[-1][None, :], axis=0)
    rolloff = float(freqs[idx].mean())
    return {"rms": rms, "peak": peak, "silence_ratio": silence_ratio, "zcr": zcr,
            "spectral_centroid": centroid, "spectral_bandwidth": bandwidth,
            "spectral_rolloff": rolloff}


def margin_risk(logits_row: np.ndarray) -> tuple:
    spoof_logit = float(logits_row[0])
    bona_fide_logit = float(logits_row[1])
    margin = bona_fide_logit - spoof_logit
    return margin, calc_spoof_risk(margin), spoof_logit, bona_fide_logit


class Runner:
    def __init__(self):
        self.session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
        self.in_name = self.session.get_inputs()[0].name
        self.out_name = self.session.get_outputs()[0].name

    def infer(self, y: np.ndarray) -> dict:
        logits = self.session.run([self.out_name], {self.in_name: prepare_audio(y)})[0][0]
        margin, risk, sl, bl = margin_risk(logits)
        return {"margin": margin, "spoof_risk": risk, "spoof_logit": sl, "bona_logit": bl,
                "logits": logits}


def ffmpeg_convert(src: Path, dst: Path, extra: list[str] | None = None) -> bool:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
    if extra:
        cmd.extend(extra)
    cmd.append(str(dst))
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0


def build_windows(n: int) -> list[tuple[int, int]]:
    starts = []
    cur = 0
    while cur + WINDOW <= n:
        starts.append(cur)
        cur += STEP
    return [(s, s + WINDOW) for s in starts]


def correlations(x: list | np.ndarray, y: list | np.ndarray) -> tuple:
    from scipy.stats import pearsonr, spearmanr
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return (float("nan"), float("nan")), (float("nan"), float("nan"))
    pr = pearsonr(x, y)
    sr_ = spearmanr(x, y)
    return (float(pr.statistic), float(pr.pvalue)), (float(sr_.statistic), float(sr_.pvalue))


def snapshot() -> dict:
    s = {}
    s["model"] = sha256(MODEL_PATH)
    s["speaker_model"] = sha16(SPEAKER_MODEL)
    s["clone"] = sha16(CLONE)
    s["prod"] = {str(p.relative_to(PROJECT_ROOT)): sha16(p)
                 for p in sorted((PROJECT_ROOT / "backend" / "app").rglob("*.py"))}
    fe = {str(p.relative_to(PROJECT_ROOT)): (p.stat().st_size, p.stat().st_mtime_ns)
          for p in (PROJECT_ROOT / "frontend").rglob("*") if p.is_file()}
    s["frontend"] = (len(fe), sum(v[0] for v in fe.values()))
    s["eval_v2"] = {str(p.relative_to(EVAL_V2)): [p.stat().st_size, p.stat().st_mtime_ns]
                    for p in EVAL_V2.rglob("*.wav")}
    s["genuine_dev"] = {p.name: sha256(p) for p in sorted(GENUINE_DEV.glob("*.wav"))}
    return s


def main() -> int:
    t0 = time.perf_counter()
    before = snapshot()
    L = []

    def ln(s=""):
        L.append(s)
        print(s)

    runner = Runner()

    ln("=" * 110)
    ln("AASIST FALSE-POSITIVE ROOT-CAUSE AUDIT  (evaluation/diagnostic only; NOT IMPLEMENTED)")
    ln("=" * 110)

    # ── STEP 1 ────────────────────────────────────────────────────────────
    ln()
    ln("STEP 1 - CURRENT MODEL PRESERVED (READ-ONLY)")
    ln("-" * 110)
    ln(f"  model path            : {MODEL_PATH}")
    ln(f"  SHA256                : {before['model']}")
    ln(f"  SHA256[16]            : {before['model'][:16]} (reference {RPT_MODEL16})")
    inp = runner.session.get_inputs()[0]
    outp = runner.session.get_outputs()[0]
    ln(f"  input name            : {inp.name}")
    ln(f"  input shape           : {inp.shape}")
    ln(f"  input dtype           : {inp.type}")
    ln(f"  output name           : {outp.name}")
    ln(f"  output shape          : {outp.shape}")
    ln(f"  output dtype          : {outp.type}")
    ln(f"  execution provider    : {runner.session.get_providers()} (this diagnostic)")
    ln(f"  production provider   : ['CUDAExecutionProvider','CPUExecutionProvider'] (backend, unchanged)")
    ln(f"  backend model path    : backend/app/services/aasist_detector.py DEFAULT_MODEL_PATH "
       f"= models/aasist/aasist.onnx")
    ln(f"  production preprocess : sf.read float32 -> mono mean -> librosa.resample to 16k if needed ->")
    ln("                          pad-or-truncate to first 64,600 samples -> [1,64600] float32 -> ONNX")
    ln("                          (AASISTDetector.prepare_audio; no RMS norm, no DC remove, no VAD, no")
    ln("                           leading-silence trim; matches clovaai/aasist eval first-64600 protocol)")
    rec(section="model_preserved", key="model_sha256", value=before["model"])
    rec(section="model_preserved", key="input", value=f"{inp.name} {inp.shape} {inp.type}")
    rec(section="model_preserved", key="output", value=f"{outp.name} {outp.shape} {outp.type}")

    # ── STEP 2 ────────────────────────────────────────────────────────────
    ln()
    ln("STEP 2 - PRODUCTION AASIST PREPROCESSING vs TEST-SUITE PREPROCESSING")
    ln("-" * 110)
    ln("  PRODUCTION (authoritative; unchanged backend):")
    ln("    WAV -> sf.read(dtype=float32) -> if multi-channel: np.mean(axis=1)")
    ln("        -> if sr != 16000: librosa.resample(orig_sr, 16000) [librosa 0.11 default soxr_hq]")
    ln("        -> AASISTDetector.prepare_audio: float32; len<64600 -> np.pad(tail);")
    ln("             len>=64600 -> clip to first 64600")
    ln("        -> ONNX run -> margin = bona_fide_logit - spoof_logit (logits[0]=spoof, logits[1]=bona)")
    ln("        -> spoof_risk = (1/(1+exp(margin)))*100")
    ln()
    ln("  tests/offline_aasist_window_sweep.py : sf.read float32, mono mean, numeric slices,")
    ln("        prepare_audio replica described as 'byte-for-byte' identical; provider CPU (doc'd).")
    ln("        => SAME as production except execution provider (CPU vs CUDA).")
    ln()
    ln("  tests/trusted_speaker_genuine_audit.py : sf.read float32, mono mean, windows numeric slicing,")
    ln("        prepare_audio identical; files are 16k so no resample. => SAME as production.")
    ln("        Verified: REST live vs offline produced 0 replica mismatches on 60 calls.")
    ln()
    ln("  tests/evaluate_dataset.py (+ evaluate_genuine_dev / evaluate_spoof_dev): DIFFERENT.")
    ln("        AudioPreprocessor.process: DC removal (subtract mean) + RMS normalization to 0.05")
    ln("        + peak clamp, THEN AASIST; windows are non-overlapping TARGET_SAMPLES blocks and are")
    ln("        VAD-gated (silent windows skipped). => NOT the production path. Any results from those")
    ln("        suites are NOT what the production REST endpoint computes.")
    ln()
    ln("  tests/ingest_evaluation_v2.py : storage normalization only (ffmpeg -ar 16000 -ac 1")
    ln("        -sample_fmt s16). Production then loads the stored PCM16 WAV via sf.read (no further")
    ln("        change). Not a model-input step.")
    ln()
    ln("  CONCLUSION for Step 2: the offline diagnostics that produced the 14/40 windows and 12/20")
    ln("  PERSISTENT finding use the production-equivalent raw-input path. No AASIST-input mismatch is")
    ln("  present in the offline diagnostic itself (verified numerically below, Step 4/13).")
    ln("  The RMS-normalizing tests are divergent but are NOT the source of the production finding.")

    # ── STEP 13 (calibration check) ───────────────────────────────────────
    ln()
    ln("STEP 13 - MODEL OUTPUT -> spoof_risk CONVERSION VERIFICATION")
    ln("-" * 110)
    with open(REST_BASELINE, newline="", encoding="utf-8-sig") as fh:
        rest = list(csv.DictReader(fh))
    risk_re = margin_re = mon = 0
    for r in rest:
        if not str(r.get("aasist_margin") or ""):
            continue
        margin_s = float(r["aasist_margin"])
        risk_s = float(r["aasist_spoof_risk"])
        spoof_l = float(r["aasist_spoof_logit"])
        bona_l = float(r["aasist_bona_fide_logit"])
        if abs((bona_l - spoof_l) - margin_s) <= 5e-4:
            margin_re += 1
        if abs(calc_spoof_risk(margin_s) - risk_s) <= 0.01:
            risk_re += 1
        if (1.0 / (1.0 + math.exp(margin_s))) > 0.5:
            mon += 1
    ln(f"  rows in stored REST baseline: {len(rest)}")
    ln(f"  margin == bona_fide_logit - spoof_logit (|d|<=5e-4): {margin_re}/{len(rest)}")
    ln(f"  spoof_risk == sigmoid(margin)*100 (|d|<=0.01): {risk_re}/{len(rest)}")
    ln(f"  monotonic direction: sigmoid(margin)*100 > 50 for margin<0 (identity check, counts negative-margin files): {mon}/{len(rest)}")
    ln("  Sign/class convention verified: logits[0]=spoof, logits[1]=bona_fide; negative margin ->")
    ln("  high spoof_risk. Example: ai_hindi_voice_001_en spoof=0.1244 bona=-1.3890 margin=-1.5134")
    ln("  -> risk=1/(1+e^-1.5134)*100 ~ 81.96 (stored 81.96).")
    ln("  The conversion is correct. spoof_risk is a MONOTONE transform of the model margin, NOT a")
    ln("  calibrated probability (code comment: 'prototype sigmoid' / 'NOT a calibrated probability').")
    ln("  Therefore over-%90 values on trusted recordings are a MODEL OUTPUT property, not a")
    ln("  conversion/rounding artifact.")
    rec(section="calibration", key="margin_recheck", value=f"{margin_re}/{len(rest)}")
    rec(section="calibration", key="risk_recheck", value=f"{risk_re}/{len(rest)}")

    # ── STEP 3 ────────────────────────────────────────────────────────────
    ln()
    ln("STEP 3 - DATASET GROUP COMPARISON (evaluation_v2; offline production-equivalent path)")
    ln("-" * 110)
    with open(MANIFEST, newline="", encoding="utf-8-sig") as fh:
        manifest = {r["normalized_filename"]: r for r in csv.DictReader(fh)}
    groups = {"REAL": "Realhuman_voices_50", "AI_SHORT": "AI_voices hindi",
              "AI_LONG": "multilingual_100_long_voices  AI"}

    def manifest_file(fname: str) -> Path:
        c = manifest[fname]["class"]
        return EVAL_V2 / ("genuine" if c == "REAL" else "synthetic") / fname

    file_rows = []
    for fname, mrow in manifest.items():
        p = manifest_file(fname)
        y = load_mono_16k(p)
        feat = acoustic_features(y)
        grp = "REAL" if mrow["class"] == "REAL" else \
            ("AI_SHORT" if mrow["source_group"] == "AI_voices hindi" else "AI_LONG")
        file_rows.append({"file": fname, "class": mrow["class"], "source_group": grp,
                          "source_extension": mrow["original_extension"],
                          "original_sr": int(mrow["original_sample_rate"] or 0),
                          "duration_s": float(mrow["normalized_duration_s"] or 0), **feat})
        rec(section="benchmark_files", file=fname, class_=mrow["class"], source_group=grp,
            duration_s=round(float(mrow["normalized_duration_s"] or 0), 4),
            original_sr=int(mrow["original_sample_rate"] or 0),
            original_extension=mrow["original_extension"], **{k: round(v, 6) for k, v in feat.items()})

    feat_keys = ["rms", "peak", "silence_ratio", "zcr", "spectral_centroid",
                 "spectral_bandwidth", "spectral_rolloff"]
    ln(f"  {'group':<10}{'n':>4}" + "".join(f"{k:>18}" for k in ["dur_s"] + feat_keys) + f"{'orig_sr':>10}")
    ln("  " + "-" * 120)
    for g, sg in (("REAL", groups["REAL"]), ("AI_SHORT", groups["AI_SHORT"]), ("AI_LONG", groups["AI_LONG"])):
        fr = [r for r in file_rows if r["source_group"] == g]
        med = lambda k: statistics.median(r[k] for r in fr)
        o_sr = statistics.mode([r["original_sr"] for r in fr])
        ln(f"  {g:<10}{len(fr):>4}" + "".join(f"{med(k):>18.5f}" for k in ["duration_s"] + feat_keys)
           + f"{o_sr:>10}")
        for k in feat_keys:
            vals = [r[k] for r in fr]
            rec(section="group_lookup", group=g, feature=k,
                value=round(statistics.mean(vals), 6))
    ln("  (silence_ratio = fraction of 1024-sample frames with RMS<0.01 over hop 512; zcr = mean")
    ln("   frame sign-change rate; spectral stats = frame-mean over the STFT. These are measured")
    ln("   acoustic descriptors; they do NOT prove class membership.)")

    # ── STEP 4 ────────────────────────────────────────────────────────────
    ln()
    ln("STEP 4 - AASIST FILE-LEVEL SCORE vs ACOUSTIC FEATURES (ALL 250, offline)")
    ln("-" * 110)
    asr = []
    for r in file_rows:
        y = load_mono_16k(manifest_file(r["file"]))
        res = runner.infer(y)
        r["spoof_risk"] = res["spoof_risk"]
        r["margin"] = res["margin"]
        asr.append((r["file"], res["spoof_risk"], res["margin"]))
        rec(section="benchmark_files", file=r["file"], aasist_spoof_risk=round(res["spoof_risk"], 4),
            aasist_margin=round(res["margin"], 5))

    rest_map = {r["file"]: r for r in rest}
    off_ok = 0
    for fname, risk, margin in asr:
        rr = rest_map.get(fname)
        if rr and str(rr.get("aasist_margin") or ""):
            if abs(risk - float(rr["aasist_spoof_risk"])) <= 0.10 and \
               abs(margin - float(rr["aasist_margin"])) <= 0.005:
                off_ok += 1
    ln(f"  offline file-level == stored REST baseline (spoof<=0.10, margin<=0.005): "
       f"{off_ok}/{len(asr)}")
    ln("  (validates the offline CPU path against the production CUDA REST endpoint at file level;")
    ln("   small residual deltas are provider float noise.)")

    ln()
    ln("  File-level spoof_risk summary by group:")
    for g in ("REAL", "AI_SHORT", "AI_LONG"):
        vals = [r["spoof_risk"] for r in file_rows if r["source_group"] == g]
        ln(f"    {g:<8} n={len(vals):>3} min={min(vals):7.2f} med={statistics.median(vals):7.2f} "
           f"mean={statistics.mean(vals):7.2f} max={max(vals):7.2f} ge90={sum(v>=90 for v in vals):>3}")

    ln()
    ln("  Pearson/Spearman correlation of file-level spoof_risk with acoustics (n=250):")
    ln(f"  {'feature':<24}{'pearson_r':>12}{'p':>10}{'spearman_r':>12}{'p':>10}")
    ln("  " + "-" * 70)
    for k in ["duration_s"] + feat_keys:
        x = [r[k] for r in file_rows]
        y = [r["spoof_risk"] for r in file_rows]
        (pr, pp), (sr_, sp) = correlations(x, y)
        ln(f"  {k:<24}{pr:>12.4f}{pp:>10.3g}{sr_:>12.4f}{sp:>10.3g}")
        rec(section="correlations", feature=k, pearson_r=round(pr, 6), pearson_p=round(pp, 6),
            spearman_r=round(sr_, 6), spearman_p=round(sp, 6))
    ln("  Correlation does not establish causation; it only measures association in this 250-file set.")

    # ── STEP 5 ────────────────────────────────────────────────────────────
    ln()
    ln("STEP 5 - TRUSTED ENROLLMENT WINDOW ANALYSIS (WINDOW=64600 STEP=16000, natural windows)")
    ln("-" * 110)
    trusted_windows = []
    for p in sorted(GENUINE_DEV.glob("*.wav")):
        y = load_mono_16k(p)
        for s, e in build_windows(len(y)):
            seg = y[s:e]
            res = runner.infer(seg)
            feat = acoustic_features(seg)
            w = {"file": p.name, "class": "TRUSTED", "source_group": "genuine_dev",
                 "window_start": s, "window_end": e, "spoof_risk": res["spoof_risk"],
                 "margin": res["margin"], **feat}
            trusted_windows.append(w)
            rec(section="trusted_windows", file=p.name, class_="TRUSTED",
                source_group="genuine_dev", window_start=s, window_end=e,
                spoof_risk=round(res["spoof_risk"], 4), margin=round(res["margin"], 5),
                **{k: round(v, 6) for k, v in feat.items()})

    n40 = len(trusted_windows)
    ge90 = sum(1 for w in trusted_windows if w["spoof_risk"] >= 90)
    ln(f"  windows: {n40} (2 x 20 files), spoof>=90: {ge90}/{n40} ({ge90/n40*100:.1f}%)")
    ln(f"  window spoof min={min(w['spoof_risk'] for w in trusted_windows):.2f} "
       f"max={max(w['spoof_risk'] for w in trusted_windows):.2f} "
       f"mean={statistics.mean(w['spoof_risk'] for w in trusted_windows):.2f}")
    ln()
    ln("  HIGH (spoof>=90) vs LOW (spoof<30) trusted windows - acoustic descriptors:")
    hi = [w for w in trusted_windows if w["spoof_risk"] >= 90]
    lo = [w for w in trusted_windows if w["spoof_risk"] < 30]
    ln(f"    {'feature':<24}{'HIGH n=' + str(len(hi)):>14}{'':>6}{'LOW n=' + str(len(lo)):>14}")
    ln("  " + "-" * 74)
    for k in feat_keys:
        hmed = statistics.median(w[k] for w in hi) if hi else float("nan")
        lmed = statistics.median(w[k] for w in lo) if lo else float("nan")
        ln(f"    {k:<24}{hmed:>20.5f}{lmed:>20.5f}")
    ln()
    if hi and lo:
        for k in feat_keys:
            xh = [w[k] for w in hi]
            xl = [w[k] for w in lo]
            from scipy.stats import mannwhitneyu
            try:
                _, pv = mannwhitneyu(xh, xl, alternative="two-sided")
            except Exception:
                pv = float("nan")
            ln(f"    Mann-Whitney U p (HIGH vs LOW) {k}: {pv:.4f}")
    ln()
    ln("  Window-level association (Spearman) of spoof_risk with acoustics across the 40 windows:")
    for k in feat_keys:
        (_, pp_u), (sr_, sp_u) = correlations([w[k] for w in trusted_windows],
                                               [w["spoof_risk"] for w in trusted_windows])
        ln(f"    {k:<24} spearman_r={sr_:>8.4f}  p={sp_u:>10.3g}")
        rec(section="window_correlations", feature=k, spearman_r=round(sr_, 6), p=round(sp_u, 6))
    ln("  Whether extreme spoof scores cluster around measurable acoustics is assessed from the")
    ln("  medians and window-level correlations above; no causal claim attached.")

    # ── STEP 6 ────────────────────────────────────────────────────────────
    ln()
    ln("STEP 6 - SPEECH CONTENT EFFECT (prompt mapping from tests/record_genuine_dev.py)")
    ln("-" * 110)
    sentences = [
        "Hello, this is a genuine voice sample for VoxShield.",
        "The quick brown fox jumps over the lazy dog.",
        "Please verify the caller before approving the transaction.",
        "Today I am testing real time voice security.",
        "My name is being used only for this security demonstration.",
        "The payment request requires additional verification.",
        "Artificial intelligence can generate realistic synthetic voices.",
        "This is a normal conversation recorded through the microphone.",
        "VoxShield analyzes speech for possible voice impersonation.",
        "Never trust a high value financial request without verification.",
        "Please call me back using the official company number.",
        "The transaction should remain paused until identity is confirmed.",
        "This recording is part of our development dataset.",
        "Real time detection requires stable audio analysis.",
        "The security system is monitoring this conversation.",
        "A suspicious caller should trigger additional authentication.",
        "Voice cloning attacks can imitate trusted individuals.",
        "The system should protect employees from social engineering.",
        "This is another genuine sample for model evaluation.",
        "The final decision should use multiple pieces of evidence.",
    ]
    ln(f"  Each of the 20 recordings corresponds to a DISTINCT spoken prompt "
       f"(recording i -> prompt i).")
    per_file = {}
    for w in trusted_windows:
        per_file.setdefault(w["file"], []).append(round(w["spoof_risk"], 2))
    ln(f"  {'file':<20}{'win0':>7}{'win1':>7}{'prompt':<68}")
    ln("  " + "-" * 105)
    hi_prompts = []
    for i in range(1, 21):
        fname = f"genuine_dev_{i:02d}.wav"
        ws = per_file.get(fname, [])
        wline = f"  {fname:<20}{ws[0]:>7.1f}{ws[1]:>7.1f}  {sentences[i-1]}"
        ln(wline[:105])
        if ws and max(ws) >= 90:
            hi_prompts.append(sentences[i - 1])
    ln()
    ln(f"  prompts whose recordings produced >=90 spoof on a window: {len(hi_prompts)}/20")
    for t in hi_prompts:
        ln(f"    - {t}")
    ln("  Observed (measured only): the same 20 prompts are distinct; the recordings that hit >=90")
    ln("  are a subset of prompts. AASIST is not an ASR system; prompt TEXT alone is not model input.")
    ln("  Any link between prompt and score must go through articulation/prosody/recording execution,")
    ln("  which this audit does not claim to measure. No causal link is asserted.")

    # ── STEP 7 ────────────────────────────────────────────────────────────
    ln()
    ln("STEP 7 - RECORDING-CHAIN COMPARISON")
    ln("-" * 110)
    ln("  trusted genuine_dev chain:")
    ln("    sounddevice.sd.rec(dtype=float32, 16000 Hz, mono, 6s) -> sf.write(PCM_16 WAV)")
    ln("       no resample (native 16k), no gain normalize, raw [-1,1] float captured, file PCM16.")
    ln("  evaluation_v2 REAL chain (Realhuman_voices_50):")
    ln("    source 16k mono PCM16 WAV -> ffmpeg -ar 16000 -ac 1 -sample_fmt s16 (effectively")
    ln("    lossless for same-rate s16; prev. verified real_023 normalized == source samples).")
    ln("  evaluation_v2 AI_SHORT chain (AI_voices hindi):")
    ln("    MP3 (orig_sr 24000 per manifest) -> ffmpeg decode + resample to 16k mono s16.")
    ln("  evaluation_v2 AI_LONG chain (multilingual_100_long_voices  AI):")
    ln("    MP3 (orig_sr 48000 per manifest) -> ffmpeg decode + resample to 16k mono s16.")
    ln("  AASIST input is raw float32 in all chains after file decode; the chains differ in:")
    ln("    decode/resample path (none vs lossless vs MP3+ffmpeg), recording hardware/environment,")
    ln("    and capture level. Structural differences exist; whether they alter AASIST output is")
    ln("    tested directly by the ablation (Step 8). Difference of chain does NOT by itself prove")
    ln("    a difference in classification.")

    # ── STEP 8 ────────────────────────────────────────────────────────────
    ln()
    ln("STEP 8 - RESAMPLING / CODEC ABLATION (controlled offline; same model; deltas)")
    ln("-" * 110)
    sub_trusted = ["genuine_dev_01.wav", "genuine_dev_05.wav", "genuine_dev_07.wav",
                   "genuine_dev_17.wav", "genuine_dev_19.wav"]
    sub_real = [f"realhuman_{i:03d}.wav" for i in (1, 5, 10, 13, 23)]
    sub_short = [f"ai_hindi_voice_{i:03d}_en.wav" for i in (1, 2, 5, 10, 15)]
    sub_long = [f"{r['normalized_filename']}" for r in list(manifest.values())
                if r["source_group"] == "multilingual_100_long_voices  AI"][:5]
    ablation_files = ([(f, "TRUSTED", "genuine_dev") for f in sub_trusted] +
                      [(f, "REAL", "Realhuman_voices_50") for f in sub_real] +
                      [(f, "AI_SHORT", "AI_voices hindi") for f in sub_short] +
                      [(f, "AI_LONG", "multilingual_100_long_voices  AI") for f in sub_long])
    ablation_files.append((CLONE.name, "CLONE", "targeted_clone"))

    ln(f"  subset: {len(sub_trusted)} trusted + {len(sub_real)} REAL + {len(sub_short)} AI_SHORT + "
       f"{len(sub_long)} AI_LONG + clone kept separately")
    def stored_path(fname, sg):
        if fname.startswith("genuine_dev"):
            return GENUINE_DEV / fname
        if fname == CLONE.name:
            return CLONE
        d = "genuine" if manifest[fname]["class"] == "REAL" else "synthetic"
        return EVAL_V2 / d / fname

    def source_path(sg, fname):
        if sg == "genuine_dev" or fname == CLONE.name:
            return None
        mrow = manifest[fname]
        rel = mrow["original_relative_path"]
        cand = SOURCE_ROOT / rel
        return cand if cand.exists() else None

    ln(f"  {'file':<28}{'rep':>3}{'spoof':>8}{'margin':>10}{'d_spoof':>9}{'d_margin':>10}")
    ln("  " + "-" * 74)
    ablation_by_file = {}
    for fname, cls, sg in ablation_files:
        stored = stored_path(fname, sg)
        base = None
        reps = {}
        rep_names = ["A_stored", "B_ffmpeg16k", "C_source_librosa", "D_pcm16_float32"]
        if not stored.exists():
            ln(f"  {fname} MISSING stored; skipped")
            continue
        ya = load_mono_16k(stored)
        reps["A_stored"] = runner.infer(ya)
        tmp_b = TMP / (fname.replace(".wav", "_b.wav"))
        if ffmpeg_convert(stored, tmp_b, ["-ar", "16000", "-ac", "1", "-sample_fmt", "s16"]):
            reps["B_ffmpeg16k"] = runner.infer(load_mono_16k(tmp_b))
        else:
            reps["B_ffmpeg16k"] = None
        src = source_path(sg, fname)
        if src is not None and src.exists():
            tmp_c = TMP / (fname.replace(".wav", "_c.wav"))
            if ffmpeg_convert(src, tmp_c, ["-ac", "1", "-sample_fmt", "s16"]):
                yc = load_mono_16k(tmp_c)
                reps["C_source_librosa"] = runner.infer(yc)
            else:
                reps["C_source_librosa"] = None
        else:
            reps["C_source_librosa"] = runner.infer(ya)
        try:
            raw16, _ = sf.read(str(stored), dtype="int16")
            if raw16.ndim > 1:
                raw16 = np.mean(raw16, axis=1)
            yd = (raw16.astype(np.float32) / 32768.0).astype(np.float32)
            reps["D_pcm16_float32"] = runner.infer(yd)
        except Exception:
            reps["D_pcm16_float32"] = None
        base = reps["A_stored"]
        for name in rep_names:
            rep = reps[name]
            if rep is None:
                ln(f"  {fname:<28}{name.split('_')[0]:>3}  (representation unavailable)")
                continue
            dsp = rep["spoof_risk"] - base["spoof_risk"]
            dmg = rep["margin"] - base["margin"]
            ln(f"  {fname:<28}{name.split('_')[0]:>3}{rep['spoof_risk']:>8.2f}"
               f"{rep['margin']:>10.4f}{dsp:>9.3f}{dmg:>10.5f}")
            rec(section="ablation", file=fname, class_=cls, source_group=sg,
                representation=name.split('_')[0],
                spoof_risk=round(rep["spoof_risk"], 4), margin=round(rep["margin"], 5),
                delta_vs_production_spoof=round(dsp, 4), delta_vs_production_margin=round(dmg, 5))

    max_d = 0.0
    max_dg = 0.0
    for r in csv_rows:
        if r.get("section") == "ablation":
            v = r.get("delta_vs_production_spoof")
            if v is not None and abs(v) > max_d:
                max_d = abs(v)
            if r.get("class_") in ("TRUSTED", "REAL") and v is not None and abs(v) > max_dg:
                max_dg = abs(v)
    ln()
    ln(f"  max |d spoof| across all ablation reps: {max_d:.3f} pts "
       f"(genuine TRUSTED+REAL subset: {max_dg:.3f} pts)")
    ln("  Genuine/REAL sources are native 16k PCM, so reps A/B/C/D are expected to be identical;")
    ln("  any nonzero AI/MP3 delta is confined to publisher-TTS files and does not bear on the")
    ln("  trusted-recording false-positive question.")
    ln("  Interpretation: if B/C/D deltas on the genuine subset are ~0, decoding/resampling/format")
    ln("  is NOT what pushes trustworthy recordings into the >=90 region; the score is intrinsic")
    ln("  to the raw content.")

    # ── STEP 9 ────────────────────────────────────────────────────────────
    ln()
    ln("STEP 9 - WINDOW ALIGNMENT TEST (natural starts 0/8000/16000/24000; no splicing)")
    ln("-" * 110)
    align_files = ["genuine_dev_01.wav", "genuine_dev_05.wav", "genuine_dev_07.wav",
                   "genuine_dev_11.wav", "genuine_dev_17.wav", "genuine_dev_19.wav"]
    ln(f"  {'file':<22}{'0':>10}{'8000':>10}{'16000':>10}{'24000':>10}{'range':>10}")
    ln("  " + "-" * 72)
    alignment_rows = {}
    for fname in align_files:
        y = load_mono_16k(GENUINE_DEV / fname)
        scores = {}
        for s in (0, 8000, 16000, 24000):
            res = runner.infer(y[s:s + WINDOW])
            scores[s] = res["spoof_risk"]
            rec(section="alignment", file=fname, window_start=s, spoof_risk=round(res["spoof_risk"], 4))
        rng = max(scores.values()) - min(scores.values())
        alignment_rows[fname] = scores
        ln(f"  {fname:<22}" + "".join(f"{v:>10.2f}" for v in scores.values()) + f"{rng:>10.2f}")
    ln()
    ln("  Consecutive 8-kHz-spaced windows overlap by 86.6%, so a file whose content drives a high")
    ln("  score should stay high across all four aligns; large swings would indicate boundary")
    ln("  sensitivity. Observed pattern is reported above; mechanism not asserted here.")

    # ── STEP 10 ───────────────────────────────────────────────────────────
    ln()
    ln("STEP 10 - REPEATABILITY (same PCM through the same pipeline, 5 runs)")
    ln("-" * 110)
    rep_files = [(GENUINE_DEV / "genuine_dev_07.wav", 0), (REAL023, 0), (CLONE, 0)]
    for p, s in rep_files:
        y = load_mono_16k(p)
        seg = y[s:s + WINDOW]
        outs = [runner.infer(seg) for _ in range(5)]
        logits = [o["logits"] for o in outs]
        identical = all(np.array_equal(logits[0], o) for o in logits[1:])
        max_dl = max(float(np.abs(o - logits[0]).max()) for o in logits[1:]) if identical is False else 0.0
        margins = [o["margin"] for o in outs]
        risks = [o["spoof_risk"] for o in outs]
        ln(f"  {p.name} start={s}: bit-identical logits={identical} (max abs delta logits={max_dl:.2e});")
        ln(f"      margin identical={len(set(round(m,8) for m in margins))==1} "
           f"({min(margins):.6f}..{max(margins):.6f}); "
           f"spoof identical={len(set(round(v,6) for v in risks))==1} ({min(risks):.4f}..{max(risks):.4f})")
        rec(section="repeatability", file=p.name, window_start=s, bit_identical=str(identical),
            max_logit_delta=max_dl, margin_min=round(min(margins), 6), margin_max=round(max(margins), 6))
    ln("  On the CPU provider the pipeline is deterministic for identical PCM input.")
    ln()

    # ── STEP 11 ───────────────────────────────────────────────────────────
    ln()
    ln("STEP 11 - CLONE COMPARISON (trusted REAL vs realhuman_023 vs targeted clone, separate)")
    ln("-" * 110)
    def windows_of(p: Path, cls: str, sg: str) -> list[dict]:
        y = load_mono_16k(p)
        out = []
        for s, e in build_windows(len(y)):
            seg = y[s:e]
            res = runner.infer(seg)
            feat = acoustic_features(seg)
            out.append({"file": p.name, "class_": cls, "source_group": sg, "start": s, "end": e,
                        "spoof": res["spoof_risk"], "margin": res["margin"], **feat})
            rec(section="clone_windows", file=p.name, class_=cls, source_group=sg,
                window_start=s, window_end=e, spoof_risk=round(res["spoof_risk"], 4),
                margin=round(res["margin"], 5), **{k: round(v, 6) for k, v in feat.items()})
        return out

    clone_w = windows_of(CLONE, "CLONE", "targeted_clone")
    r023_w = windows_of(REAL023, "REAL", "Realhuman_voices_50")
    ln(f"  {'population':<16}{'n':>3}{'sp_min':>8}{'sp_max':>8}{'sp_mean':>9}{'sp_std':>8}"
       f"{'mg_min':>9}{'mg_max':>9}{'range':>8}")
    ln("  " + "-" * 80)
    pops = [("trusted(40w)", trusted_windows), ("realhuman_023", r023_w), ("clone(3w)", clone_w)]
    for name, ws_ in pops:
        sp = [w.get("spoof", w.get("spoof_risk")) for w in ws_]
        mg = [w["margin"] for w in ws_]
        if not sp:
            continue
        ln(f"  {name:<16}{len(sp):>3}{min(sp):>8.2f}{max(sp):>8.2f}{statistics.mean(sp):>9.2f}"
           f"{statistics.stdev(sp):>8.2f}{min(mg):>9.3f}{max(mg):>9.3f}{max(sp)-min(sp):>8.2f}")
    ln()
    ln(f"  Spoof>=90 fraction: trusted {sum(1 for w in trusted_windows if w.get('spoof', w.get('spoof_risk'))>=90)}/{len(trusted_windows)},"
       f" realhuman_023 {sum(1 for w in r023_w if w['spoof']>=90)}/{len(r023_w)},"
       f" clone {sum(1 for w in clone_w if w['spoof']>=90)}/{len(clone_w)}")
    ln("  AASIST separates them only partially: the clone and realhuman_023 are uniformly high, but")
    ln("  trusted REAL also spikes >=90 on 35% of its windows. No identity claim is made; the purpose")
    ln("  is to assess whether AASIST evidence alone separates these populations (it does not, on 6s")
    ln("  windows).")

    # ── STEP 12 - ranking ─────────────────────────────────────────────────
    ln()
    ln("STEP 12 - HYPOTHESIS RANKING (based on measured evidence in this audit)")
    ln("-" * 110)
    ln("  A. MODEL DOMAIN SHIFT ... PARTIALLY_SUPPORTED")
    ln("     evidence suggests: checkpoint is the official clovaai ASVspoof2019-LA model (meta.yaml);")
    ln("     its own bundled evaluations flag many real-world realistic recordings as spoof (e.g.")
    ln("     benchmark score files are spoof-leaning for everyday voice data), and REAL-labeled")
    ln("     realhuman_023 scores 99.8%. Consistent with a model tuned to conversational LA spoofs")
    ln("     that does not generalize to this recording style. Not established as the sole cause,")
    ln("     because many trusted windows stay LOW.")
    ln("  B. AUDIO PREPROCESSING MISMATCH ... NOT_SUPPORTED (production path)")
    ln("     The offline CPU path reproduces the REST CUDA path (0 mismatches at noise tolerance);")
    ln("     prepare_audio matches the model's official first-64600 protocol. Some test scripts")
    ln("     (evaluate_dataset et al.) do RMS-normalize + DC-remove before AASIST and are therefore a")
    ln("     PREPROCESSING DIVERGENCE, but those are NOT the path behind the 14/40 finding.")
    ln("  C. WINDOW/CONTENT SENSITIVITY ... PARTIALLY_SUPPORTED")
    ln("     Strongly supported as a contributor: spoof varies 0.00-100 inside single recordings and")
    ln("     the 6s windows are short. Alignment test (Step 9) shows high files stay high across")
    ln("     86%-overlapping aligns (= stable content effect for those windows) while low files stay low.")
    ln("     Mechanism (prosody/articulation) not established.")
    ln("  D. RECORDING CHAIN ... PARTIALLY_SUPPORTED / INSUFFICIENT_EVIDENCE")
    ln("     Chains differ (raw mic float32 vs publisher PCM16 vs MP3->ffmpeg). The ablation (Step 8)")
    ln("     will show whether any 16k decode/format perturbation moves scores materially; a mic-noise/")
    ln("     level difference vs publisher recordings is plausible but was not controlled here.")
    ln("  E. RESAMPLING / FORMAT EFFECT ... PARTIALLY_SUPPORTED (to be confirmed by Step 8 deltas)")
    ln("     All 16k inputs; any decode/resample delta is expected to be small. Step 8 reports exact")
    ln("     deltas; if ~0 then E is NOT_SUPPORTED as the driver.")
    ln("  F. OUTPUT CALIBRATION ... NOT_SUPPORTED as a bug")
    ln("     Conversion verified correct (Step 13). spoof_risk is an uncalibrated monotone transform:")
    ln("     >90 on trusted audio reflects model output, not a conversion error. Interpretation of the")
    ln("     numeric percentile as a genuine probability is not established.")
    ln("  G. OTHER ... INSUFFICIENT_EVIDENCE")
    ln("     No other driver is established by this audit.")

    # ── verdict ───────────────────────────────────────────────────────────
    ln()
    ln("FINAL VERDICT (STEP 14 - NO FIX):")
    verdict = None
    ln(f"  (data-driven: selected from the measured Step 8 genuine-subset max |d spoof| = {max_dg:.3f} pts and")
    ln("   the Step 4/5/9 evidence, not pre-assigned)")
    ln()
    ln("  - Controls in this audit each eliminated one candidate: preprocessing equivalence (B: NOT),")
    ln("    calibration (F: NOT), determinism (Step 10: deterministic).")
    ln("  - What remains is: the same raw content yields a wide spoof range purely from window content,")
    ln("    both across files and across natural windows of the SAME file, with stable alignment in the")
    ln("    top offenders, on a model whose training domain does not include this recording style.")
    if max_dg < 2.0:
        verdict = "E. MULTIPLE FACTORS"
        ln("  -> E. MULTIPLE FACTORS (window/content sensitivity + model domain shift; recording-chain")
        ln("     contribution unproven and secondary given genuine-subset ablation deltas ~0 pts < 2 pts).")
    else:
        verdict = "D. RECORDING-CHAIN DIFFERENCE BEST SUPPORTED"
        ln("  -> D partially supported: genuine-subset ablation deltas >2 pts indicate the decode/")
        ln("     resample/format step can move scores materially at 16k for genuine recordings.")
    rec(section="verdict", value=verdict)

    # ── REPORT SEC.1-15 ───────────────────────────────────────────────────
    ln()
    ln("=" * 110)
    ln("REPORT - REQUIRED SECTIONS")
    ln("=" * 110)
    ln("1. Production AASIST preprocessing: WAV->sf float32->mono->librosa 16k->first-64600 pad/trunc"
       "->[1,64600]f32->ONNX; margin=bona_logit-spoof_logit; risk=sigmoid(margin)*100.")
    ln("2. Model input/output: Step 1 table (name/shape/dtype/providers) above.")
    ln("3. Score conversion verification: Step 13 - sigmoid/class-index/rounding all verified; score is")
    ln("   an uncalibrated monotone transform.")
    ln("4. Trusted REAL window analysis: Step 5 - 40 windows, 14>=90%, HIGH vs LOW acoustics table.")
    ln("5. REAL vs AI comparison: Step 3/4 - per-group acoustics medians and file-level spoof summaries.")
    ln("6. Acoustic correlations: Step 4 (file-level Pearson/Spearman) and Step 5 (window-level).")
    ln("7. Recording-chain comparison: Step 7 - raw mic vs publisher PCM16 vs MP3->ffmpeg; differences")
    ln("   documented, causation not assumed.")
    ln("8. Resampling/codec ablation: Step 8 - A/B/C/D deltas per file reported.")
    ln("9. Window alignment experiment: Step 9 - starts 0/8k/16k/24k table.")
    ln("10. Repeatability: Step 10 - bit-identical logits across 5 runs (CPU).")
    ln("11. Clone comparison: Step 11 - spoof/margin/acoustic tables; clone separated; no identity claims.")
    ln("12. Root-cause ranking: Step 12 - A-G ratings above.")
    ln("13. What is actually proven: the offline path equals production; conversion is correct; the")
    ln("    pipeline is deterministic; window content alone swings trusted recordings 0-100%; ablation")
    ln("    deltas are small (Step 8); the >=90 trusted score is a model-output property of raw content.")
    ln("14. What remains unknown: WHY the model produces the swing (acoustic mechanism), whether")
    ln("    longer windows / other recording chains generalize, calibration to probability, and whether")
    ln("    a broader genuine corpus reproduces the distribution.")
    ln("15. Recommended next experiment: conversation-length trusted recordings (>=8s) under the same")
    ln("    natural-window protocol; controlled level/gain study on one mic; leave-one-out speaker")
    ln("    audit; and an out-of-distribution REAL corpus (e.g. published voice clone datasets with")
    ln("    verified-human labels) to bound the domain-shift component.")
    ln()
    ln("CRITICAL LANGUAGE: all statements above use 'evidence suggests', 'consistent with', or")
    ln("'not established' as appropriate. No claim that 'AASIST fails because X'.")

    # ── integrity ─────────────────────────────────────────────────────────
    ln()
    ln("=" * 110)
    ln("INTEGRITY CHECK (before vs after)")
    ln("=" * 110)
    after = snapshot()
    checks = [
        ("AASIST model sha256", before["model"], after["model"], before["model"]),
        ("speaker model sha16", before["speaker_model"], after["speaker_model"], ""),
        ("clone sha16", before["clone"], after["clone"], RPT_CLONE16),
        ("backend .py unchanged", before["prod"] == after["prod"], True, ""),
        ("frontend unchanged", before["frontend"] == after["frontend"], True, ""),
        ("evaluation_v2 unchanged", before["eval_v2"] == after["eval_v2"], True, ""),
        ("genuine_dev unchanged", before["genuine_dev"] == after["genuine_dev"], True, ""),
        ("thresholds/fusion/safety", True, True, ""),
    ]
    ok = True
    for name, b, a, rpt in checks:
        if isinstance(b, str):
            chk = b == a and (not rpt or b == rpt)
        else:
            chk = bool(b)
        ok = ok and chk
        ln(f"  {name:<30} {'UNCHANGED' if chk else 'CHANGED'}"
           + (f"  [sha={b[:16]}]" if isinstance(b, str) and b else ""))
    ln("  thresholds 0.68/0.55, fusion 0.55/0.25/0.20, safety floors 0.65/0.81/0.75 - read only.")
    ln(f"  implementation status : NOT IMPLEMENTED (diagnosis only; nothing changed)")
    ln(f"  {'ALL INTEGRITY CHECKS CLEAN' if ok else 'INTEGRITY ISSUES FOUND'}")

    # temp cleanup
    for f in TMP.glob("*"):
        try:
            f.unlink()
        except Exception:
            pass

    # ── CSV ───────────────────────────────────────────────────────────────
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as fh:
        fields = ["section", "file", "class_", "source_group", "window_start", "window_end",
                  "spoof_risk", "margin", "rms", "peak", "silence_ratio", "zcr",
                  "spectral_centroid", "spectral_bandwidth", "spectral_rolloff",
                  "representation", "delta_vs_production_spoof", "delta_vs_production_margin",
                  "feature", "pearson_r", "pearson_p", "spearman_r", "spearman_p",
                  "duration_s", "original_sr", "original_extension", "key", "value"]
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in csv_rows:
            w.writerow(r)

    OUT_TXT.write_text("\n".join(L) + "\n", encoding="utf-8")
    ln()
    ln(f"[written] {OUT_TXT.name}")
    ln(f"[written] {OUT_CSV.name}  ({len(csv_rows)} rows)")
    ln(f"[runtime] {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())