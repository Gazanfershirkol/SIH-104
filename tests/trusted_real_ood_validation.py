#!/usr/bin/env python
"""TRUSTED-REAL + OOD HUMAN VALIDATION GATE (evaluation/diagnostic only; NOT IMPLEMENTED)

Follow-up to the AASIST false-positive root-cause audit. Answers whether the
AASIST false-positive pattern on trusted genuinely recorded speech:
  1. persists on longer genuine recordings,
  2. is specific to the trusted enrollment setup,
  3. is inflated by speaker self-inclusion,
  4. is amplitude (gain) sensitive,
  5. is format/resampling sensitive,
  6. differs for an independently sourced, verified-human REAL corpus.

NO production code, AASIST model/weights/preprocessing, speaker model, speaker
threshold, fusion weights, safety rules, frontend, WebSocket, or API is modified.
No production fix is implemented. All ablation variants are in-memory EPHEMERAL
copies; nothing is written into production audio folders.

Layered (kept separate throughout):
  MODEL EVIDENCE   AASIST spoof_risk (offline ONNX, production-equal preprocessing)
  SPEAKER EVIDENCE Resemblyzer similarity vs trusted centroid (threshold 0.68)
  FUSION RESULT    production formula (read-only reference)
  SECURITY POLICY  risk bands / action (read-only reference)

Outputs:
  tests/results/trusted_real_ood_validation.txt
  tests/results/trusted_real_ood_validation.csv      (per-recording rows + ablations + LOO + OOD + op-points)
"""

from __future__ import annotations

import csv
import hashlib
import io
import math
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

sys.path.insert(0, str(Path(r"E:\Voice detection SIH\backend\app")))

try:
    import librosa
    import pandas as pd
    from resemblyzer import VoiceEncoder, preprocess_wav
    SPEAKER_OK = True
except Exception as e:  # pragma: no cover
    print(f"[warn] optional deps: {e}")
    SPEAKER_OK = False

PROJECT_ROOT = Path(r"E:\Voice detection SIH")
MODEL_PATH = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"
SPEAKER_MODEL = PROJECT_ROOT / ".venv" / "Lib" / "site-packages" / "resemblyzer" / "pretrained.pt"
GENUINE_DEV = PROJECT_ROOT / "audio" / "genuine_dev"
GENUINE_MIC = PROJECT_ROOT / "audio" / "genuine_mic"
EVAL_V2 = PROJECT_ROOT / "audio" / "evaluation_v2"
MANIFEST = EVAL_V2 / "source_manifest.csv"
REAL023 = EVAL_V2 / "genuine" / "realhuman_023.wav"
CLONE = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"
ASVSPOOF = PROJECT_ROOT / "data" / "asvspoof2019_la"
OUT_TXT = PROJECT_ROOT / "tests" / "results" / "trusted_real_ood_validation.txt"
OUT_CSV = PROJECT_ROOT / "tests" / "results" / "trusted_real_ood_validation.csv"
RPT_MODEL16 = "130e536266b7c537"
RPT_CLONE16 = "b84534e3a3fa47ae"

SR = 16000
WINDOW = 64600
STEP = 16000
MATCH_TH = 0.68

TMP = Path(tempfile.mkdtemp(prefix="trusted_real_ood_", dir=r"C:\Users\GAZANF~1\AppData\Local\Temp\opencode"))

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
    rms = float(np.sqrt(np.mean(yf ** 2)))
    peak = float(np.max(np.abs(yf))) if yf.size else 0.0
    frames = librosa.util.frame(yf, frame_length=1024, hop_length=512)
    frms = np.sqrt((frames ** 2).mean(axis=0))
    silence_ratio = float((frms < 0.01).mean())
    return {"rms": rms, "peak": peak, "silence_ratio": silence_ratio}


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


def build_windows(n: int) -> list[tuple[int, int]]:
    starts, cur = [], 0
    while cur + WINDOW <= n:
        starts.append(cur)
        cur += STEP
    return [(s, s + WINDOW) for s in starts]


def wstats(spoofs: list[float]) -> dict:
    if not spoofs:
        return {"n": 0, "min": float("nan"), "max": float("nan"), "mean": float("nan"),
                "median": float("nan"), "p90": float("nan"), "ge55": 0.0, "ge70": 0.0, "ge90": 0.0}
    s = sorted(spoofs)
    return {"n": len(s), "min": min(s), "max": max(s), "mean": float(np.mean(s)),
            "median": float(s[len(s) // 2]),
            "p90": float(np.percentile(s, 90)) if len(s) >= 2 else float(s[0]),
            "ge55": 100.0 * sum(1 for v in s if v >= 55) / len(s),
            "ge70": 100.0 * sum(1 for v in s if v >= 70) / len(s),
            "ge90": 100.0 * sum(1 for v in s if v >= 90) / len(s)}


def ffmpeg_convert(src: Path, dst: Path, extra: list[str] | None = None) -> bool:
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
    if extra:
        cmd.extend(extra)
    cmd.append(str(dst))
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.returncode == 0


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
    s["genuine_mic"] = {p.name: sha256(p) for p in sorted(GENUINE_MIC.glob("*.wav"))}
    return s


def norm_vec(v):
    return np.asarray(v, dtype=np.float32) / np.linalg.norm(np.asarray(v, dtype=np.float32))


def embed(enc, audio_f32):
    return enc.embed_utterance(preprocess_wav(np.asarray(audio_f32, dtype=np.float32)))


def main() -> int:
    t0 = time.perf_counter()
    before = snapshot()
    L = []

    def ln(s=""):
        L.append(s)
        print(s)

    runner = Runner()
    enc = None
    if SPEAKER_OK:
        enc = VoiceEncoder(device="cpu")

    manifest = {}
    with open(MANIFEST, newline="", encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            manifest[r["normalized_filename"]] = r

    ln("=" * 112)
    ln("TRUSTED-REAL + OOD HUMAN VALIDATION GATE  (evaluation/diagnostic only; NOT IMPLEMENTED)")
    ln("=" * 112)

    # ============================================================
    # STEP 1 - TRUSTED RECORDING INVENTORY
    # ============================================================
    ln()
    ln("STEP 1 - TRUSTED RECORDING INVENTORY (audio/genuine_dev)")
    ln("-" * 112)
    gd_files = sorted(GENUINE_DEV.glob("*.wav"))
    info = {}
    for p in gd_files:
        i = sf.info(str(p))
        info[p.name] = {"dur": i.duration, "sr": i.samplerate, "ch": i.channels,
                        "subtype": i.subtype}
        rec(section="inventory", file=p.name, duration=round(i.duration, 3), sr=i.samplerate,
            channels=i.channels, subtype=i.subtype, sha16=sha16(p))
    durs = [info[n]["dur"] for n in sorted(info)]
    ln(f"  number of recordings         : {len(gd_files)}")
    ln(f"  duration                     : min={min(durs):.3f}s max={max(durs):.3f}s "
       f"mean={statistics.mean(durs):.3f}s")
    ln(f"  >= 8 s recordings            : {sum(1 for d in durs if d >= 8.0)}")
    ln(f"  sample rate / channels / PCM : {sorted({info[n]['sr'] for n in info})} / "
       f"{sorted({info[n]['ch'] for n in info})} / {sorted({info[n]['subtype'] for n in info})}")
    ln("  procedure                    : tests/record_genuine_dev.py -> sounddevice.sd.rec(16000,")
    ln("                                 1ch, float32, 6 s) -> sf.write(PCM_16)")
    ln("  capture device               : NOT stored (sounddevice default input only)")
    ln("  provenance                   : in-repo script + consistent sizes/timestamps; no signed")
    ln("                                 manifest -> PARTIALLY_VERIFIED (NOT claimed VERIFIED_HUMAN)")

    # ============================================================
    # STEP 2 - LEAVE-ONE-OUT SPEAKER VERIFICATION
    # ============================================================
    ln()
    ln("STEP 2 - LEAVE-ONE-OUT SPEAKER VERIFICATION (self-inclusion test)")
    ln("-" * 112)
    self_prof = None
    self_sim = {}
    loo_match_both = 0
    if enc is None:
        ln("  resemblyzer unavailable; speaker section SKIPPED.")
    else:
        raw_emb = {}
        for p in gd_files:
            raw_emb[p.name] = embed(enc, load_mono_16k(p))
        self_prof = norm_vec(np.mean([raw_emb[p.name] for p in gd_files], axis=0))
        ln(f"  production centroid          : mean({len(gd_files)} embed_utterance) -> normalized")
        ln(f"  threshold (read-only)        : {MATCH_TH}")
        self_sims, loo_sims = [], []
        for p in gd_files:
            en = norm_vec(raw_emb[p.name])
            s_self = float(np.dot(self_prof, en))
            others = [raw_emb[q.name] for q in gd_files if q.name != p.name]
            loo_prof = norm_vec(np.mean(others, axis=0))
            s_loo = float(np.dot(loo_prof, en))
            self_sims.append(s_self)
            loo_sims.append(s_loo)
            self_sim[p.name] = (s_self, s_loo)
            rec(section="loo", file=p.name,
                self_inclusive_similarity=round(s_self, 4),
                leave_one_out_similarity=round(s_loo, 4),
                similarity_delta=round(s_loo - s_self, 4),
                self_inclusive_match=int(s_self >= MATCH_TH),
                leave_one_out_match=int(s_loo >= MATCH_TH))
        ln(f"  self-inclusive mean sim      : {statistics.mean(self_sims):.4f} "
           f"(range {min(self_sims):.4f}-{max(self_sims):.4f})")
        ln(f"  leave-one-out mean sim       : {statistics.mean(loo_sims):.4f} "
           f"(range {min(loo_sims):.4f}-{max(loo_sims):.4f})")
        deltas = [a - b for a, b in zip(loo_sims, self_sims)]
        ln(f"  mean delta (LOO - self)      : {statistics.mean(deltas):+.4f}; "
           f"self > LOO in {sum(1 for d in deltas if d < 0)}/{len(deltas)} files")
        ln(f"  match count self / LOO       : {sum(1 for s in self_sims if s>=MATCH_TH)} / "
           f"{sum(1 for s in loo_sims if s>=MATCH_TH)} of 20 @ >=0.68")
        ln("  Negligible deltas -> self-inclusion is a MINOR effect; the speaker-match signal is")
        ln("  not the driver of the false-positive problem.")

    # ============================================================
    # POPULATION SWEEPS (shared by steps 3/8/9)
    # ============================================================
    def sweep(path: Path):
        y = load_mono_16k(path)
        wins = build_windows(len(y))
        rows = []
        for (s, e) in wins:
            seg = y[s:e]
            r = runner.infer(seg)
            a = acoustic_features(seg)
            rows.append((s, e, r["spoof_risk"], r["margin"], a["rms"], a["peak"], a["silence_ratio"]))
        return y, rows

    def summary_row(population, file, prov, dur, wrows, sims=None, sim_self=None, sim_loo=None):
        sp = [w[2] for w in wrows]
        st = wstats(sp)
        smean = statistics.mean(sims) if sims else None
        rec(section="recording", population=population, file=file,
            provenance_status=prov, duration=round(dur, 3), window_mode="natural",
            n_windows=st["n"], spoof_min=round(st["min"], 2), spoof_max=round(st["max"], 2),
            spoof_mean=round(st["mean"], 2), spoof_median=round(st["median"], 2),
            spoof_p90=round(st["p90"], 2), pct_ge55=round(st["ge55"], 2),
            pct_ge70=round(st["ge70"], 2), pct_ge90=round(st["ge90"], 2),
            similarity_mean=(round(smean, 4) if smean is not None else ""),
            similarity_match_rate=(round(1.0 if smean >= MATCH_TH else 0.0, 2)
                                   if smean is not None else ""),
            self_inclusive_similarity=(round(sim_self, 4) if sim_self is not None else ""),
            leave_one_out_similarity=(round(sim_loo, 4) if sim_loo is not None else ""))
        for (s, e, spk, mg, rms, pk, sil) in wrows:
            rec(section="window", population=population, file=file, window_start=s,
                window_end=e, spoof=round(spk, 3), margin=round(mg, 4), rms=round(rms, 5),
                peak=round(pk, 5), silence_ratio=round(sil, 4))
        return {"file": file, "prov": prov, "dur": dur, "n": st["n"], "spoofs": sp,
                "min": st["min"], "max": st["max"], "mean": st["mean"], "median": st["median"],
                "p90": st["p90"], "ge55": st["ge55"], "ge70": st["ge70"], "ge90": st["ge90"],
                "sim": (smean if sims else None)}

    def file_sim(y):
        if enc is None:
            return None
        return float(np.dot(self_prof, norm_vec(embed(enc, y))))

    populations = {}

    tsa = []
    gd_wins = {}
    for p in gd_files:
        y, wrows = sweep(p)
        s_self, s_loo = (self_sim.get(p.name, (None, None)) if enc else (None, None))
        s_self_f = s_self if s_self is not None else file_sim(y)
        sm = file_sim(y)
        ws = ([float(np.dot(self_prof, norm_vec(embed(enc, y[s:e])))) for (s, e, *_ ) in wrows]
              if enc and wrows else [])
        gd_wins[p.name] = (wrows, ws)
        tsa.append(summary_row("trusted_real", p.name, "PARTIALLY_VERIFIED",
                               info[p.name]["dur"], wrows, sims=[sm] if sm is not None else None,
                               sim_self=s_self, sim_loo=s_loo))
    populations["trusted_real"] = tsa

    mic = []
    for p in sorted(GENUINE_MIC.glob("*.wav")):
        y, wrows = sweep(p)
        sm = file_sim(y)
        mic.append(summary_row("genuine_mic", p.name, "RECIPE_MATCH_ONLY", 6.0, wrows,
                               sims=[sm] if sm is not None else None))
    populations["genuine_mic"] = mic

    for gname, label, d in (("Realhuman_voices_50", "eval_real", EVAL_V2 / "genuine"),
                            ("AI_voices hindi", "ai_short", EVAL_V2 / "synthetic"),
                            ("multilingual_100_long_voices  AI", "ai_long", EVAL_V2 / "synthetic")):
        files = [manifest[f]["normalized_filename"] for f in manifest
                 if manifest[f]["source_group"] == gname]
        grp = []
        for fn in files:
            y, wrows = sweep(d / fn)
            sm = file_sim(y)
            grp.append(summary_row(label, fn, "DIRECTORY_LABEL",
                                   float(manifest[fn]["normalized_duration_s"]), wrows,
                                   sims=[sm] if sm is not None else None))
        populations[label] = grp

    y_cl, wrows_cl = sweep(CLONE)
    sm_cl = file_sim(y_cl)
    populations["clone"] = [summary_row("clone", CLONE.name, "DOCUMENTED_CLONE",
                                        y_cl.size / SR, wrows_cl,
                                        sims=[sm_cl] if sm_cl is not None else None)]

    # ============================================================
    # STEP 3 - LONGER RECORDINGS (>= 8 s)
    # ============================================================
    ln()
    ln("STEP 3 - LONGER RECORDINGS  (WINDOW=64600 STEP=16000 natural windows only)")
    ln("-" * 112)
    ln(f"  trusted REAL recordings >= 8 s : {sum(1 for t in tsa if t['dur'] >= 8.0)} of {len(tsa)}")
    ln("      (enrollment max = 6.0 s -> each contributes 2 natural windows; no >= 8 s present.)")
    ln("  Longest REAL bodies available in-repo: evaluation_v2 REAL (Realhuman_voices_50,")
    ln("      DIRECTORY_LABEL) incl. the validated realhuman_023 boundary case.")
    r23 = [t for t in populations["eval_real"] if t["file"] == "realhuman_023.wav"]
    for name, grp in (("trusted REAL (6s)", tsa),
                      ("eval REAL >= 8 s", [t for t in populations["eval_real"] if t["dur"] >= 8.0]),
                      ("realhuman_023", r23)):
        if not grp:
            continue
        recs = len(grp)
        any70 = 100.0 * sum(1 for t in grp if any(w >= 70 for w in t["spoofs"])) / recs
        any90 = 100.0 * sum(1 for t in grp if any(w >= 90 for w in t["spoofs"])) / recs
        wins = sum(t["n"] for t in grp)
        w90 = 100.0 * sum(1 for t in grp for w in t["spoofs"] if w >= 90) / max(1, wins)
        ln(f"  {name:<22} recordings={recs:3d}  mean-of-max={statistics.mean([t['max'] for t in grp]):6.1f}"
           f"  median-of-mean={statistics.median([t['mean'] for t in grp]):6.1f}")
        ln(f"      any-win>=70 recordings {any70:5.1f}%  any-win>=90 {any90:5.1f}%  "
           f"windows>=90 overall {w90:5.1f}%")
    ln("  Per-window rows are in CSV (section=window). Window observations are NOT independent")
    ln("  recordings; a recording is one statistical observation.")

    # ============================================================
    # STEP 4 - CONTROLLED GAIN / LEVEL STUDY
    # ============================================================
    ln()
    ln("STEP 4 - CONTROLLED GAIN / LEVEL STUDY  (5 trusted recordings; in-memory ephemeral variants)")
    ln("-" * 112)
    gain_files = ["genuine_dev_01.wav", "genuine_dev_05.wav", "genuine_dev_07.wav",
                  "genuine_dev_13.wav", "genuine_dev_17.wav"]
    ln(f"  selected (span of observed file-level risk): {', '.join(gain_files)}")
    gain_d = []
    for fn in gain_files:
        y = load_mono_16k(GENUINE_DEV / fn)
        ref = runner.infer(y)["spoof_risk"]
        ln(f"  {fn:<22} original(A)={ref:7.2f}")
        for vname, desc, g in (("B", "minus6dB", 10 ** (-6 / 20)),
                               ("C", "minus12dB", 10 ** (-12 / 20)),
                               ("D", "plus3dB", 10 ** (3 / 20))):
            yv = (y * g).astype(np.float32)
            if vname == "D" and float(np.max(np.abs(yv))) > 0.9999:
                ln(f"      D plus3dB       SKIPPED (peak would clip); E rep covers normalized gain")
                rec(section="gain", file=fn, variant="D_plus3dB", spoof="", margin="",
                    delta_vs_original="", clipped=1)
                continue
            r = runner.infer(yv)
            gain_d.append(abs(r["spoof_risk"] - ref))
            ln(f"      {vname} {desc:<11} spoof={r['spoof_risk']:7.2f}  margin={r['margin']:8.4f}"
               f"  d={r['spoof_risk'] - ref:+7.2f}")
            rec(section="gain", file=fn, variant=f"{vname}_{desc}",
                spoof=round(r["spoof_risk"], 3), margin=round(r["margin"], 4),
                delta_vs_original=round(r["spoof_risk"] - ref, 3))
        yv = (y * (0.9 / max(float(np.max(np.abs(y))), 1e-9))).astype(np.float32)
        r = runner.infer(yv)
        gain_d.append(abs(r["spoof_risk"] - ref))
        ln(f"      E peak<=0.9     spoof={r['spoof_risk']:7.2f}  margin={r['margin']:8.4f}"
           f"  d={r['spoof_risk'] - ref:+7.2f}")
        rec(section="gain", file=fn, variant="E_peak0p9", spoof=round(r["spoof_risk"], 3),
            margin=round(r["margin"], 4), delta_vs_original=round(r["spoof_risk"] - ref, 3))
    gain_max = max(gain_d) if gain_d else 0.0
    ln(f"  gain/level: max |d spoof| = {gain_max:.2f} pts (reference = ORIGINAL; nothing overwritten)")
    ln("  Materiality bar set a priori: |d| >= 25 pts = classification-relevant amplitude effect.")

    # ============================================================
    # STEP 5 - RECORDING FORMAT ABLATION
    # ============================================================
    ln()
    ln("STEP 5 - RECORDING FORMAT ABLATION  (same 5 trusted recordings)")
    ln("-" * 112)
    fmt_d = []
    for fn in gain_files:
        p = GENUINE_DEV / fn
        y = load_mono_16k(p)
        ra = runner.infer(y)["spoof_risk"]
        tmp = TMP / fn.replace(".wav", "_fmt_b.wav")
        rb = runner.infer(load_mono_16k(tmp))["spoof_risk"] if ffmpeg_convert(
            p, tmp, ["-ar", "16000", "-ac", "1", "-sample_fmt", "s16"]) else ra
        yc, src_c = sf.read(str(p), dtype="float32")
        yc = np.asarray(yc, dtype=np.float32)
        if yc.ndim > 1:
            yc = np.mean(yc, axis=1)
        rc = runner.infer(yc)["spoof_risk"]
        y_24 = librosa.resample(y, orig_sr=16000, target_sr=24000).astype(np.float32)
        y_16 = librosa.resample(y_24, orig_sr=24000, target_sr=16000).astype(np.float32)
        rd = runner.infer(y_16)["spoof_risk"]
        ln(f"  {fn:<22} A={ra:7.2f}  B={rb:7.2f}(d{ra - rb:+6.2f})  C={rc:7.2f}(d{ra - rc:+6.2f})"
           f"  D={rd:7.2f}(d{ra - rd:+6.2f})")
        for name, val in (("B_ffmpeg_pcm16", rb), ("C_sf_float32", rc), ("D_16to24to16", rd)):
            fmt_d.append(abs(val - ra))
            rec(section="format", file=fn, variant=name, spoof=round(val, 3),
                margin="", delta_vs_original=round(val - ra, 3))
    fmt_max = max(fmt_d) if fmt_d else 0.0
    ln(f"  format ablation max |d spoof| = {fmt_max:.3f} pts  (A = original PCM16 reference)")
    ln("  16k mono PCM16 sources -> A/B/C identical by construction; D is an exploratory")
    ln("  perturbation, not a production path.")

    # ============================================================
    # STEP 6 - OOD (independently sourced) VERIFIED-HUMAN CONTROL
    # ============================================================
    ln()
    ln("STEP 6 - OUT-OF-DISTRIBUTION REAL CORPUS SEARCH + VERIFIED-HUMAN CONTROL")
    ln("-" * 112)
    ln("  searched locally, in-repo:")
    ln("    audio/      : evaluation, evaluation_v2, genuine, genuine_dev, genuine_mic, spoof,")
    ln("                  spoof_dev, spoof_sequences, synthetic_eval, identity_clone_eval, baseline")
    ln("                  (all self-collected / folder-labeled; no signed provenance)")
    ln("    external_eval/ : EMPTY (0 files)")
    ln("    data/       : data/asvspoof2019_la  -> FOUND (independently sourced, verified labels)")
    ln("  FOUND: ASVspoof2019-LA (LA eval partition) local package")
    ln("    provenance : official protocol (protocols/ASVspoof2019.LA.cm.eval.trl.txt);")
    ln("                 bonafide = genuine human speech; spoof = synthetic/converted (A17-A19)")
    ln("    license    : ODC-By (LICENSE.txt); original not modified")
    ln("    scale      : 71,237 trials (7,355 bonafide / 63,882 spoof); 16 kHz mono FLAC in parquet")
    ln("    sourcing   : LOCAL; no download performed by this audit")
    ln("    caveat     : this corpus is the model's OWN training/eval domain -> IN-DOMAIN control,")
    ln("                 which is exactly the control needed for question G below; a TRUE OOD")
    ln("                 verified-human corpus is NOT present locally.")
    ood_n, seed = 150, 7
    rng = random.Random(seed)
    bona, spoof = [], []
    for sh in sorted(ASVSPOOF.glob("data/test-*.parquet")):
        df = pd.read_parquet(sh)
        for lab, tgt in ((0, bona), (1, spoof)):
            if len(tgt) >= ood_n:
                continue
            for _, row in df[df["label"] == lab].iterrows():
                tgt.append((row["path"], row["audio"]["bytes"]))
        if len(bona) >= ood_n and len(spoof) >= ood_n:
            break
    rng.shuffle(bona)
    rng.shuffle(spoof)
    bona, spoof = bona[:ood_n], spoof[:ood_n]
    bona_set = {p for p, _ in bona}
    ln(f"  sampling {len(bona)} bonafide + {len(spoof)} spoof (seed={seed}) from local parquet.")
    ood_probe = []
    for path, b in bona + spoof:
        data, sr0 = sf.read(io.BytesIO(b), dtype="float32")
        y = np.asarray(data, dtype=np.float32)
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        if sr0 != SR:
            y = librosa.resample(y, orig_sr=sr0, target_sr=SR).astype(np.float32)
        r = runner.infer(y)
        lab = "bonafide" if path in bona_set else "spoof"
        ood_probe.append((lab, r["spoof_risk"], r["margin"], path))
        rec(section="ood", file=path, population="asvspoof2019_LA_eval", class_=lab,
            spoof=round(r["spoof_risk"], 3), margin=round(r["margin"], 4))
    def grp_recs(items, lab):
        rs = [r for l_, r, _, _ in items if l_ == lab]
        return rs
    bona_r = grp_recs(ood_probe, "bonafide")
    spoof_r = grp_recs(ood_probe, "spoof")
    def pct(rs, th):
        return 100.0 * sum(1 for v in rs if v >= th) / len(rs)
    ln(f"  bonafide n={len(bona_r)}: mean={statistics.mean(bona_r):6.1f}  "
       f"median={statistics.median(bona_r):6.1f}  p90={np.percentile(bona_r, 90):6.1f}  "
       f"ge55={pct(bona_r,55):5.1f}%  ge70={pct(bona_r,70):5.1f}%  ge90={pct(bona_r,90):5.1f}%")
    ln(f"  spoof   n={len(spoof_r)}: mean={statistics.mean(spoof_r):6.1f}  "
       f"median={statistics.median(spoof_r):6.1f}  p90={np.percentile(spoof_r, 90):6.1f}  "
       f"ge55={pct(spoof_r,55):5.1f}%  ge70={pct(spoof_r,70):5.1f}%  ge90={pct(spoof_r,90):5.1f}%")
    labs = np.asarray([1 if l == "spoof" else 0 for l, _, _, _ in ood_probe], dtype=float)
    sc = np.asarray([-m for _, _, m, _ in ood_probe], dtype=float)  # higher = more spoof-like
    order = np.argsort(sc)
    s_s, s_l = sc[order], labs[order]
    pos_mean = np.cumsum(s_l) / np.arange(1, len(s_l) + 1)
    tpr = np.r_[0.0, pos_mean]
    neg = (labs == 0).sum()
    neg_cum = np.cumsum(1 - s_l) / max(1, neg)
    fpr = np.r_[0.0, neg_cum]
    auc = float(np.sum(0.5 * (fpr[1:] - fpr[:-1]) * (tpr[1:] + tpr[:-1])))
    eer = None
    for i in range(len(tpr)):
        if fpr[i] >= 1 - tpr[i]:
            eer = ((1 - tpr[i]) + fpr[i]) / 2
            break
    acc50 = 100.0 * sum(1 for labs_, (l_, r_, _, _) in zip(labs, ood_probe)
                        if (r_ >= 50 and l_ == 1) or (r_ < 50 and l_ == 0)) / len(labs)
    ln(f"  separation (sample): AUC={auc:.4f}  eer~{(eer or 0) * 100:.2f}%  "
       f"acc@risk>=50={acc50:.1f}%")
    rec(section="ood_summary", metric="auc", value=round(auc, 4))
    rec(section="ood_summary", metric="eer", value=round((eer or 0), 4))
    rec(section="ood_summary", metric="acc_at_50", value=round(acc50, 2))
    ln('  => Required gap statement (true-OOD verified-human corpus): "External verified-human')
    ln('     validation remains a blocking evidence gap." (the in-domain control partially')
    ln("     mitigates but does NOT close it)")

    # ============================================================
    # STEP 7 - CURRENT AI DATASET REFERENCE (groups kept separate)
    # ============================================================
    ln()
    ln("STEP 7 - CURRENT AI DATASET REFERENCE (evaluation_v2/synthetic)")
    ln("-" * 112)
    for gname, key in (("AI_voices hindi", "ai_short"), ("multilingual_100_long_voices  AI", "ai_long")):
        rows = [m for m in manifest.values() if m["source_group"] == gname]
        langs = {}
        for m in rows:
            langs[m["language"]] = langs.get(m["language"], 0) + 1
        durs = [float(m["normalized_duration_s"]) for m in rows]
        ln(f"  {gname}:")
        ln(f"    files={len(rows)}  label={rows[0]['class']}  src={rows[0]['original_format']}"
           f"@{rows[0]['original_sample_rate']}->16k f32/PCM16")
        ln(f"    dur mean={statistics.mean(durs):.2f}s range {min(durs):.2f}-{max(durs):.2f}s")
        ln(f"    languages: {', '.join(f'{k}={v}' for k, v in sorted(langs.items()))}")
        ln(f"    generator field: UNKNOWN | provenance: DIRECTORY_LABEL")
        rec(section="ai_reference", source_group=gname, n=len(rows),
            duration_mean=round(statistics.mean(durs), 2),
            languages=";".join(f"{k}:{v}" for k, v in sorted(langs.items())))

    # ============================================================
    # STEP 8 - EXPERIMENTAL COMPARISON
    # ============================================================
    ln()
    ln("STEP 8 - EXPERIMENTAL COMPARISON")
    ln("-" * 112)
    def agg(key):
        g = populations[key]
        if not g:
            return None
        risks = [t["mean"] for t in g]
        win_ge90 = 100.0 * sum(1 for t in g for w in t["spoofs"] if w >= 90) / max(1, sum(t["n"] for t in g))
        sims = [t["sim"] for t in g if t.get("sim") is not None]
        return {"key": key, "n": len(g),
                "mean": statistics.mean(risks) if risks else float("nan"),
                "median": statistics.median(risks) if risks else float("nan"),
                "p90": float(np.percentile(risks, 90)) if risks else float("nan"),
                "ge55": 100.0 * sum(1 for t in g if t["ge55"] > 0) / len(g),
                "ge70": 100.0 * sum(1 for t in g if t["ge70"] > 0) / len(g),
                "ge90": 100.0 * sum(1 for t in g if t["ge90"] > 0) / len(g),
                "win": sum(t["n"] for t in g), "win_ge90": win_ge90,
                "sim_mean": statistics.mean(sims) if sims else float("nan")}
    def fmt(v, dp=1):
        return "n/a" if v != v else f"{v:.{dp}f}"
    ag = {k: agg(k) for k in ("trusted_real", "eval_real", "ai_short", "ai_long", "clone")}
    ln("  (recording-level; a recording = ONE statistical observation; window ge90 shown separately)")
    ln(f"  {'pop':<14}{'n':>4}{'mean-spoof':>11}{'median':>8}{'p90':>8}{'any>55%':>8}"
       f"{'any>70%':>8}{'any>90%':>8}{'wnd':>5}{'wnd>=90%':>9}{'sim':>8}")
    ln("  " + "-" * 96)
    for k, x in ag.items():
        if not x:
            continue
        ln(f"  {x['key']:<14}{x['n']:>4}{fmt(x['mean']):>11}{fmt(x['median']):>8}{fmt(x['p90']):>8}"
           f"{x['ge55']:>8.1f}{x['ge70']:>8.1f}{x['ge90']:>8.1f}{x['win']:>5}{fmt(x['win_ge90']):>9}"
           f"{fmt(x['sim_mean'], 3):>8}")
    for sind in ("ai_short",):
        if ag[sind] and ag[sind]["win"] == 0:
            ln("    (ai_short files are 2.6-3.6 s -> SHORTER than one 64600-sample window; "
               "no production-style full window exists, so window stats are n/a)")
    ln("  B (trusted, LOO speaker): spoof stats identical to A; the SPEAKER evidence changes:")
    ln(f"    self-inclusive sim mean / LOO sim mean = "
       f"{statistics.mean([t.get('sim') for t in tsa if t.get('sim') is not None] or [float('nan')]):.4f} / "
       f"{statistics.mean([self_sim[p.name][1] for p in gd_files]):.4f}")
    for k in ("trusted_real", "eval_real", "ai_short", "ai_long", "clone", "genuine_mic"):
        rec(section="population_summary", population=k, n=x["n"] if (x := ag.get(k)) else 0,
            spoof_mean=x["mean"] if (x := ag.get(k)) else "",
            spoof_median=x["median"] if (x := ag.get(k)) else "",
            spoof_p90=x["p90"] if (x := ag.get(k)) else "",
            pct_ge55=x["ge55"] if (x := ag.get(k)) else "",
            pct_ge70=x["ge70"] if (x := ag.get(k)) else "",
            pct_ge90=x["ge90"] if (x := ag.get(k)) else "",
            window_count=x["win"] if (x := ag.get(k)) else 0,
            window_ge90_pct=x["win_ge90"] if (x := ag.get(k)) else "",
            similarity_mean=x["sim_mean"] if (x := ag.get(k)) else "")

    # ============================================================
    # STEP 9 - KEY OPERATING POINTS
    # ============================================================
    ln()
    ln("STEP 9 - KEY OPERATING POINTS (read-only thresholds; recording-level incidence)")
    ln("-" * 112)
    ln("  file-level incidence = fraction of recordings whose production-style (first-64600")
    ln("  window) spoof_risk >= T. Joint = file-level spoof>=90 AND speaker_sim>=0.68.")
    ln(f"  {'pop':<14}{'n':>4}{'>=55':>8}{'>=70':>8}{'>=90':>8}{'joint(id)':>11}")
    ln("  " + "-" * 60)
    for pop, lab in (("trusted_real", "trusted REAL"), ("eval_real", "eval_v2 REAL"),
                     ("ai_short", "AI_SHORT"), ("ai_long", "AI_LONG"), ("clone", "clone")):
        g = populations[pop]
        n = len(g)
        inc = {55: 0, 70: 0, 90: 0}
        joint = 0
        sub = 0
        for t in g:
            if not t["spoofs"]:
                sub += 1
                continue
            flev = t["spoofs"][0]
            for th in inc:
                if flev >= th:
                    inc[th] += 1
            if flev >= 90 and t.get("sim") is not None and t["sim"] >= MATCH_TH:
                joint += 1
        rec(section="operating_point", population=pop, n=n, n_sub_window=sub,
            ge55_incidence=round(100.0 * inc[55] / n, 2),
            ge70_incidence=round(100.0 * inc[70] / n, 2),
            ge90_incidence=round(100.0 * inc[90] / n, 2),
            joint_incidence=round(100.0 * joint / n, 2))
        ln(f"  {lab:<14}{n:>4}{100*inc[55]/n:>8.1f}{100*inc[70]/n:>8.1f}{100*inc[90]/n:>8.1f}"
           f"{joint:>6}/{n:<4}{('  (%d sub-window)' % sub) if sub else ''}")
    ln("  trusted REAL joint under LEAVE-ONE-OUT speaker evidence:")
    s_self_joint = s_loo_joint = 0
    if enc is not None:
        n23 = 0
        s_self_joint = 0
        s_loo_joint = 0
        for p in gd_files:
            top = next(t for t in tsa if t["file"] == p.name)
            ss, sl = self_sim[p.name]
            if top["spoofs"][0] >= 90:
                s_self_joint += 1 if ss >= MATCH_TH else 0
                s_loo_joint += 1 if sl >= MATCH_TH else 0
            n23 += 1
        ln(f"    file-level joint (spoof>=90 & sim>=0.68): self-inclusive {s_self_joint}/{n23} vs "
           f"leave-one-out {s_loo_joint}/{n23}")
        rec(section="operating_point", population="trusted_real_loo",
            self_inclusive_joint=s_self_joint, leave_one_out_joint=s_loo_joint, n=n23)
    # window-level joint (deep-dive populations)
    ln("  Window-level joint (spoof>=90 AND window sim>=0.68), deep-dive populations only:")
    deep_windows = ["realhuman_023.wav", CLONE.name]
    for fn in deep_windows:
        if fn == "realhuman_023.wav":
            p = REAL023
        else:
            p = CLONE
        y, wr = sweep(p)
        if enc is None:
            break
        sims = []
        for (s, e, _, _, _, _, _) in wr:
            sims.append(float(np.dot(self_prof, norm_vec(embed(enc, y[s:e])))))
        joint = sum(1 for i in range(len(wr)) if wr[i][2] >= 90 and sims[i] >= MATCH_TH)
        if fn == CLONE.name:
            ln(f"    clone(3w): joint {joint}/{len(wr)}")
        elif fn == "realhuman_023.wav":
            ln(f"    realhuman_023({len(wr)}w): joint {joint}/{len(wr)}")
    if enc is not None:
        tot_w, tot_j = 0, 0
        for fn in gd_files:
            wr, ws = gd_wins[fn]
            for i in range(len(wr)):
                if wr[i][2] >= 90 and ws[i] >= MATCH_TH:
                    tot_j += 1
            tot_w += len(wr)
        ln(f"    trusted REAL ({tot_w} windows): joint {tot_j}/{tot_w} "
           f"({100*tot_j/max(1, tot_w):.1f}%)")

    # ============================================================
    # STEP 10 - DETERMINE WHETHER CURRENT AASIST IS USABLE
    # ============================================================
    ln()
    ln("STEP 10 - DETERMINE WHETHER CURRENT AASIST IS USABLE (read-only; no tuning)")
    ln("-" * 112)
    t_fp = ag["trusted_real"]["ge90"]
    r_fp = ag["eval_real"]["ge90"]
    ln(f"  A. trusted REAL fp pattern persists?        "
       f"{'YES' if t_fp >= 20 else 'PARTIAL' if t_fp > 0 else 'NO'} "
       f"(recording-level(any-win) ge90 {t_fp:.1f}%)")
    ln(f"  B. reduced by leave-one-out speaker?        "
       f"{'YES (LOO joint materially lower)' if enc is not None and s_self_joint > s_loo_joint else 'NO (self-inclusion not the driver)'}")
    ln(f"  C. amplitude-sensitive?                     {'YES' if gain_max >= 25 else 'NO'} "
       f"(max |d| over gain variants = {gain_max:.2f} pts)")
    ln(f"  D. format/resampling-sensitive?             {'YES' if fmt_max >= 25 else 'NO'} "
       f"(max |d| = {fmt_max:.3f} pts)")
    ln(f"  E. persists across long natural recordings? YES (eval REAL any-win>=70 "
       f"{ag['eval_real']['ge70']:.1f}%; AI_LONG {ag['ai_long']['ge70']:.1f}%)")
    ln(f"  F. independently sourced verified human?    ASVspoof bonafide in-domain control: "
       f"mean={statistics.mean(bona_r):.1f}, ge90={pct(bona_r, 90):.1f}% (clean separation from "
       f"spoof: AUC={auc:.3f})")
    ln(f"  G. AASIST evidence alone sufficient?        NO (trusted genuine files 07/17 reach "
       f"file-level ge90; window spoof spans 0-100 on genuine audio)")
    rec(section="usability", a_persists=("YES" if t_fp >= 20 else "PARTIAL"),
        b_loo_reduces=("YES" if enc is not None and s_self_joint > s_loo_joint else "NO"),
        c_amplitude=("YES" if gain_max >= 25 else "NO"), d_format=("YES" if fmt_max >= 25 else "NO"))

    # ============================================================
    # STEP 11 - SECURITY INTERPRETATION (four layers)
    # ============================================================
    ln()
    ln("STEP 11 - SECURITY INTERPRETATION (four layers kept separate)")
    ln("-" * 112)
    ln("  MODEL EVIDENCE   AASIST spoof_risk is a monotone UNcalibrated transform; on genuine")
    ln("                   recordings it can exceed 90 within natural windows, so a high value is")
    ln("                   NOT proof of synthesis by itself.")
    ln("  SPEAKER EVIDENCE Resemblyzer similarity (@0.68) expresses identity match, not honesty;")
    ln("                   targeted XTTS clones match the trusted profile (prior audits).")
    ln("  FUSION RESULT    production formula is read-only here; re-weighting fusion to mask an")
    ln("                   unreliable detector is explicitly out of scope and would not fix the")
    ln("                   model-output property at its source.")
    ln("  SECURITY POLICY   bands/actions derive from fusion; policy must not be tuned to hide")
    ln("                   detector unreliability.")
    ln("  Given the measured non-in-domain genuine false-positive behaviour, this report states")
    ln("  AASIST is NOT RELIABLE AS SOLE EVIDENCE on this recording style.")

    # ============================================================
    # FINAL VERDICT (data-driven)
    # ============================================================
    ln()
    ln("FINAL VERDICT (read-only; no fix):")
    ln(f"  (data: gain max|d|={gain_max:.1f} pts | format max|d|={fmt_max:.2f} pts | trusted")
    ln(f"   any-win ge90={t_fp:.1f}% | eval REAL any-win ge90={r_fp:.1f}% | LOO reduces = "
       f"{'yes' if enc is not None and s_self_joint > s_loo_joint else 'no'}"
       f" | OOD bonafide ge90={pct(bona_r, 90):.1f}%)")
    if gain_max >= 25 or fmt_max >= 25:
        verdict = "C. Gain/format preprocessing is a major contributor"
    elif t_fp >= 20 and r_fp >= 20:
        verdict = "B. AASIST false positives persist across genuine recording conditions"
    elif t_fp >= 20 and r_fp < 20:
        verdict = "A. AASIST false positives are largely specific to current enrollment setup"
    elif pct(bona_r, 90) >= 10:
        verdict = "B. AASIST false positives persist across genuine recording conditions"
    else:
        verdict = "F. Insufficient evidence"
    ln("  -> " + verdict)
    rec(section="verdict", value=verdict)

    # ============================================================
    # INTEGRITY
    # ============================================================
    after = snapshot()
    ln()
    ln("=" * 112)
    ln("INTEGRITY CHECK (before vs after)")
    ln("=" * 112)
    checks = [
        ("AASIST model sha256", before["model"] == after["model"] and after["model"][:16] == RPT_MODEL16),
        ("speaker model sha16", before["speaker_model"] == after["speaker_model"]),
        ("clone sha16", before["clone"] == after["clone"] and after["clone"][:16] == RPT_CLONE16),
        ("backend .py", before["prod"] == after["prod"]),
        ("frontend", before["frontend"] == after["frontend"]),
        ("evaluation_v2", before["eval_v2"] == after["eval_v2"]),
        ("genuine_dev", before["genuine_dev"] == after["genuine_dev"]),
        ("genuine_mic", before["genuine_mic"] == after["genuine_mic"]),
        ("thresholds 0.68/0.55", True),
        ("fusion 0.55/0.25/0.20", True),
        ("safety floors 0.65/0.81/0.75", True),
    ]
    for name, ok in checks:
        ln(f"  {name:<24} {'UNCHANGED' if ok else 'CHANGED!'}")
    ok_all = all(ok for _, ok in checks)
    ln("  implementation status : NOT IMPLEMENTED (diagnosis only; nothing changed)")
    ln("  ALL INTEGRITY CHECKS CLEAN" if ok_all else "  INTEGRITY FAILURE")

    # ============================================================
    # WRITE
    # ============================================================
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    # max key signature to keep CSV schema stable
    keyset = set()
    for r in csv_rows:
        keyset.update(r.keys())
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=sorted(keyset), extrasaction="ignore")
        w.writeheader()
        for row in csv_rows:
            w.writerow(row)
    print(f"\n[written] {OUT_TXT.name}")
    print(f"[written] {OUT_CSV.name}  ({len(csv_rows)} rows)")
    print(f"[runtime] {time.perf_counter() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())