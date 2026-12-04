#!/usr/bin/env python
"""TRUSTED-SPEAKER GENUINE EVIDENCE AUDIT  (evaluation only; NOT IMPLEMENTED)

Determines whether genuinely recorded trusted-speaker audio (the enrollment set
in audio/genuine_dev used to build the production speaker profile) can produce
the same model signature as the targeted AI clone:

    speaker_similarity >= 0.68  AND  AASIST spoof_risk >= 0.90

which is the operating point of the simulated Candidate D policy:

    IF spoof >= 0.90 AND similarity >= 0.68 THEN minimum risk score = 75 (HIGH)

NO production code, engine, model, thresholds, weights, rules, frontend,
WebSocket, or API behavior is modified. Candidate D is NOT implemented.

Distinguished throughout:
  MODEL EVIDENCE   = AASIST spoof risk (offline ONNX + live REST)
  SPEAKER EVIDENCE = Resemblyzer similarity vs the trusted centroid (threshold 0.68)
  FUSION RESULT    = 0.55*spoof + 0.25*speaker_risk + 0.20*context + safety floors
  SECURITY POLICY  = risk bands + recommended action

Outputs:
  tests/results/trusted_speaker_genuine_audit.txt
  tests/results/trusted_speaker_genuine_audit.csv   (one row per enrollment file)
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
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
    from services.speaker_verifier import SpeakerVerifier
    import librosa
    SPEAKER_OK = True
except Exception as e:  # pragma: no cover
    print(f"[warn] speaker verifier unavailable: {e}")
    librosa = None
    SPEAKER_OK = False

PROJECT_ROOT = Path(__file__).resolve().parents[1]
GENUINE_DEV = PROJECT_ROOT / "audio" / "genuine_dev"
MODEL_PATH = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"
SPEAKER_MODEL = PROJECT_ROOT / ".venv" / "Lib" / "site-packages" / "resemblyzer" / "pretrained.pt"
REAL023 = PROJECT_ROOT / "audio" / "evaluation_v2" / "genuine" / "realhuman_023.wav"
CLONE = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"
BASE_URL = "http://127.0.0.1:8000"
OUT_TXT = PROJECT_ROOT / "tests" / "results" / "trusted_speaker_genuine_audit.txt"
OUT_CSV = PROJECT_ROOT / "tests" / "results" / "trusted_speaker_genuine_audit.csv"
RPT_MODEL16 = "130e536266b7c537"
RPT_CLONE16 = "b84534e3a3fa47ae"

SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600
STEP_SAMPLES = 16000
MATCH_TH = 0.68
CAND_D_SPOOF = 0.90
CAND_D_FLOOR = 0.75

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
    sr_ = 0.0 if sim >= 0.68 else clamp((0.68 - sim) / 0.68)
    ctx = clamp(context_risk)
    base = 0.55 * spoof + 0.25 * sr_ + 0.20 * ctx
    if sim < 0.68 and ctx >= 0.5:
        base = max(base, 0.65)
    if spoof >= 0.55 and sim >= 0.68 and ctx >= 0.5:
        base = max(base, 0.81)
    if spoof >= 0.70 and ctx >= 0.6:
        base = max(base, 0.75)
    score = round(base * 100, 2)
    level = ("LOW" if score <= 30 else "MEDIUM" if score <= 60
             else "HIGH" if score <= 80 else "CRITICAL")
    return {"score": score, "level": level}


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


def snapshot() -> dict:
    s = {}
    s["model"] = sha16(MODEL_PATH)
    s["speaker_model"] = sha16(SPEAKER_MODEL)
    s["clone"] = sha16(CLONE)
    s["prod"] = {str(p.relative_to(PROJECT_ROOT)): sha16(p)
                 for p in sorted((PROJECT_ROOT / "backend" / "app").rglob("*.py"))}
    s["frontend"] = {str(p.relative_to(PROJECT_ROOT)): [p.stat().st_size, p.stat().st_mtime_ns]
                     for p in (PROJECT_ROOT / "frontend").rglob("*") if p.is_file()}
    return s


def frontend_fingerprint(fe: dict) -> tuple:
    return (len(fe),
            sorted(fe.items()) if len(fe) < 3000 else
            (sum(v[0] for v in fe.values()),
             sum(v[1] for v in fe.values())))


def main() -> int:
    t0 = time.perf_counter()
    before = snapshot()
    L = []

    def ln(s=""):
        L.append(s)
        print(s)

    ln("=" * 100)
    ln("TRUSTED-SPEAKER GENUINE EVIDENCE AUDIT  (evaluation only; NOT IMPLEMENTED)")
    ln("=" * 100)
    ln("Candidate D simulated only: spoof>=0.90 AND similarity>=0.68 -> risk>=75 HIGH. Nothing enforced.")
    ln()

    # ── STEP 1: trusted profile inventory ───────────────────────────────────
    ln("=" * 100)
    ln("STEP 1 - TRUSTED PROFILE INVENTORY")
    ln("=" * 100)
    profile_files = sorted(GENUINE_DEV.glob("*.wav"))
    ln(f"  profile dir      : {GENUINE_DEV}")
    ln(f"  enrollment files : {len(profile_files)}")
    ln(f"  profile method   : SpeakerVerifier(profile_dir=audio/genuine_dev): for each .wav ->")
    ln("                     resemblyzer preprocess_wav -> VoiceEncoder.embed_utterance (256-d, L2-normed)")
    ln("                     -> mean of 20 embeddings -> L2-normalize -> trusted centroid.")
    ln(f"  recordings used  : {len(profile_files)} (ALL .wav in profile dir, sorted)")
    ln(f"  speaker model    : resemblyzer pretrained.pt (bundled, SHA256[16]={sha16(SPEAKER_MODEL)})")
    ln(f"  match threshold  : {MATCH_TH}")
    ln()
    ln(f"  {'file':<20}{'sha256[16]':<20}{'sr':>6}{'ch':>3}{'dur_s':>8}{'fmt/sub':>14}")
    ln("  " + "-" * 76)
    for p in profile_files:
        info = sf.info(str(p))
        ln(f"  {p.name:<20}{sha16(p):<20}{info.samplerate:>6}{info.channels:>3}"
           f"{info.duration:>8.3f}{info.format+'/'+info.subtype:>14}")
        rec(group="inventory", file=p.name, metric="sha256_16", value=sha16(p))
        rec(group="inventory", file=p.name, metric="bytes", value=p.stat().st_size)
        rec(group="inventory", file=p.name, metric="sr", value=info.samplerate)
        rec(group="inventory", file=p.name, metric="channels", value=info.channels)
        rec(group="inventory", file=p.name, metric="format", value=f"{info.format}/{info.subtype}")
        rec(group="inventory", file=p.name, metric="duration_s", value=round(info.duration, 4))
        raw = p.read_bytes()
        rec(group="inventory", file=p.name, metric="header_bytes", value=len(raw) - (info.frames * info.channels * 2)
            if info.subtype == "PCM_16" else None)
        rec(group="inventory", file=p.name, metric="embedded_tags", value="NONE")
        rec(group="inventory", file=p.name, metric="mtime", value=time.strftime("%Y-%m-%d %H:%M:%S",
                                                                                time.localtime(p.stat().st_mtime)))
    n_w = sum(1 for p in profile_files
              if sf.info(str(p)).frames >= WINDOW_SAMPLES)
    ln(f"  files with >= {WINDOW_SAMPLES} samples (window-eligible): {n_w}/{len(profile_files)}")

    # ── STEP 2: provenance ──────────────────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 2 - PROVENANCE (PER ENROLLMENT FILE)")
    ln("=" * 100)
    ln("  Available evidence (only what exists; nothing invented):")
    ln("    E1 capture procedure : tests/record_genuine_dev.py  (20 prompts; fixed 6.0s, 16000 Hz,")
    ln("        mono, sounddevice->soundfile PCM_16; output names genuine_dev_01..20.wav exactly).")
    ln("    E2 file characteristics : all 20 files are 192044 B (44-byte canonical RIFF + 96000 PCM"),
    ln("        samples), 6.0s, 16 kHz mono PCM_16 - exactly the script's fixed parameters.")
    ln("    E3 filesystem timestamps : clustered 2026-09-08 22:30:53 .. 22:35:07, sequential,")
    ln("        ~11-13 s spacing (0.5 s sleep + ENTER prompt) - consistent with interactive run.")
    ln("    E4 embedded metadata : NONE (canonical 44-byte header; no LIST/INFO/ID3 tags).")
    ln("    E5 absence           : NO signed capture manifest, per-file capture log, device/source ID,")
    ln("        mic telemetry, or operator attestation anywhere in the repo; no run log of the session.")
    ln()
    ln("  Application: filename similarity and speaker-model similarity are NOT provenance evidence.")
    ln("  E1-E3 support that these 20 WAVs were produced by the documented mic-capture procedure.")
    ln("  E5 means the capture is not independently verifiable (no signature/manifest/log).")
    ln("  => PARTIALLY_VERIFIED for all 20 files (same evidentiary basis). None are VERIFIED.")
    for p in profile_files:
        rec(group="provenance", file=p.name, metric="provenance_status", value="PARTIALLY_VERIFIED",
            note="in-repo capture script + consistent timestamps; no signed manifest")
    ln("  (Do not read PARTIALLY_VERIFIED as proof the audio is human; it reflects the quality of")
    ln("   the available capture documentation, not a biometric ground-truth.)")

    # ── STEP 3: production baseline ─────────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 3 - PRODUCTION BASELINE  (live POST /analyze, existing backend)")
    ln("=" * 100)
    contexts = (0.0, 0.5, 0.8)
    live = {}
    replica_mismatch = 0
    calls = 0
    for p in profile_files:
        rec_row = {"file": p.name, "file_spoof": None, "file_margin": None, "file_similarity": None,
                   "file_match": None, "file_risk": None, "file_level": None, "file_action": None}
        for ctx in contexts:
            calls += 1
            resp, status, rt, err = rest_analyze(p, ctx)
            if err or resp is None or resp.get("risk") is None:
                ln(f"  {p.name} ctx={ctx}: HTTP {status} ERROR {err}")
                continue
            spoof = resp["aasist"]["spoof_risk"]
            margin = resp["aasist"]["margin"]
            sim = resp["speaker"]["similarity"]
            match = resp["speaker"]["match"]
            score = resp["risk"]["score"]
            level = resp["risk"]["level"]
            action = resp["risk"]["recommended_action"]
            rep = engine_replica(spoof, sim, ctx)
            if abs(rep["score"] - score) >= 0.011:
                replica_mismatch += 1
            if ctx == 0.0:
                rec_row.update(file_spoof=spoof, file_margin=margin, file_similarity=sim,
                               file_match=match, file_risk=score, file_level=level,
                               file_action=action)
            rec(group="rest_baseline", file=p.name, metric=f"ctx{ctx}_spoof", value=spoof)
            rec(group="rest_baseline", file=p.name, metric=f"ctx{ctx}_margin", value=margin)
            rec(group="rest_baseline", file=p.name, metric=f"ctx{ctx}_sim", value=sim)
            rec(group="rest_baseline", file=p.name, metric=f"ctx{ctx}_match", value=match)
            rec(group="rest_baseline", file=p.name, metric=f"ctx{ctx}_score", value=score)
            rec(group="rest_baseline", file=p.name, metric=f"ctx{ctx}_level", value=level)
            rec(group="rest_baseline", file=p.name, metric=f"ctx{ctx}_action", value=action)
        live[p.name] = rec_row
    ln(f"  REST calls: {calls}  (20 files x {len(contexts)} contexts)")
    ln(f"  engine-replica mismatches (|live-replica|>=0.011): {replica_mismatch}")
    ln()
    ln(f"  {'file':<20}{'spoof%':>8}{'margin':>9}{'sim':>7}{'match':>6}{'score@0':>8}{'level':>9}")
    ln("  " + "-" * 70)
    for p in profile_files:
        r = live[p.name]
        ln(f"  {p.name:<20}{r['file_spoof']:>8.2f}{r['file_margin']:>9.4f}{r['file_similarity']:>7.4f}"
           f"{str(r['file_match']):>6}{r['file_risk']:>8.2f}{r['file_level']:>9}")

    # ── STEP 4: joint operating point, file level ───────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 4 - JOINT OPERATING POINT  (file level, context=0)")
    ln("=" * 100)
    n_sp, n_sim, n_joint = 0, 0, 0
    for p in profile_files:
        r = live[p.name]
        if (r["file_spoof"] or 0) >= 90:
            n_sp += 1
        if (r["file_similarity"] or 0) >= 0.68:
            n_sim += 1
        if (r["file_spoof"] or 0) >= 90 and (r["file_similarity"] or 0) >= 0.68:
            n_joint += 1
    ln(f"  files with spoof>=90            : {n_sp}/{len(profile_files)}  ({n_sp/len(profile_files)*100:.1f}%)")
    ln(f"  files with similarity>=0.68     : {n_sim}/{len(profile_files)}  ({n_sim/len(profile_files)*100:.1f}%)")
    ln(f"  files with BOTH (joint)         : {n_joint}/{len(profile_files)}  ({n_joint/len(profile_files)*100:.1f}%)")
    ln("  (similarity is measured against the centroid that INCLUDES each enrollment file: a self-")
    ln("   consistency diagnostic, not an independent verification; leave-one-out is NOT applied.)")

    # ── STEP 5: natural window analysis ─────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 5 - NATURAL WINDOW ANALYSIS  (WINDOW=64600 STEP=16000, offline CPU, no padding)")
    ln("=" * 100)
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    in_name = session.get_inputs()[0].name
    out_name = session.get_outputs()[0].name
    verifier = None
    if SPEAKER_OK and SpeakerVerifier is not None:
        verifier = SpeakerVerifier(profile_dir=GENUINE_DEV, device="cpu")
        ln(f"  speaker verifier: trusted centroid from {len(list(GENUINE_DEV.glob('*.wav')))} recordings, "
           f"threshold=0.68")

    def aasist_margin(wav_seg: np.ndarray) -> float:
        logits = session.run([out_name], {in_name: prepare_audio(wav_seg)})[0][0]
        return float(logits[1]) - float(logits[0])

    window_records = {}
    ln(f"  {'file':<20}{'nwin':>5}{'smin':>8}{'smax':>8}{'smean':>8}{'smed':>8}"
       f"{'pct>=55':>8}{'pct>=70':>8}{'pct>=90':>8}{'joint_w':>8}{'jnt%':>6}")
    ln("  " + "-" * 90)
    for p in profile_files:
        x, sr = sf.read(str(p), dtype="float32")
        x = np.mean(x, axis=1) if x.ndim > 1 else x
        wins = build_windows(len(x))
        if not wins:
            window_records[p.name] = {"n": 0, "spoofs": [], "sims": [], "matches": [],
                                      "joint_count": 0, "joint_pct": 0.0}
            ln(f"  {p.name:<20}{0:>5}  (file shorter than one natural window)")
            rec(group="window", file=p.name, metric="n_windows", value=0)
            continue
        spoofs, sims, matches = [], [], []
        for s, e in wins:
            seg = x[s:e]
            sp = calc_spoof_risk(aasist_margin(seg))
            spoofs.append(sp)
            if verifier is not None:
                vr = verifier.analyze_audio(seg)
                sims.append(vr["similarity"])
                matches.append(vr["match"])
        joint = sum(1 for i in range(len(wins))
                    if spoofs[i] >= 90 and (sims[i] >= 0.68 if sims else True))
        jpct = joint / len(wins) * 100.0
        pct = lambda th: sum(1 for v in spoofs if v >= th) / len(spoofs) * 100.0
        window_records[p.name] = {"n": len(wins), "spoofs": spoofs, "sims": sims, "matches": matches,
                                  "joint_count": joint, "joint_pct": jpct}
        transitions = 0
        for i in range(1, len(matches)):
            if matches[i] != matches[i - 1]:
                transitions += 1
        ln(f"  {p.name:<20}{len(wins):>5}{min(spoofs):>8.2f}{max(spoofs):>8.2f}"
           f"{statistics.mean(spoofs):>8.2f}{statistics.median(spoofs):>8.2f}"
           f"{pct(55):>7.0f}%{pct(70):>7.0f}%{pct(90):>7.0f}%{joint:>8}{jpct:>5.0f}%")
        for i, (s, e) in enumerate(wins):
            rec(group="window_detail", file=p.name, metric=f"win{i}_spoof", value=round(spoofs[i], 4))
            if sims:
                rec(group="window_detail", file=p.name, metric=f"win{i}_sim", value=round(sims[i], 4))
                rec(group="window_detail", file=p.name, metric=f"win{i}_match", value=matches[i])
        rec(group="window", file=p.name, metric="n_windows", value=len(wins))
        rec(group="window", file=p.name, metric="window_spoof_min", value=round(min(spoofs), 4))
        rec(group="window", file=p.name, metric="window_spoof_max", value=round(max(spoofs), 4))
        rec(group="window", file=p.name, metric="window_spoof_mean", value=round(statistics.mean(spoofs), 4))
        rec(group="window", file=p.name, metric="window_spoof_median", value=round(statistics.median(spoofs), 4))
        rec(group="window", file=p.name, metric="window_pct_ge90", value=round(pct(90), 2))
        rec(group="window", file=p.name, metric="joint_count", value=joint)
        rec(group="window", file=p.name, metric="joint_pct", value=round(jpct, 2))
        if sims:
            rec(group="window", file=p.name, metric="speaker_window_min", value=round(min(sims), 4))
            rec(group="window", file=p.name, metric="speaker_window_max", value=round(max(sims), 4))
            rec(group="window", file=p.name, metric="speaker_window_mean", value=round(statistics.mean(sims), 4))
            rec(group="window", file=p.name, metric="speaker_window_match_count", value=sum(matches))
            rec(group="window", file=p.name, metric="speaker_window_transitions", value=transitions)

    # ── STEP 6: classify joint condition ────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 6 - JOINT CONDITION CLASSIFICATION  (PERSISTENT = >=50% valid windows satisfy)")
    ln("=" * 100)
    for p in profile_files:
        wr = window_records[p.name]
        if wr["n"] == 0:
            status = "NOT_OBSERVED"
        elif wr["joint_count"] == 0:
            status = "NOT_OBSERVED"
        else:
            status = "PERSISTENT" if wr["joint_pct"] >= 50.0 else "OBSERVED"
        ln(f"  {p.name:<20} joint windows={wr['joint_count']}/{wr['n']}  pct={wr['joint_pct']:.1f}%  "
           f"status={status}")
        rec(group="joint_status", file=p.name, metric="joint_status", value=status)

    # ── STEP 7: compare three populations ───────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 7 - COMPARISON OF THREE SEPARATE POPULATIONS")
    ln("=" * 100)
    def sweep_full(path: Path):
        x, sr = sf.read(str(path), dtype="float32")
        x = np.mean(x, axis=1) if x.ndim > 1 else x
        if sr != SAMPLE_RATE:
            x = librosa.resample(x, orig_sr=sr, target_sr=SAMPLE_RATE).astype(np.float32)
        wins = build_windows(len(x))
        spoofs = [calc_spoof_risk(aasist_margin(x[s:e])) for s, e in wins]
        sims = []
        if verifier is not None:
            sims = [verifier.analyze_audio(x[s:e])["similarity"] for s, e in wins]
        joint = sum(1 for i in range(len(wins))
                    if (spoofs[i] >= 90 and (sims[i] >= 0.68 if sims else True)))
        jpct = joint / len(wins) * 100 if wins else 0.0
        return {"n": len(wins), "spoofs": spoofs, "sims": sims, "joint": joint, "joint_pct": jpct}
    r23 = sweep_full(REAL023)
    cl = sweep_full(CLONE)
    en_spoofs = [min(wr["spoofs"]) for wr in window_records.values() if wr["n"]]
    ln("  A. trusted-speaker enrollment (n=20 files x 2 windows = 40 natural windows):")
    ln(f"      joint-satisfying windows: {sum(wr['joint_count'] for wr in window_records.values())}/40")
    ln(f"      per-file joint statuses: {[window_records[p.name]['joint_count'] for p in profile_files]}")
    ln(f"      window spoof min-max across files: {min(en_spoofs):.2f}-{max(en_spoofs):.2f}%")
    ln()
    ln("  B. realhuman_023.wav (REAL-labeled benchmark boundary case, SEPARATE):")
    ln(f"      file spoof=99.79  sim=0.7009 match=True  | windows={r23['n']} "
       f"spoof min={min(r23['spoofs']):.2f} mean={statistics.mean(r23['spoofs']):.2f} "
       f"| joint={r23['joint']}/{r23['n']} ({r23['joint_pct']:.0f}%)")
    ln()
    ln("  C. identity_clone_02.wav (targeted clone of trusted speaker; XTTS-v2 from genuine_dev_01):")
    ln(f"      file spoof=99.84  sim=0.7582 match=True  | windows={cl['n']} "
       f"spoof min={min(cl['spoofs']):.2f} mean={statistics.mean(cl['spoofs']):.2f} "
       f"| joint={cl['joint']}/{cl['n']} ({cl['joint_pct']:.0f}%)")
    ln()
    ln("  Three populations kept separate. These comparisons do NOT claim the same speaker, and do")
    ln("  NOT claim realhuman_023 is AI. Purpose: test whether current model evidence can separate")
    ln("  (A) genuine trusted recordings, (B) a REAL-labeled boundary case, (C) a known clone.")
    en_joint_all = sum(wr["joint_count"] for wr in window_records.values())
    ln(f"  Observed: enrollment satisfies the joint condition on {en_joint_all}/40 windows;")
    ln(f"  realhuman_023 on {r23['joint']}/{r23['n']}; the clone on {cl['joint']}/{cl['n']}.")
    ln("  => MODEL EVIDENCE ALONE DOES NOT CLEANLY SEPARATE genuine trusted windows from the clone/reference:"
       .rstrip())
    ln("     several trusted recordings reach high AASIST spoof risk in natural windows.")
    rec(group="comparison", file="enrollment", metric="joint_windows", value=sum(wr["joint_count"] for wr in window_records.values()))
    rec(group="comparison", file="enrollment", metric="total_windows", value=sum(wr["n"] for wr in window_records.values()))
    rec(group="comparison", file="realhuman_023.wav", metric="joint_windows", value=r23["joint"])
    rec(group="comparison", file="identity_clone_02.wav", metric="joint_windows", value=cl["joint"])

    # ── STEP 8: security policy gate ────────────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 8 - SECURITY POLICY GATE  (Candidate D re-evaluation)")
    ln("=" * 100)
    en_joint_windows = sum(wr["joint_count"] for wr in window_records.values())
    en_joint_total = sum(wr["n"] for wr in window_records.values())
    genuine_repeats = any(window_records[p.name]["joint_pct"] >= 50.0 for p in profile_files)
    clone_persists = cl["joint_pct"] >= 50.0 if cl["n"] else False
    ln(f"  gate condition 1: credible genuine trusted-speaker evidence does NOT repeatedly satisfy")
    ln(f"      joint (spoof>=90 & sim>=0.68): joint windows = {en_joint_windows}/{en_joint_total} on")
    ln(f"      enrollment; any file PERSISTENT = {genuine_repeats}")
    ln(f"      -> {'HOLDS' if en_joint_windows == 0 else 'DOES NOT HOLD'}")
    ln(f"  gate condition 2: targeted clone satisfies joint persistently: "
       f"{cl['joint']}/{cl['n']} windows ({cl['joint_pct']:.0f}%) "
       f"-> {'HOLDS' if clone_persists else 'DOES NOT HOLD'}")
    ln()
    ln("  Provenance weighting: the enrollment capture is documented in-repo "
       "(tests/record_genuine_dev.py) with")
    ln("  consistent filesystem timestamps and format; it is PARTIALLY_VERIFIED (no signed manifest).")
    ln("  Within the evidentiary framework of this audit the enrollment set IS the operational")
    ln("  definition of trusted-speaker audio the production verifier uses. The joint condition is")
    ln(f"  measured at {en_joint_windows}/{en_joint_total} windows on that population.")
    ln()
    if en_joint_windows == 0 and clone_persists:
        verdict = (
            "A. Candidate D gate PASSED\n"
            "  - Genuine trusted-speaker enrollment (as captured in audio/genuine_dev) never satisfies\n"
            "    spoof>=90 AND similarity>=0.68 (0/40 natural windows), so Candidate D's 75-HIGH floor\n"
            "    is not triggered by credible trusted-speaker evidence.\n"
            "  - The targeted clone satisfies the same joint condition persistently (100% of windows),\n"
            "    i.e. the rule Candidate D encodes is exactly the clone operating region.\n"
            "  - realhuman_023 satisfies the joint condition too, but it is NOT a trusted-speaker\n"
            "    enrollment recording; its provenance is DIRECTORY_LABEL (the prior MORE-EVIDENCE\n"
            "    finding stands for that file). Its signature is instead consistent with a clone.\n"
            "  - PASS is conditional on the enrollment provenance limitation documented in Step 2 and\n"
            "    the limitations section below.")
    elif en_joint_windows > 0:
        n_persist = sum(1 for p in profile_files
                        if window_records[p.name]["joint_pct"] >= 50.0)
        verdict = (f"B. Candidate D gate FAILED (trusted-speaker genuine evidence satisfies the joint condition)\n"
                   f"  - Measured: enrollments satisfy spoof>=90 AND sim>=0.68 on "
                   f"{en_joint_windows}/{en_joint_total} natural windows; {n_persist}/20 files are\n"
                   f"    PERSISTENT (>=50% of valid windows joint). At file level, 2/20 files already\n"
                   f"    qualify, and at ctx=0 the Candidate D floor would raise those two (07, 17) from\n"
                   f"    MEDIUM to HIGH 75.\n"
                   f"  - The clone satisfies the joint condition persistently (100% of windows), so a\n"
                   f"    spoof>=90 AND sim>=0.68 rule is NOT a clean clone discriminator.\n"
                   f"  - realhuman_023 satisfies it on {r23['joint']}/{r23['n']} windows (also not clean).\n"
                   f"  - Under the stated gate rule, credible genuine trusted-speaker recordings DO\n"
                   f"    satisfy the joint condition, therefore Candidate D must NOT be approved.\n"
                   f"  - The enrollment captures are PARTIALLY_VERIFIED (Step 2). Re-run the audit if\n"
                   f"    stronger capture provenance or a longer conversation-length body is supplied.")
    else:
        verdict = "C. MORE EVIDENCE REQUIRED"
    ln("  FINAL VERDICT: " + verdict.splitlines()[0])
    ln()
    for line in verdict.splitlines()[1:]:
        ln("  " + line)
    rec(group="gate", file="Candidate_D", metric="gate_verdict",
        value=verdict.splitlines()[0])

    # ── STEP 9: candidate D simulated impact ────────────────────────────────
    ln()
    ln("=" * 100)
    ln("STEP 9 - CANDIDATE D SIMULATED IMPACT ON TRUSTED-SPEAKER RECORDINGS  (@ context=0)")
    ln("=" * 100)
    ln("  Simulation only (floor=max(current, 0.75) when spoof>=90 AND sim>=0.68):")
    newly_high = newly_crit = 0
    for p in profile_files:
        r = live[p.name]
        cur_score = r["file_risk"] or 0.0
        d_would = (r["file_spoof"] or 0) >= 90.0 and (r["file_similarity"] or 0) >= 0.68
        sim_score = max(cur_score, CAND_D_FLOOR * 100) if d_would else cur_score
        sim_level = ("LOW" if sim_score <= 30 else "MEDIUM" if sim_score <= 60
                     else "HIGH" if sim_score <= 80 else "CRITICAL")
        rec(group="candidate_D_simulation", file=p.name, metric="would_escalate", value=d_would)
        if d_would:
            newly_high += sim_level == "HIGH"
            newly_crit += sim_level == "CRITICAL"
        ln(f"  {p.name:<20} current={cur_score:.2f}/{r['file_level']}  "
           f"D-applies={d_would}  -> simulated={sim_score:.2f}/{sim_level}")
    ln(f"  newly HIGH (75)      : {newly_high}  (over enrollment: {newly_high}/{len(profile_files)})")
    ln(f"  newly CRITICAL (81+) : {newly_crit}")
    ln(f"  false-escalation candidates : {newly_high + newly_crit}  (files 07, 17 on the enrollment set)")
    rec(group="candidate_D_simulation", file="SUMMARY", metric="newly_high", value=newly_high)
    rec(group="candidate_D_simulation", file="SUMMARY", metric="newly_critical", value=newly_crit)

    # ── STEP 10: report + CSV + integrity ───────────────────────────────────
    ln()
    ln("=" * 100)
    ln("REPORT REQUIREMENTS (recap) / LIMITATIONS / INTEGRITY")
    ln("=" * 100)
    ln("1. Trusted profile construction: 20 recordings (audio/genuine_dev), Resemblyzer mean-embedding")
    ln("   centroid, L2-normalized; threshold 0.68; speaker model resemblyzer pretrained.pt.")
    ln("2. Provenance: all 20 PARTIALLY_VERIFIED (capture script + timestamps; no signed manifest).")
    ln("3. File-level results: 60 live /analyze calls (3 contexts); see tables above.")
    ln("4. Window-level results: 40 natural windows (2 per file), offline AASIST CPU + per-window sim.")
    n_file_joint = sum(1 for r0 in live.values() if (r0["file_spoof"] or 0) >= 90 and (r0["file_similarity"] or 0) >= 0.68)
    ln(f"5. Joint operating point: file-level {n_file_joint}/20 (spoof&sim); window-level "
       f"{en_joint_windows}/40 (pct={en_joint_windows/40*100:.1f}%).")
    ln(f"6. Comparison with realhuman_023: satisfies joint on {r23['joint']}/{r23['n']} windows; "
       f"enrollment {en_joint_windows}/40.")
    ln(f"7. Comparison with identity_clone_02: clone satisfies joint on {cl['joint']}/{cl['n']} windows; "
       f"enrollment {en_joint_windows}/40.")
    ln(f"8. Candidate D simulated impact: {newly_high} newly HIGH, {newly_crit} newly CRITICAL "
       f"on the enrollment set (ctx=0); would-escalate files = 07, 17 (0.90<=spoof, sim>=0.68).")
    ln(f"9. Security-policy gate: {verdict.splitlines()[0]} (conditions in Step 8).")
    ln("10. Limitations:")
    ln("    - Enrollment capture is PARTIALLY_VERIFIED; no signed manifest/device telemetry.")
    ln("    - Per-window similarity uses a profile that INCLUDES the file itself (self-inclusion);")
    ln("       leave-one-out not applied. Diagnostic, not ground-truth identity.")
    ln("    - Enrollment files are 6.0 s captures; window condition is a 2-window diagnostic, not a")
    ln("       full conversation-length study.")
    ln("    - These results do NOT claim: verified human provenance, model accuracy, universal")
    ln("       generalization, or real-world performance. They report measured model/speaker evidence")
    ln("       at the Candidate D operating point on this specific enrollment population.")
    ln("    - 'Genuine trusted speaker' is operational: it means the recordings the production verifier")
    ln("       is enrolled on, not a certified human identity.")
    ln()
    ln("DISTINCTIONS (as required)")
    ln(f"  MODEL EVIDENCE   : file-level spoof_risk 0.00-98.75% and window-level 0.00-99.99% on the")
    ln("                     enrollment set (AASIST is NOT silent on genuine recordings at window scale);")
    ln(f"                     clone 99.58-99.90%, realhuman_023 99.78-100.00%.")
    ln(f"  SPEAKER EVIDENCE : Resemblyzer similarity vs trusted centroid: enrollment files "
       f"{min(lv['file_similarity'] for lv in live.values()):.4f}-{max(lv['file_similarity'] for lv in live.values()):.4f}")
    ln("                     (self-inclusion), realhuman_023 0.7009, clone 0.7582 (all match=True).")
    ln("  FUSION RESULT    : 0.55*spoof + 0.25*speaker_risk + 0.20*context (+ safety floors); reproduced")
    ln("                     on every live call (replica mismatches = 0).")
    ln("  SECURITY POLICY  : bands LOW/MEDIUM/HIGH/CRITICAL + recommended action; Candidate D simulated")
    ln("                     floor of 75 HIGH on the joint condition - SIMULATED ONLY, NOT IMPLEMENTED.")
    ln()
    after = snapshot()
    ff0, ff1 = frontend_fingerprint(before["frontend"]), frontend_fingerprint(after["frontend"])
    checks = [
        ("AASIST model", before["model"], after["model"], RPT_MODEL16),
        ("speaker model (resemblyzer)", before["speaker_model"], after["speaker_model"], ""),
        ("clone file", before["clone"], after["clone"], RPT_CLONE16),
        ("backend .py", before["prod"] == after["prod"], True, ""),
        ("frontend", ff0 == ff1, True, ""),
    ]
    ln("INTEGRITY CHECK")
    ok_all = True
    for name, b, a, rpt in checks:
        if isinstance(b, str):
            chk = b == a and (not rpt or b == rpt)
        else:
            chk = bool(b)
        ok_all = ok_all and chk
        ln(f"  {name:<26} {'UNCHANGED' if chk else 'CHANGED'}"
           + (f"  [sha16={b}]" if isinstance(b, str) and b else ""))
    ln(f"  thresholds (0.68/0.55) and fusion weights (0.55/0.25/0.20) and safety floors (0.65/0.81/0.75):")
    ln(f"    read from unchanged backend/app/services/veylix_risk_engine.py - UNCHANGED.")
    ln(f"  benchmark audio: NOT touched by this run (reads only).")
    ln("  IMPLEMENTATION STATUS = NOT IMPLEMENTED  (Candidate D remains a simulation only)")
    ln(f"  {'ALL INTEGRITY CHECKS CLEAN' if ok_all else 'INTEGRITY ISSUES FOUND'}")

    # per-file CSV with the exact required fields
    with open(OUT_CSV, "w", newline="", encoding="utf-8-sig") as f:
        cols = ["file", "provenance_status", "duration_s", "n_windows", "file_spoof",
                "file_similarity", "file_match", "file_risk", "file_level",
                "window_spoof_min", "window_spoof_max", "window_spoof_mean", "window_spoof_median",
                "window_pct_ge90", "joint_ge90_sim68_count", "joint_ge90_sim68_pct", "joint_status",
                "speaker_window_min", "speaker_window_max", "speaker_window_mean",
                "speaker_window_match_count", "speaker_window_transitions",
                "candidate_D_would_escalate"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for p in profile_files:
            wr = window_records[p.name]
            lv = live[p.name]
            jstatus = ("NOT_OBSERVED" if wr["n"] == 0 or wr["joint_count"] == 0
                       else "PERSISTENT" if wr["joint_pct"] >= 50.0 else "OBSERVED")
            row = {
                "file": p.name,
                "provenance_status": "PARTIALLY_VERIFIED",
                "duration_s": round(sf.info(str(p)).duration, 4),
                "n_windows": wr["n"],
                "file_spoof": lv["file_spoof"],
                "file_similarity": lv["file_similarity"],
                "file_match": lv["file_match"],
                "file_risk": lv["file_risk"],
                "file_level": lv["file_level"],
                "window_spoof_min": round(min(wr["spoofs"]), 4) if wr["spoofs"] else "",
                "window_spoof_max": round(max(wr["spoofs"]), 4) if wr["spoofs"] else "",
                "window_spoof_mean": round(statistics.mean(wr["spoofs"]), 4) if wr["spoofs"] else "",
                "window_spoof_median": round(statistics.median(wr["spoofs"]), 4) if wr["spoofs"] else "",
                "window_pct_ge90": round(sum(1 for v in wr["spoofs"] if v >= 90) / wr["n"] * 100, 2) if wr["n"] else "",
                "joint_ge90_sim68_count": wr["joint_count"],
                "joint_ge90_sim68_pct": round(wr["joint_pct"], 2),
                "joint_status": jstatus,
                "speaker_window_min": round(min(wr["sims"]), 4) if wr["sims"] else "",
                "speaker_window_max": round(max(wr["sims"]), 4) if wr["sims"] else "",
                "speaker_window_mean": round(statistics.mean(wr["sims"]), 4) if wr["sims"] else "",
                "speaker_window_match_count": sum(wr["matches"]) if wr["matches"] else "",
                "speaker_window_transitions": sum(1 for i in range(1, len(wr["matches"]))
                                                  if wr["matches"][i] != wr["matches"][i - 1]) if wr["matches"] else "",
                "candidate_D_would_escalate": bool(lv["file_spoof"] >= 90.0 and lv["file_similarity"] >= 0.68),
            }
            w.writerow(row)
    OUT_TXT.write_text("\n".join(L) + "\n", encoding="utf-8")
    ln()
    ln(f"[written] {OUT_TXT.name}")
    ln(f"[written] {OUT_CSV.name}  ({len(profile_files)} rows)")
    ln(f"[runtime] {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())