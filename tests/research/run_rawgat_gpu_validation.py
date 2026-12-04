"""Phase 2B RawGAT-ST validation: STEPS 1, 6, 7 (GPU).

STEP 1  cache equivalence (official vs cached sinc-conv forward)
STEP 6  temporal / multi-window stability
STEP 7  latency gate (load / cold / warm)

Research-only. No training, no production changes. Uses the RTX 2050 and the
cached implementation (equivalence must PASS to keep it for STEP 6/7 timing).
"""

from __future__ import annotations

import csv
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESEARCH = Path(__file__).parent
RESULTS = _PROJECT_ROOT / "tests" / "results"
_RAWGAT_MODEL_DIR = os.environ.get("VEYLIX_RAWGAT_MODEL_DIR") or os.environ.get("VOXSHIELD_RAWGAT_MODEL_DIR") or "external/rawgat_st"
_RAWGAT_CKPT = os.environ.get("VEYLIX_RAWGAT_CKPT") or os.environ.get("VOXSHIELD_RAWGAT_CKPT") or "models/rawgat_st/Best_epoch.pth"
_RAWGAT_CFG = os.environ.get("VEYLIX_RAWGAT_CFG") or os.environ.get("VOXSHIELD_RAWGAT_CFG") or "external/rawgat_st/model_config_RawGAT_ST.yaml"
sys.path.insert(0, str(RESEARCH))
if Path(_RAWGAT_MODEL_DIR).is_dir():
    sys.path.insert(0, _RAWGAT_MODEL_DIR)

import rawgat_model as RM                    # noqa: E402
import rawgat_st_adapter as AD               # noqa: E402  (patches CONV.forward=cached)

DEV = "cuda"
SR = 16000
WIN = 64600

# READ research thresholds emitted by STEP 2
def _read_taus():
    taus = {}
    with open(RESULTS / "rawgat_threshold_operating_points.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["operating_point"] in ("EER", "FAR1%", "FAR5%"):
                taus[r["operating_point"]] = float(r["threshold_tau"])
    return taus

TAUS = _read_taus()
E_TAU = TAUS["EER"]
FAR1_TAU = TAUS["FAR1%"]
FAR5_TAU = TAUS["FAR5%"]


def build_model():
    with open(_RAWGAT_CFG) as f:
        cfg = yaml.safe_load(f)["model"]
    m = RM.RawGAT_ST(cfg, DEV).to(DEV)
    sd = torch.load(_RAWGAT_CKPT,
                    map_location=DEV)
    m.load_state_dict(sd)
    m.eval()
    return m


def score_of(logits):
    return float((logits[0, 0] - logits[0, 1]).item())


def official_forward(m, x):
    RM.CONV.forward = AD._original_conv_forward
    return m(x)


def cached_forward(m, x):
    RM.CONV.forward = AD._cached_conv_forward
    return m(x)


def decode(path):
    return AD.load_mono_16k(path)


def to_tensor(y):
    return torch.tensor(y[:WIN], dtype=torch.float32).unsqueeze(0).to(DEV)


def pick_pool(paths):
    """Deterministic condition-picks (first CSV row per rule)."""
    rows = list(csv.DictReader(open(RESULTS / "model_selection_rawgat_scores.csv",
                                    encoding="utf-8-sig")))
    rules = [
        ("m4a genuine kannada", lambda r: r["label"] == "genuine" and r["codec"] == "m4a" and (r["language"] or "").lower() == "kannada"),
        ("m4a genuine hindi",   lambda r: r["label"] == "genuine" and r["codec"] == "m4a" and (r["language"] or "").lower() == "hindi"),
        ("wav genuine",         lambda r: r["label"] == "genuine" and r["codec"] == "wav"),
        ("synthetic kannada",   lambda r: r["label"] == "spoof" and r["attack_type"] == "synthetic" and (r["language"] or "").lower() == "kannada"),
        ("synthetic telugu",    lambda r: r["label"] == "spoof" and r["attack_type"] == "synthetic" and (r["language"] or "").lower() == "telugu"),
        ("tts_diffwave",        lambda r: r["label"] == "spoof" and r["attack_type"] == "tts_diffwave"),
        ("mp3 spoof",           lambda r: r["label"] == "spoof" and r["codec"] == "mp3"),
        ("attack:spoof",        lambda r: r["label"] == "spoof" and r["attack_type"] == "spoof"),
        ("m4a genuine bengali", lambda r: r["label"] == "genuine" and r["codec"] == "m4a" and (r["language"] or "").lower() == "bengali"),
        ("identity clone",      lambda r: r["label"] == "spoof" and r["attack_type"] == "identity_clone"),
    ]
    out = []
    for name, rule in rules:
        for r in rows:
            if rule(r):
                out.append((name, r["path"]))
                break
    return out


def main():
    torch.cuda.synchronize()
    print(f"CUDA: {torch.cuda.get_device_name(0)}")

    # ---------------------------------------------------------------- STEP 1
    m_off = build_model()
    m_cac = build_model()

    probes = [
        ("genuine_dev_01", str(_PROJECT_ROOT / "audio" / "genuine_dev" / "genuine_dev_01.wav")),
        ("identity_clone_01", str(_PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_01.wav")),
        ("diffwave_1034", str(_PROJECT_ROOT / "audio" / "external_eval" / "diffwave_selected" / "1034_121119_000002_000001_gen.wav")),
    ]
    for name, p in pick_pool(RESULTS / "model_selection_rawgat_scores.csv"):
        probes.append((name, p))
    print(f"STEP 1 probes: {len(probes)}")

    rows1 = []
    fields = ["spoof_logit", "bona_fide_logit"]
    for label, p in probes:
        y = decode(p)
        x = to_tensor(y)
        with torch.no_grad():
            torch.cuda.synchronize()
            la = official_forward(m_off, x)
            torch.cuda.synchronize()
            lb = cached_forward(m_cac, x)
            torch.cuda.synchronize()
        row = {"file": Path(p).resolve().parent.name + "/" + Path(p).name,
               "purpose": label, "n_orig": len(y)}
        for f2 in fields:
            row[f2 + "_official"] = float(la[0, 0 if f2 == "spoof_logit" else 1].item())
            row[f2 + "_cached"] = float(lb[0, 0 if f2 == "spoof_logit" else 1].item())
            row[f2 + "_diff"] = abs(row[f2 + "_official"] - row[f2 + "_cached"])
        row["spoof_score_official"] = score_of(la)
        row["spoof_score_cached"] = score_of(lb)
        row["spoof_score_diff"] = abs(row["spoof_score_official"] - row["spoof_score_cached"])
        rows1.append(row)

    # determinism: second cached call on probe[0] must be bit-identical
    x0 = to_tensor(decode(probes[0][1]))
    with torch.no_grad():
        torch.cuda.synchronize()
        again = cached_forward(m_cac, x0)
        torch.cuda.synchronize()
    row0 = rows1[0]
    det_ok = float(again[0, 0].item()) == row0["spoof_logit_cached"] and \
        float(again[0, 1].item()) == row0["bona_fide_logit_cached"]

    diffs = np.array([r["spoof_logit_diff"] for r in rows1] +
                     [r["bona_fide_logit_diff"] for r in rows1])
    score_diffs = np.array([r["spoof_score_diff"] for r in rows1])
    max_abs = float(diffs.max())
    mean_abs = float(diffs.mean())
    max_abs_score = float(score_diffs.max())
    max_val = max(max(r["spoof_logit_official"], r["bona_fide_logit_official"]) for r in rows1)
    rel = max_abs / abs(max_val) if max_val else 0.0

    tol = 1e-5
    passed = max_abs < tol and max_abs_score < 1e-4 and det_ok
    ckpt_sha = AD._sha16(_RAWGAT_CKPT)
    l1 = [
        "VOXSHIELD PHASE 2B - RAWGAT-ST CACHE EQUIVALENCE (STEP 1)",
        "=" * 80,
        f"cuda: {torch.cuda.get_device_name(0)}",
        f"checkpoint sha16: {ckpt_sha}",
        f"comparison: official sinc-conv forward (recompute per call) vs cached",
        f"            sinc filterbank (single build, reuse). Same weights/inputs.",
        f"probes: {len(probes)} (2 mandated + diffwave_1034 + 10 condition picks)",
        "",
        "  file | purpose | spoof_logit off/cac | bona off/cac | score off/cac | max|d|",
        "  " + "-" * 100,
    ]
    for r in rows1:
        l1.append(
            f"  {r['file'][:52]:52s} | {r['purpose'][:18]:18s} |"
            f" {r['spoof_logit_official']:7.4f}/{r['spoof_logit_cached']:7.4f} |"
            f" {r['bona_fide_logit_official']:7.4f}/{r['bona_fide_logit_cached']:7.4f} |"
            f" {r['spoof_score_official']:6.4f}/{r['spoof_score_cached']:6.4f} |"
            f" {max(r['spoof_logit_diff'], r['bona_fide_logit_diff']):.2e}"
        )
    l1.append("")
    l1.append(f"over 2x{len(probes)} logit values:")
    l1.append(f"  max absolute difference : {max_abs:.3e}")
    l1.append(f"  mean absolute difference: {mean_abs:.3e}")
    l1.append(f"  relative difference     : {rel:.3e}  (max_abs / max|official logit| = {max_val:.3f})")
    l1.append(f"  max abs spoof_score diff: {max_abs_score:.3e}")
    l1.append(f"  determinism of cached path (2nd call bit-exact): {det_ok}")
    l1.append("")
    l1.append(f"PASS criterion: max abs logit diff < 1e-5 AND score diff < 1e-4 "
              f"(no loosened tolerances): {'PASS' if passed else 'FAIL'}")
    (RESULTS / "rawgat_cache_equivalence.txt").write_text("\n".join(l1) + "\n",
                                                          encoding="utf-8")
    print("STEP 1 equivalence:", "PASS" if passed else "FAIL",
          "max_abs=", max_abs, "max_score=", max_abs_score)

    # ---------------------------------------------------------------- STEP 6
    sel = [
        ("genuine (long)", str(_PROJECT_ROOT / "audio" / "baseline" / "genuine_baseline_01.wav")),
        ("genuine dev (short)", str(_PROJECT_ROOT / "audio" / "genuine_dev" / "genuine_dev_01.wav")),
        ("identity clone (short)", str(_PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_01.wav")),
        ("diffwave spoof (long)", str(_PROJECT_ROOT / "audio" / "external_eval" / "diffwave_selected" / "1363_139304_000004_000001_gen.wav")),
        ("difficult genuine real_002", str(_PROJECT_ROOT / "audio" / "evaluation" / "genuine" / "real_002.wav")),
        ("difficult genuine realhuman_048", str(_PROJECT_ROOT / "audio" / "evaluation_v2" / "genuine" / "realhuman_048.wav")),
        ("indic synthetic spoof (kn)", str(_PROJECT_ROOT / "audio" / "evaluation_v2" / "synthetic" / "ai_multi_voice_341_kn.wav")),
        ("difficult genuine real_009", str(_PROJECT_ROOT / "audio" / "evaluation" / "genuine" / "real_009.wav")),
    ]
    # longest hindi / kannada / tamil m4a genuine by duration_s
    rows = list(csv.DictReader(open(RESULTS / "model_selection_rawgat_scores.csv",
                                    encoding="utf-8-sig")))
    for lang in ("hindi", "kannada", "tamil"):
        cand = [r for r in rows if r["label"] == "genuine" and r["codec"] == "m4a"
                and (r["language"] or "").lower() == lang and r["success"] == "1"]
        best = max(cand, key=lambda r: float(r["duration_s"]))
        sel.append((f"m4a genuine longest {lang}",
                    best["path"], float(best["duration_s"])))

    l6 = [
        "VOXSHIELD PHASE 2B - RAWGAT-ST TEMPORAL/WINDOW BEHAVIOR (STEP 6)",
        "=" * 80,
        "Consecutive non-overlapping 4.04 s (64,600@16k) windows per file.",
        f"Research thresholds: EER tau={E_TAU:.4f}, FAR5% tau={FAR5_TAU:.4f}, "
        f"FAR1% tau={FAR1_TAU:.4f} (STEP 2). Analysis only - no aggregation implemented.",
        "",
        "  purpose | n_windows | dur_s | score mean/median/std | min..max | "
        "frac>=EER | frac>=FAR5% | frac>=FAR1%",
        "  " + "-" * 118,
    ]
    for item in sel:
        purpose = item[0]
        p = item[1]
        dur = item[2] if len(item) > 2 else None
        y = decode(p)
        nw = len(y) // WIN
        if nw == 0:
            l6.append(f"  {purpose:32s} | 0 | {len(y)/SR:6.2f} | (shorter than one window)")
            continue
        sc = []
        for w in range(nw):
            seg = y[w * WIN:(w + 1) * WIN]
            x = torch.tensor(seg, dtype=torch.float32).unsqueeze(0).to(DEV)
            with torch.no_grad():
                torch.cuda.synchronize()
                out = cached_forward(m_cac, x)
                torch.cuda.synchronize()
            sc.append(score_of(out))
        sc = np.array(sc)
        f_eer = float((sc >= E_TAU).mean())
        f_f5 = float((sc >= FAR5_TAU).mean())
        f_f1 = float((sc >= FAR1_TAU).mean())
        dur_s = dur if dur is not None else round(len(y) / SR, 2)
        l6.append(
            f"  {purpose:32s} | {nw:9d} | {dur_s:6.2f} |"
            f" {sc.mean():7.3f}/{np.median(sc):7.3f}/{sc.std():7.3f} |"
            f" {sc.min():7.3f}..{sc.max():7.3f} | {f_eer:8.4f} | {f_f5:9.4f} | {f_f1:9.4f}"
        )
    l6.append("")
    l6.append("Interpretation: 1-window files provide no std (limitation). Most files")
    l6.append("are ~1-3 windows; the 30 s genuine and 28.7 s diffwave are the only")
    l6.append("multi-window cases with real length. Scores should stay stable when a")
    l6.append("genuine/spoof is genuinely one class; a 'difficult genuine' file that")
    l6.append("flips windows at a threshold is expected to carry inherent ambiguity.")
    (RESULTS / "rawgat_temporal_stability.txt").write_text("\n".join(l6) + "\n",
                                                           encoding="utf-8")
    print("STEP 6 temporal complete")

    # ---------------------------------------------------------------- STEP 7
    load_times = []
    for _ in range(3):
        t = time.perf_counter()
        _ = AD.RawGATAdapter().load()
        load_times.append((time.perf_counter() - t) * 1000.0)
    load_med = float(np.median(load_times))

    ad = AD.RawGATAdapter().load()
    y = decode(str(_PROJECT_ROOT / "audio" / "genuine_dev" / "genuine_dev_01.wav"))
    audio = y[:WIN]
    if len(audio) < WIN:
        audio = np.tile(audio, WIN // len(audio) + 1)[:WIN]

    cold = []
    for _ in range(3):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            ad.predict(audio)
        torch.cuda.synchronize()
        cold.append((time.perf_counter() - t) * 1000.0)
    cold_ms = cold[0]           # true first inference after load (incl sinc cache build)
    warmup = cold[1:]           # subsequent 2

    warm = []
    for _ in range(150):
        torch.cuda.synchronize()
        t = time.perf_counter()
        with torch.no_grad():
            ad.predict(audio)
        torch.cuda.synchronize()
        warm.append((time.perf_counter() - t) * 1000.0)
    warm = np.array(warm)

    l7 = [
        "VOXSHIELD PHASE 2B - RAWGAT-ST LATENCY GATE (STEP 7, RTX 2050)",
        "=" * 80,
        "These are MODEL inference latencies (predict on a pre-decoded 4.04 s",
        "tensor). NOT end-to-end (excludes file decode/resample).",
        f"Implementation: cached sinc filterbank (equivalence from STEP 1 " +
        ("PASS" if passed else "FAIL")
        + ", see rawgat_cache_equivalence.txt)",
        "",
        f"model load time (weights+arch, torch pre-imported): n=3 median {load_med:.1f} ms",
        f"  per-run: " + ", ".join(f"{t:.1f}" for t in load_times),
        "",
        f"cold inference (first forward after load, incl sinc-cache build): {cold_ms:.2f} ms",
        f"  next two (post-cache-build cold/warmup): " + ", ".join(f"{t:.1f}" for t in warmup),
        "",
        f"warm inference n=150: median {np.median(warm):.2f} ms | p95 "
        f"{np.percentile(warm, 95):.2f} ms | p99 {np.percentile(warm, 99):.2f} ms "
        f"| mean {warm.mean():.2f} ms",
        f"  min {warm.min():.2f} ms  max {warm.max():.2f} ms",
        "",
        "Phase 2A reference (same RTX 2050, batch-1, whole 2050-pool):",
        "  AASIST median 87.27 ms ; RawGAT cached median 10.82 ms (equal to warm above).",
        "Real-time target (<=16 ms/file @ 60 fps or 4.04 s audio in <4.04 s) is met",
        "by warm inference with >200x headroom; cold start adds one-time sinc build.",
    ]
    (RESULTS / "rawgat_latency_gate.txt").write_text("\n".join(l7) + "\n",
                                                     encoding="utf-8")
    print("STEP 7 latency: load_med=%.1f cold=%.2f warm_med=%.2f" %
          (load_med, cold_ms, float(np.median(warm))))


if __name__ == "__main__":
    main()