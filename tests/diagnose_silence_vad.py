import sys, os, numpy as np, math, soundfile as sf
from pathlib import Path
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_PROJECT_ROOT))
sys.path.insert(0, str(_PROJECT_ROOT / "backend"))
from backend.app.services.analysis_service import get_analysis_service
print("=" * 70)
print("PHASE 3G.1 - SILENCE / VAD DIAGNOSTIC")
print("=" * 70)
service = get_analysis_service()
TARGET_SAMPLES = 64600
SR = 16000

def rms_db(a):
    rms = float(np.sqrt(np.mean(a.astype(np.float64)**2)))
    db = 20.0*math.log10(rms+1e-12)
    return rms, db

def run_analysis(label, audio, ctx=0.8):
    rms_lin, rms_dbval = rms_db(audio)
    nz = int(np.count_nonzero(audio))
    pk = float(np.max(np.abs(audio)))
    print(f"\n--- {label} ---")
    print(f"  RMS={rms_lin:.2e}  dBFS={rms_dbval:.1f}  peak={pk:.2e}  nonzero={nz}/{len(audio)}  ctx={ctx}")
    r = service.analyze_audio(audio, context_risk=ctx)
    a = r["aasist"]
    sp = r["speaker"]
    rk = r["risk"]
    print(f"  AASIST: spoof={a['spoof_logit']:.3f}  bf={a['bona_fide_logit']:.3f}  margin={a['margin']:.3f}  spoof_risk={a['spoof_risk']:.1f}%")
    print(f"  SPEAKER: similarity={sp['similarity']:.4f}  match={sp['match']}")
    print(f"  RISK: score={rk['score']:.1f}/100  level={rk['level']}  action={rk['recommended_action']}")
    return r

silence = np.zeros(TARGET_SAMPLES, dtype=np.float32)
run_analysis("PURE DIGITAL SILENCE", silence, ctx=0.8)

rng = np.random.default_rng(42)
mic_noise = rng.normal(0.0, 1e-3, TARGET_SAMPLES).astype(np.float32)
run_analysis("MIC NOISE FLOOR ~-60dBFS", mic_noise, ctx=0.8)

loud_noise = rng.normal(0.0, 0.03, TARGET_SAMPLES).astype(np.float32)
run_analysis("LOUD NOISE ~-30dBFS", loud_noise, ctx=0.8)

genuine_path = str(_PROJECT_ROOT / "audio" / "genuine_dev" / "genuine_dev_01.wav")
if os.path.exists(genuine_path):
    ga, _ = sf.read(genuine_path, dtype="float32")
    if ga.ndim > 1: ga = np.mean(ga, axis=1)
    w = ga[:TARGET_SAMPLES].astype(np.float32)
    if len(w) < TARGET_SAMPLES: w = np.pad(w, (0, TARGET_SAMPLES-len(w)))
    run_analysis("GENUINE SPEAKER (genuine_dev_01)", w, ctx=0.0)

clone_path = str(_PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav")
if os.path.exists(clone_path):
    ca, _ = sf.read(clone_path, dtype="float32")
    if ca.ndim > 1: ca = np.mean(ca, axis=1)
    w = ca[:TARGET_SAMPLES].astype(np.float32)
    if len(w) < TARGET_SAMPLES: w = np.pad(w, (0, TARGET_SAMPLES-len(w)))
    run_analysis("AI CLONE (identity_clone_02)", w, ctx=0.8)

print("\n=== DIAGNOSTIC COMPLETE ===")
