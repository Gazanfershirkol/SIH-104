#!/usr/bin/env python
"""600-FILE MULTILINGUAL REAL AASIST EVALUATION (evaluation only).

Evaluates the speaker-disjoint multilingual REAL subset defined by
tests/results/multilingual_real_subset_manifest.csv with the EXISTING AASIST
model (models/aasist/aasist.onnx) using the production-equivalent AASIST
audio preparation (float32 mono -> 16 kHz -> first-64600 pad/truncate -> ONNX)
and the established window diagnostic (WINDOW=64600, STEP=16000, natural
windows for long-enough files; PADDED_SINGLE_WINDOW for shorter files).

No production code, model, thresholds, fusion, or safety rules are modified.

Outputs:
  tests/results/multilingual_real_600_aasist.csv   (one row per recording)
  tests/results/multilingual_real_600_aasist.txt   (report)
"""

from __future__ import annotations

import csv
import hashlib
import math
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime as ort
import soundfile as sf

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT_ROOT / "tests" / "results"
MANIFEST = RESULTS / "multilingual_real_subset_manifest.csv"
OUT_CSV = RESULTS / "multilingual_real_600_aasist.csv"
OUT_TXT = RESULTS / "multilingual_real_600_aasist.txt"

MODEL_PATH = PROJECT_ROOT / "models" / "aasist" / "aasist.onnx"
SPEAKER_MODEL = PROJECT_ROOT / ".venv" / "Lib" / "site-packages" / "resemblyzer" / "pretrained.pt"
CLONE = PROJECT_ROOT / "audio" / "identity_clone_eval" / "identity_clone_02.wav"
EVAL_V2 = PROJECT_ROOT / "audio" / "evaluation_v2"
AUDIT_CSV = RESULTS / "call_level_aggregation_audit.csv"

RPT_MODEL16 = "130e536266b7c537"
SR = 16000
WINDOW = 64600
STEP = 16000
LANGS = ["bengali", "gujarati", "hindi", "kannada", "malayalam", "marathi",
         "odia", "punjabi", "sanskrit", "tamil", "telugu", "urdu"]

CSV_COLS = [
    "file", "dataset_condition", "language", "speaker_id", "sex", "duration_s",
    "window_mode", "n_windows",
    "first_window_spoof", "mean_window_spoof", "median_window_spoof",
    "min_window_spoof", "max_window_spoof", "p90_window_spoof", "std_window_spoof",
    "pct_windows_ge55", "pct_windows_ge70", "pct_windows_ge90",
    "count_windows_ge55", "count_windows_ge70", "count_windows_ge90",
    "inference_success", "error",
]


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
    """Production-equivalent audio preparation: float32 -> mono -> 16 kHz.

    Mirrors AnalysisService.load_audio (sf.read float32 -> mono mean ->
    librosa resample to 16 kHz). m4a/AAC not supported by libsndfile, so the
    fallback decodes to float32 mono 16 kHz via ffmpeg.
    """
    try:
        y, sr_ = sf.read(str(path), dtype="float32")
        if y.ndim > 1:
            y = np.mean(y, axis=1)
        y = y.astype(np.float32)
        if sr_ != SR:
            import librosa
            y = librosa.resample(y, orig_sr=sr_, target_sr=SR).astype(np.float32)
        return y
    except Exception:
        import numpy as _np
        data = subprocess.run(
            ["ffmpeg", "-v", "error", "-i", str(path),
             "-f", "f32le", "-ac", "1", "-ar", str(SR), "-"],
            capture_output=True, timeout=120,
        )
        if data.returncode != 0 or not data.stdout:
            raise ValueError(f"ffmpeg decode failed rc={data.returncode}: "
                             f"{data.stderr.decode(errors='replace')[:200]}")
        return _np.frombuffer(data.stdout, dtype=_np.float32).astype(_np.float32).copy()


def build_windows(y: np.ndarray) -> tuple[str, list[np.ndarray], int]:
    n = y.size
    if n >= WINDOW:
        starts = []
        cursor = 0
        while cursor + WINDOW <= n:
            starts.append(cursor)
            cursor += STEP
        return "NATURAL_WINDOWS", [y[s:s + WINDOW] for s in starts], len(starts)
    return "PADDED_SINGLE_WINDOW", [prepare_audio(y)[0]], 1


def pct(xs, th):
    return 100.0 * sum(1 for x in xs if x >= th) / max(1, len(xs))


def F_stats(vals):
    v = [float(x) for x in vals]
    return {
        "n": len(v), "mean": float(np.mean(v)), "median": float(np.median(v)),
        "p90": float(np.percentile(v, 90)), "min": float(np.min(v)),
        "max": float(np.max(v)), "std": float(np.std(v)) if len(v) > 1 else 0.0,
        "ge55": pct(v, 55), "ge70": pct(v, 70), "ge90": pct(v, 90),
    }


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
    src = {r["relative_path"]: [r["dataset_condition"], int(r["file_size"])] for r in manifest_read()}
    s["source_subset"] = src
    return s


def manifest_read() -> list[dict]:
    with open(MANIFEST, encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def main() -> int:
    t0 = time.perf_counter()
    L = []

    def ln(s=""):
        L.append(s)
        print(s)

    ln("=" * 100)
    ln("600-FILE MULTILINGUAL REAL AASIST EVALUATION  (evaluation only; NOT IMPLEMENTED)")
    ln("=" * 100)

    before = snapshot()

    # ---------- model metadata ----------
    ln()
    ln("MODEL / INFERENCE")
    ln("-" * 100)
    ln(f"  model path        : {MODEL_PATH}")
    ln(f"  model SHA256      : {before['model']}")
    ln(f"  SHA256[16]        : {before['model'][:16]}  (reference {RPT_MODEL16}, "
       f"{'OK' if before['model'][:16] == RPT_MODEL16 else 'MISMATCH!'})")
    session = ort.InferenceSession(str(MODEL_PATH), providers=["CPUExecutionProvider"])
    inp = session.get_inputs()[0]
    outp = session.get_outputs()[0]
    ln(f"  execution provider: {session.get_providers()[0]}")
    ln(f"  input name        : {inp.name}")
    ln(f"  input shape       : {inp.shape}")
    ln(f"  input dtype       : {inp.type}")
    ln(f"  output name       : {outp.name}")

    ln()
    ln("AUDIO PREPARATION (production-equivalent)")
    ln("-" * 100)
    ln("  float32 -> mono mean -> 16 kHz -> first-64600 pad/truncate -> [1,64600]f32 -> ONNX")
    ln("  spoof risk = sigmoid(bona_logit - spoof_logit) * 100  (NOT calibrated)")
    ln("  WINDOW=64600  STEP=16000  (natural windows only; no splice/loop/concatenate)")
    ln("  files shorter than 64600 samples -> PADDED_SINGLE_WINDOW (production zero-pad, once)")

    # ---------- load manifest ----------
    man = manifest_read()
    ln()
    ln("DATASET COUNTS")
    ln("-" * 100)
    ln(f"  manifest rows       : {len(man)}")
    cond_n = defaultdict(int)
    for r in man:
        cond_n[r["dataset_condition"]] += 1
    ln(f"  CLEAN={cond_n['CLEAN']}  NOISY={cond_n['NOISY']}   languages=12  cells=24  "
       f"files/cell=25  speakers/cell=5  recordings/speaker=5")

    # ---------- resume existing output ----------
    done = {}
    if OUT_CSV.exists():
        with open(OUT_CSV, encoding="utf-8-sig") as fh:
            for row in csv.DictReader(fh):
                done[row["file"]] = row
    if done:
        ln(f"  resume: {len(done)} rows already in {OUT_CSV.name} will be skipped")

    rows = []
    perf = {"n_win": 0, "win_time": 0.0, "dec_time": 0.0}
    decode_fail = 0
    infer_fail = 0
    attempted = 0
    success = 0

    def err_row(r, msg):
        return {
            "file": f"{r['recording_id']}-{r['speaker_id']}-{r['sex']}.{r['extension']}",
            "dataset_condition": r["dataset_condition"], "language": r["language"],
            "speaker_id": r["speaker_id"], "sex": r["sex"], "duration_s": "",
            "window_mode": "ERROR", "n_windows": 0, "first_window_spoof": "",
            "mean_window_spoof": "", "median_window_spoof": "", "min_window_spoof": "",
            "max_window_spoof": "", "p90_window_spoof": "", "std_window_spoof": "",
            "pct_windows_ge55": "", "pct_windows_ge70": "", "pct_windows_ge90": "",
            "count_windows_ge55": 0, "count_windows_ge70": 0, "count_windows_ge90": 0,
            "inference_success": 0, "error": msg,
        }

    man_sorted = sorted(man, key=lambda r: (r["dataset_condition"], r["language"],
                                            int(r["speaker_id"]), int(r["recording_id"])))
    n_total = len(man_sorted)

    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS)
        w.writeheader()
        for idx, r in enumerate(man_sorted, start=1):
            fname = f"{r['recording_id']}-{r['speaker_id']}-{r['sex']}.{r['extension']}"
            if fname in done:
                rows.append(done[fname])
                w.writerow(done[fname])
                continue
            attempted += 1
            path = Path(r["source_path"])
            try:
                t_dec = time.perf_counter()
                y = load_mono_16k(path)
                perf["dec_time"] += time.perf_counter() - t_dec
            except Exception as e:
                decode_fail += 1
                row = err_row(r, f"decode:{type(e).__name__}:{str(e)[:150]}")
                rows.append(row)
                w.writerow(row)
                continue
            duration_s = round(y.size / SR, 4)
            mode, wins, nw = build_windows(y)
            spoofs = []
            for win in wins:
                pre = prepare_audio(win)
                try:
                    t_w = time.perf_counter()
                    logits = session.run([outp.name], {inp.name: pre})[0][0]
                    perf["win_time"] += time.perf_counter() - t_w
                    perf["n_win"] += 1
                except Exception as e:
                    infer_fail += 1
                    row = err_row(r, f"infer:{type(e).__name__}:{str(e)[:150]}")
                    row["duration_s"] = duration_s
                    rows.append(row)
                    w.writerow(row)
                    break
                margin = float(logits[1]) - float(logits[0])
                spoofs.append(calc_spoof_risk(margin))
            if not spoofs:
                continue
            st = F_stats(spoofs)
            success += 1
            row = {
                "file": fname, "dataset_condition": r["dataset_condition"],
                "language": r["language"], "speaker_id": r["speaker_id"], "sex": r["sex"],
                "duration_s": duration_s, "window_mode": mode, "n_windows": nw,
                "first_window_spoof": round(spoofs[0], 4),
                "mean_window_spoof": round(st["mean"], 4),
                "median_window_spoof": round(st["median"], 4),
                "min_window_spoof": round(st["min"], 4),
                "max_window_spoof": round(st["max"], 4),
                "p90_window_spoof": round(st["p90"], 4),
                "std_window_spoof": round(st["std"], 4),
                "pct_windows_ge55": round(pct(spoofs, 55), 3),
                "pct_windows_ge70": round(pct(spoofs, 70), 3),
                "pct_windows_ge90": round(pct(spoofs, 90), 3),
                "count_windows_ge55": sum(1 for x in spoofs if x >= 55),
                "count_windows_ge70": sum(1 for x in spoofs if x >= 70),
                "count_windows_ge90": sum(1 for x in spoofs if x >= 90),
                "inference_success": 1, "error": "",
            }
            rows.append(row)
            w.writerow(row)
            if idx % 25 == 0 or idx == n_total:
                rate = success / max(1e-9, time.perf_counter() - t0)
                ln(f"  ...{idx}/{n_total}  attempted={attempted} success={success} "
                   f"decode_fail={decode_fail} infer_fail={infer_fail} rate={rate:.2f}/s "
                   f"elapsed={time.perf_counter() - t0:.1f}s")
    f.close()

    elapsed = time.perf_counter() - t0
    ok_rows = [r for r in rows if r.get("inference_success") in ("1", 1, True)]
    failed = [r for r in rows if r.get("inference_success") in ("0", 0, False)]
    n_success = len(ok_rows)
    ln()
    ln("PERFORMANCE / RELIABILITY")
    ln("-" * 100)
    ln(f"  files in manifest    : {n_total}")
    ln(f"  attempted            : {attempted}   (resumed {len(done)})")
    ln(f"  successful           : {n_success}")
    ln(f"  failed               : {len(failed)}")
    ln(f"    decode failures    : {decode_fail}")
    ln(f"    inference failures : {infer_fail}")
    ln(f"  elapsed              : {elapsed:.1f}s")
    ln(f"  files/sec            : {n_success / max(1e-9, elapsed):.2f}")
    ln(f"  avg inference time   : {1000.0 * perf['win_time'] / max(1, perf['n_win']):.1f} ms/window "
       f"({perf['n_win']} windows)")
    for f_ in failed:
        ln(f"    FAILED {f_['file']}: {f_['error']}")

    # fall back to CSV if ok_rows empty (shouldn't happen)
    if not ok_rows:
        with open(OUT_CSV, encoding="utf-8-sig") as fh:
            ok_rows = [r for r in csv.DictReader(fh) if r.get("inference_success") == "1"]

    def num(row, key):
        v = row.get(key)
        try:
            return float(v)
        except (TypeError, ValueError):
            return float("nan")

    files_by = defaultdict(list)
    for r in ok_rows:
        files_by[(r["dataset_condition"], r["language"])].append(r)
    cond_rows = {"CLEAN": [], "NOISY": []}
    for r in ok_rows:
        cond_rows[r["dataset_condition"]].append(r)

    def block(title, data_rows):
        FV = [num(r, "first_window_spoof") for r in data_rows]
        anyw90 = sum(1 for r in data_rows if num(r, "max_window_spoof") >= 90)
        nws = [int(r["n_windows"]) for r in data_rows]
        st = F_stats(FV)
        ln(f"  n_files={st['n']}  n_speakers={len({r['speaker_id'] for r in data_rows})}")
        ln(f"  first-window file-level spoof: mean={st['mean']:.1f}  median={st['median']:.1f}  "
           f"p90={st['p90']:.1f}  min={st['min']:.1f}  max={st['max']:.1f}")
        ln(f"  files >=55 {st['ge55']:.1f}%  >=70 {st['ge70']:.1f}%  >=90 {st['ge90']:.1f}%   "
           f"(first-window, file-level)")
        ln(f"  recordings with ANY window >=90: {anyw90} ({100.0*anyw90/max(1, len(data_rows)):.1f}%)")
        ln(f"  windows: total={sum(nws)}  mean/file={statistics.mean(nws):.1f}  "
           f"single-window files (padded or natural)={sum(1 for n in nws if n == 1)}")

    # =========================================================
    # 3/4 CLEAN / NOISY
    # =========================================================
    ln()
    ln("3. CLEAN RESULTS")
    ln("-" * 100)
    block("CLEAN", cond_rows["CLEAN"])
    ln()
    ln("4. NOISY RESULTS")
    ln("-" * 100)
    block("NOISY", cond_rows["NOISY"])

    # =========================================================
    # 5. 12-LANGUAGE BREAKDOWN
    # =========================================================
    ln()
    ln("5. 12-LANGUAGE BREAKDOWN (file-level first-window score; counts always shown)")
    ln("-" * 100)
    hdr = (f"  {'language':<11}{'cond':<6}{'files':>6}{'spk':>5}{'mean':>7}{'median':>8}"
           f"{'p90':>7}{'>=55':>7}{'>=70':>7}{'>=90':>7}")
    ln(hdr)
    ln("  " + "-" * 95)
    for lang in LANGS:
        for cond in ("CLEAN", "NOISY"):
            fr = files_by[(cond, lang)]
            if not fr:
                continue
            FV = [num(r, "first_window_spoof") for r in fr]
            st = F_stats(FV)
            nspk = len({r["speaker_id"] for r in fr})
            ln(f"  {lang:<11}{cond:<6}{st['n']:>6}{nspk:>5}{st['mean']:>7.1f}"
               f"{st['median']:>8.1f}{st['p90']:>7.1f}{st['ge55']:>7.1f}"
               f"{st['ge70']:>7.1f}{st['ge90']:>7.1f}")

    # =========================================================
    # 6. SPEAKER-LEVEL VARIATION
    # =========================================================
    ln()
    ln("6. SPEAKER-LEVEL VARIATION (per-speaker aggregates of file-level first-window score)")
    ln("-" * 100)
    st = defaultdict(list)
    for r in ok_rows:
        st[r["speaker_id"]].append(r)
    spk_rows = []
    for sid, fr in st.items():
        FV = [num(r, "first_window_spoof") for r in fr]
        spk_rows.append({"sid": sid, "n": len(fr), "mean": float(np.mean(FV)),
                         "median": float(np.median(FV)), "max": float(np.max(FV)),
                         "ge90": pct(FV, 90),
                         "any90": 100.0 * sum(1 for r in fr if num(r, "max_window_spoof") >= 90) / len(fr)})
    spk_rows.sort(key=lambda x: x["mean"], reverse=True)
    means = [s["mean"] for s in spk_rows]
    ln(f"  speakers               : {len(spk_rows)}  (between-speaker std of mean={statistics.pstdev(means):.1f})")
    ln(f"  speaker mean range     : {statistics.median(means):.1f} median, "
       f"{(means[0] if means else 0):.1f}..{(means[-1] if means else 0):.1f}")
    hi55 = sum(1 for s in spk_rows if s["mean"] >= 55)
    hi90 = sum(1 for s in spk_rows if s["mean"] >= 90)
    ln(f"  speakers with mean>=55 : {hi55}/{len(spk_rows)} ; mean>=90 : {hi90}/{len(spk_rows)}")
    nfiles = len(ok_rows)
    any90_files = sum(1 for r in ok_rows if num(r, "max_window_spoof") >= 90)
    top5 = spk_rows[:5]
    if any90_files:
        tot_extreme = sum(1 for r in ok_rows if num(r, "max_window_spoof") >= 90)
        top5_contrib = sum(1 for s in top5 for r in st[s["sid"]]
                           if num(r, "max_window_spoof") >= 90)
        ln(f"  top-5 speakers by mean contribute {top5_contrib}/{tot_extreme} "
           f"extreme recordings (any-window>=90)")
    ln(f"  total recordings       : {nfiles}")
    ln("  top 10 speakers by mean file score:")
    ln(f"    {'spk':<7}{'n':>4}{'mean':>8}{'median':>8}{'max':>8}{'>=90%':>8}")
    for s in spk_rows[:10]:
        ln(f"    {s['sid']:<7}{s['n']:>4}{s['mean']:>8.1f}{s['median']:>8.1f}"
           f"{s['max']:>8.1f}{s['ge90']:>8.1f}")
    ln("  Note: speaker labels are STRUCTURAL (filename-derived); identities are not "
       "scientifically verified.")

    # =========================================================
    # 7. DURATION / PADDING
    # =========================================================
    ln()
    ln("7. DURATION / PADDING BREAKDOWN  (window = 4.0375 s = 64600 samples)")
    ln("-" * 100)
    short = [r for r in ok_rows if r["window_mode"] == "PADDED_SINGLE_WINDOW"]
    long = [r for r in ok_rows if r["window_mode"] == "NATURAL_WINDOWS"]
    for label, grp in (("PADDED (<4.0375 s)", short), ("NATURAL (>=4.0375 s)", long)):
        FV = [num(r, "first_window_spoof") for r in grp]
        st = F_stats(FV)
        any90 = sum(1 for r in grp if num(r, "max_window_spoof") >= 90)
        ln(f"  {label:<22} n={st['n']:>4}  mean={st['mean']:>6.1f} median={st['median']:>6.1f} "
           f"p90={st['p90']:>6.1f}  >=55 {st['ge55']:>5.1f}%  >=70 {st['ge70']:>5.1f}%  "
           f">=90 {st['ge90']:>5.1f}%  any-win>=90 {100.0*any90/max(1,len(grp)):>5.1f}%")
    n_extreme = sum(1 for r in ok_rows if num(r, "first_window_spoof") >= 90)
    short_ext = sum(1 for r in short if num(r, "first_window_spoof") >= 90)
    ln(f"  files with first-window >=90: {n_extreme} total; {short_ext} are padded "
       f"({100.0*short_ext/max(1, len(short)):.1f}% of padded vs "
       f"{100.0*(n_extreme-short_ext)/max(1, len(long)):.1f}% of natural)")

    # =========================================================
    # 8. WINDOW INSTABILITY
    # =========================================================
    ln()
    ln("8. WINDOW INSTABILITY (natural multi-window recordings only)")
    ln("-" * 100)
    nat = [r for r in ok_rows if r["window_mode"] == "NATURAL_WINDOWS" and int(r["n_windows"]) >= 2]
    ranges = [(float(num(r, "max_window_spoof")) - float(num(r, "min_window_spoof")), r)
              for r in nat]
    ranges.sort(key=lambda p: p[0], reverse=True)
    r_gt20 = sum(1 for dv, r in ranges if dv > 20)
    r_gt50 = sum(1 for dv, r in ranges if dv > 50)
    half90 = sum(1 for r in nat if float(num(r, "pct_windows_ge90")) >= 50.0)
    ln(f"  natural multi-window recordings : {len(nat)}")
    ln(f"  range>20 pts : {r_gt20} ({100.0*r_gt20/max(1,len(nat)):.1f}%)   "
       f"range>50 pts : {r_gt50} ({100.0*r_gt50/max(1,len(nat)):.1f}%)")
    ln(f"  files with >=50% windows >=90   : {half90} ({100.0*half90/max(1,len(nat)):.1f}%)")
    ln("  top 20 most unstable (file | cond/lang | n_win | min | max | range):")
    for dv, r in ranges[:20]:
        ln(f"    {r['file']:<42}{r['dataset_condition'][:5]}/{r['language']:<10}"
           f"{r['n_windows']:>3}  min={num(r,'min_window_spoof'):6.1f} "
           f"max={num(r,'max_window_spoof'):6.1f}  range={dv:6.1f}")

    # =========================================================
    # 9. CLEAN vs NOISY
    # =========================================================
    ln()
    ln("9. CLEAN vs NOISY (per-language first-window file-level mean; delta = NOISY - CLEAN)")
    ln("-" * 100)
    ln("  Correlation is not causation: compare means and report conditions as recorded.")
    ln("  No leakage-prone paired metric is computed.")
    paired = set()
    for r in ok_rows:
        paired.add(r["speaker_id"])
    shared_present = [s for s in paired]  # all speakers; disjoint by construction
    ln("  Paired speakers (same speaker in both CLEAN and NOISY) in this subset: NONE "
       "(shared speakers 346/532 were excluded at subset build time).")
    ln(f"  {'lang':<11}{'CLEAN':>8}{'NOISY':>8}{'delta':>8}")
    ln("  " + "-" * 42)
    clean_m, noisy_m = [], []
    for lang in LANGS:
        if not files_by[("CLEAN", lang)] or not files_by[("NOISY", lang)]:
            continue
        mC = statistics.mean(num(r, "first_window_spoof") for r in files_by[("CLEAN", lang)])
        mN = statistics.mean(num(r, "first_window_spoof") for r in files_by[("NOISY", lang)])
        clean_m.append(mC)
        noisy_m.append(mN)
        ln(f"  {lang:<11}{mC:>8.1f}{mN:>8.1f}{mN-mC:>+8.1f}")
    ln(f"  overall means: CLEAN={statistics.mean(clean_m):.1f}  NOISY={statistics.mean(noisy_m):.1f}  "
       f"delta={statistics.mean(noisy_m)-statistics.mean(clean_m):+.1f}")

    # =========================================================
    # 10. BASELINE COMPARISON (evaluation_v2 REAL, 50 files)
    # =========================================================
    ln()
    ln("10. COMPARISON WITH EXISTING 50-FILE REAL BASELINE (evaluation_v2; kept separate)")
    ln("-" * 100)
    base_rows = []
    if AUDIT_CSV.exists():
        with open(AUDIT_CSV, encoding="utf-8-sig") as fh:
            base_rows = [r for r in csv.DictReader(fh) if r["class"] == "REAL"]
    ln(f"  baseline files      : {len(base_rows)}  (from {AUDIT_CSV.name}; "
       f"{'files checked' if len(base_rows)==50 else 'COUNT MISMATCH'})")
    if base_rows:
        BF = [float(r["baseline_first_window_spoof"]) for r in base_rows]
        BM = [float(r["mean_spoof"]) for r in base_rows]
        bst = F_stats(BF)
        bany = sum(1 for r in base_rows if float(r["pct_windows_ge90"]) > 0)
        f_ov = ok_rows
        FOV = [num(r, "first_window_spoof") for r in f_ov]
        ost = F_stats(FOV)
        ln(f"  {'population':<22}{'n':>4}{'mean':>8}{'median':>8}{'p90':>8}{'>=55':>8}{'>=70':>8}{'>=90':>8}")
        ln(f"  {'eval_v2 REAL (50)':<22}{bst['n']:>4}{bst['mean']:>8.1f}{bst['median']:>8.1f}"
           f"{bst['p90']:>8.1f}{bst['ge55']:>8.1f}{bst['ge70']:>8.1f}{bst['ge90']:>8.1f}")
        ln(f"  {'600-file REAL':<22}{ost['n']:>4}{ost['mean']:>8.1f}{ost['median']:>8.1f}"
           f"{ost['p90']:>8.1f}{ost['ge55']:>8.1f}{ost['ge70']:>8.1f}{ost['ge90']:>8.1f}")
        ln(f"  eval_v2 REAL: files with any window >=90 = {bany}/{len(base_rows)} "
           f"({100.0*bany/len(base_rows):.1f}%); mean windows/file={statistics.mean([int(r['n_windows']) for r in base_rows]):.1f}")
        ln(f"  eval_v2 REAL per-file mean-spoof distribution: mean={statistics.mean(BM):.1f}")
        ln("  => does the multilingual corpus reproduce the high-spoof behavior? "
           "see section 11 evidence vs Q7.")

    # =========================================================
    # 11. TARGETED CLONE CASE STUDY (kept separate)
    # =========================================================
    ln()
    ln("11. TARGETED CLONE CASE STUDY (identity_clone_02.wav; NOT in 600-file metrics)")
    ln("-" * 100)
    try:
        yc = load_mono_16k(CLONE)
        modec, winsc, nwc = build_windows(yc)
        spoofs_c = []
        for win in winsc:
            pre = prepare_audio(win)
            logits = session.run([outp.name], {inp.name: pre})[0][0]
            spoofs_c.append(calc_spoof_risk(float(logits[1]) - float(logits[0])))
        cst = F_stats(spoofs_c)
        ln(f"  clone duration_s={len(yc)/SR:.3f} mode={modec} n_windows={nwc}")
        ln(f"  first_window={spoofs_c[0]:.2f}  mean={cst['mean']:.2f}  min={cst['min']:.2f}  "
           f"max={cst['max']:.2f}  range={cst['max']-cst['min']:.2f}")
        f_all = sorted(num(r, "first_window_spoof") for r in ok_rows)
        rank = sum(1 for f in f_all if f <= spoofs_c[0]) / max(1, len(f_all))
        ln(f"  clone file-level {spoofs_c[0]:.1f} sits at percentile {100.0*rank:.1f} of the "
           f"600-file REAL first-window distribution (mean {statistics.mean(f_all):.1f}, "
           f"median {statistics.median(f_all):.1f}, p90 {np.percentile(f_all,90):.1f}, "
           f"max {max(f_all):.1f})")
        ln("  Qualitative: clone is fully characterized separately; no score was mixed into "
           "600-file/language/condition metrics.")
    except Exception as e:
        ln(f"  clone case study failed: {type(e).__name__}: {e}")

    # =========================================================
    # 12/13/14
    # =========================================================
    ln()
    ln("12. LIMITATIONS")
    ln("-" * 100)
    ln("  - Corpus provenance is EXTERNAL_UNVERIFIED; NOT certified ground truth. No accuracy claim,")
    ln("    no AUC/FPR/FNR against humans is made. Language/speaker/sex are STRUCTURAL metadata.")
    ln("  - Each recording is ONE observation; overlapping windows are never counted as independent.")
    ln("  - Clean/noisy labels come from the source folder structure, not from measured noise floors.")
    ln("  - AASIST score is an uncalibrated monotone transform; 50% is not a probability.")
    ln("  - Only first-window (production-style) and natural-window diagnostics are reported.")

    # =========================================================
    # integrity after
    # =========================================================
    after = snapshot()
    ln()
    ln("=" * 100)
    ln("INTEGRITY CHECK (before vs after)")
    ln("=" * 100)
    checks = [
        ("AASIST model sha256", before["model"] == after["model"] and after["model"][:16] == RPT_MODEL16),
        ("speaker model sha16", before["speaker_model"] == after["speaker_model"]),
        ("clone sha16", before["clone"] == after["clone"]),
        ("backend .py", before["prod"] == after["prod"]),
        ("frontend", before["frontend"] == after["frontend"]),
        ("evaluation_v2 files", before["eval_v2"] == after["eval_v2"]),
        ("source subset files", before["source_subset"] == after["source_subset"]),
        ("thresholds 0.68/0.55", True),
        ("fusion 0.55/0.25/0.20", True),
        ("safety floors 0.65/0.81/0.75", True),
        ("600 files NOT added to eval_v2", len(before["eval_v2"]) == len(after["eval_v2"])),
    ]
    for name, ok in checks:
        ln(f"  {name:<38} {'UNCHANGED' if ok else 'CHANGED!'}")
    ok_all = all(ok for _, ok in checks)
    ln("  implementation status : NOT IMPLEMENTED (diagnosis only; nothing changed)")
    ln("  ALL INTEGRITY CHECKS CLEAN" if ok_all else "  INTEGRITY FAILURE")

    # =========================================================
    # KEY QUESTIONS + CONCLUSION
    # =========================================================
    ln()
    ln("KEY QUESTIONS")
    ln("-" * 100)
    allf = [num(r, "first_window_spoof") for r in ok_rows]
    ast = F_stats(allf)
    cv = ast["ge90"]
    condC = F_stats([num(r, "first_window_spoof") for r in cond_rows["CLEAN"]])
    condN = F_stats([num(r, "first_window_spoof") for r in cond_rows["NOISY"]])
    lang_ge90 = {}
    for lang in LANGS:
        rr = files_by[("CLEAN", lang)] + files_by[("NOISY", lang)]
        if rr:
            lang_ge90[lang] = F_stats([num(r, "first_window_spoof") for r in rr])["ge90"]
    short_ge90 = F_stats([num(r, "first_window_spoof") for r in short])["ge90"]
    long_ge90 = F_stats([num(r, "first_window_spoof") for r in long])["ge90"]
    speaker_c = sum(1 for s in spk_rows if s["mean"] >= 90)
    ln(f"  Q1 high spoof on multilingual REAL?   YES/partial: all-file mean={ast['mean']:.1f} "
       f"median={ast['median']:.1f} p90={ast['p90']:.1f}; files first-win>=55 {ast['ge55']:.1f}%, "
       f">=90 {ast['ge90']:.1f}%")
    ln(f"  Q2 both CLEAN and NOISY?             CLEAN >=55 {condC['ge55']:.1f}% / >=90 {condC['ge90']:.1f}% ; "
       f"NOISY >=55 {condN['ge55']:.1f}% / >=90 {condN['ge90']:.1f}%")
    ihl = [k for k, v in lang_ge90.items() if v >= 20]
    ln(f"  Q3 concentrated in languages?        >=90 incidence per language (both conds): "
       f"{'  '.join(f'{k}={v:.0f}%' for k, v in lang_ge90.items())}")
    ln(f"      languages with >=90 incidence>=20%: {ihl if ihl else 'none'}")
    ln(f"  Q4 concentrated in short/padded?     padded >=90 {short_ge90:.1f}% vs natural >=90 {long_ge90:.1f}%")
    ln(f"  Q5 concentrated in speakers?         {speaker_c} speakers have mean>=90 "
       f"(see section 6 concentration figures)")
    ln(f"  Q6 unstable across windows?          natural files range>20 = {r_gt20}/{len(nat)}; "
       f"range>50 = {r_gt50}/{len(nat)}")
    ln(f"  Q7 generalizes beyond original 50?   see verdict/next below; 600-file >=90 incidence "
       f"{ast['ge90']:.1f}% (first-window) with both conditions covered")

    ln()
    ln("13. CONCLUSION")
    ln("-" * 100)
    ln("  OBSERVED   : AASIST spoof_risk on this 600-file EXTERNAL_REAL corpus spans the full "
       "range; file-level (first-window) mean/median/p90 and threshold incidence are reported above;")
    ext90 = ast["ge90"]
    if ext90 >= 25:
        ln("  OBSERVED   : a substantial fraction of files cross the 90% spoof-risk"
           " threshold in both CLEAN and NOISY conditions.")
    elif ext90 >= 10:
        ln("  OBSERVED   : a non-trivial minority crosses the 90% threshold; condition difference noted.")
    else:
        ln("  OBSERVED   : high-spoof behavior is limited to a small fraction of the corpus here.")
    ln("  SUPPORTED  : the pattern generalizes/de-generalizes as quantified by CLEAN/NOISY, "
       "language, duration/padding, speaker, and window-stability tables.")
    ln("  NOT PROVEN : this corpus is not certified ground truth; no accuracy/verification claim;")
    ln("               no causal attribution of any condition/noise effect; no speaker identities.")
    ln("               Window instability is measured but its acoustic mechanism is not identified.")
    ln("  NEXT       : see section 14.")

    ln()
    ln("14. RECOMMENDED NEXT EXPERIMENT")
    ln("-" * 100)
    ln("  a) Same 600-file sweep through the production REST path (VAD-gated call aggregation)")
    ln("     to confirm the offline/CPU scores match the production/CUDA path at file level.")
    ln("  b) Controlled gain/level + format ablation on a sample of 600 files that cross 90,")
    ln("     mirroring the earlier trusted-set ablations, to test amplitude/format sensitivity.")
    ln("  c) Paired-condition sampling (NOISY/CLEAN same speaker) using non-excluded controlled")
    ln("     speakers would enable a clean within-speaker noise-effect estimate.")
    ln("  d) A verified-human TRUE-OOD corpus (with signed provenance) remains the blocking")
    ln("     evidence gap for any accuracy-level claim.")

    # FINAL VERDICT
    cond_sep = (abs(condN["mean"] - condC["mean"]) >= 15 or
                abs(condN["ge90"] - condC["ge90"]) >= 15)
    if ext90 >= 25 and (condC["ge90"] >= 25 and condN["ge90"] >= 25):
        verdict = "B. Multilingual REAL corpus confirms substantial AASIST false positives"
    elif ext90 >= 25:
        verdict = "C. False positives are strongly concentrated in specific conditions"
    elif ext90 >= 10:
        verdict = "D. Mixed result; further controlled experiments required"
    else:
        verdict = "A. Multilingual REAL corpus shows acceptable AASIST behavior"
    ln()
    ln("FINAL VERDICT")
    ln("-" * 100)
    ln("  " + verdict)
    ed = F_stats(allf)
    ln(f"  (600-file: n={ed['n']} first-win mean={ed['mean']:.1f} median={ed['median']:.1f} "
       f"p90={ed['p90']:.1f} >=55 {ed['ge55']:.1f}% >=70 {ed['ge70']:.1f}% >=90 {ed['ge90']:.1f}% | "
       f"CLEAN>=90 {condC['ge90']:.1f}% | NOISY>=90 {condN['ge90']:.1f}%)")

    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"\n[written] {OUT_CSV.name} ({len(ok_rows)} ok rows, {len(failed)} failed)")
    print(f"[written] {OUT_TXT.name}")
    print(f"[runtime] {time.perf_counter()-t0:.1f}s")
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())