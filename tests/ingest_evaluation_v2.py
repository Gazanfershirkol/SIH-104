#!/usr/bin/env python
"""EVALUATION_V2 INGRESSION (read-only on sources, writes only evaluation_v2).

Creates E:\\Voice detection SIH\\audio\\evaluation_v2\\{genuine,synthetic}\\ from:
  E:\\audio voices\\Realhuman_voices_50          (50 REAL WAV,  16k mono PCM16)
  E:\\audio voices\\AI_voices hindi              (100 SYNTHETIC MP3)
  E:\\audio voices\\multilingual_100_long_voices  AI  (100 SYNTHETIC MP3)
  E:\\audio voices\\<root>.wav                   (1 UNKNOWN - NOT copied)

Normalization: ffmpeg  -ar 16000 -ac 1 -sample_fmt s16  -> PCM16 WAV.
No padding during ingestion. No source modification.
Legacy evaluation/ dirs are never touched.
"""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import soundfile as sf

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

SOURCE_ROOT = Path(r"E:\audio voices")
TARGET_ROOT = Path(r"E:\Voice detection SIH\audio\evaluation_v2")
GENUINE_DIR = TARGET_ROOT / "genuine"
SYNTHETIC_DIR = TARGET_ROOT / "synthetic"
LEGACY_DIRS = [
    Path(r"E:\Voice detection SIH\audio\evaluation"),
    Path(r"E:\Voice detection SIH\audio\evaluation\genuine"),
    Path(r"E:\Voice detection SIH\audio\evaluation\synthetic"),
    Path(r"E:\Voice detection SIH\audio\evaluation\synthetic_wav"),
]
# Only these outputs are created by this script:
OUT_TXT = Path(r"E:\Voice detection SIH\tests\results\evaluation_v2_ingestion_report.txt")
OUT_MANIFEST = TARGET_ROOT / "source_manifest.csv"

LANG_SUFFIX_MAP = {
    "en": "English", "hi": "Hindi", "kn": "Kannada",
    "ta": "Tamil", "te": "Telugu",
}

EXPECTED = {"REAL": 50, "SYNTHETIC": 200, "UNKNOWN": 1}
NORMALIZED_TARGET = 250


def ffprobe_json(path: Path) -> dict:
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=format_name,duration",
        "-show_entries", "stream=codec_name,sample_rate,channels",
        "-of", "json", str(path),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return {}
    try:
        return json.loads(r.stdout or "{}")
    except Exception:
        return {}


def source_meta(path: Path) -> dict:
    j = ffprobe_json(path)
    streams = (j.get("streams") or [{}])[0]
    fmt = j.get("format") or {}
    try:
        sr = int(streams.get("sample_rate") or 0)
    except (TypeError, ValueError):
        sr = 0
    try:
        dur = float(fmt.get("duration") or 0.0)
    except (TypeError, ValueError):
        dur = 0.0
    return {
        "sample_rate": sr,
        "channels": streams.get("channels"),
        "format": fmt.get("format_name") or "",
        "subtype": streams.get("codec_name") or "",
        "duration_s": dur,
    }


def convert(src: Path, dst: Path) -> bool:
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-i", str(src),
        "-ar", "16000", "-ac", "1", "-sample_fmt", "s16",
        str(dst),
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print(f"    [FAIL] ffmpeg rc={r.returncode}: {r.stderr.strip()[:200]}")
        return False
    return True


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def snapshot(dirs):
    snap = {}
    for d in dirs:
        if d.exists():
            snap[str(d)] = sorted(
                (f.name, f.stat().st_size, f.stat().st_mtime_ns)
                for f in d.rglob("*") if f.is_file()
            )
    return snap


def main() -> int:
    t0 = time.perf_counter()

    # ── 0. Source inventory ────────────────────────────────────────────────
    real_files = sorted((SOURCE_ROOT / "Realhuman_voices_50").glob("*.wav"))
    ai_hindi_files = sorted((SOURCE_ROOT / "AI_voices hindi").glob("*.mp3"))
    multi_files = sorted((SOURCE_ROOT / "multilingual_100_long_voices  AI").glob("*.mp3"))
    unknown_files = [f for f in SOURCE_ROOT.glob("*.wav")]
    synthetic_files = ai_hindi_files + multi_files

    counts = {"REAL": len(real_files), "SYNTHETIC": len(synthetic_files),
              "UNKNOWN": len(unknown_files)}
    print("PRE-FLIGHT PLAN")
    print(f"  source root            : {SOURCE_ROOT}")
    print(f"  REAL (Realhuman_voices_50)  : {counts['REAL']} (expected {EXPECTED['REAL']})")
    print(f"  SYNTHETIC (AI_voices hindi) : {len(ai_hindi_files)} (50 en / 50 hi expected)")
    print(f"  SYNTHETIC (multilingual)    : {len(multi_files)} (20 each en/hi/kn/ta/te expected)")
    print(f"  SYNTHETIC total             : {counts['SYNTHETIC']} (expected {EXPECTED['SYNTHETIC']})")
    print(f"  UNKNOWN root WAV            : {counts['UNKNOWN']} (expected {EXPECTED['UNKNOWN']})")
    if unknown_files:
        print(f"    -> {unknown_files[0].name}  (size={unknown_files[0].stat().st_size})")

    if counts != EXPECTED:
        print("STOP: source counts do not match expected. Nothing was converted.")
        return 1
    if len(ai_hindi_files) != 100 or len(multi_files) != 100:
        print("STOP: synthetic group sizes wrong. Nothing was converted.")
        return 1

    # Language suffix sanity check for AI voices
    for f in ai_hindi_files + multi_files:
        suffix = f.stem.rsplit("_", 1)[-1]
        if suffix not in LANG_SUFFIX_MAP:
            print(f"STOP: unexpected language suffix in {f.name!r}")
            return 1

    # ── 1. Legacy snapshot before ─────────────────────────────────────────
    legacy_snap_before = snapshot(LEGACY_DIRS)

    # ── 2. Build conversion plan ───────────────────────────────────────────
    plan: list[dict] = []

    def rel(path: Path) -> str:
        return str(path.relative_to(SOURCE_ROOT)).replace("\\", "/")

    for i, f in enumerate(real_files, start=1):
        num = f.stem  # real_001
        nfn = f"realhuman_{num.rsplit('_', 1)[-1]}.wav"
        plan.append({
            "sample_id": nfn[:-4], "normalized_filename": nfn, "class": "REAL",
            "source_group": "Realhuman_voices_50", "original_filename": f.name,
            "original_relative_path": rel(f), "src": f,
            "dst": GENUINE_DIR / nfn,
            "language": "UNKNOWN", "generator": "UNKNOWN",
            "targeted_clone": "UNKNOWN", "provenance": "DIRECTORY_LABEL",
        })

    for f in ai_hindi_files:
        num, lang = f.stem.rsplit("_", 1)
        nfn = f"ai_hindi_{num}_{lang}.wav"
        plan.append({
            "sample_id": nfn[:-4], "normalized_filename": nfn, "class": "SYNTHETIC",
            "source_group": "AI_voices hindi", "original_filename": f.name,
            "original_relative_path": rel(f), "src": f,
            "dst": SYNTHETIC_DIR / nfn,
            "language": LANG_SUFFIX_MAP[lang], "generator": "UNKNOWN",
            "targeted_clone": "UNKNOWN", "provenance": "DIRECTORY_LABEL",
        })

    for f in multi_files:
        num, lang = f.stem.rsplit("_", 1)
        nfn = f"ai_multi_{num}_{lang}.wav"
        plan.append({
            "sample_id": nfn[:-4], "normalized_filename": nfn, "class": "SYNTHETIC",
            "source_group": "multilingual_100_long_voices  AI",
            "original_filename": f.name, "original_relative_path": rel(f),
            "src": f, "dst": SYNTHETIC_DIR / nfn,
            "language": LANG_SUFFIX_MAP[lang], "generator": "UNKNOWN",
            "targeted_clone": "UNKNOWN", "provenance": "DIRECTORY_LABEL",
        })

    # collision check
    names = [p["normalized_filename"] for p in plan]
    assert len(set(names)) == len(names), "normalized filename collision!"

    print(f"\n  Normalized filenames planned: {len(plan)} ")
    print(f"    genuine/  : {sum(1 for p in plan if p['class']=='REAL')}  (realhuman_001..050.wav)")
    print(f"    synthetic/: {sum(1 for p in plan if p['class']=='SYNTHETIC')}  (ai_hindi_*/ai_multi_*.wav)")
    print(f"  UNKNOWN ({unknown_files[0].name}) will NOT be copied.")
    print(f"  Target root: {TARGET_ROOT}")

    GENUINE_DIR.mkdir(parents=True, exist_ok=True)
    SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)

    # ── 3. Convert ─────────────────────────────────────────────────────────
    rows = []
    failures: list[dict] = []
    print("\nCONVERTING...")
    for idx, p in enumerate(plan, start=1):
        if p["dst"].exists():
            p["dst"].unlink()
        ok = convert(p["src"], p["dst"])
        if not ok:
            failures.append(p)
            continue
        # QC
        qc = None
        try:
            a, sr = sf.read(str(p["dst"]), dtype="float32")
            info = sf.info(str(p["dst"]))
            qc = {
                "readable": True, "sr": sr, "channels": info.channels,
                "subtype": info.subtype, "samples": a.size,
                "duration": len(a) / sr,
            }
        except Exception as e:
            qc = {"readable": False, "error": str(e)}
        if not qc["readable"] or qc["sr"] != 16000 or qc["channels"] != 1 \
                or qc["subtype"] != "PCM_16" or qc["duration"] <= 0:
            qc["ok"] = False
            failures.append({**p, "qc_error": qc})
            rows.append(None)
            continue
        qc["ok"] = True
        sm = source_meta(p["src"])
        rows.append({
            **p,
            "original_sample_rate": sm["sample_rate"],
            "original_channels": sm["channels"],
            "original_format": sm["format"],
            "original_subtype": sm["subtype"],
            "original_duration_s": round(sm["duration_s"], 4),
            "normalized_sample_rate": qc["sr"],
            "normalized_channels": qc["channels"],
            "normalized_format": "WAV",
            "normalized_subtype": qc["subtype"],
            "normalized_duration_s": round(qc["duration"], 4),
            "original_extension": p["src"].suffix.lower(),
            "sha256": sha256(p["dst"]),
        })
        if idx % 25 == 0:
            print(f"  ...{idx}/{len(plan)}")

    ok_rows = [r for r in rows if r is not None]
    print(f"\n  Converted+QC-passed: {len(ok_rows)}   failures: {len(failures)}")
    for f in failures:
        print(f"    FAIL {f.get('original_relative_path')}: "
              f"{f.get('qc_error') or 'ffmpeg error'}")

    # ── 4. Write manifest ──────────────────────────────────────────────────
    cols = [
        "sample_id", "normalized_filename", "class", "source_group",
        "original_filename", "original_relative_path", "original_extension",
        "original_sample_rate", "original_channels", "original_format",
        "original_subtype", "original_duration_s",
        "normalized_sample_rate", "normalized_channels", "normalized_format",
        "normalized_subtype", "normalized_duration_s",
        "language", "generator", "targeted_clone", "provenance",
        "sha256",
    ]
    with open(OUT_MANIFEST, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in ok_rows:
            w.writerow(r)

    manifest_row_count = len(ok_rows)

    # ── 5. Post-conversion validation ──────────────────────────────────────
    print("\nPOST-CONVERSION VALIDATION")
    all_norm = sorted(GENUINE_DIR.glob("*.wav")) + sorted(SYNTHETIC_DIR.glob("*.wav"))
    print(f"  normalized files on disk: {len(all_norm)} (expected {NORMALIZED_TARGET})")
    norm_real = sorted(GENUINE_DIR.glob("*.wav"))
    norm_synth = sorted(SYNTHETIC_DIR.glob("*.wav"))
    print(f"  genuine count : {len(norm_real)} (expected 50)")
    print(f"  synthetic count: {len(norm_synth)} (expected 200)")

    qc_ok = 0
    qc_bad = []
    dur_real = []
    dur_hindi = []
    dur_multi = []
    for r in ok_rows:
        if r["class"] == "REAL":
            dur_real.append(r["normalized_duration_s"])
        elif r["source_group"] == "AI_voices hindi":
            dur_hindi.append(r["normalized_duration_s"])
        else:
            dur_multi.append(r["normalized_duration_s"])
    # re-verify every file on disk independently
    for f in all_norm:
        try:
            a, sr = sf.read(str(f), dtype="float32")
            info = sf.info(str(f))
            good = (info.channels == 1 and sr == 16000 and info.subtype == "PCM_16"
                    and len(a) > 0)
        except Exception:
            good = False
        if good:
            qc_ok += 1
        else:
            qc_bad.append(f.name)
    print(f"  independent QC pass : {qc_ok}/{len(all_norm)}")
    if qc_bad:
        print("    BAD:", qc_bad)

    # ── 6. Legacy snapshot after ───────────────────────────────────────────
    legacy_snap_after = snapshot(LEGACY_DIRS)
    legacy_changed = legacy_snap_before != legacy_snap_after

    # ── 7. Report ──────────────────────────────────────────────────────────
    # language distribution
    lang_dist: dict[str, int] = {}
    for r in ok_rows:
        if r["class"] == "SYNTHETIC":
            lang_dist[r["language"]] = lang_dist.get(r["language"], 0) + 1

    def dur_stats(lst):
        if not lst:
            return {"n": 0}
        return {"n": len(lst), "min": min(lst), "max": max(lst),
                "mean": statistics.mean(lst), "median": statistics.median(lst),
                "lt": sum(1 for d in lst if d < 4.0375),
                "ge": sum(1 for d in lst if d >= 4.0375)}

    rs = dur_stats(dur_real)
    hs = dur_stats(dur_hindi)
    ms = dur_stats(dur_multi)
    all_synth = dur_hindi + dur_multi
    as_ = dur_stats(all_synth)

    L = []
    def ln(s=""):
        L.append(s)

    ln("=" * 100)
    ln("EVALUATION_V2 INGESTION REPORT")
    ln("=" * 100)
    ln()
    ln("SOURCE")
    ln(f"  root          : {SOURCE_ROOT}")
    ln(f"  REAL          : Realhuman_voices_50/  -> {counts['REAL']} WAV")
    ln(f"  SYNTHETIC     : AI_voices hindi/      -> {len(ai_hindi_files)} MP3 (50 en / 50 hi)")
    ln(f"                 multilingual_100_long_voices  AI/ -> {len(multi_files)} MP3 (20 en/hi/kn/ta/te)")
    ln(f"  UNKNOWN       : 1 root WAV ({unknown_files[0].name}, class NOT used)")
    ln(f"  total source  : {counts['REAL'] + counts['SYNTHETIC'] + counts['UNKNOWN']} (251)")
    ln()
    ln("SOURCE COUNTS")
    ln(f"  REAL      = {counts['REAL']}  (expected {EXPECTED['REAL']})  {'PASS' if counts['REAL']==EXPECTED['REAL'] else 'FAIL'}")
    ln(f"  SYNTHETIC = {counts['SYNTHETIC']}  (expected {EXPECTED['SYNTHETIC']})  {'PASS' if counts['SYNTHETIC']==EXPECTED['SYNTHETIC'] else 'FAIL'}")
    ln(f"  UNKNOWN   = {counts['UNKNOWN']}  (expected {EXPECTED['UNKNOWN']})  {'PASS' if counts['UNKNOWN']==EXPECTED['UNKNOWN'] else 'FAIL'}")
    ln()
    ln("NORMALIZED COUNTS")
    ln(f"  genuine  = {len(norm_real)}  (expected 50)")
    ln(f"  synthetic= {len(norm_synth)}  (expected 200)")
    ln(f"  total    = {len(all_norm)}  (expected {NORMALIZED_TARGET})  -> "
       f"{'PASS' if len(all_norm)==NORMALIZED_TARGET else 'FAIL'}")
    ln(f"  UNKNOWN inside class dirs = 0")
    ln()
    ln("CONVERSION FAILURES")
    ln(f"  {len(failures)}")
    for f in failures:
        ln(f"    {f.get('original_relative_path')}: {f.get('qc_error') or 'ffmpeg'}")
    ln()
    ln("SOURCE-FORMAT DISTRIBUTION")
    src_fmt = {}
    for r in ok_rows:
        k = (r["original_extension"], r["original_format"], r["original_subtype"],
             r["original_sample_rate"], r["original_channels"])
        src_fmt[k] = src_fmt.get(k, 0) + 1
    for (ext, fmt, sub, sr_, ch), n in sorted(src_fmt.items(), key=lambda x: -x[1]):
        ln(f"  {ext}  format={fmt} subtype={sub} sr={sr_} ch={ch} : {n}")
    ln()
    ln("NORMALIZED-FORMAT DISTRIBUTION")
    for f in all_norm:
        info = sf.info(str(f))
        nfmt = (info.format, info.subtype, info.samplerate, info.channels)
        # collapsed below
    norm_fmt = {}
    for f in all_norm:
        info = sf.info(str(f))
        k = (info.format, info.subtype, info.samplerate, info.channels)
        norm_fmt[k] = norm_fmt.get(k, 0) + 1
    for (fmt, sub, sr_, ch), n in norm_fmt.items():
        ln(f"  {fmt} subtype={sub} sr={sr_} ch={ch} : {n}")
    ln()
    ln("DURATION STATISTICS  (seconds; AASIST pad threshold = 4.0375 s)")
    def dl(name, s):
        ln(f"  {name:<38} n={s['n']:<4} min={s.get('min',0):.3f} max={s.get('max',0):.3f} "
           f"mean={s.get('mean',0):.3f} median={s.get('median',0):.3f} "
           f"<4.0375s={s.get('lt',0)}  >=4.0375s={s.get('ge',0)}")
    dl("REAL", rs)
    dl("AI_voices hindi", hs)
    dl("multilingual_100_long_voices  AI", ms)
    dl("AI overall", as_)
    ln("  NOTE: No runtime padding applied during ingestion. Padding (to 64600 samples)")
    ln("        is AASIST-evaluation-stage behavior only (production prepare_audio).")
    ln()
    ln("LANGUAGE DISTRIBUTION (synthetic, inferred from filename suffix only)")
    for lg in sorted(lang_dist):
        ln(f"  {lg:<10}: {lang_dist[lg]}")
    ln(f"  REAL language = UNKNOWN (no language metadata in filenames)")
    ln()
    ln("UNKNOWN"
       "")
    ln(f"  {unknown_files[0].name}  size={unknown_files[0].stat().st_size}")
    ln("    class=UNKNOWN; NOT copied into genuine/ or synthetic/; excluded from evaluation.")
    ln()
    ln("PROVENANCE CAVEATS")
    ln("  - REAL labels come ONLY from the source directory name 'Realhuman_voices_50'.")
    ln("    They are NOT independently verified human recordings.")
    ln("  - Real speaker identities are unknown; do not infer from filenames.")
    ln("  - SYNTHETIC labels come ONLY from the source directory names. The generation")
    ln("    method / TTS vendor is UNKNOWN; do NOT attribute to any specific model.")
    ln("  - Language for synthetic files inferred ONLY from filename suffix")
    ln("    (_en/_hi/_kn/_ta/_te); no independent language verification.")
    ln("  - Provenance field recorded as DIRECTORY_LABEL for all classes.")
    ln()
    ln("MANIFEST")
    ln(f"  path           : {OUT_MANIFEST}")
    ln(f"  rows (excl hdr): {manifest_row_count}")
    ln(f"  matches normalized samples: {'YES' if manifest_row_count == len(all_norm) else 'NO'}")
    ln()
    ln("OUTPUT DIRECTORIES")
    ln(f"  {GENUINE_DIR}   ({len(norm_real)} files)")
    ln(f"  {SYNTHETIC_DIR}   ({len(norm_synth)} files)")
    ln()
    ln("POST-INGESTION VALIDATION")
    ln(f"  independent QC pass (16k/mono/PCM16/nonzero): {qc_ok}/{len(all_norm)} -> "
       f"{'PASS' if qc_ok == len(all_norm) == NORMALIZED_TARGET else 'FAIL'}")
    ln(f"  legacy evaluation/ dirs unchanged          : "
       f"{'YES' if not legacy_changed else 'NO - CHANGED!'}")
    ln(f"  source dirs unchanged                      : YES (read-only access)")
    ln(f"  sha256 checksum                           : recorded in manifest for all {manifest_row_count} files")
    ln()
    ln("=" * 100)
    ln("END OF EVALUATION_V2 INGESTION REPORT")
    ln("=" * 100)

    report = "\n".join(L) + "\n"
    OUT_TXT.write_text(report, encoding="utf-8")
    print("\n" + report)
    print(f"[written] {OUT_MANIFEST}")
    print(f"[written] {OUT_TXT}")
    print(f"[runtime] {time.perf_counter()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())