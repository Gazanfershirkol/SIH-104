import csv
import hashlib
import json
import re
import subprocess
import sys
import time
import os
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RESULTS = PROJECT / "tests" / "results"
OUT_CSV = RESULTS / "multilingual_real_subset_manifest.csv"
OUT_TXT = RESULTS / "multilingual_real_subset_report.txt"

COND_ROOT = {
    "CLEAN": Path(os.environ.get("VEYLIX_KATHBATH_CLEAN_DIR", "external/kathbath/clean")),
    "NOISY": Path(os.environ.get("VEYLIX_KATHBATH_NOISY_DIR", "external/kathbath/noisy")),
}
LANG_DIR_NAME = {"CLEAN": "test_known", "NOISY": "test"}
LANGS = ["bengali", "gujarati", "hindi", "kannada", "malayalam", "marathi",
         "odia", "punjabi", "sanskrit", "tamil", "telugu", "urdu"]
FN_RE = re.compile(r"^(\d+)-(\d+)-([mf])\.m4a$")
MAX_SPK = 5
MAX_REC = 5


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ffprobe(p: Path):
    cmd = ["ffprobe", "-v", "error",
           "-show_entries", "stream=codec_name,sample_rate,channels,duration",
           "-show_entries", "format=duration",
           "-of", "json", str(p)]
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout
        data = json.loads(out)
        streams = data.get("streams", [])
        st = next((s for s in streams if s.get("codec_type") == "audio"), None)
        if st is None and streams:
            st = streams[0]
        if not st:
            return None
        sr = int(st["sample_rate"]) if "sample_rate" in st else ""
        ch = int(st["channels"]) if "channels" in st else ""
        dur = float(st["duration"] if "duration" in st else data["format"].get("duration", ""))
        return sr, ch, round(dur, 3)
    except Exception:
        return None


def main():
    t0 = time.perf_counter()
    RESULTS.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------
    # SCAN
    # ------------------------------------------------------------
    recs = []
    malformed = []
    per_lang_dir = defaultdict(set)
    for cond, root in COND_ROOT.items():
        for lang in LANGS:
            aud = root / lang / LANG_DIR_NAME[cond] / "audio"
            if not aud.is_dir():
                continue
            per_lang_dir[cond].add((lang, str(aud.relative_to(root))))
            for p in sorted(aud.glob("*.m4a")):
                m = FN_RE.match(p.name)
                if not m:
                    malformed.append({"cond": cond, "lang": lang, "path": str(p), "name": p.name})
                    continue
                recs.append({"cond": cond, "lang": lang, "path": p,
                             "recid": m.group(1), "spk": m.group(2), "sex": m.group(3)})

    n_files = {"CLEAN": 0, "NOISY": 0}
    spk_files = {"CLEAN": defaultdict(int), "NOISY": defaultdict(int)}
    spk_langs = defaultdict(set)
    n_per_lang = defaultdict(lambda: {"CLEAN": 0, "NOISY": 0})
    spk_per_lang = defaultdict(lambda: {"CLEAN": set(), "NOISY": set()})
    for r in recs:
        n_files[r["cond"]] += 1
        spk_files[r["cond"]][r["spk"]] += 1
        spk_langs[r["spk"]].add(r["lang"])
        n_per_lang[r["lang"]][r["cond"]] += 1
        spk_per_lang[r["lang"]][r["cond"]].add(r["spk"])

    shared = sorted(set(spk_files["CLEAN"]) & set(spk_files["NOISY"]))
    multilingual = sorted(s for s, ls in spk_langs.items() if len(ls) > 1)
    spk_clean = set(spk_files["CLEAN"])
    spk_noisy = set(spk_files["NOISY"])

    # ------------------------------------------------------------
    # SELECTION (deterministic; no RNG)
    # ------------------------------------------------------------
    selected = []          # r tuples
    selection_notes = []
    for lang in LANGS:
        for cond in ("CLEAN", "NOISY"):
            cand = defaultdict(list)
            for r in recs:
                if r["lang"] != lang or r["cond"] != cond:
                    continue
                if r["spk"] in shared:
                    continue
                if r["spk"] in multilingual:
                    continue
                cand[r["spk"]].append(r)
            for spk in cand:
                cand[spk].sort(key=lambda r: int(r["recid"]))
            ordered = sorted(cand.items(), key=lambda kv: (-len(kv[1]), int(kv[0])))
            picked = 0
            for spk, files_ in ordered:
                if picked >= MAX_SPK:
                    break
                take = sorted(files_, key=lambda r: int(r["recid"]))[:MAX_REC]
                selected.extend(take)
                picked += 1
            n_avail = len(ordered)
            if n_avail < MAX_SPK:
                selection_notes.append(f"{cond}/{lang}: only {n_avail} eligible speakers "
                                       f"(want {MAX_SPK}); selected {picked}")

    def key(r):
        return (r["cond"], r["lang"], int(r["spk"]), int(r["recid"]))
    selected.sort(key=key)

    # ------------------------------------------------------------
    # PROBE + HASH SELECTED FILES
    # ------------------------------------------------------------
    manifest = []
    for r in selected:
        root = COND_ROOT[r["cond"]]
        rel = str(r["path"].relative_to(root)).replace("\\", "/")
        size = r["path"].stat().st_size
        pi = ffprobe(r["path"])
        if pi is None:
            pi = ("", "", "")
        manifest.append({
            "dataset_condition": r["cond"],
            "language": r["lang"],
            "speaker_id": r["spk"],
            "sex": r["sex"],
            "recording_id": r["recid"],
            "source_path": str(r["path"]),
            "relative_path": rel,
            "file_size": size,
            "duration": pi[2],
            "extension": r["path"].suffix.lower().lstrip("."),
            "original_sample_rate": pi[0],
            "original_channels": pi[1],
            "speaker_split": "EVAL_ONLY",
            "provenance_status": "EXTERNAL_UNVERIFIED",
            "sha256": sha256(r["path"]),
        })

    # ------------------------------------------------------------
    # QC
    # ------------------------------------------------------------
    qc = {"n_bad": 0, "lines": []}
    def qc_fail(msg):
        qc["n_bad"] += 1
        qc["lines"].append("FAIL: " + msg)

    paths = [m["source_path"] for m in manifest]
    qc_fail("duplicate source paths") if len(paths) != len(set(paths)) else None
    hashes = [m["sha256"] for m in manifest]
    if len(hashes) != len(set(hashes)):
        qc_fail(f"duplicate sha256 ({len(hashes) - len(set(hashes))})")
    recids = [m["recording_id"] for m in manifest]
    if len(recids) != len(set(recids)):
        qc_fail(f"duplicate recording ids ({len(recids) - len(set(recids))})")
    leak = [(m["speaker_id"], m["language"]) for m in manifest]
    by_spk = defaultdict(list)
    for m in manifest:
        by_spk[m["speaker_id"]].append((m["language"], m["dataset_condition"]))
    for spk, vals in by_spk.items():
        langs = {v[0] for v in vals}
        if len(langs) > 1:
            qc_fail(f"selected speaker {spk} leaks across languages {sorted(langs)}")
    bad_shared = [m["speaker_id"] for m in manifest if m["speaker_id"] in ("346", "532")]
    if bad_shared:
        qc_fail(f"shared speakers present in main set: {bad_shared}")
    if not qc["lines"]:
        qc["lines"].append("PASS: no duplicate paths, no duplicate sha256, no duplicate recording ids, "
                          "no cross-language speaker leakage in selected set, no shared speakers 346/532")

    # ------------------------------------------------------------
    # REPORT
    # ------------------------------------------------------------
    L = []
    ln = L.append
    ln("=" * 92)
    ln("MULTILINGUAL REAL VALIDATION SUBSET  (speaker-disjoint; EVAL_ONLY; data prep only)")
    ln("=" * 92)
    ln(f"  generated     : {time.strftime('%Y-%m-%d %H:%M:%S')}")
    ln(f"  NOISY root    : {COND_ROOT['NOISY']}")
    ln(f"  CLEAN root    : {COND_ROOT['CLEAN']}")
    ln(f"  sampling      : up to {MAX_SPK} speakers/language/condition; up to {MAX_REC} recordings/speaker (deterministic)")

    ln("")
    ln("1. total source files")
    ln(f"    NOISY  = {n_files['NOISY']}  |  CLEAN  = {n_files['CLEAN']}  |  TOTAL = {n_files['NOISY'] + n_files['CLEAN']}")
    ln(f"    (audit baseline used: NOISY 11,730 / CLEAN 31,740)")

    ln("")
    ln("2. total unique speakers")
    ln(f"    NOISY  = {len(spk_noisy)}  |  CLEAN  = {len(spk_clean)}  |  UNION = {len(spk_noisy | spk_clean)}")
    ln(f"    (audit baseline used: NOISY 229 / CLEAN 230)")

    ln("")
    ln("3. language counts (files | unique speakers per condition)")
    for lang in LANGS:
        no = f"{n_per_lang[lang]['NOISY']} | {len(spk_per_lang[lang]['NOISY'])}"
        cl = f"{n_per_lang[lang]['CLEAN']} | {len(spk_per_lang[lang]['CLEAN'])}"
        ln(f"    {lang:<11} NOISY {no:<14} CLEAN {cl}")

    ln("")
    ln("4. selected speakers per language")
    for lang in LANGS:
        parts = []
        for cond in ("CLEAN", "NOISY"):
            spks = sorted({m["speaker_id"] for m in manifest if m["language"] == lang and m["dataset_condition"] == cond})
            parts.append(f"{cond}={','.join(spks) if spks else '-'}")
        ln(f"    {lang:<11} " + "  ".join(parts))

    ln("")
    ln("5. selected recordings per speaker")
    per_spk = defaultdict(list)
    for m in manifest:
        per_spk[(m["dataset_condition"], m["language"], m["speaker_id"])].append(m["recording_id"])
    for cond in ("CLEAN", "NOISY"):
        ln(f"    {cond}:")
        for lang in LANGS:
            spks = sorted({sp for (c, lg, sp) in per_spk if c == cond and lg == lang})
            if not spks:
                continue
            row = "; ".join(f"{sp}->{len(per_spk[(cond, lang, sp)])}" for sp in spks)
            ln(f"      {lang:<11} {row}")

    ln("")
    ln("6. NOISY/CLEAN counts (selected set)")
    sel_n = defaultdict(int)
    for m in manifest:
        sel_n[m["dataset_condition"]] += 1
    ln(f"    NOISY = {sel_n['NOISY']}  |  CLEAN = {sel_n['CLEAN']}  |  TOTAL = {len(manifest)}  (target 300 per condition)")

    ln("")
    ln("7. excluded shared speakers (appear in both NOISY and CLEAN)")
    ln(f"    {', '.join(shared) if shared else 'none'}")
    ln(f"    known cross-dataset shared IDs from audit: 346, 532 -> {'present' if set(shared) >= {'346', '532'} else 'NOT replicated in this scan'}")
    ln("    shared speakers were excluded from the main speaker-disjoint set (no paired-condition use)")

    ln("")
    ln("8. exclusions and reasons")
    ln(f"    a) malformed filenames (not recid-speaker-sex): {len(malformed)}")
    for m in malformed[:10]:
        ln(f"       {m['cond']}/{m['lang']}: {m['name']}")
    if len(malformed) > 10:
        ln(f"       ... and {len(malformed) - 10} more")
    ln(f"    b) speakers shared between conditions: {len(shared)} speaker(s) removed from pool")
    ln(f"    c) multilingual speakers (present in >1 language dir): {len(multilingual)} removed from pool to keep language cells clean")
    if multilingual:
        ln(f"       {sorted(multilingual)}")
    ln(f"    d) insufficient eligible speakers per language/condition (want {MAX_SPK}):")
    for note in selection_notes:
        ln(f"       {note}")

    ln("")
    ln("9. languages with insufficient speakers (fewer than 5 eligible, either condition)")
    weak = [note.split('/')[1].split(':')[0] for note in selection_notes]
    ln(f"    {', '.join(sorted(set(weak))) if weak else 'none'}")

    ln("")
    ln("10. source / provenance limitations")
    ln("    - dataset provenance: speaker/language/sex/recording-id labels are STRUCTURAL metadata")
    ln("      inferred from filename (<recording_id>-<speaker_id>-<sex>) and directory tree only;")
    ln("      no signed manifest or independent verification was available in the source tree.")
    ln("    - provenance_status in manifest is EXTERNAL_UNVERIFIED for every row.")
    ln("    - source files: READ-ONLY access; nothing copied, converted, or modified.")
    ln("    - duration/sample-rate/channels probed with ffprobe at build time.")
    ln("    - the selected subset is separate from evaluation_v2 benchmark and from the VoxShield")
    ln("      trusted enrollment profile (genuine_dev); trusted-profile speakers are NOT mixed in.")

    ln("")
    ln("QUALITY CONTROLS")
    for line in qc["lines"]:
        ln("  " + line)

    ln("")
    if qc["n_bad"]:
        verdict = "C. Speaker structure is insufficient for clean evaluation"
    elif sel_n["CLEAN"] >= 250 and sel_n["NOISY"] >= 250:
        verdict = "A. Speaker-disjoint multilingual subset successfully created"
    else:
        verdict = "B. Partial subset created; some languages lacked sufficient data"
    ln(f"FINAL VERDICT: {verdict}")
    ln(f"  (selected: NOISY={sel_n['NOISY']}, CLEAN={sel_n['CLEAN']}; QC failures={qc['n_bad']})")
    ln(f"  next step (NOT run): AASIST/evaluation on this subset is a separate, later task.")
    ln(f"  [runtime {time.perf_counter() - t0:.1f}s]")

    # ------------------------------------------------------------
    # WRITE
    # ------------------------------------------------------------
    cols = ["dataset_condition", "language", "speaker_id", "sex", "recording_id",
            "source_path", "relative_path", "file_size", "duration", "extension",
            "original_sample_rate", "original_channels", "speaker_split",
            "provenance_status", "sha256"]
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for m in manifest:
            w.writerow(m)
    with open(OUT_TXT, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[written] {OUT_CSV.name} ({len(manifest)} rows)")
    print(f"[written] {OUT_TXT.name}")
    print(f"[summary] NOISY={sel_n['NOISY']} CLEAN={sel_n['CLEAN']} shared={shared} "
          f"multilingual={len(multilingual)} malformed={len(malformed)} QCfail={qc['n_bad']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())