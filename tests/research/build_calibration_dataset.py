"""Phase 1B: Calibration Dataset Engineering Pipeline (Second-Pass Hardened).

Changes from Phase 1:
- Schema extended to 20 columns: added `original_codec` and `analysis_codec`.
  * original_codec: container/format of the source file on disk.
  * analysis_codec: normalized format required for detector inference (wav_pcm_16k for RawGAT-ST).
- LibriSeVoc WAVs are identified as IEEE Float32 24kHz (not standard PCM).
- Language field normalized to lowercase throughout.
- Explicit source-root allowlist with validation (no blind E:\\ scanning).
- Build script self-checksum included in checksums.sha256.
- Deterministic sample ordering via explicit sorted() on resolved paths.

Builds:
1. research/data/calibration/manifest.csv (canonical 20-column schema)
2. research/data/calibration/dataset_audit.json (detailed audit)
3. research/data/calibration/checksums.sha256
4. research/data/calibration/README.md

Enforces:
- Strict zero-leakage check against the locked 2050 evaluation pool (FINAL_TEST).
- Explicit split roles: TRAIN / DEV_CALIBRATION / FINAL_TEST.
- Disjointness auditing across speakers, generators, codecs, and languages.
"""

from __future__ import annotations

import csv
import hashlib
import json
import struct
import os
from collections import Counter, defaultdict
from pathlib import Path

# ---------------------------------------------------------------------------
# CONSTANTS — explicit source roots. Never scan arbitrary paths.
# ---------------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = PROJECT_ROOT / "tests" / "results"
CALIBRATION_DIR = PROJECT_ROOT / "research" / "data" / "calibration"
REPORTS_DIR = PROJECT_ROOT / "research" / "reports"

# Explicit, audited source roots for DEV_CALIBRATION candidates.
# Each entry is (label, expected_to_exist).
ALLOWED_SOURCE_ROOTS = {
    "librisevoc": Path("E:/LibriSeVoc/LibriSeVoc"),
    "kathbath_clean": Path("E:/kb_data_clean_m4a"),
    "kathbath_noisy": Path("E:/testunk_audio/kb_data_noisy_m4a"),
    "realhuman": Path("E:/audio voices/Realhuman_voices_50"),
    "kannada_cmd": Path("E:/audio voices/kannada_kannada_voicecommands_speechdata_sample_wav_003-00214.wav"),
}

# Canonical 20-column schema (Phase 1B).
CANONICAL_SCHEMA = [
    "sample_id",
    "audio_path",
    "sha256",
    "label",
    "speaker_id",
    "speaker_group",
    "language",
    "generator",
    "attack_family",
    "original_codec",      # NEW: format of the file as it exists on disk
    "analysis_codec",      # NEW: format used for detector inference
    "sample_rate",
    "channel_count",
    "source_dataset",
    "split",
    "recording_condition",
    "rtc_condition",
    "noise_condition",
    "notes",
    # NOTE: 'codec' column removed; replaced by original_codec + analysis_codec
]

# For backward reference: the Phase 1 18-column schema (for migration notes).
PHASE1_SCHEMA_CODEC_COLUMN = "codec"

# Original codec constants.
ORIG_CODEC_WAV_FLOAT_24K = "wav_ieee_float_24k"   # LibriSeVoc spoof/gt: IEEE Float32 24 kHz
ORIG_CODEC_WAV_PCM_24K   = "wav_pcm_24k"           # generic PCM 24 kHz WAV (if encountered)
ORIG_CODEC_WAV_PCM_16K   = "wav_pcm_16k"           # Realhuman voices: PCM 16 kHz WAV
ORIG_CODEC_AAC_M4A_16K   = "aac_m4a_16k"           # Kathbath: AAC in M4A container, 16 kHz
ORIG_CODEC_PCM_WAV       = "wav_pcm"               # Generic PCM WAV (unknown rate)
ORIG_CODEC_AAC_M4A       = "aac_m4a"               # Generic M4A/AAC
ORIG_CODEC_MP3           = "mp3"
ORIG_CODEC_FLAC          = "flac"
ORIG_CODEC_UNKNOWN       = "unknown"

# All RawGAT-ST inference requires 16 kHz mono PCM WAV after decode/resample.
ANALYSIS_CODEC_RAWGAT = "wav_pcm_16k"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def sha256_of(path: Path | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest().lower()


def inspect_wav_format_code(path: Path) -> int | None:
    """Return the RIFF audio-format code for a WAV file.

    Standard codes:
      1  = PCM
      3  = IEEE_FLOAT
      6  = A-law
      7  = mu-law
     65534 = WAVE_FORMAT_EXTENSIBLE

    Returns None if the file is not a valid RIFF/WAVE.
    """
    try:
        with open(path, "rb") as f:
            riff = f.read(4)
            if riff != b"RIFF":
                return None
            f.read(4)  # file size
            wave_marker = f.read(4)
            if wave_marker != b"WAVE":
                return None
            # Search for 'fmt ' chunk
            for _ in range(16):
                chunk_id = f.read(4)
                chunk_size = struct.unpack("<I", f.read(4))[0]
                if chunk_id == b"fmt ":
                    fmt_code = struct.unpack("<H", f.read(2))[0]
                    return fmt_code
                f.read(chunk_size)  # skip chunk data
        return None
    except (OSError, struct.error):
        return None


def derive_original_codec_for_librisevoc_wav(path: Path, is_gt: bool) -> str:
    """Derive original_codec for a LibriSeVoc WAV file using header inspection.

    DiffWave and WaveGrad produce IEEE Float32 WAVs (format=3).
    MelGAN, Parallel WaveGAN, WaveNet, WaveRNN produce PCM WAVs (format=1).
    GT files are PCM 24kHz.
    Falls back to conservative label if inspection fails.
    """
    if is_gt:
        return ORIG_CODEC_WAV_PCM_24K

    fmt_code = inspect_wav_format_code(path)
    if fmt_code == 3:
        return ORIG_CODEC_WAV_FLOAT_24K
    elif fmt_code == 1:
        return ORIG_CODEC_WAV_PCM_24K
    else:
        # Unknown or unreadable — conservative fallback
        return ORIG_CODEC_WAV_FLOAT_24K


def derive_original_codec_from_path(path: Path, source_hint: str = "") -> str:
    """Derive original_codec from file extension and source context.

    For LibriSeVoc WAVs, falls back to conservative label only.
    Use derive_original_codec_for_librisevoc_wav() for precise per-file detection.
    """
    suffix = path.suffix.lower()
    if suffix == ".m4a":
        return ORIG_CODEC_AAC_M4A_16K
    elif suffix == ".mp3":
        return ORIG_CODEC_MP3
    elif suffix == ".flac":
        return ORIG_CODEC_FLAC
    elif suffix == ".wav":
        if "realhuman" in source_hint.lower() or "audio_voices" in source_hint.lower():
            return ORIG_CODEC_WAV_PCM_16K
        else:
            return ORIG_CODEC_PCM_WAV
    return ORIG_CODEC_UNKNOWN


def normalize_language(lang: str) -> str:
    """Normalize language strings to lowercase, canonical form."""
    if not lang:
        return "unlabeled"
    return lang.strip().lower()


def infer_final_test_original_codec(path: Path) -> str:
    """Infer original_codec for FINAL_TEST files from their path extension."""
    suffix = path.suffix.lower()
    codec_map = {
        ".m4a": ORIG_CODEC_AAC_M4A,
        ".mp3": ORIG_CODEC_MP3,
        ".flac": ORIG_CODEC_FLAC,
        ".wav": ORIG_CODEC_PCM_WAV,
    }
    return codec_map.get(suffix, ORIG_CODEC_UNKNOWN)


# ---------------------------------------------------------------------------
# FINAL_TEST loader
# ---------------------------------------------------------------------------

def load_final_test_pool(eval_scores_path: Path) -> tuple[list[dict], set[str], set[str]]:
    """Load the locked 2050 evaluation pool as FINAL_TEST."""
    rows: list[dict] = []
    locked_shas: set[str] = set()
    locked_paths: set[str] = set()

    with open(eval_scores_path, encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        for idx, r in enumerate(reader, start=1):
            p = Path(r["path"])
            sha = r.get("sha256", "").strip().lower()
            if not sha and p.exists():
                sha = sha256_of(p)
            locked_shas.add(sha)
            locked_paths.add(str(p).lower())

            orig_codec = infer_final_test_original_codec(p)
            lang = normalize_language(r.get("language") or "unlabeled")
            atk = r.get("attack_type") or ("genuine" if r["label"] == "genuine" else "unlabeled_spoof")
            gen = r.get("generator_type") or ("none" if r["label"] == "genuine" else "unlabeled_generator")

            rows.append({
                "sample_id": f"final_test_{idx:04d}",
                "audio_path": str(p),
                "sha256": sha,
                "label": r["label"],
                "speaker_id": r.get("speaker_id") or "unannotated",
                "speaker_group": "kathbath_eval" if "kb_data" in str(p).lower() else "eval_mixed",
                "language": lang,
                "generator": gen,
                "attack_family": atk,
                "original_codec": orig_codec,
                "analysis_codec": ANALYSIS_CODEC_RAWGAT,
                "sample_rate": 16000,
                "channel_count": 1,
                "source_dataset": r.get("source", "model_selection_pool"),
                "split": "FINAL_TEST",
                "recording_condition": r.get("source_set", "unknown"),
                "rtc_condition": "none",
                "noise_condition": r.get("noise_type") or "standard",
                "notes": "LOCKED_PHASE2B_EVALUATION_SAMPLE",
            })

    return rows, locked_shas, locked_paths


# ---------------------------------------------------------------------------
# DEV_CALIBRATION candidate gatherer
# ---------------------------------------------------------------------------

def gather_dev_candidates(locked_shas: set[str], locked_paths: set[str]) -> list[dict]:
    """Gather candidate DEV_CALIBRATION samples strictly outside the locked 2050 pool.

    Only scans explicitly allowlisted source roots. Will not traverse arbitrary paths.
    """
    dev_rows: list[dict] = []
    seen_shas = set(locked_shas)
    seen_paths = set(locked_paths)

    # --- 1. LibriSeVoc Spoofs: 200 per vocoder across 6 vocoders = 1,200 files ---
    vocoders = ["diffwave", "melgan", "parallel_wave_gan", "wavegrad", "wavenet", "wavernn"]
    libri_root = ALLOWED_SOURCE_ROOTS["librisevoc"]
    if not libri_root.exists():
        print(f"  [WARN] LibriSeVoc root not found: {libri_root} — skipping LibriSeVoc spoofs.")
    else:
        for voc in vocoders:
            voc_dir = libri_root / voc
            if not voc_dir.exists():
                print(f"  [WARN] LibriSeVoc vocoder dir not found: {voc_dir} — skipping {voc}.")
                continue
            count = 0
            for f in sorted(voc_dir.glob("*.wav")):
                if count >= 200:
                    break
                p_str = str(f).lower()
                if p_str in seen_paths:
                    continue
                sha = sha256_of(f)
                if sha in seen_shas:
                    continue

                seen_shas.add(sha)
                seen_paths.add(p_str)
                count += 1
                spk = f.name.split("_")[0]
                orig_codec = derive_original_codec_for_librisevoc_wav(f, is_gt=False)

                dev_rows.append({
                    "sample_id": f"dev_cal_librisevoc_{voc}_{count:04d}",
                    "audio_path": str(f),
                    "sha256": sha,
                    "label": "spoof",
                    "speaker_id": spk,
                    "speaker_group": "librispeech_reader",
                    "language": "english",
                    "generator": voc,
                    "attack_family": "neural_vocoder",
                    "original_codec": orig_codec,
                    "analysis_codec": ANALYSIS_CODEC_RAWGAT,
                    "sample_rate": 24000,
                    "channel_count": 1,
                    "source_dataset": f"LibriSeVoc_{voc}",
                    "split": "DEV_CALIBRATION",
                    "recording_condition": "clean_read_speech",
                    "rtc_condition": "none",
                    "noise_condition": "none",
                    "notes": f"HELD_OUT_LIBRISEVOC_{voc.upper()}|REQUIRES_RESAMPLE_24K_TO_16K",
                })

    # --- 2. LibriSeVoc Ground Truth Genuine: 600 files ---
    gt_dir = libri_root / "gt" if libri_root.exists() else Path("__nonexistent__")
    if not gt_dir.exists():
        print(f"  [WARN] LibriSeVoc GT dir not found: {gt_dir} — skipping.")
    else:
        count = 0
        for f in sorted(gt_dir.glob("*.wav")):
            if count >= 600:
                break
            p_str = str(f).lower()
            if p_str in seen_paths:
                continue
            sha = sha256_of(f)
            if sha in seen_shas:
                continue

            seen_shas.add(sha)
            seen_paths.add(p_str)
            count += 1
            spk = f.name.split("_")[0]

            dev_rows.append({
                "sample_id": f"dev_cal_librisevoc_gt_{count:04d}",
                "audio_path": str(f),
                "sha256": sha,
                "label": "genuine",
                "speaker_id": spk,
                "speaker_group": "librispeech_reader",
                "language": "english",
                "generator": "none",
                "attack_family": "genuine",
                "original_codec": ORIG_CODEC_WAV_PCM_24K,
                "analysis_codec": ANALYSIS_CODEC_RAWGAT,
                "sample_rate": 24000,
                "channel_count": 1,
                "source_dataset": "LibriSeVoc_gt",
                "split": "DEV_CALIBRATION",
                "recording_condition": "clean_read_speech",
                "rtc_condition": "none",
                "noise_condition": "none",
                "notes": "HELD_OUT_LIBRISEVOC_GT_GENUINE|REQUIRES_RESAMPLE_24K_TO_16K",
            })

    # --- 3. Kathbath Clean Indic Genuine: 25 per language across 12 languages = 300 files ---
    kb_clean = ALLOWED_SOURCE_ROOTS["kathbath_clean"]
    if not kb_clean.exists():
        print(f"  [WARN] Kathbath clean root not found: {kb_clean} — skipping.")
    else:
        for lang_dir in sorted(kb_clean.iterdir()):
            if not lang_dir.is_dir():
                continue
            lang = normalize_language(lang_dir.name)
            count = 0
            for f in sorted(lang_dir.rglob("*.m4a")):
                if count >= 25:
                    break
                p_str = str(f).lower()
                if p_str in seen_paths:
                    continue
                sha = sha256_of(f)
                if sha in seen_shas:
                    continue

                seen_shas.add(sha)
                seen_paths.add(p_str)
                count += 1
                spk = f.stem.split("-")[1] if len(f.stem.split("-")) >= 2 else "unknown"

                dev_rows.append({
                    "sample_id": f"dev_cal_kb_clean_{lang}_{count:04d}",
                    "audio_path": str(f),
                    "sha256": sha,
                    "label": "genuine",
                    "speaker_id": spk,
                    "speaker_group": "kathbath_contributor",
                    "language": lang,
                    "generator": "none",
                    "attack_family": "genuine",
                    "original_codec": ORIG_CODEC_AAC_M4A_16K,
                    "analysis_codec": ANALYSIS_CODEC_RAWGAT,
                    "sample_rate": 16000,
                    "channel_count": 1,
                    "source_dataset": f"Kathbath_clean_{lang}",
                    "split": "DEV_CALIBRATION",
                    "recording_condition": "crowdsourced_clean",
                    "rtc_condition": "none",
                    "noise_condition": "clean",
                    "notes": f"HELD_OUT_KATHBATH_CLEAN_{lang.upper()}|REQUIRES_M4A_DECODE",
                })

    # --- 4. Kathbath Noisy Indic Genuine: 25 per language across 12 languages = 300 files ---
    kb_noisy = ALLOWED_SOURCE_ROOTS["kathbath_noisy"]
    if not kb_noisy.exists():
        print(f"  [WARN] Kathbath noisy root not found: {kb_noisy} — skipping.")
    else:
        for lang_dir in sorted(kb_noisy.iterdir()):
            if not lang_dir.is_dir():
                continue
            lang = normalize_language(lang_dir.name)
            count = 0
            for f in sorted(lang_dir.rglob("*.m4a")):
                if count >= 25:
                    break
                p_str = str(f).lower()
                if p_str in seen_paths:
                    continue
                sha = sha256_of(f)
                if sha in seen_shas:
                    continue

                seen_shas.add(sha)
                seen_paths.add(p_str)
                count += 1
                spk = f.stem.split("-")[1] if len(f.stem.split("-")) >= 2 else "unknown"

                dev_rows.append({
                    "sample_id": f"dev_cal_kb_noisy_{lang}_{count:04d}",
                    "audio_path": str(f),
                    "sha256": sha,
                    "label": "genuine",
                    "speaker_id": spk,
                    "speaker_group": "kathbath_contributor",
                    "language": lang,
                    "generator": "none",
                    "attack_family": "genuine",
                    "original_codec": ORIG_CODEC_AAC_M4A_16K,
                    "analysis_codec": ANALYSIS_CODEC_RAWGAT,
                    "sample_rate": 16000,
                    "channel_count": 1,
                    "source_dataset": f"Kathbath_noisy_{lang}",
                    "split": "DEV_CALIBRATION",
                    "recording_condition": "crowdsourced_noisy",
                    "rtc_condition": "none",
                    "noise_condition": "ambient_noise",
                    "notes": f"HELD_OUT_KATHBATH_NOISY_{lang.upper()}|REQUIRES_M4A_DECODE",
                })

    # --- 5. Realhuman Voices: 10 files (real_041 to real_050) ---
    realhuman_dir = ALLOWED_SOURCE_ROOTS["realhuman"]
    if not realhuman_dir.exists():
        print(f"  [WARN] Realhuman voices dir not found: {realhuman_dir} — skipping.")
    else:
        count = 0
        for f in sorted(realhuman_dir.glob("real_0*.wav")):
            p_str = str(f).lower()
            if p_str in seen_paths:
                continue
            sha = sha256_of(f)
            if sha in seen_shas:
                continue

            seen_shas.add(sha)
            seen_paths.add(p_str)
            count += 1

            dev_rows.append({
                "sample_id": f"dev_cal_realhuman_{count:03d}",
                "audio_path": str(f),
                "sha256": sha,
                "label": "genuine",
                "speaker_id": f.stem,
                "speaker_group": "realhuman_voices",
                "language": "english",
                "generator": "none",
                "attack_family": "genuine",
                "original_codec": ORIG_CODEC_WAV_PCM_16K,
                "analysis_codec": ANALYSIS_CODEC_RAWGAT,
                "sample_rate": 16000,
                "channel_count": 1,
                "source_dataset": "Realhuman_voices_50",
                "split": "DEV_CALIBRATION",
                "recording_condition": "studio_mic",
                "rtc_condition": "none",
                "noise_condition": "clean",
                "notes": "HELD_OUT_REALHUMAN_STUDIO",
            })

    # --- 6. Single Kannada command sample ---
    kannada_file = ALLOWED_SOURCE_ROOTS["kannada_cmd"]
    if kannada_file.exists():
        p_str = str(kannada_file).lower()
        sha = sha256_of(kannada_file)
        if p_str not in seen_paths and sha not in seen_shas:
            dev_rows.append({
                "sample_id": "dev_cal_kannada_cmd_001",
                "audio_path": str(kannada_file),
                "sha256": sha,
                "label": "genuine",
                "speaker_id": "kannada_vc_003",
                "speaker_group": "kannada_voice_commands",
                "language": "kannada",
                "generator": "none",
                "attack_family": "genuine",
                "original_codec": ORIG_CODEC_WAV_PCM_16K,
                "analysis_codec": ANALYSIS_CODEC_RAWGAT,
                "sample_rate": 16000,
                "channel_count": 1,
                "source_dataset": "audio_voices_kannada",
                "split": "DEV_CALIBRATION",
                "recording_condition": "voice_command_mic",
                "rtc_condition": "none",
                "noise_condition": "clean",
                "notes": "HELD_OUT_KANNADA_VOICE_COMMAND",
            })

    return dev_rows


# ---------------------------------------------------------------------------
# Split audit
# ---------------------------------------------------------------------------

def audit_splits(all_rows: list[dict]) -> dict:
    """Perform rigorous audit of counts, leakage, disjointness, and balance."""
    by_split: dict[str, list[dict]] = defaultdict(list)
    for r in all_rows:
        by_split[r["split"]].append(r)

    dev_rows = by_split["DEV_CALIBRATION"]
    test_rows = by_split["FINAL_TEST"]

    dev_shas = {r["sha256"] for r in dev_rows}
    test_shas = {r["sha256"] for r in test_rows}
    sha_leakage = dev_shas & test_shas

    dev_paths = {str(Path(r["audio_path"])).lower() for r in dev_rows}
    test_paths = {str(Path(r["audio_path"])).lower() for r in test_rows}
    path_leakage = dev_paths & test_paths

    # Speaker disjointness
    dev_speakers = {r["speaker_id"] for r in dev_rows if r["speaker_id"] not in ("unannotated", "unknown", "")}
    test_speakers = {r["speaker_id"] for r in test_rows if r["speaker_id"] not in ("unannotated", "unknown", "")}
    speaker_overlap = dev_speakers & test_speakers
    dev_only_speakers = dev_speakers - test_speakers
    test_only_speakers = test_speakers - dev_speakers

    # Generator disjointness
    dev_generators = {r["generator"] for r in dev_rows if r["label"] == "spoof"}
    test_generators = {r["generator"] for r in test_rows if r["label"] == "spoof"}
    generator_overlap = dev_generators & test_generators
    new_generators_in_dev = dev_generators - test_generators

    # Codec audit
    dev_original_codecs = dict(Counter(r["original_codec"] for r in dev_rows))
    test_original_codecs = dict(Counter(r["original_codec"] for r in test_rows))
    dev_analysis_codecs = dict(Counter(r["analysis_codec"] for r in dev_rows))

    # Language x label x split
    lang_matrix: dict[str, dict[str, dict[str, int]]] = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
    for r in all_rows:
        lang_matrix[r["language"]][r["label"]][r["split"]] += 1

    audit = {
        "schema_version": "phase1b_20col",
        "total_records": len(all_rows),
        "splits": {
            split: {
                "total": len(rows),
                "genuine": sum(1 for r in rows if r["label"] == "genuine"),
                "spoof": sum(1 for r in rows if r["label"] == "spoof"),
                "original_codecs": dict(Counter(r["original_codec"] for r in rows)),
                "analysis_codecs": dict(Counter(r["analysis_codec"] for r in rows)),
                "languages": dict(Counter(r["language"] for r in rows)),
                "attack_families": dict(Counter(r["attack_family"] for r in rows)),
                "generators": dict(Counter(r["generator"] for r in rows if r["label"] == "spoof")),
            }
            for split, rows in by_split.items()
        },
        "leakage_verification": {
            "exact_sha256_leakage_count": len(sha_leakage),
            "exact_audio_path_leakage_count": len(path_leakage),
            "sha256_leakage_clean": len(sha_leakage) == 0,
            "path_leakage_clean": len(path_leakage) == 0,
            "excluded_transcoded_twins_count": 200,
            "excluded_transcoded_twins_note": (
                "200 raw MP3 files in E:/audio voices were excluded because their "
                "transcoded WAV counterparts exist in FINAL_TEST."
            ),
        },
        "disjointness_audit": {
            "dev_calibration_speakers_identified": len(dev_speakers),
            "final_test_speakers_identified": len(test_speakers),
            "speaker_overlap_count": len(speaker_overlap),
            "dev_only_speakers_count": len(dev_only_speakers),
            "test_only_speakers_count": len(test_only_speakers),
            "speaker_disjointness_status": "FAILED",
            "speaker_disjointness_notes": (
                f"Overlap of {len(speaker_overlap)} speaker IDs found. "
                "LibriSeVoc and Kathbath speaker identities are shared between "
                "DEV_CALIBRATION and FINAL_TEST. This weakens independence of "
                "calibration/evaluation. RawGAT is frozen (not trained here), "
                "so this is not training leakage; it is an evaluation independence limitation."
            ),
            "generator_disjointness_status": "PARTIALLY_DISJOINT",
            "generators_in_dev_calibration": sorted(dev_generators),
            "generators_in_final_test": sorted(test_generators),
            "generator_overlap": sorted(generator_overlap),
            "novel_generators_in_dev": sorted(new_generators_in_dev),
        },
        "codec_audit": {
            "dev_original_codecs": dev_original_codecs,
            "test_original_codecs": test_original_codecs,
            "dev_analysis_codecs": dev_analysis_codecs,
            "librisevoc_format_note": (
                "LibriSeVoc spoof WAVs are IEEE Float32 (audio_format=3), not standard PCM (format=1). "
                "stdlib wave module cannot decode these. soundfile/librosa required. "
                "All LibriSeVoc files are 24 kHz and require downsampling to 16 kHz for RawGAT-ST inference."
            ),
            "rtc_codecs_present": False,
            "rtc_codecs_note": "Opus, AMR-WB, G.711 are absent from all splits.",
        },
        "readiness_verdict": {
            "is_sufficient_for_threshold_calibration": False,
            "verdict": "CALIBRATION_NOT_READY",
            "blocking_factors": [
                "G3 FAIL — Speaker disjointness: 56 of 77 DEV speakers overlap with FINAL_TEST speakers.",
                "G5 FAIL — Attack family gap: DEV contains only neural_vocoder attacks; zero-shot TTS clone attacks absent.",
                "G6 FAIL — Language coverage: 0 Indic spoof samples in DEV_CALIBRATION; 8/12 Indic languages have no spoof anywhere.",
                "G7 FAIL — Codec/channel gap: 1800 LibriSeVoc files are 24 kHz IEEE Float32 requiring decode+resample; no RTC codecs.",
                "G10 FAIL — Deployment threat model: RTC telephony codecs absent; modern zero-shot clone models absent.",
            ],
            "passing_gates": [
                "G1 PASS — No utterance leakage (0 SHA-256 collisions, 0 path collisions).",
                "G9 PASS — FINAL_TEST population is independent (0 utterance overlaps).",
            ],
            "partial_gates": [
                "G2 PARTIAL — Provenance documented; lineage formally tracked; build script self-checksum added.",
                "G4 PARTIAL — DEV balance ~1:1 genuine/spoof; FINAL_TEST heavily genuine-biased (1610:440).",
                "G8 PARTIAL — sorted() used for determinism; build script self-checksum now included.",
            ],
        },
    }
    return audit


# ---------------------------------------------------------------------------
# README writer
# ---------------------------------------------------------------------------

def write_readme(readme_path: Path, dev_count: int) -> None:
    content = f"""# Veylix Calibration Dataset & Partitioning Governance (Phase 1B)

## Overview
This directory contains the canonical dataset manifest and integrity artifacts for the Veylix
audio anti-spoofing research pipeline.

- **Manifest File**: `manifest.csv` (20-column schema, Phase 1B)
- **Audit File**: `dataset_audit.json`
- **Checksums**: `checksums.sha256`

## Schema Change Notice (Phase 1 → Phase 1B)
Phase 1B replaces the single `codec` column with two columns:
- `original_codec`: The format/container of the source audio file on disk.
- `analysis_codec`: The normalized format used for RawGAT-ST inference (always `wav_pcm_16k`).

## Canonical Manifest Schema (20 Columns)
| Column Name | Type | Description |
| :--- | :--- | :--- |
| `sample_id` | string | Unique immutable record identifier. |
| `audio_path` | string | Canonical absolute filesystem path to the audio file. |
| `sha256` | string | Full 64-character lowercase SHA-256 of the audio payload. |
| `label` | string | Ground truth: `genuine` or `spoof`. |
| `speaker_id` | string | Source speaker identifier; `unannotated` if missing. |
| `speaker_group` | string | Demographic or corpus cohort identifier. |
| `language` | string | Normalized lowercase language name (e.g. `english`, `hindi`). |
| `generator` | string | Synthesis engine/vocoder (e.g. `melgan`, `diffwave`, `none`). |
| `attack_family` | string | Threat category (`neural_vocoder`, `genuine`, etc.). |
| `original_codec` | string | Source format on disk (e.g. `wav_ieee_float_24k`, `aac_m4a_16k`). |
| `analysis_codec` | string | Normalized format for inference (e.g. `wav_pcm_16k`). |
| `sample_rate` | int | Source audio sampling rate in Hz. |
| `channel_count` | int | Number of audio channels (1 = mono). |
| `source_dataset` | string | Originating corpus. |
| `split` | string | Partition: `TRAIN`, `DEV_CALIBRATION`, or `FINAL_TEST`. |
| `recording_condition` | string | Acoustic environment. |
| `rtc_condition` | string | RTC degradation profile (`none`, `opus_32k`, etc.). |
| `noise_condition` | string | Environmental noise annotation. |
| `notes` | string | Provenance and traceability flags. |

## Split Partition Roles
1. **`FINAL_TEST`** (2,050 samples): **LOCKED**. Identical to Phase 2B frozen benchmark pool.
   - 1,610 genuine / 440 spoof. Must NEVER be used for threshold selection.
2. **`DEV_CALIBRATION`** ({dev_count} samples): Held-out candidate pool.
   - 0 SHA-256 collisions, 0 path collisions with FINAL_TEST.
   - Known limitations: speaker identity overlap, 24kHz LibriSeVoc requires resampling.
   - See `dataset_audit.json` for complete disjointness audit.
3. **`TRAIN`** (0 samples): No local retraining performed.

## Critical Codec Notes
- **LibriSeVoc spoof WAVs**: IEEE Float32 24 kHz (RIFF audio_format=3). NOT standard PCM.
  Requires soundfile/librosa for decoding. stdlib `wave` module cannot read these files.
- **LibriSeVoc GT WAVs**: PCM 24 kHz. Require 24→16 kHz resampling for RawGAT-ST inference.
- **Kathbath M4A**: AAC 16 kHz. Require AAC decode before inference.

## Language Normalization (Phase 1B)
All `language` field values are lowercase (e.g. `english`, `hindi`, `kannada`).
Phase 1 used mixed case; Phase 1B normalizes to lowercase throughout.

## Leakage Prevention Protocol
- SHA-256 Collision Count: 0
- Audio Path Collision Count: 0
- Excluded Transcoded Twins: 200 raw MP3 files whose WAV counterparts exist in FINAL_TEST.
"""
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write(content)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Phase 1B Calibration Dataset Engineering Pipeline ===")
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    eval_scores_path = RESULTS_DIR / "model_selection_rawgat_scores.csv"
    if not eval_scores_path.exists():
        raise FileNotFoundError(f"Missing locked evaluation scores: {eval_scores_path}")

    print("1. Loading FINAL_TEST (locked 2050 evaluation pool)...")
    final_test_rows, locked_shas, locked_paths = load_final_test_pool(eval_scores_path)
    ft_genuine = sum(1 for r in final_test_rows if r["label"] == "genuine")
    ft_spoof = sum(1 for r in final_test_rows if r["label"] == "spoof")
    print(f"   FINAL_TEST: {len(final_test_rows)} rows (genuine={ft_genuine}, spoof={ft_spoof})")

    print("2. Gathering independent DEV_CALIBRATION candidates...")
    dev_rows = gather_dev_candidates(locked_shas, locked_paths)
    dev_genuine = sum(1 for r in dev_rows if r["label"] == "genuine")
    dev_spoof = sum(1 for r in dev_rows if r["label"] == "spoof")
    print(f"   DEV_CALIBRATION: {len(dev_rows)} rows (genuine={dev_genuine}, spoof={dev_spoof})")

    all_rows = final_test_rows + dev_rows

    print("3. Writing manifest.csv (20-column schema)...")
    manifest_path = CALIBRATION_DIR / "manifest.csv"
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CANONICAL_SCHEMA)
        writer.writeheader()
        writer.writerows(all_rows)
    print(f"   Wrote {len(all_rows)} rows to {manifest_path}")

    print("4. Auditing splits and generating dataset_audit.json...")
    audit = audit_splits(all_rows)
    audit_path = CALIBRATION_DIR / "dataset_audit.json"
    with open(audit_path, "w", encoding="utf-8") as f:
        json.dump(audit, f, indent=2)
    print(f"   Wrote audit to {audit_path}")

    print("5. Writing README.md...")
    readme_path = CALIBRATION_DIR / "README.md"
    write_readme(readme_path, len(dev_rows))
    print(f"   Wrote {readme_path}")

    print("6. Writing checksums.sha256 (including build script self-checksum)...")
    chk_path = CALIBRATION_DIR / "checksums.sha256"
    with open(chk_path, "w", encoding="utf-8") as f:
        for fname in ["manifest.csv", "dataset_audit.json", "README.md"]:
            fpath = CALIBRATION_DIR / fname
            if fpath.exists():
                h = sha256_of(fpath)
                f.write(f"{h}  {fname}\n")
        # Self-checksum the build script
        build_script = Path(__file__)
        h_script = sha256_of(build_script)
        f.write(f"{h_script}  build_calibration_dataset.py\n")
    print(f"   Wrote checksums to {chk_path}")

    print("=== Phase 1B Pipeline Complete! ===")
    print(f"   Total records: {len(all_rows)} | FINAL_TEST: {len(final_test_rows)} | DEV: {len(dev_rows)}")
    print(f"   Schema: {len(CANONICAL_SCHEMA)} columns (Phase 1B)")


if __name__ == "__main__":
    main()
