"""Unit tests for Phase 1B: Calibration Dataset Second-Pass Audit.

Verifies:
 Existing (Phase 1, 5 tests — preserved):
  1. All Phase 1 calibration artifacts exist.
  2. Manifest schema matches exactly (updated for 19-column Phase 1B schema).
  3. Manifest records and split integrity (FINAL_TEST=2050, zero SHA/path collisions).
  4. dataset_audit.json consistency.
  5. checksums.sha256 file integrity.

 New (Phase 1B, 14 additional tests):
  6.  Schema has exactly 19 columns (original_codec + analysis_codec added, old codec removed).
  7.  original_codec column is present and non-empty for all rows.
  8.  analysis_codec column is present and non-empty for all rows.
  9.  LibriSeVoc spoof original_codec is per-file correct (DiffWave/WaveGrad = IEEE Float, others = PCM).
 10.  LibriSeVoc GT original_codec is wav_pcm_24k.
 11.  Kathbath original_codec is aac_m4a_16k.
 12.  analysis_codec is wav_pcm_16k for ALL DEV_CALIBRATION rows.
 13.  sample_rate for LibriSeVoc is 24000 (source rate) not 16000.
 14.  All language values are lowercase.
 15.  sample_id values are unique across the entire manifest.
 16.  sha256 values are unique within each split.
 17.  label values are exactly 'genuine' or 'spoof'.
 18.  All Phase 1B audit report files exist.
 19.  checksums.sha256 includes a build script self-checksum entry.
"""

from __future__ import annotations

import csv
import hashlib
import json
import struct
from collections import Counter
from pathlib import Path
import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CALIBRATION_DIR = PROJECT_ROOT / "research" / "data" / "calibration"
REPORTS_DIR = PROJECT_ROOT / "research" / "reports"
MANIFEST_PATH = CALIBRATION_DIR / "manifest.csv"
AUDIT_PATH = CALIBRATION_DIR / "dataset_audit.json"
CHECKSUMS_PATH = CALIBRATION_DIR / "checksums.sha256"

# Phase 1B canonical 19-column schema (old 'codec' removed; original_codec + analysis_codec added)
EXPECTED_SCHEMA = [
    "sample_id",
    "audio_path",
    "sha256",
    "label",
    "speaker_id",
    "speaker_group",
    "language",
    "generator",
    "attack_family",
    "original_codec",
    "analysis_codec",
    "sample_rate",
    "channel_count",
    "source_dataset",
    "split",
    "recording_condition",
    "rtc_condition",
    "noise_condition",
    "notes",
]

ALLOWED_SPLITS = {"TRAIN", "DEV_CALIBRATION", "FINAL_TEST"}
ALLOWED_LABELS = {"genuine", "spoof"}

# Expected original_codec values for LibriSeVoc vocoders (per-file verified)
LIBRISEVOC_IEEE_FLOAT_VOCODERS = {"LibriSeVoc_diffwave", "LibriSeVoc_wavegrad"}
LIBRISEVOC_PCM_VOCODERS = {
    "LibriSeVoc_melgan",
    "LibriSeVoc_parallel_wave_gan",
    "LibriSeVoc_wavenet",
    "LibriSeVoc_wavernn",
}


# ---------------------------------------------------------------------------
# Phase 1 tests (preserved, updated for 19-column schema)
# ---------------------------------------------------------------------------

def test_calibration_directory_artifacts_exist():
    """Verify that all Phase 1 calibration dataset deliverables exist."""
    assert CALIBRATION_DIR.is_dir(), f"Missing calibration directory: {CALIBRATION_DIR}"
    assert MANIFEST_PATH.is_file(), f"Missing canonical manifest: {MANIFEST_PATH}"
    assert AUDIT_PATH.is_file(), f"Missing dataset audit: {AUDIT_PATH}"
    assert CHECKSUMS_PATH.is_file(), f"Missing checksums file: {CHECKSUMS_PATH}"


def test_manifest_schema_exact_match():
    """Verify that manifest.csv matches the 19-column Phase 1B canonical schema exactly."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        reader = csv.DictReader(f)
        assert reader.fieldnames == EXPECTED_SCHEMA, (
            f"Schema mismatch.\n  Expected: {EXPECTED_SCHEMA}\n  Got:      {reader.fieldnames}"
        )


def test_manifest_records_and_split_integrity():
    """Verify manifest integrity, split counts, and non-empty required fields."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    assert len(rows) >= 4000, f"Expected at least 4000 records, got {len(rows)}"

    final_test_shas: set[str] = set()
    final_test_paths: set[str] = set()
    dev_shas: set[str] = set()
    dev_paths: set[str] = set()

    for r in rows:
        assert r["split"] in ALLOWED_SPLITS, f"Invalid split {r['split']} in {r['sample_id']}"
        assert r["label"] in ALLOWED_LABELS, f"Invalid label {r['label']} in {r['sample_id']}"
        assert len(r["sha256"]) == 64, f"Invalid sha256 length in {r['sample_id']}"
        assert len(r["sample_id"]) > 0, "sample_id must not be empty"
        assert len(r["audio_path"]) > 0, "audio_path must not be empty"

        p_norm = str(Path(r["audio_path"])).lower()
        sha_norm = r["sha256"].lower()

        if r["split"] == "FINAL_TEST":
            final_test_shas.add(sha_norm)
            final_test_paths.add(p_norm)
        elif r["split"] == "DEV_CALIBRATION":
            dev_shas.add(sha_norm)
            dev_paths.add(p_norm)

    assert len(final_test_shas) == 2050, f"Expected 2050 unique FINAL_TEST samples, got {len(final_test_shas)}"

    sha_leakage = dev_shas & final_test_shas
    path_leakage = dev_paths & final_test_paths
    assert len(sha_leakage) == 0, f"Critical leakage: {len(sha_leakage)} SHA-256 collisions"
    assert len(path_leakage) == 0, f"Critical leakage: {len(path_leakage)} path collisions"


def test_dataset_audit_json_consistency():
    """Verify that dataset_audit.json confirms zero leakage and records correct verdict."""
    with open(AUDIT_PATH, encoding="utf-8") as f:
        audit = json.load(f)

    assert audit["leakage_verification"]["sha256_leakage_clean"] is True
    assert audit["leakage_verification"]["path_leakage_clean"] is True
    assert audit["leakage_verification"]["exact_sha256_leakage_count"] == 0
    assert audit["leakage_verification"]["exact_audio_path_leakage_count"] == 0

    assert audit["readiness_verdict"]["is_sufficient_for_threshold_calibration"] is False
    assert audit["readiness_verdict"]["verdict"] == "CALIBRATION_NOT_READY"
    assert len(audit["readiness_verdict"]["blocking_factors"]) >= 3


def test_checksums_sha256_verification():
    """Verify that the recorded checksums match the on-disk calibration artifacts."""
    with open(CHECKSUMS_PATH, encoding="utf-8") as f:
        lines = [line.strip().split() for line in f if line.strip()]

    for recorded_sha, fname in lines:
        # Build script self-checksum references a file outside CALIBRATION_DIR
        if fname == "build_calibration_dataset.py":
            target = PROJECT_ROOT / "tests" / "research" / fname
        else:
            target = CALIBRATION_DIR / fname
        assert target.is_file(), f"Checksum target {fname} not found at {target}"
        computed_sha = hashlib.sha256(target.read_bytes()).hexdigest().lower()
        assert computed_sha == recorded_sha.lower(), (
            f"Checksum mismatch for {fname}: recorded={recorded_sha}, computed={computed_sha}"
        )


# ---------------------------------------------------------------------------
# Phase 1B tests (14 new)
# ---------------------------------------------------------------------------

def test_schema_has_exactly_19_columns():
    """Phase 1B: manifest must have exactly 19 columns (original_codec + analysis_codec replace codec)."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        cols = csv.DictReader(f).fieldnames
    assert len(cols) == 19, f"Expected 19 columns, got {len(cols)}: {cols}"
    assert "original_codec" in cols, "Missing column: original_codec"
    assert "analysis_codec" in cols, "Missing column: analysis_codec"
    assert "codec" not in cols, "Old 'codec' column must be removed in Phase 1B schema"


def test_original_codec_column_non_empty():
    """Every row must have a non-empty original_codec value."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    empty = [r["sample_id"] for r in rows if not r.get("original_codec", "").strip()]
    assert len(empty) == 0, f"Empty original_codec in {len(empty)} rows: {empty[:5]}"


def test_analysis_codec_column_non_empty():
    """Every row must have a non-empty analysis_codec value."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    empty = [r["sample_id"] for r in rows if not r.get("analysis_codec", "").strip()]
    assert len(empty) == 0, f"Empty analysis_codec in {len(empty)} rows: {empty[:5]}"


def test_librisevoc_spoof_original_codec_per_vocoder():
    """DiffWave and WaveGrad LibriSeVoc spoofs must be wav_ieee_float_24k; others must be wav_pcm_24k."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    librisevoc_spoof = [
        r for r in rows
        if r["split"] == "DEV_CALIBRATION"
        and r["label"] == "spoof"
        and r.get("source_dataset", "").startswith("LibriSeVoc_")
    ]
    assert len(librisevoc_spoof) == 1200, f"Expected 1200 LibriSeVoc spoof rows, got {len(librisevoc_spoof)}"

    for r in librisevoc_spoof:
        src = r["source_dataset"]
        ocodec = r["original_codec"]
        if src in LIBRISEVOC_IEEE_FLOAT_VOCODERS:
            assert ocodec == "wav_ieee_float_24k", (
                f"{src}: expected wav_ieee_float_24k, got {ocodec} for {r['sample_id']}"
            )
        elif src in LIBRISEVOC_PCM_VOCODERS:
            assert ocodec == "wav_pcm_24k", (
                f"{src}: expected wav_pcm_24k, got {ocodec} for {r['sample_id']}"
            )
        else:
            pytest.fail(f"Unknown LibriSeVoc source: {src}")


def test_librisevoc_gt_original_codec_is_pcm_24k():
    """LibriSeVoc GT genuine rows must have original_codec=wav_pcm_24k."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    gt_rows = [r for r in rows if r.get("source_dataset") == "LibriSeVoc_gt"]
    assert len(gt_rows) == 600, f"Expected 600 LibriSeVoc_gt rows, got {len(gt_rows)}"

    wrong = [r for r in gt_rows if r["original_codec"] != "wav_pcm_24k"]
    assert len(wrong) == 0, f"{len(wrong)} LibriSeVoc GT rows have wrong original_codec: {wrong[:3]}"


def test_kathbath_original_codec_is_aac_m4a():
    """Kathbath clean and noisy rows must have original_codec=aac_m4a_16k."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    kb_rows = [
        r for r in rows
        if r.get("source_dataset", "").startswith("Kathbath_")
    ]
    assert len(kb_rows) == 600, f"Expected 600 Kathbath rows, got {len(kb_rows)}"

    wrong = [r for r in kb_rows if r["original_codec"] != "aac_m4a_16k"]
    assert len(wrong) == 0, f"{len(wrong)} Kathbath rows have wrong original_codec: {wrong[:3]}"


def test_analysis_codec_is_wav_pcm_16k_for_all_dev():
    """All DEV_CALIBRATION rows must have analysis_codec=wav_pcm_16k (RawGAT inference target)."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    dev_rows = [r for r in rows if r["split"] == "DEV_CALIBRATION"]
    wrong = [r for r in dev_rows if r["analysis_codec"] != "wav_pcm_16k"]
    assert len(wrong) == 0, (
        f"{len(wrong)} DEV_CALIBRATION rows have wrong analysis_codec: {wrong[:3]}"
    )


def test_librisevoc_sample_rate_is_24000():
    """LibriSeVoc files (both GT and spoof) must have sample_rate=24000 in the manifest
    (source rate, before resampling)."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    librisevoc_rows = [r for r in rows if "LibriSeVoc_" in r.get("source_dataset", "")]
    assert len(librisevoc_rows) == 1800, f"Expected 1800 LibriSeVoc rows, got {len(librisevoc_rows)}"

    wrong_rate = [r for r in librisevoc_rows if r["sample_rate"] != "24000"]
    assert len(wrong_rate) == 0, (
        f"{len(wrong_rate)} LibriSeVoc rows have incorrect sample_rate: {wrong_rate[:3]}"
    )


def test_language_field_is_lowercase():
    """All language values in the manifest must be lowercase (Phase 1B normalization)."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    uppercase_langs = [
        (r["sample_id"], r["language"])
        for r in rows
        if r["language"] != r["language"].lower()
    ]
    assert len(uppercase_langs) == 0, (
        f"{len(uppercase_langs)} rows have non-lowercase language values: {uppercase_langs[:5]}"
    )


def test_sample_id_uniqueness():
    """All sample_id values must be globally unique across the entire manifest."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    ids = [r["sample_id"] for r in rows]
    duplicates = {k: v for k, v in Counter(ids).items() if v > 1}
    assert len(duplicates) == 0, f"Duplicate sample_ids found: {duplicates}"


def test_sha256_uniqueness_within_each_split():
    """SHA-256 values must be unique within each split (no exact duplicate audio files)."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    from collections import defaultdict
    by_split: dict[str, list[str]] = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r["sha256"])

    for split, shas in by_split.items():
        duplicates = {k: v for k, v in Counter(shas).items() if v > 1}
        assert len(duplicates) == 0, (
            f"Duplicate SHA-256 values in split {split}: {list(duplicates.keys())[:3]}"
        )


def test_label_validity():
    """All label values must be exactly 'genuine' or 'spoof'."""
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    invalid = [(r["sample_id"], r["label"]) for r in rows if r["label"] not in ALLOWED_LABELS]
    assert len(invalid) == 0, f"Invalid label values: {invalid[:5]}"


def test_all_phase1b_audit_report_files_exist():
    """All 9 Phase 1B audit report files must exist on disk."""
    expected_files = [
        CALIBRATION_DIR / "speaker_overlap.csv",
        CALIBRATION_DIR / "generator_matrix.csv",
        CALIBRATION_DIR / "language_matrix.csv",
        CALIBRATION_DIR / "codec_matrix.csv",
        CALIBRATION_DIR / "lineage_duplicate_report.csv",
        CALIBRATION_DIR / "audio_quality_report.csv",
        CALIBRATION_DIR / "provenance_report.csv",
        REPORTS_DIR / "calibration_second_pass_audit.json",
        REPORTS_DIR / "calibration_second_pass_audit.md",
    ]
    missing = [str(f) for f in expected_files if not f.is_file()]
    assert len(missing) == 0, f"Missing Phase 1B audit files:\n" + "\n".join(missing)


def test_build_script_self_checksum_present():
    """checksums.sha256 must include a self-checksum entry for build_calibration_dataset.py."""
    with open(CHECKSUMS_PATH, encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip()]

    filenames = [line.split()[-1] for line in lines if len(line.split()) == 2]
    assert "build_calibration_dataset.py" in filenames, (
        f"Build script self-checksum not found in checksums.sha256. Found: {filenames}"
    )
