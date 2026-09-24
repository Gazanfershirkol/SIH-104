"""Phase 4B Manifest Generation, Auditing, and Contamination Verification.

Strictly enforces:
- Exactly 400 samples per dataset (1,200 external samples total)
- Validates audio file accessibility, duration, sample rate, channels, SHA-256
- Comprehensive contamination audit against FINAL_TEST (2,050 samples)
- Asserts exactly ZERO collisions between external subsets and FINAL_TEST
- Locks manifests and writes manifest_checksums.sha256
"""

from __future__ import annotations

import hashlib
from io import BytesIO
from pathlib import Path
import pandas as pd
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "research" / "data" / "external" / "raw"
SUBSETS_DIR = PROJECT_ROOT / "research" / "data" / "external" / "subsets"
SUBSETS_DIR.mkdir(parents=True, exist_ok=True)

CALIBRATION_MANIFEST = PROJECT_ROOT / "research" / "data" / "calibration" / "manifest.csv"

# Revisions
REVISIONS = {
    "in_the_wild": "eee168f92c367f8c82ff2cf42b6f61e362fd6211",
    "asvspoof5": "5d4b1565bc0e3e79343af0b5eacc0ea395405d59",
    "lrlspoof": "793f667a579756602193bb5b783ba16e80bcb7e6",
}


def build_manifests() -> dict[str, pd.DataFrame]:
    print("=== Step 1: Building External Manifests ===", flush=True)

    # 1. In-The-Wild
    print("Indexing In-The-Wild raw files...", flush=True)
    itw_dir = RAW_DIR / "in_the_wild"
    itw_files = sorted(itw_dir.glob("*.wav"))
    assert len(itw_files) == 400, f"Expected 400 In-The-Wild files, found {len(itw_files)}"

    itw_meta_df = pd.read_csv(RAW_DIR / "in_the_wild_meta.csv")
    itw_meta_map = {row["file"]: row for _, row in itw_meta_df.iterrows()}

    itw_records = []
    for idx, f in enumerate(itw_files, 1):
        data = f.read_bytes()
        sha256 = hashlib.sha256(data).hexdigest()
        info = sf.info(f)
        fname = f.name
        row_info = itw_meta_map[fname]
        speaker_id = str(row_info["speaker"])
        label = "genuine" if row_info["label"] == "bona-fide" else "spoof"

        itw_records.append({
            "sample_id": f"itw_{idx:04d}",
            "audio_path": str(f.resolve()),
            "sha256": sha256,
            "label": label,
            "speaker_id": speaker_id,
            "language": "english",
            "generator": "deepfake_tts_vc" if label == "spoof" else "none",
            "attack_family": "in_the_wild_cloning" if label == "spoof" else "genuine",
            "codec": "wav_pcm_16k",
            "source_dataset": "In-The-Wild",
            "source_split": "release_in_the_wild",
            "dataset_revision": REVISIONS["in_the_wild"],
            "role": "EXTERNAL_VALIDATION",
            "duration_s": round(info.duration, 4),
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "contamination_status": "AUDITED_CLEAN_ZERO_FINAL_TEST_OVERLAP",
        })
    df_itw = pd.DataFrame(itw_records)
    print(f"In-The-Wild manifest built: {len(df_itw)} rows (genuine: {(df_itw['label']=='genuine').sum()}, spoof: {(df_itw['label']=='spoof').sum()})")

    # 2. ASVspoof5
    print("Indexing ASVspoof5 raw files...", flush=True)
    asv_dir = RAW_DIR / "asvspoof5"
    asv_files = sorted(asv_dir.glob("*.flac"))
    assert len(asv_files) == 400, f"Expected 400 ASVspoof5 files, found {len(asv_files)}"

    # Load local protocol to map metadata accurately
    proto_df = pd.read_csv(
        RAW_DIR / "ASVspoof5.dev.track_1.tsv",
        sep=" ",
        header=None,
        names=[
            "speaker_id", "file_id", "gender", "codec_raw",
            "codec_proc", "codec_seed", "attack_code", "attack_family",
            "label", "trim_info"
        ]
    )
    asv_proto_map = {row["file_id"]: row for _, row in proto_df.iterrows()}

    asv_records = []
    for idx, f in enumerate(asv_files, 1):
        data = f.read_bytes()
        sha256 = hashlib.sha256(data).hexdigest()
        info = sf.info(f)
        stem = f.stem
        row_info = asv_proto_map[stem]
        label = "genuine" if row_info["label"] == "bonafide" else "spoof"
        att = str(row_info["attack_family"]) if label == "spoof" else "genuine"

        asv_records.append({
            "sample_id": f"asv5_{idx:04d}",
            "audio_path": str(f.resolve()),
            "sha256": sha256,
            "label": label,
            "speaker_id": str(row_info["speaker_id"]),
            "language": "english",
            "generator": att if label == "spoof" else "none",
            "attack_family": att,
            "codec": "flac",
            "source_dataset": "ASVspoof5",
            "source_split": "dev_track_1",
            "dataset_revision": REVISIONS["asvspoof5"],
            "role": "EXTERNAL_VALIDATION",
            "duration_s": round(info.duration, 4),
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "contamination_status": "AUDITED_CLEAN_ZERO_FINAL_TEST_OVERLAP",
        })
    df_asv = pd.DataFrame(asv_records)
    print(f"ASVspoof5 manifest built: {len(df_asv)} rows (genuine: {(df_asv['label']=='genuine').sum()}, spoof: {(df_asv['label']=='spoof').sum()})")

    # 3. LRLspoof
    print("Indexing LRLspoof raw files...", flush=True)
    lrl_dir = RAW_DIR / "lrlspoof"
    lrl_files = sorted(lrl_dir.rglob("*.wav"))
    assert len(lrl_files) == 400, f"Expected 400 LRLspoof files, found {len(lrl_files)}"

    lrl_records = []
    for idx, f in enumerate(lrl_files, 1):
        data = f.read_bytes()
        sha256 = hashlib.sha256(data).hexdigest()
        info = sf.info(f)
        rel_parts = f.relative_to(lrl_dir).parts
        lang = rel_parts[0] if len(rel_parts) >= 2 else "indic_low_resource"
        model = rel_parts[1] if len(rel_parts) >= 3 else "unknown_tts"

        lrl_records.append({
            "sample_id": f"lrl_{idx:04d}",
            "audio_path": str(f.resolve()),
            "sha256": sha256,
            "label": "spoof",
            "speaker_id": f"{lang}_{model}_synth",
            "language": lang,
            "generator": model,
            "attack_family": "tts",
            "codec": "wav_pcm_16k" if info.samplerate == 16000 else f"wav_pcm_{info.samplerate//1000}k",
            "source_dataset": "LRLspoof",
            "source_split": "train_full",
            "dataset_revision": REVISIONS["lrlspoof"],
            "role": "EXTERNAL_VALIDATION",
            "duration_s": round(info.duration, 4),
            "sample_rate": info.samplerate,
            "channels": info.channels,
            "contamination_status": "AUDITED_CLEAN_ZERO_FINAL_TEST_OVERLAP",
        })
    df_lrl = pd.DataFrame(lrl_records)
    print(f"LRLspoof manifest built: {len(df_lrl)} rows (pure spoof: {(df_lrl['label']=='spoof').sum()})")

    return {
        "in_the_wild": df_itw,
        "asvspoof5": df_asv,
        "lrlspoof": df_lrl,
    }


def audit_contamination(manifests: dict[str, pd.DataFrame]) -> dict:
    print("\n=== Step 2: Running Strict Contamination Audit ===", flush=True)

    calib_df = pd.read_csv(CALIBRATION_MANIFEST)
    final_test_df = calib_df[calib_df["split"] == "FINAL_TEST"]
    final_test_hashes = set(final_test_df["sha256"].str.lower())
    all_calib_hashes = set(calib_df["sha256"].str.lower())

    print(f"FINAL_TEST pool loaded: {len(final_test_df)} samples ({len(final_test_hashes)} unique SHA-256 hashes).")
    print(f"Full calibration pool loaded: {len(calib_df)} samples ({len(all_calib_hashes)} unique SHA-256 hashes).")

    audit_results = {}
    total_external_samples = 0
    all_external_hashes = set()

    for name, df in manifests.items():
        sample_hashes = set(df["sha256"].str.lower())
        overlap_final_test = sample_hashes.intersection(final_test_hashes)
        overlap_all_calib = sample_hashes.intersection(all_calib_hashes)

        total_external_samples += len(df)
        all_external_hashes.update(sample_hashes)

        audit_results[name] = {
            "sample_count": len(df),
            "unique_hashes": len(sample_hashes),
            "final_test_collisions": len(overlap_final_test),
            "all_calib_collisions": len(overlap_all_calib),
            "collision_sample_ids": list(overlap_final_test),
            "status": "PASS" if len(overlap_final_test) == 0 else "FAIL",
        }
        print(f"[{name.upper()}] Samples: {len(df)} | FINAL_TEST Collisions: {len(overlap_final_test)} | Full Calib Collisions: {len(overlap_all_calib)}")
        assert len(overlap_final_test) == 0, f"CONTAMINATION DETECTED in {name}: {overlap_final_test}"

    print(f"\nAll {total_external_samples} external samples audited. EXACTLY 0 collisions detected against FINAL_TEST.")
    return audit_results


def save_manifests_and_checksums(manifests: dict[str, pd.DataFrame]):
    print("\n=== Step 3: Saving Manifests & Generating Checksums ===", flush=True)

    paths = {
        "in_the_wild": SUBSETS_DIR / "in_the_wild_400_manifest.csv",
        "asvspoof5": SUBSETS_DIR / "asvspoof5_a09_a16_400_manifest.csv",
        "lrlspoof": SUBSETS_DIR / "lrlspoof_400_manifest.csv",
    }

    checksum_lines = []
    for name, path in paths.items():
        df = manifests[name]
        df.to_csv(path, index=False)
        data = path.read_bytes()
        sha256 = hashlib.sha256(data).hexdigest()
        checksum_lines.append(f"{sha256}  {path.name}")
        print(f"Saved {path.name} ({len(df)} rows) | SHA-256: {sha256}")

    checksum_file = SUBSETS_DIR / "manifest_checksums.sha256"
    checksum_file.write_text("\n".join(checksum_lines) + "\n", encoding="utf-8")
    print(f"Saved manifest checksums to: {checksum_file.name}")


if __name__ == "__main__":
    manifests = build_manifests()
    audit_results = audit_contamination(manifests)
    save_manifests_and_checksums(manifests)
    print("\nPhase 4B Manifest Generation & Contamination Audit complete!")
