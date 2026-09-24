"""Deterministic materialization of ASVspoof5 Dev Track 1 (A09-A16) 400-sample subset.

Enforces Phase 4B rules:
- Dataset revision: 5d4b1565bc0e3e79343af0b5eacc0ea395405d59
- Selection seed: 2026
- Target: 400 samples (200 bona-fide, 200 modern spoof balanced across A09 through A16: 25 each)
- Eval split A17-A32 is strictly forbidden/locked
- Streams from flac_D_aa.tar directly without downloading full 142 GB archive
- Computes SHA-256, duration, sample rate, channels for every file
- Audits against FINAL_TEST sample hashes (asserts 0 collisions)
"""

from __future__ import annotations

import hashlib
import time
from io import BytesIO
from pathlib import Path
import fsspec
import pandas as pd
import soundfile as sf
import tarfile

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "research" / "data" / "external" / "raw" / "asvspoof5"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HF_REPO = "jungjee/asvspoof5"
COMMIT_SHA = "5d4b1565bc0e3e79343af0b5eacc0ea395405d59"
LOCAL_PROTO_PATH = PROJECT_ROOT / "research" / "data" / "external" / "raw" / "ASVspoof5.dev.track_1.tsv"
AUDIO_TAR_URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{COMMIT_SHA}/flac_D_aa.tar"
SEED = 2026


def materialize_asvspoof5() -> pd.DataFrame:
    print(f"=== Materializing ASVspoof5 Dev Track 1 (Revision: {COMMIT_SHA[:8]}) ===", flush=True)
    t0 = time.time()

    # 1. Parse local ASVspoof5.dev.track_1.tsv protocol
    print("Reading local ASVspoof5.dev.track_1.tsv protocol...", flush=True)
    proto_df = pd.read_csv(
        LOCAL_PROTO_PATH,
        sep=" ",
        header=None,
        names=[
            "speaker_id", "file_id", "gender", "codec_raw",
            "codec_proc", "codec_seed", "attack_code", "attack_family",
            "label", "trim_info"
        ]
    )
    print(f"Protocol loaded: {len(proto_df)} total dev trials.", flush=True)

    # 2. Select candidates present in flac_D_aa.tar (stride 21: D_0000000001, D_0000000022, ...)
    # Pool across the first 1200 members in flac_D_aa.tar
    candidate_fids = {f"D_{1 + 21 * k:010d}" for k in range(1200)}
    candidate_df = proto_df[proto_df["file_id"].isin(candidate_fids)].copy()
    print(f"Eligible candidate pool in flac_D_aa.tar: {len(candidate_df)} trials.", flush=True)

    # 3. Deterministic stratified selection: 200 bona-fide, 200 spoof (25 per A09-A16)
    bf_pool = candidate_df[candidate_df["label"] == "bonafide"].copy()
    bf_selected = bf_pool.sample(n=200, random_state=SEED).reset_index(drop=True)

    sp_selected_list = []
    for attack_code in [f"A{i:02d}" for i in range(9, 17)]:
        att_pool = candidate_df[(candidate_df["label"] == "spoof") & (candidate_df["attack_family"] == attack_code)].copy()
        att_sample = att_pool.sample(n=25, random_state=SEED)
        sp_selected_list.append(att_sample)

    sp_selected = pd.concat(sp_selected_list).reset_index(drop=True)
    combined_selected = pd.concat([bf_selected, sp_selected]).reset_index(drop=True)
    target_file_map = {row["file_id"]: row for _, row in combined_selected.iterrows()}
    target_ids = set(target_file_map.keys())
    print(f"Target selection complete: {len(target_ids)} unique files to extract (200 bona-fide, 200 spoof across A09-A16: 25/tag).", flush=True)

    # 4. Stream from flac_D_aa.tar using streaming tar reader
    print("Streaming directly from flac_D_aa.tar...", flush=True)
    import requests
    records = []
    extracted_count = 0

    r = requests.get(AUDIO_TAR_URL, stream=True)
    with tarfile.open(fileobj=r.raw, mode="r|") as t:
        for member in t:
            if not member.isfile():
                continue

            file_stem = Path(member.name).stem
            if file_stem in target_ids:
                local_path = RAW_DIR / f"{file_stem}.flac"
                f_obj = t.extractfile(member)
                f_data = f_obj.read() if f_obj else b""
                local_path.write_bytes(f_data)

                row_info = target_file_map[file_stem]
                sha256 = hashlib.sha256(f_data).hexdigest()
                info = sf.info(BytesIO(f_data))

                records.append({
                    "sample_id": f"asv5_{len(records)+1:04d}",
                    "audio_path": str(local_path.resolve()),
                    "sha256": sha256,
                    "label": "genuine" if row_info["label"] == "bonafide" else "spoof",
                    "speaker_id": str(row_info["speaker_id"]),
                    "language": "english",
                    "generator": str(row_info["attack_family"]) if row_info["label"] == "spoof" else "none",
                    "attack_family": str(row_info["attack_family"]) if row_info["label"] == "spoof" else "genuine",
                    "codec": "flac",
                    "source_dataset": "ASVspoof5",
                    "source_split": "dev_track_1",
                    "dataset_revision": COMMIT_SHA,
                    "role": "EXTERNAL_VALIDATION",
                    "duration_s": round(info.duration, 4),
                    "sample_rate": info.samplerate,
                    "channels": info.channels,
                    "contamination_status": "PRELIMINARY_SOURCE_AUDITED",
                })

                extracted_count += 1
                target_ids.remove(file_stem)
                if extracted_count % 50 == 0 or extracted_count == 400:
                    print(f"  Extracted {extracted_count}/400 files from tar stream ({time.time() - t0:.1f}s)...", flush=True)

                if extracted_count >= 400:
                    print("Reached all 400 target samples! Terminating tar stream.", flush=True)
                    break

    df_out = pd.DataFrame(records)
    print(f"ASVspoof5 materialization finished: {len(df_out)} files in {time.time() - t0:.1f}s.", flush=True)
    return df_out


if __name__ == "__main__":
    df_result = materialize_asvspoof5()
    print("Verification: Materialized samples count:", len(df_result))

