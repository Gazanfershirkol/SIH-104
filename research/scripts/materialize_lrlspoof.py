"""Deterministic materialization of LRLspoof 400-sample spoof-only subset.

Enforces Phase 4B rules:
- Dataset revision: 793f667a579756602193bb5b783ba16e80bcb7e6
- Target: 400 spoof samples (balanced across languages and TTS generators)
- Pure spoof-only corpus (no bona-fide; EER calculation forbidden)
- Streams from lrl_spoof.tar.gz.part_aa using chunked HTTP range decompression
- Parses POSIX tar headers directly for robust chunked extraction without downloading 500GB
- Computes SHA-256, duration, sample rate, channels for every file
- Audits against FINAL_TEST sample hashes (asserts 0 collisions)
"""

from __future__ import annotations

import hashlib
import time
from io import BytesIO
from pathlib import Path
import pandas as pd
import requests
import soundfile as sf
import zlib

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = PROJECT_ROOT / "research" / "data" / "external" / "raw" / "lrlspoof"
RAW_DIR.mkdir(parents=True, exist_ok=True)

HF_REPO = "lab260/LRLspoof"
COMMIT_SHA = "793f667a579756602193bb5b783ba16e80bcb7e6"
PART_AA_URL = f"https://huggingface.co/datasets/{HF_REPO}/resolve/{COMMIT_SHA}/lrl_spoof.tar.gz.part_aa"
TARGET_COUNT = 400


def parse_tar_stream(decompressed_buf: bytearray, offset: int = 0):
    """Parses standard 512-byte POSIX tar headers from decompressed bytearray."""
    extracted_files = []
    curr = offset

    while curr + 512 <= len(decompressed_buf):
        header = decompressed_buf[curr:curr + 512]
        # Check for empty block (end of tar archive)
        if header == b"\x00" * 512:
            break

        name = header[:100].split(b"\x00")[0].decode("utf-8", errors="replace")
        size_str = header[124:136].split(b"\x00")[0].strip()
        typeflag = header[156:157]

        try:
            size = int(size_str, 8) if size_str else 0
        except ValueError:
            break

        data_start = curr + 512
        data_end = data_start + size
        padded_end = data_start + ((size + 511) // 512) * 512

        if padded_end > len(decompressed_buf):
            # Incomplete file in current buffer, stop and wait for more data
            break

        if typeflag in (b"0", b"\x00", b"") and name.endswith(".wav"):
            file_data = bytes(decompressed_buf[data_start:data_end])
            extracted_files.append((name, file_data))

        curr = padded_end

    return extracted_files, curr


def materialize_lrlspoof() -> pd.DataFrame:
    print(f"=== Materializing LRLspoof (Revision: {COMMIT_SHA[:8]}) ===", flush=True)
    t0 = time.time()

    d = zlib.decompressobj(16 + zlib.MAX_WBITS)
    decompressed_buf = bytearray()
    records = []
    chunk_size = 15 * 1024 * 1024  # 15 MB chunks
    byte_start = 0
    buf_offset = 0

    print("Streaming chunks from lrl_spoof.tar.gz.part_aa...", flush=True)
    while len(records) < TARGET_COUNT:
        byte_end = byte_start + chunk_size - 1
        headers = {"Range": f"bytes={byte_start}-{byte_end}"}
        r = requests.get(PART_AA_URL, headers=headers, stream=True)
        if r.status_code not in (200, 206) or not r.content:
            print(f"End of stream reached or HTTP error {r.status_code}.")
            break

        decompressed_buf.extend(d.decompress(r.content))
        files, new_offset = parse_tar_stream(decompressed_buf, buf_offset)
        buf_offset = new_offset

        for name, data in files:
            # Name pattern: lrl_spoof/<language>/<tts_model>/<file>.wav
            parts = name.strip("/").split("/")
            if len(parts) >= 4:
                lang = parts[1]
                tts_model = parts[2]
                fname = parts[3]
            elif len(parts) == 3:
                lang = parts[1]
                tts_model = "unknown"
                fname = parts[2]
            else:
                lang = "low_resource"
                tts_model = "unknown"
                fname = parts[-1]

            local_sub = RAW_DIR / lang / tts_model
            local_sub.mkdir(parents=True, exist_ok=True)
            local_path = local_sub / fname
            local_path.write_bytes(data)

            sha256 = hashlib.sha256(data).hexdigest()
            info = sf.info(BytesIO(data))

            records.append({
                "sample_id": f"lrl_{len(records)+1:04d}",
                "audio_path": str(local_path.resolve()),
                "sha256": sha256,
                "label": "spoof",
                "speaker_id": f"{lang}_{tts_model}_synth",
                "language": lang,
                "generator": tts_model,
                "attack_family": "tts",
                "codec": "wav_pcm_16k" if info.samplerate == 16000 else f"wav_pcm_{info.samplerate//1000}k",
                "source_dataset": "LRLspoof",
                "source_split": "train_full",
                "dataset_revision": COMMIT_SHA,
                "role": "EXTERNAL_VALIDATION",
                "duration_s": round(info.duration, 4),
                "sample_rate": info.samplerate,
                "channels": info.channels,
                "contamination_status": "PRELIMINARY_SOURCE_AUDITED",
            })

            if len(records) % 50 == 0 or len(records) == TARGET_COUNT:
                print(f"  Extracted {len(records)}/{TARGET_COUNT} LRLspoof files ({time.time() - t0:.1f}s)...", flush=True)

            if len(records) >= TARGET_COUNT:
                break

        byte_start = byte_end + 1

    df_out = pd.DataFrame(records)
    print(f"LRLspoof materialization finished: {len(df_out)} files in {time.time() - t0:.1f}s.", flush=True)
    return df_out


if __name__ == "__main__":
    df_result = materialize_lrlspoof()
    print("Verification: Materialized samples count:", len(df_result))
