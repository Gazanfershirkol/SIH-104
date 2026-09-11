import glob
import os
import numpy as np
import pandas as pd
import soundfile as sf
from io import BytesIO

DATA_DIR = "data/asvspoof2019_la/data"
OUT_DIR = "audio/spoof_dev"
TARGET_SR = 16000
MIN_SECONDS = 6.0
TARGET_SAMPLES = int(TARGET_SR * MIN_SECONDS)

os.makedirs(OUT_DIR, exist_ok=True)

parquet_files = sorted(
    glob.glob(os.path.join(DATA_DIR, "test-*.parquet"))
)

print("=" * 80)
print("VOXSHIELD - BUILD SPOOF DEVELOPMENT SET")
print("=" * 80)

print(f"Found {len(parquet_files)} parquet files.")

created = 0
seen = set()

for parquet_path in parquet_files:
    print(f"\nScanning: {os.path.basename(parquet_path)}")

    df = pd.read_parquet(parquet_path)

    for _, row in df.iterrows():

        # label 1 = spoof in ASVspoof2019 LA
        if int(row["label"]) != 1:
            continue

        path = str(row["path"])

        if path in seen:
            continue

        try:
            audio_bytes = row["audio"]["bytes"]

            audio, sr = sf.read(
                BytesIO(audio_bytes),
                dtype="float32"
            )

            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)

            if sr != TARGET_SR:
                continue

            if len(audio) < TARGET_SAMPLES:
                continue

            # Normalize only storage length; do NOT RMS-normalize here.
            audio = audio[:TARGET_SAMPLES]

            output_path = os.path.join(
                OUT_DIR,
                f"spoof_dev_{created + 1:02d}.wav"
            )

            sf.write(
                output_path,
                audio,
                TARGET_SR,
                subtype="PCM_16"
            )

            print(
                f"  {created + 1:02d}/20 "
                f"{os.path.basename(output_path)} "
                f"{len(audio)/TARGET_SR:.2f}s"
            )

            seen.add(path)
            created += 1

            if created >= 20:
                break

        except Exception as e:
            print(f"  Skipped sample: {e}")

    if created >= 20:
        break

print("\n" + "=" * 80)
print("RESULT")
print("=" * 80)
print(f"Spoof development samples created: {created}")

if created < 20:
    print("WARNING: Fewer than 20 suitable spoof samples were found.")
else:
    print("SUCCESS: 20 spoof development samples are ready.")

print(f"Output directory: {OUT_DIR}")
