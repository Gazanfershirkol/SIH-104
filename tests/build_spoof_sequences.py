import os
import glob
import numpy as np
import soundfile as sf
import pyarrow.parquet as pq
import io


DATASET_DIR = "data/asvspoof2019_la/data"
GENUINE_DIR = "audio/genuine_dev"
OUTPUT_DIR = "audio/spoof_sequences"

SAMPLE_RATE = 16000
GENUINE_SECONDS = 4
SPOOF_SECONDS = 6

os.makedirs(OUTPUT_DIR, exist_ok=True)


def get_spoof_samples():

    spoof_samples = []

    parquet_files = sorted(
        glob.glob(
            os.path.join(
                DATASET_DIR,
                "test-*.parquet"
            )
        )
    )

    print(f"Searching {len(parquet_files)} ASVspoof parquet files...")

    for parquet_path in parquet_files:

        parquet = pq.ParquetFile(parquet_path)

        for batch in parquet.iter_batches(
            batch_size=256
        ):

            table = batch.to_pydict()

            labels = table["label"]
            audios = table["audio"]

            for label, audio_info in zip(
                labels,
                audios
            ):

                if int(label) != 1:
                    continue

                if audio_info is None:
                    continue

                audio_bytes = audio_info["bytes"]

                if audio_bytes is None:
                    continue

                try:

                    audio, sr = sf.read(
                        io.BytesIO(audio_bytes),
                        dtype="float32"
                    )

                    audio = np.asarray(
                        audio,
                        dtype=np.float32
                    )

                    if audio.ndim > 1:
                        audio = np.mean(
                            audio,
                            axis=1
                        )

                    if sr != SAMPLE_RATE:
                        continue

                    required = SPOOF_SECONDS * SAMPLE_RATE

                    if len(audio) < required:
                        continue

                    spoof_samples.append(audio)

                    print(
                        f"Found spoof sample "
                        f"{len(spoof_samples)} "
                        f"({len(audio)/sr:.2f}s)"
                    )

                    if len(spoof_samples) >= 5:
                        return spoof_samples

                except Exception:
                    continue

    return spoof_samples


def main():

    print("=" * 80)
    print("VOXSHIELD - SPOOF ATTACK SEQUENCE BUILDER")
    print("=" * 80)

    genuine_files = sorted(
        glob.glob(
            os.path.join(
                GENUINE_DIR,
                "genuine_dev_*.wav"
            )
        )
    )

    if len(genuine_files) < 5:
        print("ERROR: Need at least 5 genuine development recordings.")
        return

    spoof_samples = get_spoof_samples()

    if len(spoof_samples) < 5:
        print(
            f"ERROR: Only found {len(spoof_samples)} suitable spoof samples."
        )
        return

    print("\nBuilding attack sequences...\n")

    genuine_samples = []

    for path in genuine_files[:5]:

        audio, sr = sf.read(
            path,
            dtype="float32"
        )

        audio = np.asarray(
            audio,
            dtype=np.float32
        )

        if audio.ndim > 1:
            audio = np.mean(
                audio,
                axis=1
            )

        if sr != SAMPLE_RATE:
            print(
                f"WARNING: {path} has sample rate {sr}"
            )

        required = GENUINE_SECONDS * SAMPLE_RATE

        if len(audio) < required:
            audio = np.pad(
                audio,
                (
                    0,
                    required - len(audio)
                )
            )

        genuine_samples.append(
            audio[:required]
        )

    for i in range(5):

        genuine = genuine_samples[i]

        spoof = spoof_samples[i][
            :SPOOF_SECONDS * SAMPLE_RATE
        ]

        sequence = np.concatenate(
            [
                genuine,
                spoof
            ]
        )

        output_path = os.path.join(
            OUTPUT_DIR,
            f"spoof_attack_{i+1:02d}.wav"
        )

        sf.write(
            output_path,
            sequence,
            SAMPLE_RATE,
            subtype="PCM_16"
        )

        print(
            f"Created: {output_path}"
        )

        print(
            f"  Genuine portion : {GENUINE_SECONDS}s"
        )

        print(
            f"  Spoof portion   : {SPOOF_SECONDS}s"
        )

        print(
            f"  Total duration   : {len(sequence)/SAMPLE_RATE:.2f}s"
        )

        print("-" * 80)

    print("\n")
    print("=" * 80)
    print("SEQUENCE BUILD COMPLETE")
    print("=" * 80)

    print(
        f"\nCreated 5 attack sequences in:"
        f"\n{OUTPUT_DIR}"
    )

    print("""
Each sequence contains:

0-4 seconds   : genuine microphone speech
4-10 seconds  : ASVspoof synthetic/spoof speech

This is a controlled development experiment.
It is NOT a realistic telephone recording and should
not be presented as real-world attack accuracy.
""")


if __name__ == "__main__":
    main()
