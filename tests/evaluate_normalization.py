import io
import numpy as np
import soundfile as sf
from datasets import load_dataset, Audio

from aasist_detector import AASISTDetector


TARGET_SAMPLES = 64600
TARGET_RMS = 0.1

detector = AASISTDetector()


def decode_audio(audio_info):
    audio_bytes = audio_info["bytes"]

    audio, sr = sf.read(
        io.BytesIO(audio_bytes),
        dtype="float32"
    )

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    return audio, sr


def rms_normalize(audio, target_rms=TARGET_RMS):
    audio = np.asarray(audio, dtype=np.float32)

    rms = np.sqrt(np.mean(np.square(audio)))

    if rms < 1e-8:
        return audio

    normalized = audio * (target_rms / rms)

    return np.clip(normalized, -1.0, 1.0)


def prepare(audio):
    audio = np.asarray(audio, dtype=np.float32)

    if len(audio) < TARGET_SAMPLES:
        audio = np.pad(
            audio,
            (0, TARGET_SAMPLES - len(audio))
        )
    else:
        audio = audio[:TARGET_SAMPLES]

    return audio


print("=" * 80)
print("VOXSHIELD - RAW vs RMS-NORMALIZED BENCHMARK")
print("=" * 80)

print("\nLoading local ASVspoof2019 LA dataset...")

dataset = load_dataset(
    "parquet",
    data_files="data/asvspoof2019_la/data/test-*.parquet",
    split="train",
)

dataset = dataset.cast_column(
    "audio",
    Audio(decode=False),
)

print("Dataset rows:", len(dataset))


genuine = []
spoof = []


print("\nCollecting 20 genuine + 20 spoof samples...")

for row in dataset:

    label = int(row["label"])

    if label == 0 and len(genuine) >= 20:
        continue

    if label == 1 and len(spoof) >= 20:
        continue

    audio, sr = decode_audio(row["audio"])

    if sr != 16000:
        continue

    if len(audio) < TARGET_SAMPLES:
        continue

    if label == 0:
        genuine.append(audio)

    elif label == 1:
        spoof.append(audio)

    if len(genuine) >= 20 and len(spoof) >= 20:
        break


print("Genuine collected:", len(genuine))
print("Spoof collected  :", len(spoof))


def evaluate(samples, expected_label, name):

    raw_correct = 0
    norm_correct = 0

    raw_margins = []
    norm_margins = []

    print("\n" + "=" * 80)
    print(name)
    print("=" * 80)

    for i, audio in enumerate(samples, 1):

        audio = prepare(audio)

        normalized = rms_normalize(audio)

        raw_result = detector.analyze(audio)
        norm_result = detector.analyze(normalized)

        raw_margin = raw_result["margin"]
        norm_margin = norm_result["margin"]

        raw_prediction = 0 if raw_margin >= 0 else 1
        norm_prediction = 0 if norm_margin >= 0 else 1

        raw_ok = raw_prediction == expected_label
        norm_ok = norm_prediction == expected_label

        raw_correct += int(raw_ok)
        norm_correct += int(norm_ok)

        raw_margins.append(raw_margin)
        norm_margins.append(norm_margin)

        print(
            f"{i:02d} | "
            f"RAW {raw_margin:+8.3f} "
            f"{'OK' if raw_ok else 'WRONG':5s} | "
            f"NORM {norm_margin:+8.3f} "
            f"{'OK' if norm_ok else 'WRONG':5s}"
        )

    return (
        raw_correct,
        norm_correct,
        raw_margins,
        norm_margins,
    )


g_raw, g_norm, g_raw_m, g_norm_m = evaluate(
    genuine,
    0,
    "GENUINE"
)


s_raw, s_norm, s_raw_m, s_norm_m = evaluate(
    spoof,
    1,
    "SPOOF"
)


total = len(genuine) + len(spoof)

raw_correct = g_raw + s_raw
norm_correct = g_norm + s_norm


raw_accuracy = raw_correct / total * 100
norm_accuracy = norm_correct / total * 100


# Genuine incorrectly classified as spoof
raw_fpr_count = len(genuine) - g_raw
norm_fpr_count = len(genuine) - g_norm

# Spoof incorrectly classified as genuine
raw_fnr_count = len(spoof) - s_raw
norm_fnr_count = len(spoof) - s_norm


raw_fpr = raw_fpr_count / len(genuine) * 100
norm_fpr = norm_fpr_count / len(genuine) * 100

raw_fnr = raw_fnr_count / len(spoof) * 100
norm_fnr = norm_fnr_count / len(spoof) * 100


print("\n" + "=" * 80)
print("FINAL COMPARISON")
print("=" * 80)


print("\nRAW")
print(f"Accuracy : {raw_accuracy:.2f}%")
print(f"FPR      : {raw_fpr:.2f}%")
print(f"FNR      : {raw_fnr:.2f}%")


print("\nRMS NORMALIZED")
print(f"Accuracy : {norm_accuracy:.2f}%")
print(f"FPR      : {norm_fpr:.2f}%")
print(f"FNR      : {norm_fnr:.2f}%")


print("\nMean margins")

print(
    f"Genuine RAW        : "
    f"{np.mean(g_raw_m):+.4f}"
)

print(
    f"Genuine NORMALIZED : "
    f"{np.mean(g_norm_m):+.4f}"
)

print(
    f"Spoof RAW          : "
    f"{np.mean(s_raw_m):+.4f}"
)

print(
    f"Spoof NORMALIZED   : "
    f"{np.mean(s_norm_m):+.4f}"
)


print("\n" + "=" * 80)
print("BENCHMARK COMPLETE")
print("=" * 80)
