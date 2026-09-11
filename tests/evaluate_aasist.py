import io
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from datasets import load_dataset, Audio

sys.path.insert(0, str(Path(__file__).parent))

from aasist_detector import AASISTDetector


SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600

# Number of samples from each class
SAMPLES_PER_CLASS = 10


def load_audio_bytes(audio_bytes):
    audio, sr = sf.read(
        io.BytesIO(audio_bytes),
        dtype="float32",
    )

    if sr != SAMPLE_RATE:
        return None

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    return audio


def evaluate_class(ds, detector, target_label, class_name):

    total = 0
    correct = 0
    false_predictions = 0

    results = []

    print("\n" + "=" * 70)
    print(f"EVALUATING: {class_name}")
    print("=" * 70)

    for item in ds:

        if item["label"] != target_label:
            continue

        audio_bytes = item["audio"]["bytes"]

        audio = load_audio_bytes(audio_bytes)

        if audio is None:
            continue

        if len(audio) < WINDOW_SAMPLES:
            continue

        audio = audio[:WINDOW_SAMPLES]

        result = detector.analyze(audio)

        # AASIST convention:
        # higher margin = more bona fide
        predicted_label = 0 if result["margin"] >= 0 else 1

        is_correct = predicted_label == target_label

        total += 1

        if is_correct:
            correct += 1
        else:
            false_predictions += 1

        results.append(
            {
                "file": item["path"],
                "margin": result["margin"],
                "prediction": predicted_label,
                "correct": is_correct,
            }
        )

        status = "CORRECT" if is_correct else "WRONG"

        print(
            f"{total:2d}. "
            f"{item['path']} | "
            f"margin={result['margin']:8.3f} | "
            f"{status}"
        )

        if total >= SAMPLES_PER_CLASS:
            break

    return total, correct, false_predictions, results


print("=" * 70)
print("VOXSHIELD - AASIST BASELINE EVALUATION")
print("=" * 70)

print("\nLoading AASIST...")

detector = AASISTDetector()

print("\nLoading ASVspoof2019 LA test dataset...")

ds = load_dataset(
    "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA",
    split="test",
    streaming=True,
)

ds = ds.cast_column(
    "audio",
    Audio(decode=False),
)

print("Dataset ready.")


# ---------------------------------------------------------
# Genuine evaluation
# ---------------------------------------------------------

genuine_total, genuine_correct, genuine_wrong, genuine_results = (
    evaluate_class(
        ds,
        detector,
        target_label=0,
        class_name="GENUINE / BONA FIDE",
    )
)


# ---------------------------------------------------------
# Reload dataset for spoof evaluation
# ---------------------------------------------------------

print("\nReloading dataset for spoof evaluation...")

ds = load_dataset(
    "SpeechAntiSpoofingBenchmarks/ASVspoof2019_LA",
    split="test",
    streaming=True,
)

ds = ds.cast_column(
    "audio",
    Audio(decode=False),
)


# ---------------------------------------------------------
# Spoof evaluation
# ---------------------------------------------------------

spoof_total, spoof_correct, spoof_wrong, spoof_results = (
    evaluate_class(
        ds,
        detector,
        target_label=1,
        class_name="SPOOF",
    )
)


# ---------------------------------------------------------
# Metrics
# ---------------------------------------------------------

total = genuine_total + spoof_total
correct = genuine_correct + spoof_correct

accuracy = (
    correct / total * 100
    if total > 0
    else 0
)

false_positive_rate = (
    genuine_wrong / genuine_total * 100
    if genuine_total > 0
    else 0
)

false_negative_rate = (
    spoof_wrong / spoof_total * 100
    if spoof_total > 0
    else 0
)


print("\n" + "=" * 70)
print("VOXSHIELD BASELINE RESULTS")
print("=" * 70)

print(
    f"\nGenuine samples tested : {genuine_total}"
)

print(
    f"Genuine correctly      : {genuine_correct}"
)

print(
    f"Genuine misclassified  : {genuine_wrong}"
)

print(
    f"\nSpoof samples tested   : {spoof_total}"
)

print(
    f"Spoof correctly        : {spoof_correct}"
)

print(
    f"Spoof misclassified    : {spoof_wrong}"
)

print(
    f"\nTotal samples          : {total}"
)

print(
    f"Correct predictions    : {correct}"
)

print(
    f"Accuracy               : {accuracy:.2f}%"
)

print(
    f"False positive rate    : {false_positive_rate:.2f}%"
)

print(
    f"False negative rate    : {false_negative_rate:.2f}%"
)

print("\nInterpretation:")

print(
    "Higher AASIST margin = more bona fide."
)

print(
    "Margin < 0 = spoof prediction."
)

print(
    "These are baseline benchmark metrics, "
    "not calibrated real-world probabilities."
)

print("\nEvaluation complete.")
