import sys
from pathlib import Path

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))

from aasist_detector import AASISTDetector


SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600

INPUT_DIR = Path("audio") / "genuine_mic"


print("=" * 70)
print("VOXSHIELD - MICROPHONE AASIST BASELINE")
print("=" * 70)

detector = AASISTDetector()

results = []


for path in sorted(INPUT_DIR.glob("*.wav")):

    print("\n" + "-" * 70)
    print("File:", path)

    audio, sr = sf.read(
        path,
        dtype="float32",
    )

    print("Sample rate:", sr)
    print("Samples:", len(audio))
    print(
        "Duration:",
        round(len(audio) / sr, 2),
        "seconds",
    )

    if sr != SAMPLE_RATE:
        print("SKIPPED: incorrect sample rate")
        continue

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if len(audio) < WINDOW_SAMPLES:
        print("SKIPPED: shorter than AASIST window")
        continue

    audio = audio[:WINDOW_SAMPLES]

    result = detector.analyze(audio)

    results.append(result)

    print(
        "Spoof logit     :",
        round(result["spoof_logit"], 4),
    )

    print(
        "Bona fide logit :",
        round(result["bona_fide_logit"], 4),
    )

    print(
        "Margin          :",
        round(result["margin"], 4),
    )

    if result["margin"] >= 0:
        print("Prediction      : BONA FIDE")
    else:
        print("Prediction      : SPOOF")


print("\n" + "=" * 70)
print("MICROPHONE BASELINE SUMMARY")
print("=" * 70)


if results:

    margins = np.array(
        [r["margin"] for r in results],
        dtype=np.float32,
    )

    print("\nSamples analyzed:", len(results))

    print(
        "Minimum margin :",
        round(float(np.min(margins)), 4),
    )

    print(
        "Maximum margin :",
        round(float(np.max(margins)), 4),
    )

    print(
        "Mean margin    :",
        round(float(np.mean(margins)), 4),
    )

    print(
        "Median margin  :",
        round(float(np.median(margins)), 4),
    )

    print(
        "Std deviation  :",
        round(float(np.std(margins)), 4),
    )

    genuine_predictions = int(
        np.sum(margins >= 0)
    )

    spoof_predictions = int(
        np.sum(margins < 0)
    )

    print(
        "\nPredicted BONA FIDE:",
        genuine_predictions,
        "/",
        len(results),
    )

    print(
        "Predicted SPOOF    :",
        spoof_predictions,
        "/",
        len(results),
    )

else:

    print("\nNo valid recordings were analyzed.")


print("\nAnalysis complete.")
