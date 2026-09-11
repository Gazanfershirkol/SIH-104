import numpy as np
import soundfile as sf
from pathlib import Path

from aasist_detector import AASISTDetector


TARGET_SAMPLES = 64600
HOP_SAMPLES = 16000          # 1 second
TARGET_RMS = 0.1

detector = AASISTDetector()


def rms_normalize(audio):

    rms = np.sqrt(
        np.mean(np.square(audio))
    )

    if rms < 1e-8:
        return audio

    audio = audio * (
        TARGET_RMS / rms
    )

    return np.clip(
        audio,
        -1.0,
        1.0
    )


file = Path(
    "audio/genuine_mic/genuine_mic_1.wav"
)

audio, sr = sf.read(
    file,
    dtype="float32"
)

if audio.ndim > 1:
    audio = np.mean(
        audio,
        axis=1
    )

print("=" * 80)
print("VOXSHIELD - FIXED RECORDING STABILITY TEST")
print("=" * 80)

print(
    f"\nFile: {file}"
)

print(
    f"Sample rate: {sr}"
)

print(
    f"Duration: {len(audio) / sr:.2f} seconds"
)


raw_margins = []
norm_margins = []


window_number = 0

for start in range(
    0,
    len(audio) - TARGET_SAMPLES + 1,
    HOP_SAMPLES
):

    window_number += 1

    chunk = audio[
        start:start + TARGET_SAMPLES
    ]

    normalized = rms_normalize(
        chunk
    )

    raw_result = detector.analyze(
        chunk
    )

    norm_result = detector.analyze(
        normalized
    )

    raw_margin = raw_result["margin"]
    norm_margin = norm_result["margin"]

    raw_margins.append(
        raw_margin
    )

    norm_margins.append(
        norm_margin
    )

    raw_prediction = (
        "BONA FIDE"
        if raw_margin >= 0
        else "SPOOF"
    )

    norm_prediction = (
        "BONA FIDE"
        if norm_margin >= 0
        else "SPOOF"
    )

    print(
        f"\nWindow {window_number:02d}"
    )

    print(
        f"  Time        : "
        f"{start / sr:.2f}s - "
        f"{(start + TARGET_SAMPLES) / sr:.2f}s"
    )

    print(
        f"  RAW         : "
        f"{raw_margin:+8.3f} "
        f"{raw_prediction}"
    )

    print(
        f"  RMS         : "
        f"{norm_margin:+8.3f} "
        f"{norm_prediction}"
    )


print("\n" + "=" * 80)
print("STABILITY SUMMARY")
print("=" * 80)


def summarize(name, margins):

    margins = np.asarray(
        margins,
        dtype=np.float32
    )

    positive = np.sum(
        margins >= 0
    )

    negative = len(margins) - positive

    print(
        f"\n{name}"
    )

    print(
        f"  Mean   : {np.mean(margins):+.3f}"
    )

    print(
        f"  Median : {np.median(margins):+.3f}"
    )

    print(
        f"  Min    : {np.min(margins):+.3f}"
    )

    print(
        f"  Max    : {np.max(margins):+.3f}"
    )

    print(
        f"  Std    : {np.std(margins):.3f}"
    )

    print(
        f"  Genuine: {positive}/{len(margins)}"
    )

    print(
        f"  Spoof  : {negative}/{len(margins)}"
    )


summarize(
    "RAW",
    raw_margins
)

summarize(
    "RMS NORMALIZED",
    norm_margins
)


print("\n" + "=" * 80)
print("STABILITY TEST COMPLETE")
print("=" * 80)
