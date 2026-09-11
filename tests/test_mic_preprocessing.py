import numpy as np
import soundfile as sf
from pathlib import Path

from aasist_detector import AASISTDetector

TARGET_SAMPLES = 64600

detector = AASISTDetector()


def prepare(audio):
    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if len(audio) < TARGET_SAMPLES:
        audio = np.pad(
            audio,
            (0, TARGET_SAMPLES - len(audio))
        )
    else:
        audio = audio[:TARGET_SAMPLES]

    return audio


def rms_normalize(audio, target_rms=0.1):
    rms = np.sqrt(np.mean(audio ** 2))

    if rms < 1e-8:
        return audio.copy()

    return np.clip(
        audio * (target_rms / rms),
        -1.0,
        1.0
    )


def peak_normalize(audio, target_peak=0.9):
    peak = np.max(np.abs(audio))

    if peak < 1e-8:
        return audio.copy()

    return np.clip(
        audio * (target_peak / peak),
        -1.0,
        1.0
    )


def dc_correct(audio):
    return audio - np.mean(audio)


def peak_then_dc(audio):
    audio = dc_correct(audio)
    return peak_normalize(audio)


def analyze(name, audio):
    result = detector.analyze(audio)
    margin = result["margin"]

    prediction = "BONA FIDE" if margin >= 0 else "SPOOF"

    return margin, prediction


files = sorted(
    Path("audio/genuine_mic").glob("*.wav")
)

print("=" * 100)
print("VOXSHIELD - MICROPHONE PREPROCESSING EXPERIMENT")
print("=" * 100)

print(f"\nFound {len(files)} microphone recordings.")

all_results = []

for file in files:

    audio, sr = sf.read(
        file,
        dtype="float32"
    )

    audio = prepare(audio)

    variants = {
        "RAW": audio,
        "RMS": rms_normalize(audio),
        "PEAK": peak_normalize(audio),
        "DC": dc_correct(audio),
        "DC+PEAK": peak_then_dc(audio),
    }

    print("\n" + "-" * 100)
    print(file.name)
    print("-" * 100)

    row = {
        "file": file.name
    }

    for name, processed in variants.items():

        margin, prediction = analyze(
            name,
            processed
        )

        row[name] = margin

        print(
            f"{name:8s} | "
            f"margin {margin:+8.3f} | "
            f"{prediction}"
        )

    all_results.append(row)


print("\n" + "=" * 100)
print("SUMMARY")
print("=" * 100)

variant_names = [
    "RAW",
    "RMS",
    "PEAK",
    "DC",
    "DC+PEAK",
]

for variant in variant_names:

    margins = [
        row[variant]
        for row in all_results
    ]

    bona_fide = sum(
        margin >= 0
        for margin in margins
    )

    spoof = len(margins) - bona_fide

    print(
        f"{variant:8s} | "
        f"Mean margin {np.mean(margins):+8.3f} | "
        f"Median {np.median(margins):+8.3f} | "
        f"BONA FIDE {bona_fide}/{len(margins)}"
    )


print("\n" + "=" * 100)
print("EXPERIMENT COMPLETE")
print("=" * 100)
