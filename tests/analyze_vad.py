import numpy as np
import soundfile as sf
from pathlib import Path

from aasist_detector import AASISTDetector


TARGET_SAMPLES = 64600
FRAME_SAMPLES = 1600       # 100 ms
ENERGY_THRESHOLD = 0.02

detector = AASISTDetector()


def frame_rms(audio):

    values = []

    for start in range(
        0,
        len(audio) - FRAME_SAMPLES + 1,
        FRAME_SAMPLES
    ):

        frame = audio[
            start:start + FRAME_SAMPLES
        ]

        rms = np.sqrt(
            np.mean(frame ** 2)
        )

        values.append(rms)

    return np.asarray(values)


def analyze_file(file):

    audio, sr = sf.read(
        file,
        dtype="float32"
    )

    if audio.ndim > 1:
        audio = np.mean(
            audio,
            axis=1
        )

    print("\n" + "=" * 80)
    print(file.name)
    print("=" * 80)

    print(
        f"Sample rate : {sr}"
    )

    print(
        f"Duration    : "
        f"{len(audio) / sr:.2f}s"
    )

    rms_values = frame_rms(audio)

    speech_frames = (
        rms_values >= ENERGY_THRESHOLD
    )

    speech_ratio = (
        np.mean(speech_frames) * 100
    )

    silence_ratio = (
        100 - speech_ratio
    )

    print(
        f"\nEnergy threshold : "
        f"{ENERGY_THRESHOLD}"
    )

    print(
        f"Speech frames    : "
        f"{speech_ratio:.2f}%"
    )

    print(
        f"Silence frames   : "
        f"{silence_ratio:.2f}%"
    )

    print(
        f"Frame RMS min    : "
        f"{np.min(rms_values):.5f}"
    )

    print(
        f"Frame RMS max    : "
        f"{np.max(rms_values):.5f}"
    )

    print(
        f"Frame RMS mean   : "
        f"{np.mean(rms_values):.5f}"
    )

    if len(audio) >= TARGET_SAMPLES:

        window = audio[:TARGET_SAMPLES]

        result = detector.analyze(
            window
        )

        margin = result["margin"]

        prediction = (
            "BONA FIDE"
            if margin >= 0
            else "SPOOF"
        )

        print(
            f"\nAASIST margin   : "
            f"{margin:+.3f}"
        )

        print(
            f"AASIST prediction: "
            f"{prediction}"
        )


files = sorted(
    Path("audio/genuine_mic").glob("*.wav")
)

print("=" * 80)
print("VOXSHIELD - MICROPHONE VAD ANALYSIS")
print("=" * 80)

print(
    f"\nAnalyzing {len(files)} recordings..."
)

for file in files:
    analyze_file(file)

print("\n" + "=" * 80)
print("VAD ANALYSIS COMPLETE")
print("=" * 80)
