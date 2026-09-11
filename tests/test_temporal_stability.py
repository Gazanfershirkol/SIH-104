import os
import glob
import numpy as np
import soundfile as sf
from aasist_detector import AASISTDetector


DATA_DIR = "audio/genuine_dev"
TARGET_RMS = 0.1
WINDOWS = [1, 3, 5]


def rms_normalize(audio, target_rms=0.1):
    audio = audio.astype(np.float32)

    rms = np.sqrt(np.mean(audio ** 2))

    if rms < 1e-8:
        return audio

    audio = audio * (target_rms / rms)
    return np.clip(audio, -1.0, 1.0)


def margin_to_risk(margin):
    # Prototype score mapping only.
    # NOT a calibrated probability.
    return 100.0 / (1.0 + np.exp(margin))


def classify_risk(risk):
    if risk <= 30:
        return "LOW"
    elif risk <= 60:
        return "MEDIUM"
    elif risk <= 80:
        return "HIGH"
    return "CRITICAL"


def main():

    print("=" * 80)
    print("VOXSHIELD - TEMPORAL STABILITY EXPERIMENT")
    print("=" * 80)

    detector = AASISTDetector()

    files = sorted(
        glob.glob(os.path.join(DATA_DIR, "*.wav"))
    )

    if not files:
        print("ERROR: No development recordings found.")
        return

    print(f"\nFound {len(files)} genuine recordings.")

    all_window_margins = []

    print("\nAnalyzing recordings...")
    print("-" * 80)

    for path in files:

        audio, sr = sf.read(path, dtype="float32")
        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # Create multiple overlapping 4.04-second windows.
        # Start every 1 second.
        margins = []

        max_start = len(audio) - detector.TARGET_SAMPLES

        if max_start < 0:
            audio = np.pad(
                audio,
                (0, detector.TARGET_SAMPLES - len(audio))
            )
            max_start = 0

        starts = range(
            0,
            min(max_start + 1, 3 * 16000),
            16000
        )

        for start in starts:

            window = audio[
                start:start + detector.TARGET_SAMPLES
            ]

            if len(window) < detector.TARGET_SAMPLES:
                window = np.pad(
                    window,
                    (0, detector.TARGET_SAMPLES - len(window))
                )

            # Use the RMS preprocessing that we just validated.
            window = rms_normalize(window)

            result = detector.analyze(window)

            margins.append(result["margin"])

        all_window_margins.extend(margins)

        print(
            f"{os.path.basename(path):25s} "
            f"windows={len(margins)} "
            f"margins="
            + ", ".join(f"{m:+.2f}" for m in margins)
        )

    print("\n")
    print("=" * 80)
    print("TEMPORAL AGGREGATION")
    print("=" * 80)

    margins = np.array(all_window_margins)

    print(f"\nTotal AASIST windows: {len(margins)}")
    print(f"Mean margin        : {np.mean(margins):+.4f}")
    print(f"Median margin      : {np.median(margins):+.4f}")
    print(f"Std deviation      : {np.std(margins):.4f}")

    for window_size in WINDOWS:

        if len(margins) < window_size:
            continue

        averaged = []

        for i in range(window_size - 1, len(margins)):
            recent = margins[
                i - window_size + 1:i + 1
            ]

            averaged.append(np.mean(recent))

        averaged = np.array(averaged)

        risks = np.array([
            margin_to_risk(m)
            for m in averaged
        ])

        negative = np.sum(averaged < 0)

        low = np.sum(risks <= 30)
        medium = np.sum(
            (risks > 30) & (risks <= 60)
        )
        high = np.sum(
            (risks > 60) & (risks <= 80)
        )
        critical = np.sum(risks > 80)

        print("\n" + "-" * 80)
        print(f"{window_size}-WINDOW MOVING AVERAGE")

        print(
            f"Evaluated averages : {len(averaged)}"
        )

        print(
            f"Negative averages  : {negative}"
        )

        print(
            f"Mean risk           : {np.mean(risks):.2f}"
        )

        print(
            f"Median risk         : {np.median(risks):.2f}"
        )

        print(
            f"Risk std deviation  : {np.std(risks):.2f}"
        )

        print(
            f"LOW                 : {low}"
        )

        print(
            f"MEDIUM              : {medium}"
        )

        print(
            f"HIGH                : {high}"
        )

        print(
            f"CRITICAL            : {critical}"
        )

    print("\n")
    print("=" * 80)
    print("IMPORTANT")
    print("=" * 80)

    print("""
This experiment measures temporal smoothing behavior on genuine
development recordings.

It does NOT establish spoof detection performance.

The goal is to determine whether averaging recent AASIST margins
reduces unstable one-window false alarms.

The final temporal strategy must also be tested on spoof audio.
""")


if __name__ == "__main__":
    main()
