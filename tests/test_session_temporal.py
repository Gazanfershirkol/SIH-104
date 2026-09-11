import os
import glob
import numpy as np
import soundfile as sf
from aasist_detector import AASISTDetector


DATA_DIR = "audio/genuine_dev"
TARGET_RMS = 0.1


def rms_normalize(audio, target_rms=0.1):
    audio = audio.astype(np.float32)

    rms = np.sqrt(np.mean(audio ** 2))

    if rms < 1e-8:
        return audio

    return np.clip(
        audio * (target_rms / rms),
        -1.0,
        1.0
    )


def margin_to_risk(margin):
    # Prototype score mapping only.
    # NOT a calibrated probability.
    return 100.0 / (1.0 + np.exp(margin))


def risk_level(risk):
    if risk <= 30:
        return "LOW"
    elif risk <= 60:
        return "MEDIUM"
    elif risk <= 80:
        return "HIGH"
    return "CRITICAL"


def main():

    print("=" * 80)
    print("VOXSHIELD - PER-SESSION TEMPORAL STABILITY")
    print("=" * 80)

    detector = AASISTDetector()

    files = sorted(
        glob.glob(os.path.join(DATA_DIR, "*.wav"))
    )

    print(f"\nFound {len(files)} genuine recordings.\n")

    session_results = []

    for path in files:

        audio, sr = sf.read(path, dtype="float32")
        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        margins = []

        # Two overlapping windows:
        # 0.0 - 4.04 sec
        # 1.0 - 5.04 sec
        starts = [0, 16000]

        for start in starts:

            window = audio[
                start:start + detector.TARGET_SAMPLES
            ]

            if len(window) < detector.TARGET_SAMPLES:
                window = np.pad(
                    window,
                    (0, detector.TARGET_SAMPLES - len(window))
                )

            window = rms_normalize(window)

            result = detector.analyze(window)

            margins.append(result["margin"])

        margins = np.array(margins)

        # Different aggregation strategies
        instant_risks = [
            margin_to_risk(m)
            for m in margins
        ]

        mean_margin = np.mean(margins)
        mean_risk = margin_to_risk(mean_margin)

        worst_margin = np.min(margins)
        worst_risk = margin_to_risk(worst_margin)

        best_margin = np.max(margins)
        best_risk = margin_to_risk(best_margin)

        session_results.append({
            "name": os.path.basename(path),
            "margins": margins,
            "mean_margin": mean_margin,
            "mean_risk": mean_risk,
            "worst_risk": worst_risk,
        })

        print(
            f"{os.path.basename(path):25s}"
        )

        print(
            f"  Window 1 : {margins[0]:+7.3f} "
            f"risk={instant_risks[0]:6.2f}% "
            f"{risk_level(instant_risks[0])}"
        )

        print(
            f"  Window 2 : {margins[1]:+7.3f} "
            f"risk={instant_risks[1]:6.2f}% "
            f"{risk_level(instant_risks[1])}"
        )

        print(
            f"  Mean     : {mean_margin:+7.3f} "
            f"risk={mean_risk:6.2f}% "
            f"{risk_level(mean_risk)}"
        )

        print(
            f"  Worst    : {worst_margin:+7.3f} "
            f"risk={worst_risk:6.2f}% "
            f"{risk_level(worst_risk)}"
        )

        print("-" * 80)

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------

    mean_risks = np.array([
        x["mean_risk"]
        for x in session_results
    ])

    worst_risks = np.array([
        x["worst_risk"]
        for x in session_results
    ])

    print("\n")
    print("=" * 80)
    print("SESSION-LEVEL SUMMARY")
    print("=" * 80)

    print(f"\nSessions evaluated : {len(session_results)}")

    print("\nMEAN-MARGIN STRATEGY")
    print(
        f"  Mean risk       : {np.mean(mean_risks):.2f}%"
    )
    print(
        f"  Median risk     : {np.median(mean_risks):.2f}%"
    )
    print(
        f"  Std deviation   : {np.std(mean_risks):.2f}"
    )

    print(
        f"  LOW             : "
        f"{np.sum(mean_risks <= 30)}"
    )

    print(
        f"  MEDIUM          : "
        f"{np.sum((mean_risks > 30) & (mean_risks <= 60))}"
    )

    print(
        f"  HIGH            : "
        f"{np.sum((mean_risks > 60) & (mean_risks <= 80))}"
    )

    print(
        f"  CRITICAL        : "
        f"{np.sum(mean_risks > 80)}"
    )

    print("\nWORST-WINDOW STRATEGY")

    print(
        f"  Mean risk       : {np.mean(worst_risks):.2f}%"
    )

    print(
        f"  Median risk     : {np.median(worst_risks):.2f}%"
    )

    print(
        f"  Std deviation   : {np.std(worst_risks):.2f}"
    )

    print(
        f"  LOW             : "
        f"{np.sum(worst_risks <= 30)}"
    )

    print(
        f"  MEDIUM          : "
        f"{np.sum((worst_risks > 30) & (worst_risks <= 60))}"
    )

    print(
        f"  HIGH            : "
        f"{np.sum((worst_risks > 60) & (worst_risks <= 80))}"
    )

    print(
        f"  CRITICAL        : "
        f"{np.sum(worst_risks > 80)}"
    )

    print("\n")
    print("=" * 80)
    print("IMPORTANT")
    print("=" * 80)

    print("""
Each recording is treated as an independent session.

No temporal average crosses from one recording into another.

Mean-margin aggregation is a candidate for stable risk scoring.

Worst-window aggregation is intentionally shown as a comparison,
but it is expected to be more sensitive to false positives.

These results are development observations, not final accuracy.
""")


if __name__ == "__main__":
    main()
