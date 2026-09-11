import os
import glob
from collections import deque

import numpy as np
import soundfile as sf

from aasist_detector import AASISTDetector


DATA_DIR = "audio/spoof_sequences"

SAMPLE_RATE = 16000
STEP_SAMPLES = 16000       # 1 second
TARGET_RMS = 0.1

# Security policy under test:
# Alert when 2 of the latest 3 windows are suspicious.
HISTORY_SIZE = 3
SUSPICIOUS_RISK = 60.0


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

    # Prototype risk mapping only.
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
    print("VOXSHIELD - SPOOF ATTACK TRANSITION TEST")
    print("=" * 80)

    detector = AASISTDetector()

    files = sorted(
        glob.glob(
            os.path.join(
                DATA_DIR,
                "*.wav"
            )
        )
    )

    if not files:

        print(
            "\nERROR: No spoof attack sequences found."
        )

        return

    print(
        f"\nFound {len(files)} attack sequences."
    )

    print(
        "\nExpected structure:"
        "\n  0-4 sec  : genuine"
        "\n  4-10 sec : spoof"
    )

    print(
        "\nPolicy:"
        "\n  Suspicious = risk > 60"
        "\n  Alert      = 2 suspicious windows within latest 3"
    )

    print("\n")

    total_false_alerts_before_attack = 0
    total_detected = 0
    detection_times = []

    for file_index, path in enumerate(files, 1):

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
                f"WARNING: {os.path.basename(path)} "
                f"has sample rate {sr}"
            )

        print("=" * 80)

        print(
            f"ATTACK {file_index}: "
            f"{os.path.basename(path)}"
        )

        print("=" * 80)

        history = deque(
            maxlen=HISTORY_SIZE
        )

        alerted = False
        first_alert_time = None

        # Start a new analysis every second.
        starts = range(
            0,
            len(audio) - detector.TARGET_SAMPLES + 1,
            STEP_SAMPLES
        )

        for start in starts:

            window = audio[
                start:start + detector.TARGET_SAMPLES
            ]

            window = rms_normalize(
                window,
                TARGET_RMS
            )

            result = detector.analyze(
                window
            )

            margin = result["margin"]

            risk = margin_to_risk(
                margin
            )

            level = risk_level(
                risk
            )

            suspicious = risk > SUSPICIOUS_RISK

            history.append(
                suspicious
            )

            suspicious_count = sum(history)

            policy_alert = (
                len(history) >= 2
                and suspicious_count >= 2
            )

            window_time = (
                start / SAMPLE_RATE
            )

            phase = (
                "GENUINE"
                if window_time < 4.0
                else "SPOOF"
            )

            if (
                phase == "GENUINE"
                and policy_alert
            ):

                total_false_alerts_before_attack += 1

            if (
                policy_alert
                and not alerted
            ):

                alerted = True

                first_alert_time = window_time

                if phase == "SPOOF":

                    detection_times.append(
                        window_time - 4.0
                    )

                    total_detected += 1

            print(
                f"{window_time:5.1f}s "
                f"{phase:7s} "
                f"margin={margin:+7.3f} "
                f"risk={risk:6.2f} "
                f"{level:8s} "
                f"evidence={suspicious_count}/{len(history)} "
                f"{'ALERT' if policy_alert else ''}"
            )

        if alerted:

            print(
                f"\nRESULT: ALERT"
            )

            print(
                f"First alert at: "
                f"{first_alert_time:.1f}s"
            )

            if first_alert_time >= 4.0:

                print(
                    f"Detection latency after spoof start: "
                    f"{first_alert_time - 4.0:.1f}s"
                )

        else:

            print(
                "\nRESULT: NO ALERT"
            )

        print()

    print("=" * 80)
    print("FINAL SUMMARY")
    print("=" * 80)

    print(
        f"\nAttack sequences evaluated : "
        f"{len(files)}"
    )

    print(
        f"Spoof attacks detected     : "
        f"{total_detected}/{len(files)}"
    )

    print(
        f"False alerts before attack : "
        f"{total_false_alerts_before_attack}"
    )

    if detection_times:

        print(
            f"\nDetection latency:"
        )

        print(
            f"  Mean   : "
            f"{np.mean(detection_times):.2f}s"
        )

        print(
            f"  Median : "
            f"{np.median(detection_times):.2f}s"
        )

        print(
            f"  Min    : "
            f"{np.min(detection_times):.2f}s"
        )

        print(
            f"  Max    : "
            f"{np.max(detection_times):.2f}s"
        )

    print("\n")
    print("=" * 80)
    print("IMPORTANT")
    print("=" * 80)

    print("""
This is a controlled transition experiment.

The spoof section comes from ASVspoof2019 LA and is
concatenated after genuine microphone speech.

This does NOT represent real telephone-call accuracy.

The purpose is to measure:

1. Whether the genuine portion triggers an alert.
2. Whether the spoof transition is detected.
3. How quickly persistent evidence triggers the policy.

Risk values are prototype score mappings, not calibrated
probabilities.
""")


if __name__ == "__main__":
    main()
