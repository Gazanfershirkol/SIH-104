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
    # Prototype mapping only. NOT calibrated probability.
    return 100.0 / (1.0 + np.exp(margin))


def risk_level(risk):
    if risk <= 30:
        return "LOW"
    elif risk <= 60:
        return "MEDIUM"
    elif risk <= 80:
        return "HIGH"
    return "CRITICAL"


def policy_instant(risks):
    """
    Immediate decision from the current window.
    """
    return [
        risk_level(risk)
        for risk in risks
    ]


def policy_two_consecutive(risks):
    """
    Escalate to suspicious only after two consecutive
    suspicious windows.

    Suspicious = risk > 60.
    """
    states = []
    suspicious_count = 0

    for risk in risks:

        if risk > 60:
            suspicious_count += 1
        else:
            suspicious_count = 0

        if suspicious_count >= 2:
            states.append("ALERT")
        else:
            states.append("NORMAL")

    return states


def policy_two_of_three(risks):
    """
    Alert when at least 2 of the most recent 3 windows
    are suspicious.

    Suspicious = risk > 60.
    """
    states = []

    for i in range(len(risks)):

        start = max(0, i - 2)
        recent = risks[start:i + 1]

        suspicious = sum(
            risk > 60
            for risk in recent
        )

        if suspicious >= 2:
            states.append("ALERT")
        else:
            states.append("NORMAL")

    return states


def main():

    print("=" * 80)
    print("VOXSHIELD - STATEFUL ALERT POLICY EXPERIMENT")
    print("=" * 80)

    detector = AASISTDetector()

    files = sorted(
        glob.glob(os.path.join(DATA_DIR, "*.wav"))
    )

    print(f"\nFound {len(files)} genuine recordings.\n")

    total_windows = 0

    instant_alert_windows = 0
    two_consecutive_alert_windows = 0
    two_of_three_alert_windows = 0

    instant_bad_sessions = 0
    two_consecutive_bad_sessions = 0
    two_of_three_bad_sessions = 0

    for path in files:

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

        margins = []

        # Two independent overlapping windows
        for start in [0, 16000]:

            window = audio[
                start:start + detector.TARGET_SAMPLES
            ]

            if len(window) < detector.TARGET_SAMPLES:
                window = np.pad(
                    window,
                    (
                        0,
                        detector.TARGET_SAMPLES - len(window)
                    )
                )

            window = rms_normalize(window)

            result = detector.analyze(window)

            margins.append(
                result["margin"]
            )

        risks = [
            margin_to_risk(m)
            for m in margins
        ]

        instant = policy_instant(risks)
        consecutive = policy_two_consecutive(risks)
        two_of_three = policy_two_of_three(risks)

        total_windows += len(risks)

        instant_alert_windows += sum(
            level in ["HIGH", "CRITICAL"]
            for level in instant
        )

        two_consecutive_alert_windows += sum(
            state == "ALERT"
            for state in consecutive
        )

        two_of_three_alert_windows += sum(
            state == "ALERT"
            for state in two_of_three
        )

        if any(
            level in ["HIGH", "CRITICAL"]
            for level in instant
        ):
            instant_bad_sessions += 1

        if any(
            state == "ALERT"
            for state in consecutive
        ):
            two_consecutive_bad_sessions += 1

        if any(
            state == "ALERT"
            for state in two_of_three
        ):
            two_of_three_bad_sessions += 1

        print(
            f"{os.path.basename(path):25s}"
        )

        print(
            "  Risk windows : "
            + ", ".join(
                f"{r:.1f}"
                for r in risks
            )
        )

        print(
            "  Instant      : "
            + " -> ".join(instant)
        )

        print(
            "  2 consecutive: "
            + " -> ".join(consecutive)
        )

        print(
            "  2 of 3       : "
            + " -> ".join(two_of_three)
        )

        print("-" * 80)

    print("\n")
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print(
        f"\nTotal windows evaluated : {total_windows}"
    )

    print("\nINSTANT POLICY")
    print(
        f"  Alert windows  : "
        f"{instant_alert_windows}/{total_windows}"
    )
    print(
        f"  Alert sessions  : "
        f"{instant_bad_sessions}/{len(files)}"
    )

    print("\n2 CONSECUTIVE POLICY")
    print(
        f"  Alert windows  : "
        f"{two_consecutive_alert_windows}/{total_windows}"
    )
    print(
        f"  Alert sessions  : "
        f"{two_consecutive_bad_sessions}/{len(files)}"
    )

    print("\n2 OF 3 POLICY")
    print(
        f"  Alert windows  : "
        f"{two_of_three_alert_windows}/{total_windows}"
    )
    print(
        f"  Alert sessions  : "
        f"{two_of_three_bad_sessions}/{len(files)}"
    )

    print("\n")
    print("=" * 80)
    print("IMPORTANT")
    print("=" * 80)

    print("""
This experiment uses genuine development recordings only.

The purpose is to measure how often each alert policy
would generate a false alert on genuine speech.

It does NOT measure spoof detection.

The 2-consecutive and 2-of-3 policies are candidate
stateful policies for the VoxShield real-time risk engine.

They must also be tested against spoof sequences before
choosing the final policy.
""")


if __name__ == "__main__":
    main()
