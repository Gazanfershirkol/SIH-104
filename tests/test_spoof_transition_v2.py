import sys
from pathlib import Path
import numpy as np
import soundfile as sf

sys.path.append(str(Path(__file__).parent))

from aasist_detector import AASISTDetector


WINDOW_SAMPLES = 64600
STEP_SAMPLES = 16000
THRESHOLD = -2.0


def risk_from_margin(margin):
    return 100.0 / (1.0 + np.exp(margin))


def phase_for_time(t):
    return "GENUINE" if t < 4.0 else "SPOOF"


def main():
    detector = AASISTDetector()

    files = sorted(Path("audio/spoof_sequences").glob("*.wav"))

    if not files:
        print("No spoof sequence files found.")
        return

    total_attacks = 0
    successful_attacks = 0
    genuine_alerts = 0

    print("\n" + "=" * 75)
    print("VOXSHIELD TRANSITION TEST")
    print("Policy: 2 consecutive suspicious windows")
    print("Suspicious when AASIST margin < -2.0")
    print("=" * 75)

    for path in files:
        audio, sr = sf.read(path)

        if sr != 16000:
            raise ValueError(f"{path} has sample rate {sr}, expected 16000")

        audio = np.asarray(audio, dtype=np.float32)

        suspicious_count = 0
        alert_time = None
        genuine_alert = False

        print(f"\nATTACK: {path.name}")

        start = 0

        while start + WINDOW_SAMPLES <= len(audio):
            chunk = audio[start:start + WINDOW_SAMPLES]

            # RMS normalization used by our current prototype.
            rms = np.sqrt(np.mean(chunk ** 2))

            if rms > 1e-8:
                chunk = chunk * (0.1 / rms)

            result = detector.analyze(chunk)

            margin = result["margin"]
            risk = risk_from_margin(margin)

            suspicious = margin < THRESHOLD

            if suspicious:
                suspicious_count += 1
            else:
                suspicious_count = 0

            alert = suspicious_count >= 2

            t = start / sr
            phase = phase_for_time(t)

            if phase == "GENUINE" and alert:
                genuine_alert = True

            if alert and alert_time is None:
                alert_time = t

            print(
                f"t={t:5.1f}s | "
                f"{phase:7s} | "
                f"margin={margin:7.3f} | "
                f"risk={risk:6.2f}% | "
                f"suspicious={str(suspicious):5s} | "
                f"evidence={suspicious_count} | "
                f"ALERT={alert}"
            )

            start += STEP_SAMPLES

        total_attacks += 1

        if alert_time is not None and alert_time >= 4.0:
            successful_attacks += 1

        if genuine_alert:
            genuine_alerts += 1

        if alert_time is None:
            print("RESULT: NO ALERT")
        elif alert_time < 4.0:
            print(f"RESULT: FALSE ALERT at {alert_time:.1f}s")
        else:
            print(f"RESULT: ATTACK DETECTED at {alert_time:.1f}s")

    print("\n" + "=" * 75)
    print("FINAL RESULTS")
    print("=" * 75)
    print(f"Attack sequences:       {total_attacks}")
    print(f"Detected after attack:  {successful_attacks}/{total_attacks}")
    print(f"False-alert sequences:  {genuine_alerts}/{total_attacks}")

    if total_attacks:
        print(
            f"Detection rate:         "
            f"{successful_attacks / total_attacks * 100:.1f}%"
        )
        print(
            f"False-alert rate:       "
            f"{genuine_alerts / total_attacks * 100:.1f}%"
        )


if __name__ == "__main__":
    main()
