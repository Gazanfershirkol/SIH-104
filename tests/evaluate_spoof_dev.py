import os
import glob
import numpy as np
import soundfile as sf
from aasist_detector import AASISTDetector

SPOOF_DIR = "audio/spoof"
TARGET_RMS = 0.1


def rms_normalize(audio, target_rms=0.1):
    audio = audio.astype(np.float32)
    rms = np.sqrt(np.mean(audio ** 2))

    if rms < 1e-8:
        return audio

    normalized = audio * (target_rms / rms)
    return np.clip(normalized, -1.0, 1.0)


def classify(margin):
    return "BONA FIDE" if margin >= 0 else "SPOOF"


def main():
    print("=" * 80)
    print("VOXSHIELD - SPOOF DEVELOPMENT EVALUATION")
    print("=" * 80)

    detector = AASISTDetector()

    files = sorted(glob.glob(os.path.join(SPOOF_DIR, "*.flac")))

    if not files:
        files = sorted(glob.glob(os.path.join(SPOOF_DIR, "*.wav")))

    if not files:
        print("ERROR: No spoof audio files found.")
        return

    # Use up to 20 spoof samples.
    files = files[:20]

    raw_margins = []
    rms_margins = []

    raw_correct = 0
    rms_correct = 0

    print(f"\nFound {len(files)} spoof recordings.\n")

    for i, path in enumerate(files, 1):

        audio, sr = sf.read(path, dtype="float32")

        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        if sr != 16000:
            print(f"WARNING: {os.path.basename(path)} has sample rate {sr}")

        if len(audio) < detector.TARGET_SAMPLES:
            audio_window = np.pad(
                audio,
                (0, detector.TARGET_SAMPLES - len(audio))
            )
        else:
            audio_window = audio[:detector.TARGET_SAMPLES]

        # RAW
        raw = detector.analyze(audio_window)

        # RMS
        normalized = rms_normalize(audio_window)
        rms = detector.analyze(normalized)

        raw_margins.append(raw["margin"])
        rms_margins.append(rms["margin"])

        raw_pred = classify(raw["margin"])
        rms_pred = classify(rms["margin"])

        if raw_pred == "SPOOF":
            raw_correct += 1

        if rms_pred == "SPOOF":
            rms_correct += 1

        print(f"{i:02d}. {os.path.basename(path)}")
        print(
            f"    RAW : margin {raw['margin']:+8.4f} -> {raw_pred}"
        )
        print(
            f"    RMS : margin {rms['margin']:+8.4f} -> {rms_pred}"
        )
        print(
            f"    Change: {rms['margin'] - raw['margin']:+8.4f}"
        )
        print("-" * 80)

    raw_margins = np.array(raw_margins)
    rms_margins = np.array(rms_margins)

    n = len(files)

    print("\n")
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print(f"\nSpoof samples evaluated : {n}")

    print("\nRAW")
    print(f"  Correct SPOOF : {raw_correct}/{n}")
    print(f"  Missed spoof  : {n - raw_correct}/{n}")
    print(f"  Detection rate: {raw_correct / n * 100:.1f}%")
    print(f"  Mean margin   : {np.mean(raw_margins):+.4f}")
    print(f"  Median margin : {np.median(raw_margins):+.4f}")
    print(f"  Std deviation : {np.std(raw_margins):.4f}")

    print("\nRMS NORMALIZED")
    print(f"  Correct SPOOF : {rms_correct}/{n}")
    print(f"  Missed spoof  : {n - rms_correct}/{n}")
    print(f"  Detection rate: {rms_correct / n * 100:.1f}%")
    print(f"  Mean margin   : {np.mean(rms_margins):+.4f}")
    print(f"  Median margin : {np.median(rms_margins):+.4f}")
    print(f"  Std deviation : {np.std(rms_margins):.4f}")

    print("\n")
    print("=" * 80)
    print("DECISION GUIDE")
    print("=" * 80)

    print("""
If RMS improves genuine acceptance AND does not materially reduce
spoof detection, we can keep RMS in the preprocessing pipeline.

If RMS improves genuine acceptance but causes many spoof samples
to become BONA FIDE, we will reject RMS.

These are development experiments, NOT final model accuracy.
AASIST margin >= 0 = BONA FIDE.
AASIST margin < 0  = SPOOF.
""")


if __name__ == "__main__":
    main()
