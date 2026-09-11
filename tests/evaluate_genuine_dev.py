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

    audio = audio * (target_rms / rms)

    return np.clip(audio, -1.0, 1.0)


def classify(margin):
    return "BONA FIDE" if margin >= 0 else "SPOOF"


def main():

    print("=" * 80)
    print("VOXSHIELD - GENUINE DEVELOPMENT SET EVALUATION")
    print("=" * 80)

    detector = AASISTDetector()

    files = sorted(glob.glob(os.path.join(DATA_DIR, "*.wav")))

    if not files:
        print("ERROR: No WAV files found.")
        return

    raw_results = []
    rms_results = []

    print(f"\nFound {len(files)} recordings.\n")

    print("-" * 80)

    for i, path in enumerate(files, 1):

        audio, sr = sf.read(path, dtype="float32")

        if sr != 16000:
            print(f"WARNING: {os.path.basename(path)} has sample rate {sr}")

        audio = np.asarray(audio, dtype=np.float32)

        # First AASIST window
        audio_window = audio[:detector.TARGET_SAMPLES]

        # RAW
        raw = detector.analyze(audio_window)

        # RMS normalized
        normalized_audio = rms_normalize(audio_window, TARGET_RMS)
        rms = detector.analyze(normalized_audio)

        raw_pred = classify(raw["margin"])
        rms_pred = classify(rms["margin"])

        raw_results.append(raw["margin"])
        rms_results.append(rms["margin"])

        print(
            f"{i:02d}. {os.path.basename(path)}"
        )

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

    raw_results = np.array(raw_results)
    rms_results = np.array(rms_results)

    raw_correct = np.sum(raw_results >= 0)
    rms_correct = np.sum(rms_results >= 0)

    print("\n")
    print("=" * 80)
    print("SUMMARY")
    print("=" * 80)

    print(f"\nSamples evaluated : {len(files)}")

    print("\nRAW")
    print(f"  BONA FIDE : {raw_correct}/{len(files)}")
    print(f"  SPOOF     : {len(files) - raw_correct}/{len(files)}")
    print(f"  Mean margin   : {np.mean(raw_results):+.4f}")
    print(f"  Median margin : {np.median(raw_results):+.4f}")
    print(f"  Std deviation : {np.std(raw_results):.4f}")

    print("\nRMS NORMALIZED")
    print(f"  BONA FIDE : {rms_correct}/{len(files)}")
    print(f"  SPOOF     : {len(files) - rms_correct}/{len(files)}")
    print(f"  Mean margin   : {np.mean(rms_results):+.4f}")
    print(f"  Median margin : {np.median(rms_results):+.4f}")
    print(f"  Std deviation : {np.std(rms_results):.4f}")

    print("\n")
    print("=" * 80)
    print("INTERPRETATION")
    print("=" * 80)

    raw_rate = raw_correct / len(files) * 100
    rms_rate = rms_correct / len(files) * 100

    print(f"\nRAW genuine acceptance      : {raw_rate:.1f}%")
    print(f"RMS genuine acceptance      : {rms_rate:.1f}%")

    print("\nNOTE:")
    print("These are development-set results only.")
    print("They must NOT be presented as final model accuracy.")
    print("AASIST margin >= 0 = BONA FIDE.")
    print("AASIST margin < 0  = SPOOF.")
    print("RMS normalization is being evaluated experimentally.")


if __name__ == "__main__":
    main()
