from pathlib import Path
import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav


GENUINE_DIR = Path("audio/genuine_dev")
SPOOF_DIR = Path("audio/spoof_dev")


def cosine_similarity(a, b):
    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


def embedding(encoder, path):
    wav = preprocess_wav(str(path))
    return encoder.embed_utterance(wav)


def main():
    genuine_files = sorted(GENUINE_DIR.glob("*.wav"))
    spoof_files = sorted(SPOOF_DIR.glob("*.wav"))

    print("=" * 75)
    print("VOXSHIELD SPEAKER THRESHOLD CALIBRATION")
    print("=" * 75)

    encoder = VoiceEncoder()

    print("Building genuine speaker profile...")

    genuine_embeddings = np.asarray([
        embedding(encoder, p)
        for p in genuine_files
    ])

    profile = np.mean(genuine_embeddings, axis=0)
    profile = profile / np.linalg.norm(profile)

    genuine_scores = np.asarray([
        cosine_similarity(e, profile)
        for e in genuine_embeddings
    ])

    spoof_scores = np.asarray([
        cosine_similarity(embedding(encoder, p), profile)
        for p in spoof_files
    ])

    print(f"Genuine samples: {len(genuine_scores)}")
    print(f"Spoof samples:   {len(spoof_scores)}")

    print("\n" + "-" * 75)
    print("THRESHOLD RESULTS")
    print("-" * 75)

    print(
        f"{'Threshold':>10} "
        f"{'FPR':>10} "
        f"{'FNR':>10} "
        f"{'Accuracy':>10} "
        f"{'Genuine OK':>12} "
        f"{'Spoof OK':>10}"
    )

    best = None

    for threshold in np.arange(0.50, 0.91, 0.01):
        genuine_ok = genuine_scores >= threshold
        spoof_ok = spoof_scores < threshold

        false_positives = np.sum(~genuine_ok)
        false_negatives = np.sum(~spoof_ok)

        total = len(genuine_scores) + len(spoof_scores)

        fpr = false_positives / len(genuine_scores) * 100
        fnr = false_negatives / len(spoof_scores) * 100
        accuracy = (
            (np.sum(genuine_ok) + np.sum(spoof_ok))
            / total
            * 100
        )

        print(
            f"{threshold:10.2f} "
            f"{fpr:9.1f}% "
            f"{fnr:9.1f}% "
            f"{accuracy:9.1f}% "
            f"{np.sum(genuine_ok):12d} "
            f"{np.sum(spoof_ok):10d}"
        )

        if best is None or accuracy > best["accuracy"]:
            best = {
                "threshold": threshold,
                "fpr": fpr,
                "fnr": fnr,
                "accuracy": accuracy,
            }

    print("\n" + "=" * 75)
    print("BEST DEVELOPMENT RESULT")
    print("=" * 75)

    print(f"Threshold: {best['threshold']:.2f}")
    print(f"FPR:       {best['fpr']:.1f}%")
    print(f"FNR:       {best['fnr']:.1f}%")
    print(f"Accuracy:  {best['accuracy']:.1f}%")

    print("\nIMPORTANT:")
    print("This is development-set calibration only.")
    print("Do not treat the selected threshold as production validated.")


if __name__ == "__main__":
    main()
