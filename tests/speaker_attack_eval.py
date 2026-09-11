from pathlib import Path
import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav


GENUINE_DIR = Path("audio/genuine_dev")
SPOOF_DIR = Path("audio/spoof_dev")

THRESHOLDS = [
    0.60,
    0.62,
    0.64,
    0.66,
    0.68,
    0.70,
    0.72,
    0.74,
    0.76,
    0.78,
    0.80,
    0.82,
    0.84,
    0.86,
    0.88,
    0.90,
]


def cosine_similarity(a, b):
    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


def main():

    genuine_files = sorted(
        GENUINE_DIR.glob("*.wav")
    )

    spoof_files = sorted(
        SPOOF_DIR.glob("*.wav")
    )

    print("=" * 75)
    print("VOXSHIELD SPEAKER IMPERSONATION EVALUATION")
    print("=" * 75)

    print(f"Genuine recordings: {len(genuine_files)}")
    print(f"Spoof recordings:   {len(spoof_files)}")

    print("\nLoading speaker encoder...")

    encoder = VoiceEncoder()

    print("Speaker encoder ready.")

    print("\nBuilding expected-speaker profile...")

    genuine_embeddings = []

    for path in genuine_files:

        wav = preprocess_wav(str(path))
        embedding = encoder.embed_utterance(wav)

        genuine_embeddings.append(embedding)

    genuine_embeddings = np.asarray(
        genuine_embeddings
    )

    profile = np.mean(
        genuine_embeddings,
        axis=0
    )

    profile /= np.linalg.norm(profile)

    print(
        f"Profile built from "
        f"{len(genuine_embeddings)} genuine recordings."
    )

    print("\nCalculating speaker similarities...")

    genuine_scores = []

    for path in genuine_files:

        wav = preprocess_wav(str(path))
        embedding = encoder.embed_utterance(wav)

        similarity = cosine_similarity(
            embedding,
            profile
        )

        genuine_scores.append(similarity)

        print(
            f"G {path.name}: "
            f"{similarity:.4f}"
        )

    spoof_scores = []

    for path in spoof_files:

        wav = preprocess_wav(str(path))
        embedding = encoder.embed_utterance(wav)

        similarity = cosine_similarity(
            embedding,
            profile
        )

        spoof_scores.append(similarity)

        print(
            f"S {path.name}: "
            f"{similarity:.4f}"
        )

    genuine_scores = np.asarray(genuine_scores)
    spoof_scores = np.asarray(spoof_scores)

    print("\n" + "=" * 75)
    print("SCORE DISTRIBUTIONS")
    print("=" * 75)

    print(
        f"Genuine min:     {genuine_scores.min():.4f}"
    )
    print(
        f"Genuine max:     {genuine_scores.max():.4f}"
    )
    print(
        f"Genuine mean:    {genuine_scores.mean():.4f}"
    )
    print(
        f"Genuine median:  {np.median(genuine_scores):.4f}"
    )

    print()

    print(
        f"Spoof min:       {spoof_scores.min():.4f}"
    )
    print(
        f"Spoof max:       {spoof_scores.max():.4f}"
    )
    print(
        f"Spoof mean:      {spoof_scores.mean():.4f}"
    )
    print(
        f"Spoof median:    {np.median(spoof_scores):.4f}"
    )

    print("\n" + "=" * 75)
    print("THRESHOLD ANALYSIS")
    print("=" * 75)

    print(
        f"{'Threshold':<12}"
        f"{'FPR':<10}"
        f"{'FNR':<10}"
        f"{'Accuracy':<10}"
    )

    print("-" * 42)

    best = None

    for threshold in THRESHOLDS:

        # Genuine should be >= threshold.
        # Spoof should be < threshold.

        false_positives = np.sum(
            genuine_scores < threshold
        )

        false_negatives = np.sum(
            spoof_scores >= threshold
        )

        fpr = (
            false_positives /
            len(genuine_scores)
            * 100
        )

        fnr = (
            false_negatives /
            len(spoof_scores)
            * 100
        )

        accuracy = (
            (
                np.sum(
                    genuine_scores >= threshold
                )
                +
                np.sum(
                    spoof_scores < threshold
                )
            )
            /
            (
                len(genuine_scores)
                +
                len(spoof_scores)
            )
            * 100
        )

        print(
            f"{threshold:<12.2f}"
            f"{fpr:<10.1f}"
            f"{fnr:<10.1f}"
            f"{accuracy:<10.1f}"
        )

        candidate = (
            accuracy,
            -fpr,
            -fnr
        )

        if best is None or candidate > best[0]:

            best = (
                candidate,
                threshold,
                fpr,
                fnr,
                accuracy
            )

    print("\n" + "=" * 75)
    print("BEST DEVELOPMENT THRESHOLD")
    print("=" * 75)

    _, threshold, fpr, fnr, accuracy = best

    print(
        f"Threshold: {threshold:.2f}"
    )

    print(
        f"FPR:       {fpr:.1f}%"
    )

    print(
        f"FNR:       {fnr:.1f}%"
    )

    print(
        f"Accuracy:  {accuracy:.1f}%"
    )

    print("\nIMPORTANT:")
    print(
        "This is a development experiment, "
        "not production validation."
    )
    print(
        "The spoof recordings come from ASVspoof "
        "and are not guaranteed to be cloned versions "
        "of the enrolled speaker."
    )


if __name__ == "__main__":
    main()
