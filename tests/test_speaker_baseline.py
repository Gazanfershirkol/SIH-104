from pathlib import Path
import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

AUDIO_DIR = Path("audio/genuine_dev")


def cosine_similarity(a, b):
    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


def main():
    files = sorted(AUDIO_DIR.glob("*.wav"))

    if not files:
        print("No genuine development recordings found.")
        return

    print("=" * 70)
    print("VOXSHIELD SPEAKER CONSISTENCY BASELINE")
    print("=" * 70)

    print(f"Found {len(files)} genuine recordings")

    print("\nLoading speaker encoder...")
    encoder = VoiceEncoder()
    print("Speaker encoder initialized.")

    embeddings = []

    for path in files:
        print(f"Processing: {path.name}")

        wav = preprocess_wav(str(path))
        embedding = encoder.embed_utterance(wav)

        embeddings.append(embedding)

        print(
            f"  embedding shape={embedding.shape}, "
            f"norm={np.linalg.norm(embedding):.4f}"
        )

    embeddings = np.asarray(embeddings)

    # Use the mean embedding as the speaker profile.
    profile = np.mean(embeddings, axis=0)
    profile = profile / np.linalg.norm(profile)

    similarities = []

    print("\n" + "-" * 70)
    print("Similarity to speaker profile")
    print("-" * 70)

    for path, embedding in zip(files, embeddings):
        similarity = cosine_similarity(embedding, profile)
        similarities.append(similarity)

        print(
            f"{path.name}: "
            f"similarity={similarity:.4f}"
        )

    similarities = np.asarray(similarities)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print(f"Samples:   {len(similarities)}")
    print(f"Min:       {similarities.min():.4f}")
    print(f"Max:       {similarities.max():.4f}")
    print(f"Mean:      {similarities.mean():.4f}")
    print(f"Median:    {np.median(similarities):.4f}")
    print(f"Std:       {similarities.std():.4f}")

    print("\nNo threshold is being selected yet.")
    print("This experiment only establishes the genuine-speaker baseline.")


if __name__ == "__main__":
    main()
