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


def get_embedding(encoder, path):
    wav = preprocess_wav(str(path))
    return encoder.embed_utterance(wav)


def main():
    genuine_files = sorted(GENUINE_DIR.glob("*.wav"))
    spoof_files = sorted(SPOOF_DIR.glob("*.wav"))

    print("=" * 70)
    print("VOXSHIELD SPEAKER CONSISTENCY - GENUINE VS SPOOF")
    print("=" * 70)

    print(f"Genuine files: {len(genuine_files)}")
    print(f"Spoof files:   {len(spoof_files)}")

    if not genuine_files:
        print("No genuine files found.")
        return

    if not spoof_files:
        print("No spoof files found.")
        return

    print("\nLoading speaker encoder...")
    encoder = VoiceEncoder()
    print("Speaker encoder initialized.")

    genuine_embeddings = []

    print("\nBuilding genuine speaker profile...")

    for path in genuine_files:
        embedding = get_embedding(encoder, path)
        genuine_embeddings.append(embedding)

    genuine_embeddings = np.asarray(genuine_embeddings)

    profile = np.mean(genuine_embeddings, axis=0)
    profile = profile / np.linalg.norm(profile)

    genuine_scores = []

    print("\n" + "-" * 70)
    print("GENUINE")
    print("-" * 70)

    for path, embedding in zip(genuine_files, genuine_embeddings):
        score = cosine_similarity(embedding, profile)
        genuine_scores.append(score)
        print(f"{path.name}: similarity={score:.4f}")

    spoof_scores = []

    print("\n" + "-" * 70)
    print("SPOOF")
    print("-" * 70)

    for path in spoof_files:
        embedding = get_embedding(encoder, path)
        score = cosine_similarity(embedding, profile)
        spoof_scores.append(score)
        print(f"{path.name}: similarity={score:.4f}")

    genuine_scores = np.asarray(genuine_scores)
    spoof_scores = np.asarray(spoof_scores)

    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    print("\nGENUINE")
    print(f"Count:   {len(genuine_scores)}")
    print(f"Min:     {genuine_scores.min():.4f}")
    print(f"Max:     {genuine_scores.max():.4f}")
    print(f"Mean:    {genuine_scores.mean():.4f}")
    print(f"Median:  {np.median(genuine_scores):.4f}")
    print(f"Std:     {genuine_scores.std():.4f}")

    print("\nSPOOF")
    print(f"Count:   {len(spoof_scores)}")
    print(f"Min:     {spoof_scores.min():.4f}")
    print(f"Max:     {spoof_scores.max():.4f}")
    print(f"Mean:    {spoof_scores.mean():.4f}")
    print(f"Median:  {np.median(spoof_scores):.4f}")
    print(f"Std:     {spoof_scores.std():.4f}")

    print("\nNo threshold selected yet.")
    print("This experiment only measures distribution separation.")


if __name__ == "__main__":
    main()
