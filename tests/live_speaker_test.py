from pathlib import Path
from collections import deque
import queue
import threading
import time

import numpy as np
import sounddevice as sd

from resemblyzer import VoiceEncoder, preprocess_wav


SAMPLE_RATE = 16000
BLOCK_SIZE = 1600
DURATION = 12

PROFILE_DIR = Path("audio/genuine_dev")


def cosine_similarity(a, b):
    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


def main():

    print("=" * 75)
    print("VOXSHIELD LIVE SPEAKER VERIFICATION")
    print("=" * 75)

    print("\nLoading speaker encoder...")

    encoder = VoiceEncoder()

    print("Speaker encoder ready.")

    print("\nBuilding expected-speaker profile...")

    files = sorted(
        PROFILE_DIR.glob("*.wav")
    )

    embeddings = []

    for path in files:

        wav = preprocess_wav(str(path))
        emb = encoder.embed_utterance(wav)
        embeddings.append(emb)

    profile = np.mean(
        np.asarray(embeddings),
        axis=0
    )

    profile /= np.linalg.norm(profile)

    print(
        f"Profile built from {len(files)} recordings."
    )

    audio_queue = queue.Queue()

    def callback(indata, frames, time_info, status):

        if status:
            print("Audio status:", status)

        audio_queue.put(
            indata[:, 0].copy()
        )

    print("\nStarting microphone...")
    print("Speak normally for about 12 seconds.")
    print("Press Ctrl+C to stop early.\n")

    buffer = deque(
        maxlen=SAMPLE_RATE * 4
    )

    start_time = time.time()

    last_analysis = 0

    similarities = []

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=callback,
    )

    try:

        with stream:

            while time.time() - start_time < DURATION:

                try:
                    chunk = audio_queue.get(
                        timeout=0.5
                    )
                except queue.Empty:
                    continue

                buffer.extend(chunk)

                elapsed = (
                    time.time() - start_time
                )

                if (
                    len(buffer) >= SAMPLE_RATE * 3
                    and
                    elapsed - last_analysis >= 1.0
                ):

                    last_analysis = elapsed

                    audio = np.asarray(
                        buffer,
                        dtype=np.float32
                    )

                    wav = preprocess_wav(
                        audio,
                        source_sr=SAMPLE_RATE
                    )

                    embedding = (
                        encoder.embed_utterance(wav)
                    )

                    similarity = cosine_similarity(
                        embedding,
                        profile
                    )

                    similarities.append(
                        similarity
                    )

                    if similarity >= 0.68:
                        status = "LIKELY MATCH"
                    elif similarity >= 0.60:
                        status = "UNCERTAIN"
                    else:
                        status = "LIKELY MISMATCH"

                    print(
                        f"[{elapsed:5.1f}s] "
                        f"Speaker similarity = "
                        f"{similarity:.4f} | "
                        f"{status}"
                    )

    except KeyboardInterrupt:

        print("\nStopped by user.")

    print("\n" + "=" * 75)
    print("LIVE SPEAKER RESULTS")
    print("=" * 75)

    if similarities:

        values = np.asarray(similarities)

        print(
            f"Analyses:       {len(values)}"
        )

        print(
            f"Minimum:        {values.min():.4f}"
        )

        print(
            f"Maximum:        {values.max():.4f}"
        )

        print(
            f"Mean:           {values.mean():.4f}"
        )

        print(
            f"Median:         {np.median(values):.4f}"
        )

        print(
            f"Std deviation:  {values.std():.4f}"
        )

        print(
            f">= 0.68:        "
            f"{np.sum(values >= 0.68)}/{len(values)}"
        )

        print(
            f"< 0.68:         "
            f"{np.sum(values < 0.68)}/{len(values)}"
        )

    else:

        print(
            "No analysis windows were produced."
        )


if __name__ == "__main__":
    main()
