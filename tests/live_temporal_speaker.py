from pathlib import Path
from collections import deque
import queue
import time

import numpy as np
import sounddevice as sd

from resemblyzer import VoiceEncoder, preprocess_wav


SAMPLE_RATE = 16000
BLOCK_SIZE = 1600
DURATION = 15

PROFILE_DIR = Path("audio/genuine_dev")

SPEAKER_THRESHOLD = 0.68

# Number of consecutive suspicious windows required.
REQUIRED_SUSPICIOUS = 3


def cosine_similarity(a, b):
    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


def main():

    print("=" * 75)
    print("VOXSHIELD TEMPORAL SPEAKER VERIFICATION")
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

        embedding = encoder.embed_utterance(wav)

        embeddings.append(embedding)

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

    buffer = deque(
        maxlen=SAMPLE_RATE * 4
    )

    suspicious_history = deque(
        maxlen=REQUIRED_SUSPICIOUS
    )

    similarities = []

    start_time = time.time()
    last_analysis = 0

    print("\nStarting microphone...")
    print(
        "Speak continuously for about "
        f"{DURATION} seconds."
    )
    print(
        f"Decision rule: "
        f"{REQUIRED_SUSPICIOUS} consecutive "
        f"windows below {SPEAKER_THRESHOLD}."
    )
    print()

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

                    suspicious = (
                        similarity <
                        SPEAKER_THRESHOLD
                    )

                    suspicious_history.append(
                        suspicious
                    )

                    consecutive = sum(
                        suspicious_history
                    )

                    if consecutive >= REQUIRED_SUSPICIOUS:

                        status_text = (
                            "PERSISTENT MISMATCH"
                        )

                    elif suspicious:

                        status_text = (
                            "SINGLE MISMATCH"
                        )

                    else:

                        status_text = (
                            "LIKELY MATCH"
                        )

                    print(
                        f"[{elapsed:5.1f}s] "
                        f"Similarity={similarity:.4f} | "
                        f"Suspicious={suspicious} | "
                        f"Consecutive={consecutive}/"
                        f"{REQUIRED_SUSPICIOUS} | "
                        f"{status_text}"
                    )

    except KeyboardInterrupt:

        print("\nStopped by user.")

    print("\n" + "=" * 75)
    print("TEMPORAL RESULTS")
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
            f"Below {SPEAKER_THRESHOLD}: "
            f"{np.sum(values < SPEAKER_THRESHOLD)}/"
            f"{len(values)}"
        )

        print(
            f"Final consecutive "
            f"suspicious windows: "
            f"{sum(suspicious_history)}/"
            f"{REQUIRED_SUSPICIOUS}"
        )

    else:

        print("No analysis windows produced.")

    print("\nIMPORTANT:")
    print(
        "This is a live development experiment."
    )


if __name__ == "__main__":
    main()
