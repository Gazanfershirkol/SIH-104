from pathlib import Path
from collections import deque
import queue
import time

import numpy as np
import sounddevice as sd
import soundfile as sf
from resemblyzer import VoiceEncoder, preprocess_wav

import sys
sys.path.append(str(Path(__file__).parent))
from aasist_detector import AASISTDetector


SAMPLE_RATE = 16000
BLOCK_SIZE = 1600
WINDOW_SECONDS = 4
ANALYSIS_INTERVAL = 1.0

PROFILE_DIR = Path("audio/genuine_dev")
SPOOF_FILE = Path("audio/spoof_dev/spoof_dev_01.wav")

SPEAKER_THRESHOLD = 0.68
AASIST_THRESHOLD = -2.0


def cosine_similarity(a, b):
    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


def rms_normalize(audio, target_rms=0.1):
    audio = np.asarray(audio, dtype=np.float32)

    rms = np.sqrt(np.mean(audio ** 2))

    if rms > 1e-8:
        audio = audio * (target_rms / rms)

    return audio


def calculate_risk(aasist_margin, speaker_similarity):

    # AASIST:
    # lower margin = more spoof-like
    aasist_risk = (
        1.0 /
        (1.0 + np.exp(aasist_margin))
    )

    # Speaker:
    # lower similarity = more suspicious
    speaker_risk = np.clip(
        (0.80 - speaker_similarity) / 0.20,
        0.0,
        1.0
    )

    # Prototype fusion.
    # Speaker identity is currently the more stable live signal.
    risk = (
        0.40 * aasist_risk +
        0.60 * speaker_risk
    )

    return float(risk * 100.0)


def risk_level(risk):

    if risk <= 30:
        return "LOW"

    if risk <= 60:
        return "MEDIUM"

    if risk <= 80:
        return "HIGH"

    return "CRITICAL"


def analyze_stream(duration, mode, aasist, encoder, profile):

    audio_queue = queue.Queue()

    def callback(indata, frames, time_info, status):

        if status:
            print("Audio status:", status)

        audio_queue.put(
            indata[:, 0].copy()
        )

    buffer = deque(
        maxlen=SAMPLE_RATE * WINDOW_SECONDS
    )

    start = time.time()
    last_analysis = 0

    results = []

    print("\n" + "=" * 75)
    print(f"LIVE TEST: {mode}")
    print("=" * 75)

    print(
        f"Duration: {duration}s"
    )

    stream = sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=1,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=callback,
    )

    try:

        with stream:

            while time.time() - start < duration:

                try:
                    chunk = audio_queue.get(
                        timeout=0.5
                    )
                except queue.Empty:
                    continue

                buffer.extend(chunk)

                elapsed = (
                    time.time() - start
                )

                if (
                    len(buffer)
                    >= SAMPLE_RATE * WINDOW_SECONDS
                    and
                    elapsed - last_analysis
                    >= ANALYSIS_INTERVAL
                ):

                    last_analysis = elapsed

                    audio = np.asarray(
                        buffer,
                        dtype=np.float32
                    )

                    audio = rms_normalize(audio)

                    # AASIST
                    aasist_result = aasist.analyze(
                        audio
                    )

                    margin = (
                        aasist_result["margin"]
                    )

                    # Speaker
                    wav = preprocess_wav(
                        audio,
                        source_sr=SAMPLE_RATE
                    )

                    embedding = (
                        encoder.embed_utterance(wav)
                    )

                    similarity = (
                        cosine_similarity(
                            embedding,
                            profile
                        )
                    )

                    risk = calculate_risk(
                        margin,
                        similarity
                    )

                    level = risk_level(risk)

                    results.append({
                        "time": elapsed,
                        "margin": margin,
                        "similarity": similarity,
                        "risk": risk,
                        "level": level,
                    })

                    print(
                        f"[{elapsed:5.1f}s] "
                        f"AASIST={margin:+7.3f} | "
                        f"Speaker={similarity:.4f} | "
                        f"Risk={risk:6.2f} | "
                        f"{level}"
                    )

    except KeyboardInterrupt:

        print("\nStopped.")

    return results


def summarize(results):

    print("\n" + "-" * 75)
    print("SUMMARY")
    print("-" * 75)

    if not results:
        print("No analysis windows.")
        return

    risks = np.asarray(
        [r["risk"] for r in results]
    )

    similarities = np.asarray(
        [r["similarity"] for r in results]
    )

    margins = np.asarray(
        [r["margin"] for r in results]
    )

    print(
        f"Windows:          {len(results)}"
    )

    print(
        f"Risk mean:         {risks.mean():.2f}"
    )

    print(
        f"Risk maximum:      {risks.max():.2f}"
    )

    print(
        f"Speaker mean:      {similarities.mean():.4f}"
    )

    print(
        f"Speaker minimum:   {similarities.min():.4f}"
    )

    print(
        f"AASIST mean:       {margins.mean():+.3f}"
    )

    print(
        f"AASIST minimum:    {margins.min():+.3f}"
    )

    print(
        "Risk >= 60:        "
        f"{np.sum(risks >= 60)}/{len(risks)}"
    )

    print(
        "Risk >= 80:        "
        f"{np.sum(risks >= 80)}/{len(risks)}"
    )


def main():

    print("=" * 75)
    print("VOXSHIELD END-TO-END LIVE ATTACK TEST")
    print("=" * 75)

    print("\nLoading AASIST...")

    aasist = AASISTDetector()

    print("\nLoading speaker encoder...")

    encoder = VoiceEncoder()

    print("\nBuilding speaker profile...")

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
        f"Profile ready from {len(files)} recordings."
    )

    print("\nAvailable tests:")

    print("1 = Genuine microphone")
    print("2 = Spoof WAV playback")

    choice = input(
        "\nChoose test (1/2): "
    ).strip()

    if choice == "1":

        print(
            "\nSpeak continuously for 12 seconds."
        )

        results = analyze_stream(
            12,
            "GENUINE MICROPHONE",
            aasist,
            encoder,
            profile,
        )

        summarize(results)

    elif choice == "2":

        print(
            f"\nSpoof file: {SPOOF_FILE}"
        )

        if not SPOOF_FILE.exists():

            print(
                "ERROR: Spoof file does not exist."
            )

            return

        audio, sr = sf.read(
            SPOOF_FILE,
            dtype="float32"
        )

        if audio.ndim > 1:
            audio = np.mean(
                audio,
                axis=1
            )

        if sr != SAMPLE_RATE:

            print(
                f"ERROR: Expected 16000 Hz, got {sr}"
            )

            return

        print(
            "\nIMPORTANT:"
        )

        print(
            "Set Windows playback so the spoof "
            "audio reaches the selected input."
        )

        print(
            "Then press ENTER and play the spoof."
        )

        input(
            "\nPress ENTER to start..."
        )

        results = analyze_stream(
            12,
            "SPOOF PLAYBACK",
            aasist,
            encoder,
            profile,
        )

        summarize(results)

    else:

        print("Invalid choice.")


if __name__ == "__main__":
    main()
