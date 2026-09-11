from pathlib import Path
import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

import sys
sys.path.append(str(Path(__file__).parent))

from aasist_detector import AASISTDetector


GENUINE_DIR = Path("audio/genuine_dev")
SPOOF_DIR = Path("audio/spoof_dev")

SPEAKER_THRESHOLD = 0.68
AASIST_THRESHOLD = -2.0


def cosine_similarity(a, b):
    return float(
        np.dot(a, b) /
        (np.linalg.norm(a) * np.linalg.norm(b))
    )


def rms_normalize(audio, target_rms=0.1):
    rms = np.sqrt(np.mean(audio ** 2))

    if rms > 1e-8:
        audio = audio * (target_rms / rms)

    return audio


def prepare_audio(path):
    import soundfile as sf

    audio, sr = sf.read(path)

    if sr != 16000:
        raise ValueError(f"{path} has sample rate {sr}")

    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    target = 64600

    if len(audio) < target:
        audio = np.pad(audio, (0, target - len(audio)))

    return audio[:target]


def main():

    genuine_files = sorted(GENUINE_DIR.glob("*.wav"))
    spoof_files = sorted(SPOOF_DIR.glob("*.wav"))

    print("=" * 75)
    print("VOXSHIELD MULTI-SIGNAL FUSION EXPERIMENT")
    print("=" * 75)

    print(f"Genuine samples: {len(genuine_files)}")
    print(f"Spoof samples:   {len(spoof_files)}")

    print("\nLoading AASIST...")
    aasist = AASISTDetector()

    print("\nLoading speaker encoder...")
    speaker = VoiceEncoder()

    print("Speaker encoder initialized.")

    # ------------------------------------------------------------
    # Build genuine speaker profile.
    # ------------------------------------------------------------

    print("\nBuilding speaker profile...")

    genuine_embeddings = []

    for path in genuine_files:
        wav = preprocess_wav(str(path))
        emb = speaker.embed_utterance(wav)
        genuine_embeddings.append(emb)

    genuine_embeddings = np.asarray(genuine_embeddings)

    profile = np.mean(genuine_embeddings, axis=0)
    profile = profile / np.linalg.norm(profile)

    # ------------------------------------------------------------
    # Analyze samples.
    # ------------------------------------------------------------

    def analyze(path):

        audio = prepare_audio(path)

        # AASIST
        audio_rms = rms_normalize(audio)
        aasist_result = aasist.analyze(audio_rms)

        margin = aasist_result["margin"]

        # Speaker consistency
        wav = preprocess_wav(str(path))
        emb = speaker.embed_utterance(wav)

        similarity = cosine_similarity(emb, profile)

        aasist_suspicious = margin < AASIST_THRESHOLD
        speaker_suspicious = similarity < SPEAKER_THRESHOLD

        # Fusion rule:
        # Require both independent signals to agree.
        fused_suspicious = (
            aasist_suspicious and
            speaker_suspicious
        )

        return {
            "margin": margin,
            "similarity": similarity,
            "aasist_suspicious": aasist_suspicious,
            "speaker_suspicious": speaker_suspicious,
            "fused_suspicious": fused_suspicious,
        }

    # ------------------------------------------------------------
    # Genuine
    # ------------------------------------------------------------

    genuine_results = []

    print("\n" + "-" * 75)
    print("GENUINE")
    print("-" * 75)

    for path in genuine_files:

        result = analyze(path)
        genuine_results.append(result)

        print(
            f"{path.name}: "
            f"AASIST={result['margin']:+7.3f} | "
            f"Speaker={result['similarity']:.4f} | "
            f"AASIST_susp={result['aasist_suspicious']} | "
            f"Speaker_susp={result['speaker_suspicious']} | "
            f"FUSED={result['fused_suspicious']}"
        )

    # ------------------------------------------------------------
    # Spoof
    # ------------------------------------------------------------

    spoof_results = []

    print("\n" + "-" * 75)
    print("SPOOF")
    print("-" * 75)

    for path in spoof_files:

        result = analyze(path)
        spoof_results.append(result)

        print(
            f"{path.name}: "
            f"AASIST={result['margin']:+7.3f} | "
            f"Speaker={result['similarity']:.4f} | "
            f"AASIST_susp={result['aasist_suspicious']} | "
            f"Speaker_susp={result['speaker_suspicious']} | "
            f"FUSED={result['fused_suspicious']}"
        )

    # ------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------

    genuine_fused = np.asarray([
        r["fused_suspicious"]
        for r in genuine_results
    ])

    spoof_fused = np.asarray([
        r["fused_suspicious"]
        for r in spoof_results
    ])

    false_positives = np.sum(genuine_fused)
    false_negatives = np.sum(~spoof_fused)

    fpr = false_positives / len(genuine_fused) * 100
    fnr = false_negatives / len(spoof_fused) * 100

    accuracy = (
        (
            np.sum(~genuine_fused) +
            np.sum(spoof_fused)
        )
        /
        (len(genuine_fused) + len(spoof_fused))
        * 100
    )

    print("\n" + "=" * 75)
    print("FUSION RESULTS")
    print("=" * 75)

    print("Rule:")
    print("  AASIST margin < -2")
    print("  AND")
    print("  Speaker similarity < 0.68")
    print()

    print(f"False positives: {false_positives}/{len(genuine_fused)}")
    print(f"False negatives: {false_negatives}/{len(spoof_fused)}")
    print(f"FPR:             {fpr:.1f}%")
    print(f"FNR:             {fnr:.1f}%")
    print(f"Accuracy:        {accuracy:.1f}%")

    print("\nIMPORTANT:")
    print("Development experiment only.")
    print("The threshold has not been production validated.")


if __name__ == "__main__":
    main()
