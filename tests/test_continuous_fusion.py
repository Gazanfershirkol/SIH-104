from pathlib import Path
import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav

import sys
sys.path.append(str(Path(__file__).parent))

from aasist_detector import AASISTDetector


GENUINE_DIR = Path("audio/genuine_dev")
SPOOF_DIR = Path("audio/spoof_dev")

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
        audio = np.pad(
            audio,
            (0, target - len(audio))
        )

    return audio[:target]


def main():

    genuine_files = sorted(GENUINE_DIR.glob("*.wav"))
    spoof_files = sorted(SPOOF_DIR.glob("*.wav"))

    print("=" * 75)
    print("VOXSHIELD CONTINUOUS FUSION EXPERIMENT")
    print("=" * 75)

    print(f"Genuine: {len(genuine_files)}")
    print(f"Spoof:   {len(spoof_files)}")

    print("\nLoading AASIST...")
    aasist = AASISTDetector()

    print("\nLoading speaker encoder...")
    speaker = VoiceEncoder()

    print("\nBuilding speaker profile...")

    genuine_embeddings = []

    for path in genuine_files:
        wav = preprocess_wav(str(path))
        emb = speaker.embed_utterance(wav)
        genuine_embeddings.append(emb)

    profile = np.mean(
        np.asarray(genuine_embeddings),
        axis=0
    )

    profile /= np.linalg.norm(profile)

    def analyze(path):

        audio = prepare_audio(path)
        audio = rms_normalize(audio)

        aasist_result = aasist.analyze(audio)
        margin = aasist_result["margin"]

        wav = preprocess_wav(str(path))
        emb = speaker.embed_utterance(wav)

        similarity = cosine_similarity(
            emb,
            profile
        )

        return margin, similarity

    print("\nAnalyzing samples...")

    genuine = []
    spoof = []

    for path in genuine_files:

        margin, similarity = analyze(path)

        genuine.append(
            (margin, similarity)
        )

        print(
            f"G {path.name}: "
            f"AASIST={margin:+7.3f} "
            f"Speaker={similarity:.4f}"
        )

    for path in spoof_files:

        margin, similarity = analyze(path)

        spoof.append(
            (margin, similarity)
        )

        print(
            f"S {path.name}: "
            f"AASIST={margin:+7.3f} "
            f"Speaker={similarity:.4f}"
        )

    genuine = np.asarray(genuine)
    spoof = np.asarray(spoof)

    print("\n" + "=" * 75)
    print("WEIGHTED FUSION SEARCH")
    print("=" * 75)

    best = None

    # Normalize AASIST margin into a suspiciousness score.
    # More negative = more suspicious.
    def aasist_risk(margin):
        return 1.0 / (1.0 + np.exp(margin))

    # Speaker similarity:
    # lower similarity = more suspicious.
    def speaker_risk(similarity):
        return np.clip(
            (0.80 - similarity) / 0.20,
            0.0,
            1.0
        )

    for aasist_weight in np.arange(0.0, 1.01, 0.05):

        speaker_weight = 1.0 - aasist_weight

        genuine_scores = (
            aasist_weight *
            aasist_risk(genuine[:, 0])
            +
            speaker_weight *
            speaker_risk(genuine[:, 1])
        )

        spoof_scores = (
            aasist_weight *
            aasist_risk(spoof[:, 0])
            +
            speaker_weight *
            speaker_risk(spoof[:, 1])
        )

        for threshold in np.arange(0.05, 0.96, 0.01):

            false_positive = np.sum(
                genuine_scores >= threshold
            )

            false_negative = np.sum(
                spoof_scores < threshold
            )

            fpr = (
                false_positive /
                len(genuine_scores)
                * 100
            )

            fnr = (
                false_negative /
                len(spoof_scores)
                * 100
            )

            accuracy = (
                (
                    np.sum(
                        genuine_scores < threshold
                    )
                    +
                    np.sum(
                        spoof_scores >= threshold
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

            # Prefer high accuracy,
            # then low false-positive rate.
            candidate = (
                accuracy,
                -fpr,
                -fnr
            )

            if best is None or candidate > best[0]:

                best = (
                    candidate,
                    aasist_weight,
                    speaker_weight,
                    threshold,
                    fpr,
                    fnr,
                    accuracy
                )

    (
        _,
        aasist_weight,
        speaker_weight,
        threshold,
        fpr,
        fnr,
        accuracy
    ) = best

    print("\nBEST DEVELOPMENT CONFIGURATION")
    print("-" * 75)

    print(
        f"AASIST weight:   {aasist_weight:.2f}"
    )

    print(
        f"Speaker weight:  {speaker_weight:.2f}"
    )

    print(
        f"Risk threshold:  {threshold:.2f}"
    )

    print(
        f"FPR:             {fpr:.1f}%"
    )

    print(
        f"FNR:             {fnr:.1f}%"
    )

    print(
        f"Accuracy:        {accuracy:.1f}%"
    )

    print("\nIMPORTANT:")
    print("This is development-set optimization only.")
    print("Do NOT present it as production accuracy.")
    print("The weights and threshold require independent validation.")


if __name__ == "__main__":
    main()
