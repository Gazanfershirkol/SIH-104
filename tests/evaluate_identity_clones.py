import math
from pathlib import Path

import numpy as np
import soundfile as sf

from aasist_detector import AASISTDetector
from audio_preprocessor import AudioPreprocessor
from speaker_verifier import SpeakerVerifier
from vad import VoiceActivityDetector


# ============================================================
# CONFIGURATION
# ============================================================

SAMPLE_RATE = 16000

WINDOW_SECONDS = 4.04
WINDOW_SAMPLES = int(
    SAMPLE_RATE * WINDOW_SECONDS
)

SPEAKER_THRESHOLD = 0.68

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CLONE_DIR = (
    PROJECT_ROOT
    / "audio"
    / "identity_clone_eval"
)


# ============================================================
# AASIST SCORE
# ============================================================

def sigmoid_spoof_risk(margin):
    """
    Convert AASIST margin into a prototype
    spoof-risk score from 0-100.

    This is NOT a calibrated probability.
    """

    return (
        1.0
        / (1.0 + math.exp(margin))
    ) * 100.0


# ============================================================
# STATISTICS
# ============================================================

def statistics(values):

    values = np.asarray(
        values,
        dtype=np.float64
    )

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


# ============================================================
# ANALYZE ONE CLONE
# ============================================================

def analyze_clone(
    audio_path,
    aasist,
    speaker,
    preprocessor,
    vad,
):

    audio, sample_rate = sf.read(
        audio_path
    )

    if audio.ndim > 1:
        audio = np.mean(
            audio,
            axis=1
        )

    audio = audio.astype(
        np.float32
    )

    # --------------------------------------------------------
    # RESAMPLE
    # --------------------------------------------------------

    if sample_rate != SAMPLE_RATE:

        import librosa

        audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE,
        ).astype(np.float32)

    # --------------------------------------------------------
    # WINDOWS
    # --------------------------------------------------------

    total_windows = max(
        1,
        int(
            np.ceil(
                len(audio)
                / WINDOW_SAMPLES
            )
        )
    )

    results = []

    for index in range(total_windows):

        start = (
            index
            * WINDOW_SAMPLES
        )

        end = (
            start
            + WINDOW_SAMPLES
        )

        window = audio[start:end]

        # Ignore very short final windows.
        if len(window) < SAMPLE_RATE * 2:
            continue

        # Pad final window.
        if len(window) < WINDOW_SAMPLES:

            window = np.pad(
                window,
                (
                    0,
                    WINDOW_SAMPLES
                    - len(window)
                )
            )

        # ----------------------------------------------------
        # PREPROCESS
        # ----------------------------------------------------

        processed = (
            preprocessor.process(
                window
            )
        )

        processed_audio = (
            processed["audio"]
        )

        # ----------------------------------------------------
        # VAD
        # ----------------------------------------------------

        vad_result = vad.analyze(
            processed_audio
        )

        if not vad_result[
            "speech_active"
        ]:
            continue

        # ----------------------------------------------------
        # AASIST
        # ----------------------------------------------------

        aasist_result = (
            aasist.analyze(
                processed_audio
            )
        )

        margin = float(
            aasist_result["margin"]
        )

        spoof_risk = (
            sigmoid_spoof_risk(
                margin
            )
        )

        # ----------------------------------------------------
        # SPEAKER
        # ----------------------------------------------------

        speaker_result = (
            speaker.analyze_audio(
                processed_audio
            )
        )

        similarity = float(
            speaker_result[
                "similarity"
            ]
        )

        speaker_match = (
            similarity
            >= SPEAKER_THRESHOLD
        )

        results.append(
            {
                "window": index + 1,
                "spoof_risk": spoof_risk,
                "margin": margin,
                "similarity": similarity,
                "speaker_match": speaker_match,
                "speech_ratio": vad_result[
                    "speech_ratio"
                ],
            }
        )

    return results


# ============================================================
# MAIN
# ============================================================

def main():

    print()
    print("=" * 78)
    print(
        "VOXSHIELD — IDENTITY-PRESERVING "
        "CLONE EVALUATION"
    )
    print("=" * 78)

    files = sorted(
        CLONE_DIR.glob(
            "identity_clone_*.wav"
        )
    )

    if not files:

        print()
        print(
            "ERROR: No identity clone files found."
        )

        return

    print()
    print(
        f"Found {len(files)} identity-clone samples."
    )

    # --------------------------------------------------------
    # LOAD MODELS
    # --------------------------------------------------------

    print()
    print("Loading AASIST...")

    aasist = AASISTDetector()

    print()
    print("Loading speaker verifier...")

    speaker = SpeakerVerifier(
        threshold=SPEAKER_THRESHOLD,
        device="cuda",
    )

    preprocessor = AudioPreprocessor(
        sample_rate=SAMPLE_RATE
    )

    vad = VoiceActivityDetector(
        sample_rate=SAMPLE_RATE,
        aggressiveness=2,
        frame_duration_ms=30,
        speech_ratio_threshold=0.35,
    )

    # --------------------------------------------------------
    # EVALUATE
    # --------------------------------------------------------

    all_results = []

    for index, path in enumerate(
        files,
        start=1
    ):

        print()
        print("-" * 78)

        print(
            f"CLONE {index}/{len(files)}"
        )

        print(
            f"File: {path.name}"
        )

        results = analyze_clone(
            path,
            aasist,
            speaker,
            preprocessor,
            vad,
        )

        if not results:

            print(
                "No valid speech windows."
            )

            continue

        spoof_risks = [
            x["spoof_risk"]
            for x in results
        ]

        margins = [
            x["margin"]
            for x in results
        ]

        similarities = [
            x["similarity"]
            for x in results
        ]

        match_rate = (
            sum(
                x["speaker_match"]
                for x in results
            )
            / len(results)
        ) * 100.0

        mean_spoof = np.mean(
            spoof_risks
        )

        mean_similarity = np.mean(
            similarities
        )

        print()
        print(
            f"Windows:             {len(results)}"
        )

        print(
            f"AASIST mean risk:    "
            f"{mean_spoof:.2f}"
        )

        print(
            f"AASIST median risk:  "
            f"{np.median(spoof_risks):.2f}"
        )

        print(
            f"AASIST margin mean:  "
            f"{np.mean(margins):.4f}"
        )

        print(
            f"Speaker similarity:  "
            f"{mean_similarity:.4f}"
        )

        print(
            f"Speaker match rate:  "
            f"{match_rate:.1f}%"
        )

        print()
        print("Window details:")

        for result in results:

            print(
                f"  Window "
                f"{result['window']}: "
                f"AASIST={result['spoof_risk']:6.2f} "
                f"| Similarity="
                f"{result['similarity']:.4f} "
                f"| Match="
                f"{'YES' if result['speaker_match'] else 'NO'}"
            )

        all_results.append(
            {
                "file": path.name,
                "results": results,
                "mean_spoof": mean_spoof,
                "mean_similarity": mean_similarity,
                "match_rate": match_rate,
            }
        )

    # --------------------------------------------------------
    # FINAL SUMMARY
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print(
        "IDENTITY-CLONE SUMMARY"
    )
    print("=" * 78)

    if not all_results:

        print(
            "No samples were successfully analyzed."
        )

        return

    mean_spoof_all = np.mean(
        [
            x["mean_spoof"]
            for x in all_results
        ]
    )

    mean_similarity_all = np.mean(
        [
            x["mean_similarity"]
            for x in all_results
        ]
    )

    mean_match_rate = np.mean(
        [
            x["match_rate"]
            for x in all_results
        ]
    )

    print()
    print(
        f"Samples analyzed:           "
        f"{len(all_results)}/{len(files)}"
    )

    print(
        f"Mean AASIST spoof risk:      "
        f"{mean_spoof_all:.2f}"
    )

    print(
        f"Mean speaker similarity:     "
        f"{mean_similarity_all:.4f}"
    )

    print(
        f"Mean speaker match rate:     "
        f"{mean_match_rate:.1f}%"
    )

    # --------------------------------------------------------
    # ATTACK PATTERN
    # --------------------------------------------------------

    print()
    print("-" * 78)
    print(
        "ATTACK-PATTERN ANALYSIS"
    )
    print("-" * 78)

    identity_preserving = 0

    for item in all_results:

        speaker_ok = (
            item["mean_similarity"]
            >= SPEAKER_THRESHOLD
        )

        # Use 40 as an exploratory AASIST
        # synthetic-evidence threshold.
        spoof_evidence = (
            item["mean_spoof"]
            >= 40.0
        )

        if speaker_ok and spoof_evidence:
            identity_preserving += 1

        print()

        print(
            f"{item['file']}:"
        )

        print(
            f"  Speaker identity: "
            f"{'MATCH' if speaker_ok else 'NO MATCH'}"
        )

        print(
            f"  Synthetic evidence: "
            f"{'PRESENT' if spoof_evidence else 'WEAK'}"
        )

    print()
    print(
        f"Identity + synthetic evidence: "
        f"{identity_preserving}/"
        f"{len(all_results)} samples"
    )

    print()
    print("=" * 78)
    print(
        "IDENTITY-CLONE EVALUATION COMPLETE"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()