import math
from pathlib import Path

import numpy as np
import soundfile as sf

from aasist_detector import AASISTDetector
from audio_preprocessor import AudioPreprocessor
from speaker_verifier import SpeakerVerifier
from vad import VoiceActivityDetector


SAMPLE_RATE = 16000
WINDOW_SECONDS = 4.04
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)

PROJECT_ROOT = Path(__file__).resolve().parents[1]

SYNTHETIC_DIR = (
    PROJECT_ROOT
    / "audio"
    / "synthetic_eval"
)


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


def analyze_file(
    audio_path,
    aasist,
    speaker,
    preprocessor,
    vad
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

    total_windows = max(
        1,
        int(
            np.ceil(
                len(audio)
                / WINDOW_SAMPLES
            )
        )
    )

    aasist_risks = []
    margins = []
    similarities = []

    for index in range(total_windows):

        start = index * WINDOW_SAMPLES
        end = start + WINDOW_SAMPLES

        window = audio[start:end]

        # Ignore very short final segments
        if len(window) < SAMPLE_RATE * 2:
            continue

        # Pad final segment
        if len(window) < WINDOW_SAMPLES:

            window = np.pad(
                window,
                (
                    0,
                    WINDOW_SAMPLES - len(window)
                )
            )

        processed = preprocessor.process(
            window
        )

        processed_audio = (
            processed["audio"]
        )

        vad_result = vad.analyze(
            processed_audio
        )

        if not vad_result["speech_active"]:
            continue

        # -----------------------------
        # AASIST
        # -----------------------------

        aasist_result = aasist.analyze(
            processed_audio
        )

        margin = aasist_result[
            "margin"
        ]

        spoof_risk = (
            1.0
            /
            (1.0 + math.exp(margin))
        ) * 100.0

        # -----------------------------
        # SPEAKER
        # -----------------------------

        speaker_result = (
            speaker.analyze_audio(
                processed_audio
            )
        )

        similarity = (
            speaker_result["similarity"]
        )

        aasist_risks.append(
            spoof_risk
        )

        margins.append(
            margin
        )

        similarities.append(
            similarity
        )

    if not aasist_risks:

        return None

    risk_stats = statistics(
        aasist_risks
    )

    margin_stats = statistics(
        margins
    )

    speaker_stats = statistics(
        similarities
    )

    return {
        "risk": risk_stats,
        "margin": margin_stats,
        "speaker": speaker_stats,
        "windows": len(aasist_risks),
        "speaker_match_rate": (
            sum(
                s >= 0.68
                for s in similarities
            )
            /
            len(similarities)
        ) * 100.0
    }


def main():

    print("\n" + "=" * 70)
    print(
        "VOXSHIELD — SYNTHETIC EVALUATION SET"
    )
    print("=" * 70)

    files = sorted(
        SYNTHETIC_DIR.glob(
            "synthetic_eval_*.wav"
        )
    )

    if not files:

        print(
            "\nNo synthetic evaluation files found."
        )

        return

    print(
        f"\nFound {len(files)} synthetic samples."
    )

    # ---------------------------------------------------------
    # LOAD MODELS ONCE
    # ---------------------------------------------------------

    print("\nLoading AASIST...")

    aasist = AASISTDetector()

    print("\nLoading speaker verifier...")

    speaker = SpeakerVerifier(
        threshold=0.68,
        device="cuda"
    )

    preprocessor = AudioPreprocessor(
        sample_rate=SAMPLE_RATE
    )

    vad = VoiceActivityDetector(
        sample_rate=SAMPLE_RATE,
        aggressiveness=2,
        frame_duration_ms=30,
        speech_ratio_threshold=0.35
    )

    # ---------------------------------------------------------
    # RESULTS
    # ---------------------------------------------------------

    all_risks = []
    all_margins = []
    all_similarities = []

    sample_results = []

    # ---------------------------------------------------------
    # ANALYZE EACH SAMPLE
    # ---------------------------------------------------------

    for index, path in enumerate(
        files,
        start=1
    ):

        print("\n" + "-" * 70)

        print(
            f"Sample {index}/{len(files)}"
        )

        print(
            f"File: {path.name}"
        )

        result = analyze_file(
            path,
            aasist,
            speaker,
            preprocessor,
            vad
        )

        if result is None:

            print(
                "No valid speech windows."
            )

            continue

        sample_results.append(
            result
        )

        all_risks.extend(
            [
                result["risk"]["mean"]
            ]
        )

        all_margins.extend(
            [
                result["margin"]["mean"]
            ]
        )

        all_similarities.extend(
            [
                result["speaker"]["mean"]
            ]
        )

        print(
            f"Windows:             "
            f"{result['windows']}"
        )

        print(
            f"AASIST mean risk:     "
            f"{result['risk']['mean']:.2f}"
        )

        print(
            f"AASIST median risk:   "
            f"{result['risk']['median']:.2f}"
        )

        print(
            f"AASIST margin mean:   "
            f"{result['margin']['mean']:.4f}"
        )

        print(
            f"Speaker similarity:   "
            f"{result['speaker']['mean']:.4f}"
        )

        print(
            f"Speaker match rate:   "
            f"{result['speaker_match_rate']:.1f}%"
        )

    # =========================================================
    # OVERALL STATISTICS
    # =========================================================

    if not sample_results:

        print(
            "\nNo samples could be analyzed."
        )

        return

    print("\n")
    print("=" * 70)
    print("SYNTHETIC EVALUATION SUMMARY")
    print("=" * 70)

    print(
        f"\nSamples successfully analyzed: "
        f"{len(sample_results)}/{len(files)}"
    )

    print("\nAASIST MEAN RISK ACROSS SAMPLES")

    print(
        f"  Mean:   "
        f"{np.mean(all_risks):.2f}"
    )

    print(
        f"  Min:    "
        f"{np.min(all_risks):.2f}"
    )

    print(
        f"  Max:    "
        f"{np.max(all_risks):.2f}"
    )

    print("\nAASIST MEAN MARGIN ACROSS SAMPLES")

    print(
        f"  Mean:   "
        f"{np.mean(all_margins):.4f}"
    )

    print(
        f"  Min:    "
        f"{np.min(all_margins):.4f}"
    )

    print(
        f"  Max:    "
        f"{np.max(all_margins):.4f}"
    )

    print("\nSPEAKER SIMILARITY ACROSS SAMPLES")

    print(
        f"  Mean:   "
        f"{np.mean(all_similarities):.4f}"
    )

    print(
        f"  Min:    "
        f"{np.min(all_similarities):.4f}"
    )

    print(
        f"  Max:    "
        f"{np.max(all_similarities):.4f}"
    )

    print("\n" + "=" * 70)
    print(
        "SYNTHETIC EVALUATION COMPLETE"
    )
    print("=" * 70)


if __name__ == "__main__":

    main()