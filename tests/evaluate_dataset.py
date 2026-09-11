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
WINDOW_SAMPLES = int(SAMPLE_RATE * WINDOW_SECONDS)

SPEAKER_THRESHOLD = 0.68

PROJECT_ROOT = Path(__file__).resolve().parents[1]

GENUINE_DIR = PROJECT_ROOT / "audio" / "genuine_dev"
SYNTHETIC_DIR = PROJECT_ROOT / "audio" / "synthetic_eval"


# ============================================================
# HELPERS
# ============================================================

def sigmoid_spoof_risk(margin):
    """
    Convert AASIST bona-fide-vs-spoof margin into a
    prototype spoof-risk score from 0-100.

    IMPORTANT:
    This is NOT a calibrated probability.
    """
    return (1.0 / (1.0 + math.exp(margin))) * 100.0


def statistics(values):
    values = np.asarray(values, dtype=np.float64)

    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "std": float(np.std(values)),
        "min": float(np.min(values)),
        "max": float(np.max(values)),
    }


def analyze_file(
    audio_path,
    label,
    aasist,
    speaker,
    preprocessor,
    vad,
):
    """
    Analyze every valid speech window in one file.
    """

    audio, sample_rate = sf.read(audio_path)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    # Resample if necessary.
    if sample_rate != SAMPLE_RATE:
        import librosa

        audio = librosa.resample(
            audio,
            orig_sr=sample_rate,
            target_sr=SAMPLE_RATE,
        ).astype(np.float32)

    total_windows = max(
        1,
        int(np.ceil(len(audio) / WINDOW_SAMPLES))
    )

    windows = []

    for index in range(total_windows):

        start = index * WINDOW_SAMPLES
        end = start + WINDOW_SAMPLES

        window = audio[start:end]

        # Ignore windows shorter than 2 seconds.
        if len(window) < SAMPLE_RATE * 2:
            continue

        # Pad final window.
        if len(window) < WINDOW_SAMPLES:
            window = np.pad(
                window,
                (0, WINDOW_SAMPLES - len(window))
            )

        # ----------------------------------------------------
        # PREPROCESSING
        # ----------------------------------------------------

        processed = preprocessor.process(window)

        processed_audio = processed["audio"]

        # ----------------------------------------------------
        # VAD
        # ----------------------------------------------------

        vad_result = vad.analyze(processed_audio)

        if not vad_result["speech_active"]:
            continue

        # ----------------------------------------------------
        # AASIST
        # ----------------------------------------------------

        aasist_result = aasist.analyze(processed_audio)

        margin = float(aasist_result["margin"])

        spoof_risk = sigmoid_spoof_risk(margin)

        # ----------------------------------------------------
        # SPEAKER VERIFICATION
        # ----------------------------------------------------

        speaker_result = speaker.analyze_audio(
            processed_audio
        )

        similarity = float(
            speaker_result["similarity"]
        )

        speaker_match = (
            similarity >= SPEAKER_THRESHOLD
        )

        # ----------------------------------------------------
        # SAVE WINDOW RESULT
        # ----------------------------------------------------

        windows.append(
            {
                "file": audio_path.name,
                "label": label,
                "window": index + 1,
                "aasist_risk": spoof_risk,
                "margin": margin,
                "speaker_similarity": similarity,
                "speaker_match": speaker_match,
                "speech_ratio": vad_result["speech_ratio"],
            }
        )

    return windows


# ============================================================
# DATASET ANALYSIS
# ============================================================

def analyze_dataset():

    print()
    print("=" * 78)
    print("VOXSHIELD — CONTROLLED DATASET EVALUATION")
    print("=" * 78)

    genuine_files = sorted(
        GENUINE_DIR.glob("*.wav")
    )

    synthetic_files = sorted(
        SYNTHETIC_DIR.glob("*.wav")
    )

    print()
    print(f"Genuine files:   {len(genuine_files)}")
    print(f"Synthetic files: {len(synthetic_files)}")

    if not genuine_files:
        print("\nERROR: No genuine WAV files found.")
        return

    if not synthetic_files:
        print("\nERROR: No synthetic WAV files found.")
        return

    # --------------------------------------------------------
    # LOAD MODELS ONCE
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
    # ANALYZE DATASET
    # --------------------------------------------------------

    genuine_windows = []
    synthetic_windows = []

    print()
    print("=" * 78)
    print("ANALYZING GENUINE SPEECH")
    print("=" * 78)

    for index, path in enumerate(
        genuine_files,
        start=1,
    ):

        print(
            f"[Genuine {index}/{len(genuine_files)}] "
            f"{path.name}"
        )

        results = analyze_file(
            path,
            "GENUINE",
            aasist,
            speaker,
            preprocessor,
            vad,
        )

        genuine_windows.extend(results)

    print()
    print("=" * 78)
    print("ANALYZING SYNTHETIC SPEECH")
    print("=" * 78)

    for index, path in enumerate(
        synthetic_files,
        start=1,
    ):

        print(
            f"[Synthetic {index}/{len(synthetic_files)}] "
            f"{path.name}"
        )

        results = analyze_file(
            path,
            "SYNTHETIC",
            aasist,
            speaker,
            preprocessor,
            vad,
        )

        synthetic_windows.extend(results)

    # --------------------------------------------------------
    # CHECK RESULTS
    # --------------------------------------------------------

    if not genuine_windows:
        print("\nERROR: No valid genuine speech windows.")
        return

    if not synthetic_windows:
        print("\nERROR: No valid synthetic speech windows.")
        return

    # --------------------------------------------------------
    # EXTRACT METRICS
    # --------------------------------------------------------

    genuine_risks = [
        x["aasist_risk"]
        for x in genuine_windows
    ]

    synthetic_risks = [
        x["aasist_risk"]
        for x in synthetic_windows
    ]

    genuine_margins = [
        x["margin"]
        for x in genuine_windows
    ]

    synthetic_margins = [
        x["margin"]
        for x in synthetic_windows
    ]

    genuine_similarities = [
        x["speaker_similarity"]
        for x in genuine_windows
    ]

    synthetic_similarities = [
        x["speaker_similarity"]
        for x in synthetic_windows
    ]

    # --------------------------------------------------------
    # SPEAKER VERIFICATION METRICS
    # --------------------------------------------------------

    genuine_speaker_matches = sum(
        x["speaker_match"]
        for x in genuine_windows
    )

    synthetic_speaker_matches = sum(
        x["speaker_match"]
        for x in synthetic_windows
    )

    genuine_match_rate = (
        genuine_speaker_matches
        / len(genuine_windows)
    ) * 100.0

    synthetic_match_rate = (
        synthetic_speaker_matches
        / len(synthetic_windows)
    ) * 100.0

    # --------------------------------------------------------
    # PRINT SUMMARY
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print("DATASET SUMMARY")
    print("=" * 78)

    print()
    print(
        f"Genuine speech windows:   "
        f"{len(genuine_windows)}"
    )

    print(
        f"Synthetic speech windows: "
        f"{len(synthetic_windows)}"
    )

    # --------------------------------------------------------
    # AASIST
    # --------------------------------------------------------

    print()
    print("-" * 78)
    print("AASIST SPOOF-RISK DISTRIBUTION")
    print("-" * 78)

    genuine_stats = statistics(genuine_risks)
    synthetic_stats = statistics(synthetic_risks)

    print()
    print("GENUINE")

    for key, value in genuine_stats.items():
        print(
            f"  {key:8s}: {value:8.2f}"
        )

    print()
    print("SYNTHETIC")

    for key, value in synthetic_stats.items():
        print(
            f"  {key:8s}: {value:8.2f}"
        )

    # --------------------------------------------------------
    # AASIST MARGIN
    # --------------------------------------------------------

    print()
    print("-" * 78)
    print("AASIST MARGIN DISTRIBUTION")
    print("-" * 78)

    genuine_margin_stats = statistics(
        genuine_margins
    )

    synthetic_margin_stats = statistics(
        synthetic_margins
    )

    print()
    print("GENUINE")

    for key, value in genuine_margin_stats.items():
        print(
            f"  {key:8s}: {value:8.4f}"
        )

    print()
    print("SYNTHETIC")

    for key, value in synthetic_margin_stats.items():
        print(
            f"  {key:8s}: {value:8.4f}"
        )

    # --------------------------------------------------------
    # SPEAKER SIMILARITY
    # --------------------------------------------------------

    print()
    print("-" * 78)
    print("SPEAKER SIMILARITY DISTRIBUTION")
    print("-" * 78)

    genuine_similarity_stats = statistics(
        genuine_similarities
    )

    synthetic_similarity_stats = statistics(
        synthetic_similarities
    )

    print()
    print("GENUINE")

    for key, value in genuine_similarity_stats.items():
        print(
            f"  {key:8s}: {value:8.4f}"
        )

    print()
    print("SYNTHETIC")

    for key, value in synthetic_similarity_stats.items():
        print(
            f"  {key:8s}: {value:8.4f}"
        )

    # --------------------------------------------------------
    # SPEAKER MATCH RATE
    # --------------------------------------------------------

    print()
    print("-" * 78)
    print("SPEAKER VERIFICATION")
    print("-" * 78)

    print()
    print(
        f"Genuine speaker-match rate:   "
        f"{genuine_match_rate:.2f}%"
    )

    print(
        f"Synthetic speaker-match rate: "
        f"{synthetic_match_rate:.2f}%"
    )

    # --------------------------------------------------------
    # SIMPLE AASIST THRESHOLD TEST
    # --------------------------------------------------------

    print()
    print("-" * 78)
    print("AASIST THRESHOLD EXPERIMENT")
    print("-" * 78)

    thresholds = [
        40,
        45,
        50,
        55,
        60,
        65,
        70,
        75,
        80,
    ]

    print()
    print(
        f"{'Threshold':>10} "
        f"{'FPR':>10} "
        f"{'FNR':>10} "
        f"{'Accuracy':>12}"
    )

    print("-" * 48)

    for threshold in thresholds:

        genuine_false_positive = sum(
            risk >= threshold
            for risk in genuine_risks
        )

        synthetic_false_negative = sum(
            risk < threshold
            for risk in synthetic_risks
        )

        fpr = (
            genuine_false_positive
            / len(genuine_risks)
        ) * 100.0

        fnr = (
            synthetic_false_negative
            / len(synthetic_risks)
        ) * 100.0

        correct = (
            (len(genuine_risks)
             - genuine_false_positive)
            +
            (len(synthetic_risks)
             - synthetic_false_negative)
        )

        total = (
            len(genuine_risks)
            +
            len(synthetic_risks)
        )

        accuracy = (
            correct / total
        ) * 100.0

        print(
            f"{threshold:10.0f} "
            f"{fpr:10.2f} "
            f"{fnr:10.2f} "
            f"{accuracy:12.2f}"
        )

    # --------------------------------------------------------
    # FINAL INTERPRETATION
    # --------------------------------------------------------

    print()
    print("=" * 78)
    print("INTERPRETATION")
    print("=" * 78)

    print()
    print(
        "1. AASIST and speaker verification are being "
        "measured independently."
    )

    print(
        "2. We are NOT selecting a production threshold "
        "from this small dataset."
    )

    print(
        "3. Synthetic speech with low speaker similarity "
        "does not yet represent the hardest impersonation case."
    )

    print(
        "4. The next experiment should test an "
        "identity-preserving voice clone."
    )

    print()
    print("=" * 78)
    print("EVALUATION COMPLETE")
    print("=" * 78)


if __name__ == "__main__":
    analyze_dataset()