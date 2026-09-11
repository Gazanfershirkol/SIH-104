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

AUDIO_PATH = (
    PROJECT_ROOT
    / "audio"
    / "synthetic_xtts_test.wav"
)


def main():

    print("\n" + "=" * 70)
    print("VOXSHIELD — AI CLONE ANALYSIS")
    print("=" * 70)

    print("\nLoading audio...")

    audio, sample_rate = sf.read(AUDIO_PATH)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    audio = audio.astype(np.float32)

    print(f"File:       {AUDIO_PATH}")
    print(f"Duration:   {len(audio) / sample_rate:.2f}s")
    print(f"Sample rate:{sample_rate} Hz")

    # ---------------------------------------------------------
    # INITIALIZE MODELS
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
    # COLLECT RESULTS
    # ---------------------------------------------------------

    aasist_risks = []
    margins = []
    speaker_similarities = []
    speech_ratios = []

    # ---------------------------------------------------------
    # WINDOWS
    # ---------------------------------------------------------

    total_windows = max(
        1,
        int(
            np.ceil(
                len(audio) / WINDOW_SAMPLES
            )
        )
    )

    print(
        f"\nAnalyzing {total_windows} windows..."
    )

    print("=" * 70)

    for index in range(total_windows):

        start = index * WINDOW_SAMPLES
        end = start + WINDOW_SAMPLES

        window = audio[start:end]

        # Ignore extremely short final window
        if len(window) < SAMPLE_RATE * 2:
            continue

        # Pad final window
        if len(window) < WINDOW_SAMPLES:

            window = np.pad(
                window,
                (
                    0,
                    WINDOW_SAMPLES - len(window)
                )
            )

        # -----------------------------------------------------
        # PREPROCESS
        # -----------------------------------------------------

        processed = preprocessor.process(
            window
        )

        processed_audio = processed["audio"]

        # -----------------------------------------------------
        # VAD
        # -----------------------------------------------------

        vad_result = vad.analyze(
            processed_audio
        )

        speech_ratio = (
            vad_result["speech_ratio"]
        )

        speech_ratios.append(
            speech_ratio
        )

        print(
            f"\nWindow {index + 1}/{total_windows}"
        )

        print(
            f"  Speech ratio: "
            f"{speech_ratio * 100:.1f}%"
        )

        if not vad_result["speech_active"]:

            print(
                "  Decision: SKIPPED — insufficient speech"
            )

            continue

        # -----------------------------------------------------
        # AASIST
        # -----------------------------------------------------

        aasist_result = aasist.analyze(
            processed_audio
        )

        margin = aasist_result["margin"]

        spoof_risk = (
            1.0 /
            (1.0 + math.exp(margin))
        ) * 100.0

        # -----------------------------------------------------
        # SPEAKER VERIFICATION
        # -----------------------------------------------------

        speaker_result = speaker.analyze_audio(
            processed_audio
        )

        similarity = (
            speaker_result["similarity"]
        )

        # -----------------------------------------------------
        # STORE
        # -----------------------------------------------------

        margins.append(margin)

        aasist_risks.append(
            spoof_risk
        )

        speaker_similarities.append(
            similarity
        )

        # -----------------------------------------------------
        # DISPLAY
        # -----------------------------------------------------

        print(
            f"  AASIST margin: "
            f"{margin:.4f}"
        )

        print(
            f"  AASIST spoof risk: "
            f"{spoof_risk:.2f}/100"
        )

        print(
            f"  Speaker similarity: "
            f"{similarity:.4f}"
        )

        print(
            f"  Speaker match: "
            f"{'YES' if speaker_result['match'] else 'NO'}"
        )

    # =========================================================
    # STATISTICS
    # =========================================================

    print("\n")
    print("=" * 70)
    print("AI CLONE STATISTICS")
    print("=" * 70)

    if not aasist_risks:

        print(
            "\nNo valid speech windows were analyzed."
        )

        return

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

    risk_stats = statistics(
        aasist_risks
    )

    margin_stats = statistics(
        margins
    )

    speaker_stats = statistics(
        speaker_similarities
    )

    speech_stats = statistics(
        speech_ratios
    )

    print("\nAASIST SPOOF RISK")

    print(
        f"  Mean:       {risk_stats['mean']:.2f}"
    )

    print(
        f"  Median:     {risk_stats['median']:.2f}"
    )

    print(
        f"  Std Dev:    {risk_stats['std']:.2f}"
    )

    print(
        f"  Minimum:    {risk_stats['min']:.2f}"
    )

    print(
        f"  Maximum:    {risk_stats['max']:.2f}"
    )

    print("\nAASIST MARGIN")

    print(
        f"  Mean:       {margin_stats['mean']:.4f}"
    )

    print(
        f"  Median:     {margin_stats['median']:.4f}"
    )

    print(
        f"  Std Dev:    {margin_stats['std']:.4f}"
    )

    print(
        f"  Minimum:    {margin_stats['min']:.4f}"
    )

    print(
        f"  Maximum:    {margin_stats['max']:.4f}"
    )

    print("\nSPEAKER SIMILARITY")

    print(
        f"  Mean:       {speaker_stats['mean']:.4f}"
    )

    print(
        f"  Median:     {speaker_stats['median']:.4f}"
    )

    print(
        f"  Std Dev:    {speaker_stats['std']:.4f}"
    )

    print(
        f"  Minimum:    {speaker_stats['min']:.4f}"
    )

    print(
        f"  Maximum:    {speaker_stats['max']:.4f}"
    )

    print("\nSPEECH ACTIVITY")

    print(
        f"  Mean ratio: "
        f"{speech_stats['mean'] * 100:.1f}%"
    )

    print(
        f"  Windows analyzed: "
        f"{len(aasist_risks)}"
    )

    print(
        f"  Speaker match rate: "
        f"{sum(s >= 0.68 for s in speaker_similarities) / len(speaker_similarities) * 100:.1f}%"
    )

    print("\n" + "=" * 70)
    print(
        "BASELINE ANALYSIS COMPLETE"
    )
    print("=" * 70)


if __name__ == "__main__":
    main()