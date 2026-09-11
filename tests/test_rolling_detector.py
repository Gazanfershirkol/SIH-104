import numpy as np
import soundfile as sf

from aasist_detector import AASISTDetector


SAMPLE_RATE = 16000
WINDOW_SECONDS = 4.04
WINDOW_SAMPLES = 64600

AUDIO_FILES = [
    ("GENUINE", "audio/genuine/benchmark_genuine.flac"),
    ("SPOOF", "audio/spoof/benchmark_spoof_long.flac"),
]


def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")

    if sr != SAMPLE_RATE:
        raise ValueError(
            f"{path}: expected {SAMPLE_RATE} Hz, got {sr} Hz"
        )

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    return audio


def run_rolling_detection(label, path, detector):
    print("\n" + "=" * 60)
    print(f"{label}: {path}")
    print("=" * 60)

    audio = load_audio(path)

    print(f"Audio samples: {len(audio)}")
    print(f"Audio duration: {len(audio) / SAMPLE_RATE:.2f}s")

    if len(audio) < WINDOW_SAMPLES:
        print("Audio is shorter than the AASIST window.")
        return

    total_windows = len(audio) // WINDOW_SAMPLES

    for i in range(total_windows):
        start = i * WINDOW_SAMPLES
        end = start + WINDOW_SAMPLES

        window = audio[start:end]

        result = detector.analyze(window)

        print(
            f"Window {i + 1}: "
            f"spoof={result['spoof_logit']:.3f}, "
            f"bona_fide={result['bona_fide_logit']:.3f}, "
            f"margin={result['margin']:.3f}"
        )


if __name__ == "__main__":
    detector = AASISTDetector()

    for label, path in AUDIO_FILES:
        run_rolling_detection(label, path, detector)
