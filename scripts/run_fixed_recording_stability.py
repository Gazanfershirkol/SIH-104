"""Manual/standalone validation runner for fixed recording stability testing.

Moved from tests/test_fixed_recording_stability.py to remove it from pytest discovery scope.
Importing this module has zero side-effects.
"""
import sys
from pathlib import Path
import numpy as np
import soundfile as sf

PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = PROJECT_ROOT / "tests"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))

TARGET_SAMPLES = 64600
HOP_SAMPLES = 16000          # 1 second
TARGET_RMS = 0.1


def rms_normalize(audio):
    rms = np.sqrt(np.mean(np.square(audio)))
    if rms < 1e-8:
        return audio
    audio = audio * (TARGET_RMS / rms)
    return np.clip(audio, -1.0, 1.0)


def summarize(name, margins):
    margins = np.asarray(margins, dtype=np.float32)
    positive = np.sum(margins >= 0)
    negative = len(margins) - positive

    print(f"\n{name}")
    print(f"  Mean   : {np.mean(margins):+.3f}")
    print(f"  Median : {np.median(margins):+.3f}")
    print(f"  Min    : {np.min(margins):+.3f}")
    print(f"  Max    : {np.max(margins):+.3f}")
    print(f"  Std    : {np.std(margins):.3f}")
    print(f"  Genuine: {positive}/{len(margins)}")
    print(f"  Spoof  : {negative}/{len(margins)}")


def run_stability_test(file_path=None):
    from aasist_detector import AASISTDetector

    detector = AASISTDetector()

    if file_path is None:
        file_path = PROJECT_ROOT / "audio" / "genuine_mic" / "genuine_mic_1.wav"
    else:
        file_path = Path(file_path)

    audio, sr = sf.read(file_path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    print("=" * 80)
    print("VOXSHIELD - FIXED RECORDING STABILITY TEST")
    print("=" * 80)
    print(f"\nFile: {file_path}")
    print(f"Sample rate: {sr}")
    print(f"Duration: {len(audio) / sr:.2f} seconds")

    raw_margins = []
    norm_margins = []
    window_number = 0

    for start in range(0, len(audio) - TARGET_SAMPLES + 1, HOP_SAMPLES):
        window_number += 1
        chunk = audio[start:start + TARGET_SAMPLES]
        normalized = rms_normalize(chunk)
        raw_result = detector.analyze(chunk)
        norm_result = detector.analyze(normalized)

        raw_margin = raw_result["margin"]
        norm_margin = norm_result["margin"]
        raw_margins.append(raw_margin)
        norm_margins.append(norm_margin)

        raw_prediction = "BONA FIDE" if raw_margin >= 0 else "SPOOF"
        norm_prediction = "BONA FIDE" if norm_margin >= 0 else "SPOOF"

        print(f"\nWindow {window_number:02d}")
        print(f"  Time        : {start / sr:.2f}s - {(start + TARGET_SAMPLES) / sr:.2f}s")
        print(f"  RAW         : {raw_margin:+8.3f} {raw_prediction}")
        print(f"  RMS         : {norm_margin:+8.3f} {norm_prediction}")

    print("\n" + "=" * 80)
    print("STABILITY SUMMARY")
    print("=" * 80)

    summarize("RAW", raw_margins)
    summarize("RMS NORMALIZED", norm_margins)

    print("\n" + "=" * 80)
    print("STABILITY TEST COMPLETE")
    print("=" * 80)
    return {"raw_margins": raw_margins, "norm_margins": norm_margins}


if __name__ == "__main__":
    run_stability_test()
