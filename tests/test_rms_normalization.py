import numpy as np
import soundfile as sf
from pathlib import Path

from aasist_detector import AASISTDetector


INPUT_DIR = Path("audio") / "genuine_mic"

detector = AASISTDetector()


def rms_normalize(audio, target_rms=0.1):
    audio = np.asarray(audio, dtype=np.float32)

    rms = np.sqrt(np.mean(np.square(audio)))

    if rms < 1e-8:
        return audio

    normalized = audio * (target_rms / rms)

    # Safety limiter
    normalized = np.clip(normalized, -1.0, 1.0)

    return normalized


print("=" * 80)
print("VOXSHIELD - RAW vs RMS-NORMALIZED AASIST TEST")
print("=" * 80)

raw_margins = []
normalized_margins = []

for path in sorted(INPUT_DIR.glob("*.wav")):

    audio, sr = sf.read(path, dtype="float32")

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    normalized = rms_normalize(audio)

    raw_result = detector.analyze(audio)
    normalized_result = detector.analyze(normalized)

    raw_margin = raw_result["margin"]
    normalized_margin = normalized_result["margin"]

    raw_margins.append(raw_margin)
    normalized_margins.append(normalized_margin)

    print("\n" + "-" * 80)
    print("File:", path.name)

    print(f"Original RMS   : {np.sqrt(np.mean(np.square(audio))):.6f}")
    print(f"Normalized RMS : {np.sqrt(np.mean(np.square(normalized))):.6f}")

    print("\nRAW")
    print(f"  Margin       : {raw_margin:+.4f}")
    print(f"  Prediction   : {'BONA FIDE' if raw_margin >= 0 else 'SPOOF'}")

    print("\nRMS-NORMALIZED")
    print(f"  Margin       : {normalized_margin:+.4f}")
    print(f"  Prediction   : {'BONA FIDE' if normalized_margin >= 0 else 'SPOOF'}")

    print(f"\nMargin change  : {normalized_margin - raw_margin:+.4f}")


print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print(f"Raw mean margin        : {np.mean(raw_margins):+.4f}")
print(f"Normalized mean margin : {np.mean(normalized_margins):+.4f}")

raw_bona = sum(m >= 0 for m in raw_margins)
norm_bona = sum(m >= 0 for m in normalized_margins)

print(f"\nRaw bona fide        : {raw_bona}/{len(raw_margins)}")
print(f"Normalized bona fide : {norm_bona}/{len(normalized_margins)}")

print("\n" + "=" * 80)
print("RMS NORMALIZATION TEST COMPLETE")
print("=" * 80)
