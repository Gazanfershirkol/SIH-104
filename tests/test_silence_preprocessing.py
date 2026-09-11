import numpy as np
import soundfile as sf
from pathlib import Path

from aasist_detector import AASISTDetector


INPUT_DIR = Path("audio") / "genuine_mic"

detector = AASISTDetector()


def trim_silence(audio, threshold=0.01):
    audio = np.asarray(audio, dtype=np.float32)

    mask = np.abs(audio) >= threshold

    if not np.any(mask):
        return audio

    indices = np.where(mask)[0]

    start = indices[0]
    end = indices[-1] + 1

    return audio[start:end]


print("=" * 80)
print("VOXSHIELD - RAW vs SILENCE-TRIMMED AASIST TEST")
print("=" * 80)

raw_margins = []
trimmed_margins = []

for path in sorted(INPUT_DIR.glob("*.wav")):

    audio, sr = sf.read(path, dtype="float32")

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    # Original audio
    raw_result = detector.analyze(audio)

    # Remove silence
    trimmed = trim_silence(audio)

    trimmed_result = detector.analyze(trimmed)

    raw_margin = raw_result["margin"]
    trimmed_margin = trimmed_result["margin"]

    raw_margins.append(raw_margin)
    trimmed_margins.append(trimmed_margin)

    print("\n" + "-" * 80)
    print("File:", path.name)

    print(f"Original duration : {len(audio) / sr:.2f}s")
    print(f"Trimmed duration  : {len(trimmed) / sr:.2f}s")

    print(f"\nRAW")
    print(f"  Margin          : {raw_margin:.4f}")
    print(f"  Prediction      : {'BONA FIDE' if raw_margin >= 0 else 'SPOOF'}")

    print(f"\nSILENCE-TRIMMED")
    print(f"  Margin          : {trimmed_margin:.4f}")
    print(f"  Prediction      : {'BONA FIDE' if trimmed_margin >= 0 else 'SPOOF'}")

    print(f"\nMargin change     : {trimmed_margin - raw_margin:+.4f}")


print("\n" + "=" * 80)
print("SUMMARY")
print("=" * 80)

print(f"Raw mean margin     : {np.mean(raw_margins):+.4f}")
print(f"Trimmed mean margin : {np.mean(trimmed_margins):+.4f}")

raw_bona = sum(m >= 0 for m in raw_margins)
trim_bona = sum(m >= 0 for m in trimmed_margins)

print(f"\nRaw bona fide       : {raw_bona}/{len(raw_margins)}")
print(f"Trimmed bona fide   : {trim_bona}/{len(trimmed_margins)}")

print("\n" + "=" * 80)
print("RAW vs TRIMMED TEST COMPLETE")
print("=" * 80)
