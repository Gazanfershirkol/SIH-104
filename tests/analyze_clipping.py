import numpy as np
import soundfile as sf
from pathlib import Path

INPUT_DIR = Path("audio") / "genuine_mic"

print("=" * 70)
print("VOXSHIELD - CLIPPING ANALYSIS")
print("=" * 70)

for path in sorted(INPUT_DIR.glob("*.wav")):
    audio, sr = sf.read(path, dtype="float32")

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    abs_audio = np.abs(audio)

    clipping_99 = np.mean(abs_audio >= 0.99) * 100
    clipping_995 = np.mean(abs_audio >= 0.995) * 100
    clipping_999 = np.mean(abs_audio >= 0.999) * 100

    print("\n" + "-" * 70)
    print("File:", path.name)
    print(f">= 0.990 : {clipping_99:.4f}%")
    print(f">= 0.995 : {clipping_995:.4f}%")
    print(f">= 0.999 : {clipping_999:.4f}%")

print("\n" + "=" * 70)
print("CLIPPING ANALYSIS COMPLETE")
print("=" * 70)
