import numpy as np
import soundfile as sf
from pathlib import Path


INPUT_DIR = Path("audio") / "genuine_mic"


print("=" * 70)
print("VOXSHIELD - MICROPHONE AUDIO QUALITY ANALYSIS")
print("=" * 70)


def analyze_audio(audio, sample_rate):

    audio = np.asarray(audio, dtype=np.float32)

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    rms = float(
        np.sqrt(
            np.mean(
                np.square(audio)
            )
        )
    )

    peak = float(
        np.max(
            np.abs(audio)
        )
    )

    if len(audio) > 1:

        zero_crossings = np.sum(
            np.signbit(audio[:-1])
            != np.signbit(audio[1:])
        )

        zcr = float(
            zero_crossings
            / (len(audio) - 1)
        )

    else:

        zcr = 0.0

    silence_threshold = 0.01

    silence_ratio = float(
        np.mean(
            np.abs(audio)
            < silence_threshold
        )
    )

    return {
        "rms": rms,
        "peak": peak,
        "zcr": zcr,
        "silence_ratio": silence_ratio,
        "duration": len(audio) / sample_rate,
    }


for path in sorted(INPUT_DIR.glob("*.wav")):

    audio, sr = sf.read(
        path,
        dtype="float32",
    )

    result = analyze_audio(
        audio,
        sr,
    )

    print("\n" + "-" * 70)
    print("File:", path.name)

    print(
        f"Duration       : "
        f"{result['duration']:.2f}s"
    )

    print(
        f"RMS energy     : "
        f"{result['rms']:.6f}"
    )

    print(
        f"Peak amplitude : "
        f"{result['peak']:.6f}"
    )

    print(
        f"Zero-crossing  : "
        f"{result['zcr']:.6f}"
    )

    print(
        f"Silence ratio  : "
        f"{result['silence_ratio'] * 100:.2f}%"
    )


print("\n" + "=" * 70)
print("AUDIO QUALITY ANALYSIS COMPLETE")
print("=" * 70)
