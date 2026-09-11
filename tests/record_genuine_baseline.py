import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf


SAMPLE_RATE = 16000
CHANNELS = 1
DURATION_SECONDS = 30

PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "audio" / "baseline"


def record_audio():

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "genuine_baseline_01.wav"
    )

    print("\n" + "=" * 60)
    print("VOXSHIELD GENUINE BASELINE RECORDER")
    print("=" * 60)

    print(
        f"\nSample rate: {SAMPLE_RATE} Hz"
    )

    print(
        f"Duration:    {DURATION_SECONDS} seconds"
    )

    print(
        "\nYou will now record normal human speech."
    )

    print(
        "Speak naturally as if you are on a phone call."
    )

    print(
        "Use different sentences and speaking speeds."
    )

    print(
        "\nStarting in:"
    )

    for i in [3, 2, 1]:

        print(i)

        time.sleep(1)

    print("\n🔴 RECORDING...\n")

    audio = sd.rec(
        int(
            DURATION_SECONDS
            * SAMPLE_RATE
        ),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32"
    )

    sd.wait()

    audio = audio[:, 0]

    # Remove DC offset
    audio = audio - np.mean(audio)

    # Basic statistics
    rms = float(
        np.sqrt(
            np.mean(audio ** 2)
        )
    )

    peak = float(
        np.max(
            np.abs(audio)
        )
    )

    duration = len(audio) / SAMPLE_RATE

    sf.write(
        output_path,
        audio,
        SAMPLE_RATE
    )

    print("\n" + "=" * 60)
    print("RECORDING COMPLETE")
    print("=" * 60)

    print(
        f"\nFile:       {output_path}"
    )

    print(
        f"Duration:   {duration:.2f}s"
    )

    print(
        f"RMS:        {rms:.6f}"
    )

    print(
        f"Peak:       {peak:.6f}"
    )

    print(
        "\nGenuine baseline audio saved successfully."
    )


if __name__ == "__main__":

    record_audio()