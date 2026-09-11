import sounddevice as sd
import soundfile as sf
import time
from pathlib import Path


SAMPLE_RATE = 16000
CHANNELS = 1
DURATION = 6

OUTPUT_DIR = Path("audio") / "genuine_mic"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


print("=" * 70)
print("VOXSHIELD - GENUINE MICROPHONE BASELINE")
print("=" * 70)

print("\nWe will record 5 genuine voice samples.")
print("Each sample will be 6 seconds.")
print("Speak naturally and continuously.")
print("\nDo NOT play any AI-generated audio.")

for i in range(1, 6):

    print("\n" + "-" * 70)
    print(f"Sample {i}/5")
    print("-" * 70)

    input("Press ENTER when ready...")

    print("Recording in...")
    print("3")
    time.sleep(1)
    print("2")
    time.sleep(1)
    print("1")
    time.sleep(1)

    print("RECORDING...")

    audio = sd.rec(
        int(DURATION * SAMPLE_RATE),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
    )

    sd.wait()

    output_path = OUTPUT_DIR / f"genuine_mic_{i}.wav"

    sf.write(
        output_path,
        audio,
        SAMPLE_RATE,
    )

    print("Saved:", output_path)

print("\n" + "=" * 70)
print("RECORDING COMPLETE")
print("=" * 70)

print("\nFiles created:")

for path in sorted(OUTPUT_DIR.glob("*.wav")):
    print(" ", path)

print("\nGenuine microphone baseline ready.")
