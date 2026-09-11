import sounddevice as sd
import soundfile as sf
from pathlib import Path
import time


SAMPLE_RATE = 16000
CHANNELS = 1
DURATION = 6

OUTPUT_DIR = Path(
    "audio/genuine_dev"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


sentences = [
    "Hello, this is a genuine voice sample for VoxShield.",
    "The quick brown fox jumps over the lazy dog.",
    "Please verify the caller before approving the transaction.",
    "Today I am testing real time voice security.",
    "My name is being used only for this security demonstration.",
    "The payment request requires additional verification.",
    "Artificial intelligence can generate realistic synthetic voices.",
    "This is a normal conversation recorded through the microphone.",
    "VoxShield analyzes speech for possible voice impersonation.",
    "Never trust a high value financial request without verification.",
    "Please call me back using the official company number.",
    "The transaction should remain paused until identity is confirmed.",
    "This recording is part of our development dataset.",
    "Real time detection requires stable audio analysis.",
    "The security system is monitoring this conversation.",
    "A suspicious caller should trigger additional authentication.",
    "Voice cloning attacks can imitate trusted individuals.",
    "The system should protect employees from social engineering.",
    "This is another genuine sample for model evaluation.",
    "The final decision should use multiple pieces of evidence.",
]


print("=" * 80)
print("VOXSHIELD - GENUINE DEVELOPMENT DATASET")
print("=" * 80)

print(
    f"\nWe will record {len(sentences)} samples."
)

print(
    f"Each sample: {DURATION} seconds"
)

print(
    f"Sample rate: {SAMPLE_RATE} Hz"
)

print(
    f"\nOutput directory:"
    f" {OUTPUT_DIR}"
)


for i, sentence in enumerate(
    sentences,
    start=1
):

    output_file = (
        OUTPUT_DIR /
        f"genuine_dev_{i:02d}.wav"
    )

    print("\n" + "-" * 80)

    print(
        f"Sample {i:02d}/{len(sentences)}"
    )

    print(
        f"\nSay:"
    )

    print(
        f'  "{sentence}"'
    )

    input(
        "\nPress ENTER when ready..."
    )

    print(
        "\nRecording..."
    )

    audio = sd.rec(
        int(
            DURATION *
            SAMPLE_RATE
        ),
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32"
    )

    sd.wait()

    sf.write(
        output_file,
        audio,
        SAMPLE_RATE,
        subtype="PCM_16"
    )

    print(
        f"Saved: {output_file}"
    )

    time.sleep(0.5)


print("\n" + "=" * 80)
print("DEVELOPMENT DATASET COMPLETE")
print("=" * 80)

print(
    f"\nCreated {len(sentences)} recordings."
)

print(
    f"Location: {OUTPUT_DIR}"
)
