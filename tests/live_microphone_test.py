import sounddevice as sd
import numpy as np
import time


SAMPLE_RATE = 16000
CHANNELS = 1
BLOCK_SIZE = 1600


print("=" * 60)
print("VOXSHIELD LIVE MICROPHONE TEST")
print("=" * 60)

print("\nSample rate:", SAMPLE_RATE)
print("Channels:", CHANNELS)
print("Block size:", BLOCK_SIZE)
print("Block duration:", BLOCK_SIZE / SAMPLE_RATE, "seconds")

print("\nAvailable input devices:")
print(sd.query_devices())

print("\nStarting microphone...")
print("Speak for 10 seconds.")
print("Press Ctrl+C to stop early.\n")


blocks_received = 0
total_samples = 0
start_time = time.time()


def audio_callback(indata, frames, time_info, status):

    global blocks_received
    global total_samples

    if status:
        print("Audio status:", status)

    blocks_received += 1
    total_samples += frames

    if blocks_received % 10 == 0:

        elapsed = time.time() - start_time

        print(
            f"Blocks: {blocks_received:4d} | "
            f"Samples: {total_samples:7d} | "
            f"Time: {elapsed:5.1f}s"
        )


try:

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=audio_callback,
    ):

        time.sleep(10)

except KeyboardInterrupt:

    print("\nStopped by user.")

print("\n" + "=" * 60)
print("MICROPHONE TEST COMPLETE")
print("=" * 60)

print("Blocks received:", blocks_received)
print("Total samples:", total_samples)
print(
    "Captured duration:",
    round(total_samples / SAMPLE_RATE, 2),
    "seconds",
)

expected = SAMPLE_RATE * 10

print("Expected approximately:", expected, "samples")

if total_samples > 0:
    print("\nMicrophone capture: SUCCESS")
else:
    print("\nMicrophone capture: FAILED")
