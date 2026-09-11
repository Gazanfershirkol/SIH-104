import sys
from pathlib import Path
from collections import deque

import numpy as np
import sounddevice as sd

sys.path.insert(0, str(Path(__file__).parent))

from aasist_detector import AASISTDetector
from risk_engine import RiskEngine
from temporal_risk_engine import TemporalRiskEngine


SAMPLE_RATE = 16000
CHANNELS = 1

# AASIST requires 64,600 samples (~4.04 seconds)
WINDOW_SAMPLES = 64600

# Microphone gives us 0.1 second chunks
BLOCK_SIZE = 1600

# Keep the most recent audio
AUDIO_BUFFER = deque(maxlen=WINDOW_SAMPLES)

# Analyze approximately once per second
ANALYSIS_INTERVAL_BLOCKS = 10


print("=" * 70)
print("VOXSHIELD - LIVE AASIST DETECTION")
print("=" * 70)

print("\nInitializing AI detector...")

detector = AASISTDetector()
risk_engine = RiskEngine()
temporal_engine = TemporalRiskEngine(window_size=3)

print("\nDetector ready.")
print("Sample rate:", SAMPLE_RATE)
print("Window:", WINDOW_SAMPLES, "samples")
print("Window duration:", round(WINDOW_SAMPLES / SAMPLE_RATE, 2), "seconds")
print("Analysis interval:", ANALYSIS_INTERVAL_BLOCKS * 0.1, "seconds")

print("\nSpeak normally into your microphone.")
print("The first detection will appear after approximately 4 seconds.")
print("Running for 20 seconds...\n")


blocks_received = 0
analyses_completed = 0


def audio_callback(indata, frames, time_info, status):

    global blocks_received
    global analyses_completed

    if status:
        print("\nAudio status:", status)

    blocks_received += 1

    # Add microphone samples to rolling buffer
    samples = indata[:, 0].copy()

    for sample in samples:
        AUDIO_BUFFER.append(float(sample))

    # Analyze approximately once per second
    if blocks_received % ANALYSIS_INTERVAL_BLOCKS != 0:
        return

    # Wait until we have a complete AASIST window
    if len(AUDIO_BUFFER) < WINDOW_SAMPLES:
        return

    audio = np.asarray(AUDIO_BUFFER, dtype=np.float32)

    try:

        result = detector.analyze(audio)

        risk_result = risk_engine.analyze(result["margin"])

        temporal_result = temporal_engine.analyze(
            risk_result["risk_score"]
        )

        analyses_completed += 1

        print(
            f"\nDetection #{analyses_completed}"
        )

        print(
            f"  AASIST spoof logit : "
            f"{result['spoof_logit']:.3f}"
        )

        print(
            f"  AASIST bona fide   : "
            f"{result['bona_fide_logit']:.3f}"
        )

        print(
            f"  Margin             : "
            f"{result['margin']:.3f}"
        )

        print(
            f"  Raw risk           : "
            f"{risk_result['risk_score']:.2f}"
        )

        print(
            f"  Smoothed risk      : "
            f"{temporal_result['smoothed_risk']:.2f}"
        )

        print(
            f"  Risk level         : "
            f"{temporal_result['risk_level']}"
        )

    except Exception as e:

        print("\nInference error:", repr(e))


try:

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=audio_callback,
    ):

        import time
        time.sleep(20)

except KeyboardInterrupt:

    print("\nStopped by user.")

except Exception as e:

    print("\nMicrophone error:", repr(e))


print("\n" + "=" * 70)
print("LIVE DETECTION COMPLETE")
print("=" * 70)

print("Microphone blocks:", blocks_received)
print("AI analyses:", analyses_completed)

if analyses_completed > 0:
    print("\nLive AASIST inference: SUCCESS")
else:
    print("\nNo AI analyses completed.")
