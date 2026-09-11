import sys
import time
import queue
import threading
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

BLOCK_SIZE = 1600
WINDOW_SAMPLES = 64600

ANALYSIS_INTERVAL_SECONDS = 1.0
RUN_SECONDS = 20


audio_queue = queue.Queue(maxsize=100)

audio_buffer = deque(maxlen=WINDOW_SAMPLES)

stop_event = threading.Event()

blocks_received = 0
analyses_completed = 0


print("=" * 70)
print("VOXSHIELD - ASYNC LIVE AASIST DETECTION")
print("=" * 70)

print("\nInitializing AI detector...")

detector = AASISTDetector()
risk_engine = RiskEngine()
temporal_engine = TemporalRiskEngine(window_size=3)

print("\nDetector ready.")
print("Microphone:", SAMPLE_RATE, "Hz / mono")
print("Chunk:", BLOCK_SIZE, "samples")
print("AASIST window:", WINDOW_SAMPLES, "samples")
print("AASIST window duration:", round(WINDOW_SAMPLES / SAMPLE_RATE, 2), "seconds")

print("\nArchitecture:")
print("Microphone -> Queue -> AI Worker -> Risk Engine")
print("\nSpeak normally for 20 seconds.")
print("First detection appears after approximately 4 seconds.\n")


def audio_callback(indata, frames, time_info, status):

    global blocks_received

    if status:
        print("\nAudio status:", status)

    blocks_received += 1

    samples = indata[:, 0].copy()

    try:
        audio_queue.put_nowait(samples)

    except queue.Full:
        print("\nWARNING: audio queue full")


def ai_worker():

    global analyses_completed

    last_analysis_time = 0.0

    while not stop_event.is_set():

        try:
            samples = audio_queue.get(timeout=0.2)

        except queue.Empty:
            continue

        for sample in samples:
            audio_buffer.append(float(sample))

        current_time = time.time()

        if (
            len(audio_buffer) >= WINDOW_SAMPLES
            and current_time - last_analysis_time
            >= ANALYSIS_INTERVAL_SECONDS
        ):

            last_analysis_time = current_time

            audio = np.asarray(
                audio_buffer,
                dtype=np.float32,
            )

            try:

                result = detector.analyze(audio)

                risk_result = risk_engine.analyze(
                    result["margin"]
                )

                temporal_result = temporal_engine.analyze(
                    risk_result["risk_score"]
                )

                analyses_completed += 1

                print(
                    f"\nDetection #{analyses_completed}"
                )

                print(
                    f"  Spoof logit   : "
                    f"{result['spoof_logit']:.3f}"
                )

                print(
                    f"  Bona fide     : "
                    f"{result['bona_fide_logit']:.3f}"
                )

                print(
                    f"  Margin        : "
                    f"{result['margin']:.3f}"
                )

                print(
                    f"  Raw risk      : "
                    f"{risk_result['risk_score']:.2f}"
                )

                print(
                    f"  Smoothed risk : "
                    f"{temporal_result['smoothed_risk']:.2f}"
                )

                print(
                    f"  Risk level    : "
                    f"{temporal_result['risk_level']}"
                )

            except Exception as e:

                print(
                    "\nInference error:",
                    repr(e)
                )

        audio_queue.task_done()


worker = threading.Thread(
    target=ai_worker,
    daemon=True,
)

worker.start()


try:

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        channels=CHANNELS,
        dtype="float32",
        blocksize=BLOCK_SIZE,
        callback=audio_callback,
    ):

        time.sleep(RUN_SECONDS)

except KeyboardInterrupt:

    print("\nStopped by user.")

except Exception as e:

    print(
        "\nMicrophone error:",
        repr(e)
    )

finally:

    stop_event.set()

    worker.join(timeout=3)


print("\n" + "=" * 70)
print("ASYNC LIVE DETECTION COMPLETE")
print("=" * 70)

print("Microphone blocks:", blocks_received)
print("AI analyses:", analyses_completed)
print("Remaining queued chunks:", audio_queue.qsize())

if analyses_completed > 0:

    print("\nLive asynchronous AASIST inference: SUCCESS")

else:

    print("\nNo AI analyses completed.")
