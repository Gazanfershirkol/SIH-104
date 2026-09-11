import queue
import threading
import time
from collections import deque

import numpy as np
import sounddevice as sd

from aasist_detector import AASISTDetector
from temporal_risk_engine import TemporalRiskEngine


SAMPLE_RATE = 16000
BLOCK_SIZE = 1600
WINDOW_SAMPLES = 64600
RUN_SECONDS = 15
ANALYZE_EVERY_BLOCKS = 10
TARGET_RMS = 0.1


audio_queue = queue.Queue(maxsize=100)

detector = AASISTDetector()
risk_engine = TemporalRiskEngine(window_size=3)

rolling_audio = deque(maxlen=WINDOW_SAMPLES)

stop_event = threading.Event()


def rms_normalize(audio):

    audio = np.asarray(
        audio,
        dtype=np.float32
    )

    rms = np.sqrt(
        np.mean(np.square(audio))
    )

    if rms < 1e-8:
        return audio

    audio = audio * (
        TARGET_RMS / rms
    )

    return np.clip(
        audio,
        -1.0,
        1.0
    )


def margin_to_risk(margin):

    return float(
        100.0 /
        (1.0 + np.exp(
            np.clip(margin, -50, 50)
        ))
    )


def get_level(risk):

    if risk <= 30:
        return "LOW"

    if risk <= 60:
        return "MEDIUM"

    if risk <= 80:
        return "HIGH"

    return "CRITICAL"


def get_action(level):

    if level == "LOW":
        return "Continue normally"

    if level == "MEDIUM":
        return "Request additional verification"

    if level == "HIGH":
        return "Pause sensitive action and verify caller"

    return "Block sensitive action and escalate"


def audio_callback(indata, frames, time_info, status):

    if status:
        print("Audio status:", status)

    chunk = indata[:, 0].copy()

    try:
        audio_queue.put_nowait(chunk)

    except queue.Full:
        print("WARNING: audio queue full")


def ai_worker():

    block_counter = 0
    detection_counter = 0

    while not stop_event.is_set():

        try:
            chunk = audio_queue.get(
                timeout=0.5
            )

        except queue.Empty:
            continue

        rolling_audio.extend(chunk)

        block_counter += 1

        if block_counter % ANALYZE_EVERY_BLOCKS != 0:
            continue

        if len(rolling_audio) < WINDOW_SAMPLES:
            continue

        audio = np.asarray(
            rolling_audio,
            dtype=np.float32
        )

        normalized = rms_normalize(audio)

        result = detector.analyze(
            normalized
        )

        margin = result["margin"]

        instant_risk = margin_to_risk(
            margin
        )

        level = get_level(
            instant_risk
        )

        action = get_action(
            level
        )

        detection_counter += 1

        print(
            f"\nDetection {detection_counter:02d}"
        )

        print(
            f"  AASIST margin : {margin:+.3f}"
        )

        print(
            f"  Instant risk  : "
            f"{instant_risk:6.2f}%"
        )

        print(
            f"  Level         : "
            f"{level}"
        )

        print(
            f"  Action        : "
            f"{action}"
        )


print("=" * 80)
print("VOXSHIELD - LIVE AASIST + RMS NORMALIZATION")
print("=" * 80)

print("\nMicrophone:")
print(sd.query_devices(kind="input"))

print("\nStarting microphone...")
print(
    f"Speak normally for {RUN_SECONDS} seconds."
)

print("\nPress Ctrl+C to stop.\n")


worker = threading.Thread(
    target=ai_worker,
    daemon=True
)

worker.start()


try:

    with sd.InputStream(
        samplerate=SAMPLE_RATE,
        blocksize=BLOCK_SIZE,
        channels=1,
        dtype="float32",
        callback=audio_callback
    ):

        time.sleep(RUN_SECONDS)

except KeyboardInterrupt:

    print("\nStopped by user.")

finally:

    stop_event.set()

    worker.join(timeout=3)

    print("\n" + "=" * 80)
    print("LIVE RMS TEST COMPLETE")
    print("=" * 80)

    print(
        "Remaining queued chunks:",
        audio_queue.qsize()
    )
