import glob
import math
import numpy as np
import soundfile as sf
import torch
import onnxruntime as ort

MODEL = "models/aasist/aasist.onnx"
TARGET = 64600
THRESHOLDS = [0, 2, 4, 6, 8]

def load_audio(path):
    audio, sr = sf.read(path, dtype="float32")
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    if sr != 16000:
        raise ValueError(f"{path}: expected 16kHz, got {sr}")
    return audio

def rms_normalize(audio, target_rms=0.1):
    rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2))
    if rms < 1e-8:
        return audio
    return audio * (target_rms / rms)

def prepare(audio):
    audio = np.asarray(audio, dtype=np.float32)
    if len(audio) < TARGET:
        audio = np.pad(audio, (0, TARGET - len(audio)))
    else:
        audio = audio[:TARGET]
    return audio[np.newaxis, :]

def margin(session, input_name, output_name, audio):
    x = prepare(audio)
    logits = session.run([output_name], {input_name: x})[0][0]
    return float(logits[1] - logits[0])

print("=" * 80)
print("VOXSHIELD - AASIST THRESHOLD CALIBRATION")
print("=" * 80)

ort.preload_dlls()
session = ort.InferenceSession(
    MODEL,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print("Providers:", session.get_providers())

genuine_files = sorted(glob.glob("audio/genuine_dev/*.wav"))
spoof_files = sorted(glob.glob("audio/spoof/*.flac"))

print(f"\nGenuine development files: {len(genuine_files)}")
print(f"Local spoof files:         {len(spoof_files)}")

def collect(files, normalize):
    values = []
    for path in files:
        audio = load_audio(path)
        if normalize:
            audio = rms_normalize(audio)

        if len(audio) < TARGET:
            audio = np.pad(audio, (0, TARGET - len(audio)))

        # Use first AASIST-sized window.
        m = margin(session, input_name, output_name, audio)
        values.append(m)

    return np.array(values, dtype=np.float64)

for mode, normalize in [
    ("RAW", False),
    ("RMS", True),
]:
    print("\n" + "=" * 80)
    print(mode)
    print("=" * 80)

    genuine = collect(genuine_files, normalize)
    spoof = collect(spoof_files, normalize)

    print("\nGenuine margins:")
    print(
        f"min={genuine.min():+.3f}  "
        f"median={np.median(genuine):+.3f}  "
        f"mean={genuine.mean():+.3f}  "
        f"max={genuine.max():+.3f}"
    )

    print("Spoof margins:")
    print(
        f"min={spoof.min():+.3f}  "
        f"median={np.median(spoof):+.3f}  "
        f"mean={spoof.mean():+.3f}  "
        f"max={spoof.max():+.3f}"
    )

    print("\nThreshold analysis")
    print("-" * 80)
    print(
        f"{'Threshold':>10} "
        f"{'Genuine OK':>12} "
        f"{'Genuine FP':>12} "
        f"{'Spoof OK':>10} "
        f"{'Spoof FN':>10} "
        f"{'Accuracy':>10}"
    )
    print("-" * 80)

    total = len(genuine) + len(spoof)

    for threshold in THRESHOLDS:
        genuine_ok = int(np.sum(genuine >= threshold))
        genuine_fp = len(genuine) - genuine_ok

        spoof_ok = int(np.sum(spoof < threshold))
        spoof_fn = len(spoof) - spoof_ok

        accuracy = (genuine_ok + spoof_ok) / total * 100

        print(
            f"{threshold:>10.1f} "
            f"{genuine_ok:>7}/{len(genuine):<4} "
            f"{genuine_fp:>7}/{len(genuine):<4} "
            f"{spoof_ok:>5}/{len(spoof):<4} "
            f"{spoof_fn:>5}/{len(spoof):<4} "
            f"{accuracy:>9.2f}%"
        )

print("\n" + "=" * 80)
print("INTERPRETATION")
print("=" * 80)
print("""
AASIST margin:
    positive -> more bona fide
    negative -> more spoof-like

For this experiment:
    Genuine is expected ABOVE the threshold.
    Spoof is expected BELOW the threshold.

IMPORTANT:
These are development/calibration results.
They are NOT final model accuracy and must not be presented
as overall AASIST performance.
""")

print("=" * 80)
