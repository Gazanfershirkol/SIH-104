import glob
import os
import numpy as np
import soundfile as sf
import torch
import onnxruntime as ort

MODEL = "models/aasist/aasist.onnx"
TARGET = 64600
SR = 16000
SHIFT = 16000  # 1 second

def rms_normalize(audio, target_rms=0.1):
    rms = np.sqrt(np.mean(audio.astype(np.float64) ** 2))
    if rms < 1e-8:
        return audio
    return audio * (target_rms / rms)

def get_margin(session, input_name, output_name, audio):
    audio = np.asarray(audio, dtype=np.float32)

    if len(audio) < TARGET:
        audio = np.pad(audio, (0, TARGET - len(audio)))
    else:
        audio = audio[:TARGET]

    audio = rms_normalize(audio)

    logits = session.run(
        [output_name],
        {input_name: audio[np.newaxis, :].astype(np.float32)}
    )[0][0]

    return float(logits[1] - logits[0])

print("=" * 80)
print("VOXSHIELD - SPOOF TEMPORAL BASELINE")
print("=" * 80)

ort.preload_dlls()

session = ort.InferenceSession(
    MODEL,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print("Providers:", session.get_providers())

files = sorted(glob.glob("audio/spoof_dev/*.wav"))

print(f"Spoof recordings found: {len(files)}")
print("Each recording: two overlapping 4.04-second windows")
print("Window shift: 1 second")
print("Preprocessing: RMS normalization")

all_margins = []
session_results = []

for index, path in enumerate(files, 1):

    audio, sr = sf.read(path, dtype="float32")

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != SR:
        print(f"Skipping {path}: {sr} Hz")
        continue

    if len(audio) < TARGET + SHIFT:
        print(f"Skipping {path}: too short")
        continue

    window1 = audio[:TARGET]
    window2 = audio[SHIFT:SHIFT + TARGET]

    m1 = get_margin(session, input_name, output_name, window1)
    m2 = get_margin(session, input_name, output_name, window2)

    mean_m = (m1 + m2) / 2
    min_m = min(m1, m2)
    max_m = max(m1, m2)
    variation = abs(m1 - m2)

    all_margins.extend([m1, m2])

    session_results.append({
        "name": os.path.basename(path),
        "m1": m1,
        "m2": m2,
        "mean": mean_m,
        "min": min_m,
        "max": max_m,
        "variation": variation
    })

    print(
        f"{index:02d} | "
        f"W1={m1:+7.3f} | "
        f"W2={m2:+7.3f} | "
        f"MEAN={mean_m:+7.3f} | "
        f"MIN={min_m:+7.3f} | "
        f"?={variation:6.3f}"
    )

margins = np.array(all_margins)

print("\n" + "=" * 80)
print("GLOBAL SPOOF WINDOW STATISTICS")
print("=" * 80)

print(f"Total recordings : {len(session_results)}")
print(f"Total windows    : {len(margins)}")
print(f"Mean margin      : {np.mean(margins):+.4f}")
print(f"Median margin    : {np.median(margins):+.4f}")
print(f"Std deviation    : {np.std(margins):.4f}")
print(f"Minimum margin   : {np.min(margins):+.4f}")
print(f"Maximum margin   : {np.max(margins):+.4f}")

for threshold in [0, -1, -2, -4, -6]:
    count = int(np.sum(margins < threshold))
    pct = count / len(margins) * 100
    print(
        f"Below {threshold:+d}: "
        f"{count}/{len(margins)} ({pct:.1f}%)"
    )

print("\n" + "=" * 80)
print("SESSION-LEVEL STABILITY")
print("=" * 80)

means = np.array([x["mean"] for x in session_results])
mins = np.array([x["min"] for x in session_results])
variations = np.array([x["variation"] for x in session_results])

print(f"Mean of session means : {np.mean(means):+.4f}")
print(f"Median session mean   : {np.median(means):+.4f}")
print(f"Std of session means  : {np.std(means):.4f}")
print(f"Worst session minimum : {np.min(mins):+.4f}")
print(f"Mean window variation : {np.mean(variations):.4f}")
print(f"Max window variation  : {np.max(variations):.4f}")

print("\n" + "=" * 80)
print("THRESHOLD VIEW")
print("=" * 80)

for threshold in [0, -1, -2, -4, -6]:

    sessions_with_low_window = sum(
        x["min"] < threshold
        for x in session_results
    )

    sessions_with_low_mean = sum(
        x["mean"] < threshold
        for x in session_results
    )

    print(
        f"Threshold {threshold:+d} | "
        f"Any-window below: "
        f"{sessions_with_low_window}/{len(session_results)} | "
        f"Mean below: "
        f"{sessions_with_low_mean}/{len(session_results)}"
    )

print("\n" + "=" * 80)
print("IMPORTANT")
print("=" * 80)
print("""
This is a development baseline, not final model accuracy.

The purpose is to compare temporal AASIST behavior
between spoof and genuine recordings using the same
windowing and preprocessing procedure.
""")
