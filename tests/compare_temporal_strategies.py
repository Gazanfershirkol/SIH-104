import glob
import os
import numpy as np
import soundfile as sf
import torch
import onnxruntime as ort

MODEL = "models/aasist/aasist.onnx"
TARGET = 64600
SR = 16000
SHIFT = 16000

THRESHOLDS = [0, -1, -2, -4, -6]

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

def get_session_margins(session, input_name, output_name, path):
    audio, sr = sf.read(path, dtype="float32")

    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)

    if sr != SR or len(audio) < TARGET + SHIFT:
        return None

    w1 = audio[:TARGET]
    w2 = audio[SHIFT:SHIFT + TARGET]

    return np.array([
        get_margin(session, input_name, output_name, w1),
        get_margin(session, input_name, output_name, w2)
    ])

print("=" * 80)
print("VOXSHIELD - TEMPORAL STRATEGY COMPARISON")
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
spoof_files = sorted(glob.glob("audio/spoof_dev/*.wav"))

genuine_sessions = []
spoof_sessions = []

print("\nCollecting genuine session evidence...")

for path in genuine_files:
    margins = get_session_margins(
        session, input_name, output_name, path
    )
    if margins is not None:
        genuine_sessions.append(margins)

print("Collecting spoof session evidence...")

for path in spoof_files:
    margins = get_session_margins(
        session, input_name, output_name, path
    )
    if margins is not None:
        spoof_sessions.append(margins)

print(f"\nGenuine sessions: {len(genuine_sessions)}")
print(f"Spoof sessions  : {len(spoof_sessions)}")

def evaluate(strategy_name, threshold, genuine_values, spoof_values):
    genuine_alert = sum(x < threshold for x in genuine_values)
    spoof_detect = sum(x < threshold for x in spoof_values)

    genuine_total = len(genuine_values)
    spoof_total = len(spoof_values)

    fpr = genuine_alert / genuine_total * 100
    tpr = spoof_detect / spoof_total * 100
    fnr = 100 - tpr
    accuracy = (
        (genuine_total - genuine_alert) + spoof_detect
    ) / (genuine_total + spoof_total) * 100

    print(
        f"{strategy_name:<24} "
        f"{threshold:>8.1f} "
        f"{genuine_alert:>8}/{genuine_total:<3} "
        f"{spoof_detect:>8}/{spoof_total:<3} "
        f"{fpr:>7.1f}% "
        f"{fnr:>7.1f}% "
        f"{accuracy:>8.1f}%"
    )

print("\n" + "=" * 80)
print("STRATEGY 1 - CURRENT WINDOW")
print("=" * 80)

print(
    f"{'Strategy':<24} {'Thr':>8} "
    f"{'Genuine FP':>12} {'Spoof TP':>12} "
    f"{'FPR':>8} {'FNR':>8} {'Accuracy':>10}"
)
print("-" * 80)

genuine_current = [m[-1] for m in genuine_sessions]
spoof_current = [m[-1] for m in spoof_sessions]

for t in THRESHOLDS:
    evaluate(
        "Current window",
        t,
        genuine_current,
        spoof_current
    )

print("\n" + "=" * 80)
print("STRATEGY 2 - MEAN OF TWO WINDOWS")
print("=" * 80)

print(
    f"{'Strategy':<24} {'Thr':>8} "
    f"{'Genuine FP':>12} {'Spoof TP':>12} "
    f"{'FPR':>8} {'FNR':>8} {'Accuracy':>10}"
)
print("-" * 80)

genuine_mean = [float(np.mean(m)) for m in genuine_sessions]
spoof_mean = [float(np.mean(m)) for m in spoof_sessions]

for t in THRESHOLDS:
    evaluate(
        "Mean margin",
        t,
        genuine_mean,
        spoof_mean
    )

print("\n" + "=" * 80)
print("STRATEGY 3 - BOTH WINDOWS SUSPICIOUS")
print("=" * 80)

print(
    f"{'Strategy':<24} {'Thr':>8} "
    f"{'Genuine FP':>12} {'Spoof TP':>12} "
    f"{'FPR':>8} {'FNR':>8} {'Accuracy':>10}"
)
print("-" * 80)

for t in THRESHOLDS:

    genuine_values = [
        1 if np.all(m < t) else 0
        for m in genuine_sessions
    ]

    spoof_values = [
        1 if np.all(m < t) else 0
        for m in spoof_sessions
    ]

    genuine_fp = sum(genuine_values)
    spoof_tp = sum(spoof_values)

    fpr = genuine_fp / len(genuine_values) * 100
    tpr = spoof_tp / len(spoof_values) * 100
    fnr = 100 - tpr

    accuracy = (
        (len(genuine_values) - genuine_fp) + spoof_tp
    ) / (len(genuine_values) + len(spoof_values)) * 100

    print(
        f"{'Both windows':<24} "
        f"{t:>8.1f} "
        f"{genuine_fp:>8}/{len(genuine_values):<3} "
        f"{spoof_tp:>8}/{len(spoof_values):<3} "
        f"{fpr:>7.1f}% "
        f"{fnr:>7.1f}% "
        f"{accuracy:>8.1f}%"
    )

print("\n" + "=" * 80)
print("STRATEGY 4 - SUSPICIOUS WINDOW FRACTION")
print("=" * 80)

print("""
A session is considered suspicious when the fraction
of its two windows below the margin threshold reaches
the required persistence level.
""")

print(
    f"{'Rule':<30} "
    f"{'Genuine FP':>12} "
    f"{'Spoof TP':>12} "
    f"{'FPR':>8} "
    f"{'FNR':>8} "
    f"{'Accuracy':>10}"
)
print("-" * 80)

for t in [0, -2, -4]:

    for required in [1, 2]:

        genuine_alert = sum(
            np.sum(m < t) >= required
            for m in genuine_sessions
        )

        spoof_detect = sum(
            np.sum(m < t) >= required
            for m in spoof_sessions
        )

        fpr = genuine_alert / len(genuine_sessions) * 100
        tpr = spoof_detect / len(spoof_sessions) * 100
        fnr = 100 - tpr

        accuracy = (
            (len(genuine_sessions) - genuine_alert) + spoof_detect
        ) / (len(genuine_sessions) + len(spoof_sessions)) * 100

        print(
            f"{'Thr ' + str(t) + ', ' + str(required) + '/2 windows':<30} "
            f"{genuine_alert:>8}/{len(genuine_sessions):<3} "
            f"{spoof_detect:>8}/{len(spoof_sessions):<3} "
            f"{fpr:>7.1f}% "
            f"{fnr:>7.1f}% "
            f"{accuracy:>8.1f}%"
        )

print("\n" + "=" * 80)
print("SESSION DISTRIBUTION")
print("=" * 80)

print("\nGenuine session means:")
print(
    "  min    =",
    f"{min(genuine_mean):+.3f}",
    "\n  median =",
    f"{np.median(genuine_mean):+.3f}",
    "\n  mean   =",
    f"{np.mean(genuine_mean):+.3f}",
    "\n  max    =",
    f"{max(genuine_mean):+.3f}"
)

print("\nSpoof session means:")
print(
    "  min    =",
    f"{min(spoof_mean):+.3f}",
    "\n  median =",
    f"{np.median(spoof_mean):+.3f}",
    "\n  mean   =",
    f"{np.mean(spoof_mean):+.3f}",
    "\n  max    =",
    f"{max(spoof_mean):+.3f}"
)

print("\n" + "=" * 80)
print("IMPORTANT")
print("=" * 80)
print("""
These are development-set comparisons.

They are NOT final production accuracy.

The goal is to identify a temporal evidence strategy
that reduces false alarms from unstable individual
AASIST windows while retaining spoof detection.
""")
