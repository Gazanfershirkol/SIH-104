import numpy as np
import soundfile as sf
import torch
import onnxruntime as ort

MODEL = "models/aasist/aasist.onnx"
AUDIO = "audio/spoof/benchmark_spoof.flac"

TARGET_SAMPLES = 64600
TARGET_SR = 16000

# Load CUDA libraries through the PyTorch environment
ort.preload_dlls()

print("Loading audio...")
audio, sr = sf.read(AUDIO, dtype="float32")

if sr != TARGET_SR:
    raise ValueError(f"Expected {TARGET_SR} Hz, got {sr} Hz")

if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

# Match AASIST's deterministic 64,600-sample input
if len(audio) < TARGET_SAMPLES:
    audio = np.pad(audio, (0, TARGET_SAMPLES - len(audio)))
else:
    audio = audio[:TARGET_SAMPLES]

input_audio = audio[np.newaxis, :].astype(np.float32)

print(f"Audio shape: {input_audio.shape}")

session = ort.InferenceSession(
    MODEL,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

print("Execution providers:", session.get_providers())

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

logits = session.run(
    [output_name],
    {input_name: input_audio},
)[0][0]

print("\nRaw logits:")
print(logits)

# Stable softmax
shifted = logits - np.max(logits)
exp_logits = np.exp(shifted)
probs = exp_logits / np.sum(exp_logits)

spoof_prob = float(probs[0])
bonafide_prob = float(probs[1])

print("\nClass probabilities:")
print(f"Spoof:     {spoof_prob:.6f} ({spoof_prob * 100:.2f}%)")
print(f"Bona fide: {bonafide_prob:.6f} ({bonafide_prob * 100:.2f}%)")

if bonafide_prob >= spoof_prob:
    verdict = "BONA FIDE"
else:
    verdict = "SPOOF"

print(f"\nPrediction: {verdict}")
