import numpy as np
import soundfile as sf
import torch
import onnxruntime as ort
ort.preload_dlls()

MODEL = "models/aasist/aasist.onnx"
AUDIO = "audio/genuine/genuine_test.wav"

TARGET_SAMPLES = 64600
TARGET_SR = 16000

print("Loading audio...")
audio, sr = sf.read(AUDIO, dtype="float32")

print(f"Original sample rate: {sr}")
print(f"Original shape: {audio.shape}")

if sr != TARGET_SR:
    raise ValueError(f"Expected {TARGET_SR} Hz, got {sr} Hz")

if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

if len(audio) < TARGET_SAMPLES:
    audio = np.pad(audio, (0, TARGET_SAMPLES - len(audio)))
else:
    audio = audio[:TARGET_SAMPLES]

audio = audio.astype(np.float32)

# AASIST expects [batch, 64600]
input_audio = audio[np.newaxis, :]

print(f"Model input shape: {input_audio.shape}")
print(f"Model input dtype: {input_audio.dtype}")

print("\nLoading AASIST...")
session = ort.InferenceSession(
    MODEL,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

print("Execution providers:", session.get_providers())

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

print("Input name:", input_name)
print("Output name:", output_name)

print("\nRunning inference...")
logits = session.run(
    [output_name],
    {input_name: input_audio},
)[0]

print("Raw logits:", logits)
print("Logits shape:", logits.shape)

print("\nAASIST inference completed successfully.")
