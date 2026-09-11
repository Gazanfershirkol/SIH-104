import numpy as np
import soundfile as sf
import torch
import onnxruntime as ort

MODEL = "models/aasist/aasist.onnx"
AUDIO = "audio/genuine/genuine_test.wav"

TARGET_SAMPLES = 64600
TARGET_SR = 16000

ort.preload_dlls()

audio, sr = sf.read(AUDIO, dtype="float32")

if sr != TARGET_SR:
    raise ValueError(f"Expected {TARGET_SR} Hz, got {sr} Hz")

if audio.ndim > 1:
    audio = np.mean(audio, axis=1)

if len(audio) < TARGET_SAMPLES:
    audio = np.pad(audio, (0, TARGET_SAMPLES - len(audio)))
else:
    audio = audio[:TARGET_SAMPLES]

input_audio = audio[np.newaxis, :].astype(np.float32)

session = ort.InferenceSession(
    MODEL,
    providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
)

input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

logits = session.run(
    [output_name],
    {input_name: input_audio},
)[0][0]

bonafide_score = float(logits[1])

print("====================================")
print("        AASIST OFFICIAL SCORE")
print("====================================")
print(f"Logit 0:          {logits[0]:.6f}")
print(f"Logit 1:          {logits[1]:.6f}")
print(f"Bona fide score:  {bonafide_score:.6f}")
print("------------------------------------")

if bonafide_score >= 0:
    print("Model direction: MORE BONA FIDE")
else:
    print("Model direction: MORE SPOOF")

print("====================================")
