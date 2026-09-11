import numpy as np
import soundfile as sf
import torch

from transformers import pipeline
from resemblyzer import VoiceEncoder, preprocess_wav


TEXT = (
    "This is a security test for VoxShield. "
    "Please verify the caller before approving any sensitive transaction."
)

REFERENCE_AUDIO = "audio/genuine_dev/genuine_dev_01.wav"
OUTPUT_AUDIO = "audio/synthetic/synthetic_test.wav"


print("Loading speaker encoder...")
encoder = VoiceEncoder()
reference_wav = preprocess_wav(REFERENCE_AUDIO)
speaker_embedding = encoder.embed_utterance(reference_wav)

print("Speaker embedding:", speaker_embedding.shape)

print("Loading SpeechT5...")
tts = pipeline(
    "text-to-speech",
    model="microsoft/speecht5_tts",
)

print("Generating synthetic speech...")

result = tts(
    TEXT,
    forward_params={
        "speaker_embeddings": torch.tensor(
            speaker_embedding,
            dtype=torch.float32
        ).unsqueeze(0)
    },
)

audio = result["audio"]

if isinstance(audio, torch.Tensor):
    audio = audio.cpu().numpy()

audio = np.asarray(audio)

if audio.ndim > 1:
    audio = np.squeeze(audio)

sample_rate = result["sampling_rate"]

print("Generated shape:", audio.shape)
print("Sample rate:", sample_rate)

sf.write(
    OUTPUT_AUDIO,
    audio,
    sample_rate,
)

print()
print("SUCCESS")
print("Saved:", OUTPUT_AUDIO)