from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from resemblyzer import VoiceEncoder, preprocess_wav

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROFILE_DIR = PROJECT_ROOT / "audio" / "genuine_dev"


class SpeakerVerifier:
    """
    Speaker verification component comparing incoming audio against a trusted speaker centroid profile.
    Uses Resemblyzer VoiceEncoder.
    """

    def __init__(
        self,
        profile_dir=DEFAULT_PROFILE_DIR,
        threshold=0.68,
        device=None,
    ):
        self.profile_dir = Path(profile_dir)
        self.threshold = threshold

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        print(f"Loading speaker encoder on {device}...")
        self.encoder = VoiceEncoder(device)

        print("Building trusted speaker profile...")
        files = sorted(self.profile_dir.glob("*.wav"))

        if not files:
            raise RuntimeError(
                f"No WAV files found in {self.profile_dir}"
            )

        embeddings = []
        for path in files:
            wav = preprocess_wav(str(path))
            embedding = self.encoder.embed_utterance(wav)
            embeddings.append(embedding)

        self.profile = np.mean(embeddings, axis=0)
        self.profile = self.profile / np.linalg.norm(self.profile)

        print(f"Speaker profile created from {len(files)} recordings")

    def analyze(self, audio_path):
        audio, sample_rate = sf.read(audio_path)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        audio = audio.astype(np.float32)

        if sample_rate != 16000:
            import librosa
            audio = librosa.resample(
                audio,
                orig_sr=sample_rate,
                target_sr=16000,
            ).astype(np.float32)

        return self.analyze_audio(audio)

    def analyze_audio(self, audio):
        audio = np.asarray(audio, dtype=np.float32)

        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        wav = preprocess_wav(audio)
        embedding = self.encoder.embed_utterance(wav)
        embedding = embedding / np.linalg.norm(embedding)

        similarity = float(np.dot(self.profile, embedding))
        match = similarity >= self.threshold

        return {
            "similarity": round(similarity, 4),
            "match": match,
        }
