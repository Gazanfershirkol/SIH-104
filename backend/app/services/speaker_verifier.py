import logging
from pathlib import Path
from typing import Any, Dict, Optional, Union
import numpy as np
import soundfile as sf
import torch
from resemblyzer import VoiceEncoder, preprocess_wav

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PROFILE_DIR = PROJECT_ROOT / "audio" / "genuine_dev"


class SpeakerVerifier:
    """
    Speaker verification component comparing incoming audio against a trusted speaker centroid profile.
    Uses Resemblyzer VoiceEncoder.
    
    Hardened for runtime resilience:
    - Never crashes startup if reference profiles or weights are missing
    - Strictly avoids any automatic network/model downloads
    - Safely degrades to UNVERIFIED status without throwing unhandled exceptions
    - Guarantees AASIST analysis pipeline continues uninterrupted
    """

    def __init__(
        self,
        profile_dir: Optional[Union[Path, str]] = DEFAULT_PROFILE_DIR,
        threshold: float = 0.68,
        device: Optional[str] = None,
        weights_path: Optional[Union[Path, str]] = None,
    ):
        self.threshold = float(threshold)
        self.available = False
        self.status = "unverified"
        self.encoder: Optional[VoiceEncoder] = None
        self.profile: Optional[np.ndarray] = None

        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"

        # Validate local weight existence before loading (P1-B: strictly no surprise downloads)
        resolved_weights = Path(weights_path) if weights_path is not None else None
        if resolved_weights is None:
            try:
                import resemblyzer
                resolved_weights = Path(resemblyzer.__file__).resolve().parent / "pretrained.pt"
            except Exception:
                resolved_weights = None

        if resolved_weights is None or not resolved_weights.exists():
            logger.warning(
                "Speaker verification model weights not found locally; "
                "network download strictly prohibited. Degrading to UNAVAILABLE."
            )
            self.status = "unavailable"
            self.available = False
            return

        # Initialize voice encoder locally (P1-A: catch device/model load failures)
        try:
            self.encoder = VoiceEncoder(device, weights_fpath=resolved_weights, verbose=False)
        except Exception as exc:
            if device != "cpu":
                try:
                    logger.info("VoiceEncoder failed on %s; attempting CPU fallback...", device)
                    self.encoder = VoiceEncoder("cpu", weights_fpath=resolved_weights, verbose=False)
                except Exception as cpu_exc:
                    logger.warning(
                        "VoiceEncoder CPU fallback failed (%s). Degrading to UNAVAILABLE.",
                        type(cpu_exc).__name__,
                    )
                    self.encoder = None
            else:
                logger.warning(
                    "VoiceEncoder initialization failed (%s). Degrading to UNAVAILABLE.",
                    type(exc).__name__,
                )
                self.encoder = None

        if self.encoder is None:
            self.status = "unavailable"
            self.available = False
            return

        # Reference profile loading (P1-A: missing or degenerate files degrade safely)
        if profile_dir is None:
            logger.warning("No speaker profile directory specified; running in UNVERIFIED mode.")
            self.status = "unverified"
            self.available = False
            return

        self.profile_dir = Path(profile_dir)
        if not self.profile_dir.exists() or not self.profile_dir.is_dir():
            logger.warning(
                "Speaker profile directory missing or not a directory; running in UNVERIFIED mode."
            )
            self.status = "unverified"
            self.available = False
            return

        files = sorted(self.profile_dir.glob("*.wav"))
        if not files:
            logger.warning("No WAV files found in profile directory; running in UNVERIFIED mode.")
            self.status = "unverified"
            self.available = False
            return

        embeddings = []
        for path in files:
            try:
                wav = preprocess_wav(str(path))
                if wav is not None and len(wav) > 0:
                    emb = self.encoder.embed_utterance(wav)
                    norm = np.linalg.norm(emb)
                    if norm > 1e-6 and np.all(np.isfinite(emb)):
                        embeddings.append(emb / norm)
            except Exception as f_exc:
                logger.warning(
                    "Failed processing profile audio (%s): %s",
                    path.name,
                    type(f_exc).__name__,
                )

        if not embeddings:
            logger.warning("Could not extract valid embeddings from profile audio; running in UNVERIFIED mode.")
            self.status = "unverified"
            self.available = False
            return

        centroid = np.mean(embeddings, axis=0)
        norm = np.linalg.norm(centroid)
        if norm <= 1e-6 or not np.all(np.isfinite(centroid)):
            logger.warning("Degenerate speaker centroid profile; running in UNVERIFIED mode.")
            self.status = "unverified"
            self.available = False
            return

        self.profile = centroid / norm
        self.available = True
        self.status = "available"
        logger.info("Speaker profile successfully created from %d recordings.", len(embeddings))

    def analyze(self, audio_path: Union[Path, str]) -> Dict[str, Any]:
        """Analyze an audio file path. Safely catches file read/decoding errors."""
        try:
            audio, sample_rate = sf.read(str(audio_path))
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
        except Exception as exc:
            logger.warning(
                "Speaker verification file loading failed (%s); degrading to UNVERIFIED.",
                type(exc).__name__,
            )
            return {
                "similarity": 0.0,
                "match": False,
                "available": False,
                "status": "unverified",
            }

    def analyze_audio(self, audio: np.ndarray) -> Dict[str, Any]:
        """
        Analyze audio array against trusted speaker centroid.
        Guaranteed to catch inference errors and return controlled unverified response.
        Never raises exceptions to callers.
        """
        if not self.available or self.encoder is None or self.profile is None:
            return {
                "similarity": 0.0,
                "match": False,
                "available": False,
                "status": self.status or "unverified",
            }

        try:
            audio = np.asarray(audio, dtype=np.float32)
            if audio.size == 0 or not np.all(np.isfinite(audio)):
                return {
                    "similarity": 0.0,
                    "match": False,
                    "available": False,
                    "status": "unverified",
                }

            if audio.ndim > 1:
                audio = np.mean(audio, axis=1)

            wav = preprocess_wav(audio)
            if wav is None or len(wav) == 0:
                return {
                    "similarity": 0.0,
                    "match": False,
                    "available": False,
                    "status": "unverified",
                }

            embedding = self.encoder.embed_utterance(wav)
            norm = np.linalg.norm(embedding)
            if norm <= 1e-6 or not np.all(np.isfinite(embedding)):
                return {
                    "similarity": 0.0,
                    "match": False,
                    "available": False,
                    "status": "unverified",
                }

            embedding = embedding / norm
            similarity = float(np.dot(self.profile, embedding))
            if not np.isfinite(similarity):
                similarity = 0.0

            similarity = max(-1.0, min(1.0, similarity))
            match = bool(similarity >= self.threshold)

            return {
                "similarity": round(similarity, 4),
                "match": match,
                "available": True,
                "status": "available",
            }
        except Exception as exc:
            logger.warning(
                "Speaker verification inference error (%s); degrading to UNVERIFIED.",
                type(exc).__name__,
            )
            return {
                "similarity": 0.0,
                "match": False,
                "available": False,
                "status": "unverified",
            }

