import sys
from pathlib import Path

import soundfile as sf

sys.path.insert(0, str(Path(__file__).parent))

from aasist_detector import AASISTDetector
from risk_engine import RiskEngine
from temporal_risk_engine import TemporalRiskEngine


SAMPLE_RATE = 16000
WINDOW_SAMPLES = 64600


class VoxShieldDetector:

    def __init__(self):
        print("Initializing VoxShield detector...")

        self.aasist = AASISTDetector()
        self.risk_engine = RiskEngine()
        self.temporal_engine = TemporalRiskEngine(
            window_size=3
        )

        print("VoxShield detector ready.")

    def start_session(self):
        """Start a completely new call/session."""

        self.temporal_engine.reset()

        print("New VoxShield session started.")

    def analyze_audio(self, audio):
        """Analyze one AASIST-sized audio window."""

        aasist_result = self.aasist.analyze(audio)

        risk_result = self.risk_engine.analyze(
            aasist_result["margin"]
        )

        temporal_result = self.temporal_engine.analyze(
            risk_result["risk_score"]
        )

        return {
            "spoof_logit": aasist_result["spoof_logit"],
            "bona_fide_logit": aasist_result["bona_fide_logit"],
            "margin": aasist_result["margin"],
            "raw_risk": risk_result["risk_score"],
            "smoothed_risk": temporal_result["smoothed_risk"],
            "risk_level": temporal_result["risk_level"],
            "recommended_action": self.get_action(
                temporal_result["risk_level"]
            ),
        }

    @staticmethod
    def get_action(level):

        actions = {
            "LOW": "Continue normally",
            "MEDIUM": "Request additional verification",
            "HIGH": "Pause sensitive action and verify caller",
            "CRITICAL": "Block sensitive action and escalate",
        }

        return actions[level]


def load_audio(path):

    audio, sr = sf.read(
        path,
        dtype="float32",
    )

    if sr != SAMPLE_RATE:
        raise ValueError(
            f"Expected {SAMPLE_RATE} Hz, got {sr} Hz"
        )

    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    return audio


if __name__ == "__main__":

    detector = VoxShieldDetector()

    # ================================================
    # SESSION 1 - Genuine caller
    # ================================================

    detector.start_session()

    path = "audio/genuine/benchmark_genuine.flac"

    print("\n" + "=" * 70)
    print("SESSION 1 - GENUINE")
    print("=" * 70)

    audio = load_audio(path)

    if len(audio) >= WINDOW_SAMPLES:

        result = detector.analyze_audio(
            audio[:WINDOW_SAMPLES]
        )

        print("\nDetection result:")

        for key, value in result.items():
            print(f"{key:20}: {value}")

    # ================================================
    # SESSION 2 - Spoof caller
    # ================================================

    detector.start_session()

    path = "audio/spoof/benchmark_spoof_long.flac"

    print("\n" + "=" * 70)
    print("SESSION 2 - SPOOF")
    print("=" * 70)

    audio = load_audio(path)

    if len(audio) >= WINDOW_SAMPLES:

        result = detector.analyze_audio(
            audio[:WINDOW_SAMPLES]
        )

        print("\nDetection result:")

        for key, value in result.items():
            print(f"{key:20}: {value}")
