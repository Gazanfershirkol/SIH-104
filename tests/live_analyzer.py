from backend.app.services.aasist_detector import AASISTDetector
from backend.app.services.speaker_verifier import SpeakerVerifier
from backend.app.services.veylix_risk_engine import VeylixRiskEngine


class VeylixAnalyzer:

    def __init__(self):

        print("\nInitializing VEYLIX...\n")

        self.aasist = AASISTDetector()

        self.speaker = SpeakerVerifier()

        self.engine = VeylixRiskEngine()

        print("\nVEYLIX initialization complete.\n")

    def analyze(
        self,
        audio_path,
        context_risk=0.0,
    ):

        import soundfile as sf

        print("=" * 60)
        print("VEYLIX ANALYSIS")
        print("=" * 60)

        audio, sample_rate = sf.read(audio_path)

        print(
            f"Audio: {len(audio) / sample_rate:.2f}s"
        )

        # -----------------------------
        # AASIST
        # -----------------------------

        aasist_result = self.aasist.analyze(audio)

        aasist_margin = aasist_result["margin"]

        # Same prototype conversion used earlier.
        import math

        aasist_risk = (
            1.0 /
            (1.0 + math.exp(aasist_margin))
        ) * 100

        # -----------------------------
        # Speaker verification
        # -----------------------------

        speaker_result = self.speaker.analyze(
            audio_path
        )

        similarity = speaker_result["similarity"]

        # -----------------------------
        # Fusion
        # -----------------------------

        result = self.engine.analyze(
            aasist_risk=aasist_risk,
            speaker_similarity=similarity,
            context_risk=context_risk,
        )

        # -----------------------------
        # Display
        # -----------------------------

        print("\nAASIST")
        print(f"  Margin: {aasist_margin:.4f}")
        print(f"  Spoof risk: {aasist_risk:.2f}/100")

        print("\nSpeaker Verification")
        print(f"  Similarity: {similarity:.4f}")
        print(
            f"  Match: {'YES' if speaker_result['match'] else 'NO'}"
        )

        print("\nContext")
        print(
            f"  Risk: {context_risk * 100:.2f}/100"
        )

        print("\nFINAL VEYLIX RESULT")
        print("-" * 60)

        print(
            f"Risk score: {result.risk_score}/100"
        )

        print(
            f"Risk level: {result.risk_level}"
        )

        print("\nReasons:")

        for reason in result.reasons:
            print(f"  - {reason}")

        print("\nRecommended action:")
        print(
            f"  {result.recommended_action}"
        )

        print("=" * 60)

        return result