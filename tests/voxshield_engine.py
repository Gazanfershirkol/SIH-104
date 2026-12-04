from dataclasses import dataclass


@dataclass
class VeylixRiskResult:
    risk_score: float
    risk_level: str
    spoof_risk: float
    speaker_match: float
    speaker_risk: float
    context_risk: float
    reasons: list[str]
    recommended_action: str


class VeylixRiskEngine:
    """
    Prototype multi-signal risk engine for VoxShield.

    IMPORTANT:
    risk_score is a prototype decision score, NOT a calibrated probability.
    """

    def __init__(
        self,
        speaker_match_threshold=0.68,
        high_risk_spoof_threshold=0.55,
    ):
        self.speaker_match_threshold = speaker_match_threshold
        self.high_risk_spoof_threshold = high_risk_spoof_threshold

    @staticmethod
    def clamp(value, minimum=0.0, maximum=1.0):
        return max(minimum, min(maximum, value))

    def speaker_to_risk(self, similarity):
        """
        Converts speaker similarity into identity-mismatch risk.

        High similarity = low identity risk.
        Low similarity = high identity risk.
        """
        similarity = self.clamp(similarity)

        if similarity >= self.speaker_match_threshold:
            return 0.0

        return self.clamp(
            (self.speaker_match_threshold - similarity)
            / self.speaker_match_threshold
        )

    def get_level(self, score):
        if score <= 30:
            return "LOW"
        elif score <= 60:
            return "MEDIUM"
        elif score <= 80:
            return "HIGH"
        else:
            return "CRITICAL"

    def analyze(
        self,
        aasist_risk,
        speaker_similarity,
        context_risk=0.0,
    ):
        """
        Inputs:
            aasist_risk: 0-100 prototype spoof risk
            speaker_similarity: 0-1
            context_risk: 0-1

        Fusion:
            55% anti-spoofing
            25% identity mismatch
            20% contextual risk
        """

        spoof_risk = self.clamp(aasist_risk / 100.0)
        speaker_risk = self.speaker_to_risk(speaker_similarity)
        context_risk = self.clamp(context_risk)

        # Base multi-signal fusion.
        base_score = (
            0.55 * spoof_risk
            + 0.25 * speaker_risk
            + 0.20 * context_risk
        )

        reasons = []

        if spoof_risk >= self.high_risk_spoof_threshold:
            reasons.append("AI-generated/spoof speech indicators detected")

        if speaker_similarity < self.speaker_match_threshold:
            reasons.append("Speaker identity mismatch detected")

        if context_risk >= 0.6:
            reasons.append("High-risk call context detected")

              # Safety rule 1:
        # High-risk context + speaker mismatch means possible human impersonation.
        if (
            speaker_similarity < self.speaker_match_threshold
            and context_risk >= 0.5
        ):
            base_score = max(base_score, 0.65)

            reasons.append(
                "Trusted speaker identity could not be verified"
            )

        # Safety rule 2:
        # Synthetic speech + trusted-speaker match is a strong voice-clone signal.
        if (
            spoof_risk >= self.high_risk_spoof_threshold
            and speaker_similarity >= self.speaker_match_threshold
            and context_risk >= 0.5
        ):
            base_score = max(base_score, 0.81)

            reasons.append(
                "Voice matches trusted speaker but shows synthetic-speech indicators"
            )

        # Safety rule 3:
        # Strong spoof evidence + high-risk context should never be LOW.
        if (
            spoof_risk >= 0.70
            and context_risk >= 0.6
        ):
            base_score = max(base_score, 0.75)

            reasons.append(
                "Strong synthetic-speech evidence combined with high-risk context"
            )

        score = round(base_score * 100, 2)
        level = self.get_level(score)

        if level == "LOW":
            action = "Continue normally"
        elif level == "MEDIUM":
            action = "Request additional verification"
        elif level == "HIGH":
            action = "Pause sensitive action and verify caller"
        else:
            action = "Block sensitive action and escalate"

        if not reasons:
            reasons.append("No significant impersonation indicators detected")

        return VeylixRiskResult(
            risk_score=score,
            risk_level=level,
            spoof_risk=round(spoof_risk * 100, 2),
            speaker_match=round(speaker_similarity, 4),
            speaker_risk=round(speaker_risk * 100, 2),
            context_risk=round(context_risk * 100, 2),
            reasons=reasons,
            recommended_action=action,
        )