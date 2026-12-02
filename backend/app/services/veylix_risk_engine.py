"""
VEYLIX Risk Fusion and Decision Engine.

Deterministic multi-signal risk fusion policy layer.
Combines anti-spoof evidence (AASIST), speaker similarity evidence, and
authoritative contextual threat priors.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from ..schemas.analysis import ContextEvidence, ContextSource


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
    context_evidence: Optional[ContextEvidence] = None


class VeylixRiskEngine:
    """
    Deterministic multi-signal risk fusion engine for VEYLIX.

    IMPORTANT:
    risk_score is a deterministic policy score, NOT a calibrated posterior probability.
    """

    def __init__(
        self,
        speaker_match_threshold: float = 0.68,
        high_risk_spoof_threshold: float = 0.55,
    ):
        self.speaker_match_threshold = speaker_match_threshold
        self.high_risk_spoof_threshold = high_risk_spoof_threshold

    @staticmethod
    def clamp(value: float, minimum: float = 0.0, maximum: float = 1.0) -> float:
        return max(minimum, min(maximum, float(value)))

    def speaker_to_risk(self, similarity: float) -> float:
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

    def get_level(self, score: float) -> str:
        if score <= 30.0:
            return "LOW"
        elif score <= 60.0:
            return "MEDIUM"
        elif score <= 80.0:
            return "HIGH"
        else:
            return "CRITICAL"

    def analyze(
        self,
        aasist_risk: float,
        speaker_similarity: float,
        context_risk: float = 0.0,
        context_evidence: Optional[ContextEvidence] = None,
    ) -> VeylixRiskResult:
        """
        Multi-signal fusion with security-hardened context verification.

        Inputs:
            aasist_risk: 0-100 anti-spoof risk
            speaker_similarity: 0-1 cosine similarity to trusted profile
            context_risk: fallback raw numeric prior (0.0 to 1.0)
            context_evidence: structured ContextEvidence carrying authoritative provenance

        Security Property:
            Untrusted client context is strictly non-authoritative.
            If context_evidence.is_authoritative is False, effective_context_risk = 0.0.
            Untrusted context cannot trigger safety overrides or force CRITICAL actions.

        Fusion Weights (unchanged):
            55% anti-spoofing
            25% identity mismatch
            20% authoritative contextual risk

        Anti-Dilution Invariant (MATCH != SAFE):
            A matching speaker (speaker_risk == 0) and absent context must not
            attenuate synthetic speech evidence below its standalone detector
            severity when spoof_risk >= high_risk_spoof_threshold.
        """
        spoof_risk = self.clamp(aasist_risk / 100.0)
        speaker_risk = self.speaker_to_risk(speaker_similarity)

        # Context boundary hardening:
        # Determine authoritative effective context risk
        resolved_evidence: Optional[ContextEvidence] = None
        if context_evidence is not None:
            resolved_evidence = context_evidence
            if context_evidence.is_authoritative:
                effective_context_risk = self.clamp(context_evidence.value)
            else:
                # Untrusted client context or unavailable context: authoritative contribution is 0.0
                effective_context_risk = 0.0
        else:
            # Internal direct caller path without explicit ContextEvidence
            effective_context_risk = self.clamp(context_risk)
            resolved_evidence = ContextEvidence(
                value=effective_context_risk,
                source=ContextSource.INTERNAL_TEST,
                is_authoritative=True,
                provenance="Internal direct caller parameter",
            )

        # Base multi-signal fusion
        base_score = (
            0.55 * spoof_risk
            + 0.25 * speaker_risk
            + 0.20 * effective_context_risk
        )

        # Anti-dilution invariant (MATCH != SAFE):
        # When spoof evidence meets or exceeds the spoof detection threshold,
        # a matching speaker (speaker_risk == 0) and absent context must not
        # attenuate synthetic speech evidence below its standalone detector severity.
        if spoof_risk >= self.high_risk_spoof_threshold:
            base_score = max(base_score, spoof_risk)

        reasons: list[str] = []

        if spoof_risk >= self.high_risk_spoof_threshold:
            reasons.append("AI-generated/spoof speech indicators detected")

        if speaker_similarity < self.speaker_match_threshold:
            reasons.append("Speaker identity mismatch detected")

        if effective_context_risk >= 0.6:
            reasons.append("High-risk call context detected")

        # Safety rule 1:
        # High-risk authoritative context + speaker mismatch indicates possible human impersonation.
        if (
            speaker_similarity < self.speaker_match_threshold
            and effective_context_risk >= 0.5
        ):
            base_score = max(base_score, 0.65)
            reasons.append("Trusted speaker identity could not be verified")

        # Safety rule 2:
        # Synthetic speech + trusted-speaker match + authoritative high-risk context is a voice-clone signal.
        if (
            spoof_risk >= self.high_risk_spoof_threshold
            and speaker_similarity >= self.speaker_match_threshold
            and effective_context_risk >= 0.5
        ):
            base_score = max(base_score, 0.81)
            reasons.append(
                "Voice matches trusted speaker but shows synthetic-speech indicators"
            )

        # Safety rule 3:
        # Strong spoof evidence + authoritative high-risk context should never be LOW.
        if (
            spoof_risk >= 0.70
            and effective_context_risk >= 0.6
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
            context_risk=round(effective_context_risk * 100, 2),
            reasons=reasons,
            recommended_action=action,
            context_evidence=resolved_evidence,
        )


# Backward compatibility aliases
VoxShieldResult = VeylixRiskResult
VoxShieldEngine = VeylixRiskEngine
