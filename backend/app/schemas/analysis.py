from typing import List
from pydantic import BaseModel, Field


class AASISTDetail(BaseModel):
    spoof_logit: float = Field(..., description="Raw logit for spoof/synthetic class")
    bona_fide_logit: float = Field(..., description="Raw logit for bona fide class")
    margin: float = Field(..., description="Margin (bona_fide_logit - spoof_logit)")
    spoof_risk: float = Field(..., description="Sigmoid spoof risk score (0 to 100)")


class SpeakerDetail(BaseModel):
    similarity: float = Field(..., description="Cosine similarity to trusted speaker centroid (0 to 1)")
    match: bool = Field(..., description="Boolean indicating whether similarity meets the threshold")


class RiskDetail(BaseModel):
    score: float = Field(..., description="Composite risk decision score (0 to 100)")
    level: str = Field(..., description="Qualitative risk tier: LOW, MEDIUM, HIGH, CRITICAL")
    reasons: List[str] = Field(..., description="Explainable decision rationale indicators")
    recommended_action: str = Field(..., description="Recommended defensive action")


class AnalysisResponse(BaseModel):
    filename: str = Field(..., description="Name of the analyzed audio file")
    aasist: AASISTDetail = Field(..., description="AASIST anti-spoofing detection metrics")
    speaker: SpeakerDetail = Field(..., description="Speaker verification metrics against trusted profile")
    context_risk: float = Field(..., description="Contextual threat prior applied to this analysis")
    risk: RiskDetail = Field(..., description="Fused risk score and decision outcome")
