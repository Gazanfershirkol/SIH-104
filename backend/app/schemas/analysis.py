from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, model_serializer


class AASISTDetail(BaseModel):
    spoof_logit: float = Field(..., description="Raw logit for spoof/synthetic class")
    bona_fide_logit: float = Field(..., description="Raw logit for bona fide class")
    margin: float = Field(..., description="Margin (bona_fide_logit - spoof_logit)")
    spoof_risk: float = Field(..., description="Sigmoid spoof risk score (0 to 100)")


class SpeakerDetail(BaseModel):
    similarity: float = Field(..., description="Cosine similarity to trusted speaker centroid (0 to 1)")
    match: bool = Field(..., description="Boolean indicating whether similarity meets the threshold")
    available: bool = Field(True, description="Whether speaker verification was operational for this sample")
    status: str = Field("available", description="Operational status: available | unverified | unavailable")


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
    nes2net: Optional["Nes2NetDetail"] = Field(
        None,
        description="Nes2Net-X shadow telemetry (additive; present only when VOXSHIELD_TWO_MODEL_POLICY=true)",
    )
    arbitration: Optional["ArbitrationDetail"] = Field(
        None,
        description="Evidence-arbitration shadow telemetry (additive; present only when VOXSHIELD_TWO_MODEL_POLICY=true)",
    )

    @model_serializer(mode="wrap")
    def _omit_none_shadow_blocks(self, handler) -> Dict[str, Any]:
        """Flag-off shape guarantee.

        AnalysisResponse declares two additive (shadow) fields that are None
        when VOXSHIELD_TWO_MODEL_POLICY=false. FastAPI would otherwise serialize
        them as "nes2net": null / "arbitration": null, which differs from the
        baseline response shape. Drop them whenever their value is None so the
        flag-off payload has exactly the baseline keys; entries populated under
        the shadow flag are preserved untouched. Validation is unaffected.
        """
        data = handler(self)
        if data.get("nes2net") is None:
            data.pop("nes2net", None)
        if data.get("arbitration") is None:
            data.pop("arbitration", None)
        return data


class Nes2NetDetail(BaseModel):
    margin: Optional[float] = Field(
        None,
        description="Nes2Net-X margin (logit[1]-logit[0]); lower = more spoof evidence; absent when DEGRADED",
    )
    available: bool = Field(..., description="True when the sidecar returned a valid margin for this window")


class ArbitrationDetail(BaseModel):
    state: Optional[str] = Field(None, description="Evidence state S1/S2/S3/S4 (empty when DEGRADED)")
    decision: str = Field(
        ...,
        description="CONTINUE | VERIFY | BLOCK_CAND | BLOCK | DEGRADED (shadow mode); "
        "BLOCK_SIMULATED | BLOCK_CAND_SIMULATED | VERIFY | CONTINUE | DEGRADED (canary mode)",
    )
    mode: str = Field(
        "shadow",
        description="'shadow' (raw decision telemetry) or 'canary' (real decision logic, "
        "BLOCK* simulated, no real block). 'active' does not exist.",
    )
    persistent_s2: Optional[bool] = Field(None, description="Telemetry: current BLOCK_CAND run reached the 3-window floor")
    isolated_disagreement: Optional[bool] = Field(None, description="Telemetry: latest S3/S4 or downgraded BLOCK_CAND window is isolated")
