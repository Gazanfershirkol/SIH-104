from enum import Enum
import math
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, Field, field_validator, model_serializer


class ContextSource(str, Enum):
    UNTRUSTED_CLIENT = "untrusted_client"
    INTERNAL_TEST = "internal_test"
    SYSTEM_DEFAULT = "system_default"
    TRUSTED_INTEGRATION = "trusted_integration"


class ContextEvidence(BaseModel):
    value: float = Field(0.0, ge=0.0, le=1.0, description="Authoritative context risk prior applied to security decisions (0.0 to 1.0)")
    raw_client_value: Optional[float] = Field(None, description="Raw untrusted value provided by client, if any")
    source: ContextSource = Field(ContextSource.SYSTEM_DEFAULT, description="Origin / producer of the context signal")
    is_authoritative: bool = Field(False, description="Whether this context is trusted to affect security actions and rules")
    provenance: Optional[str] = Field(None, description="Audit provenance / trust rationale")

    @field_validator("value", "raw_client_value")
    @classmethod
    def _validate_finite_float(cls, v: Optional[float]) -> Optional[float]:
        if v is not None and not math.isfinite(float(v)):
            raise ValueError("Context risk value must be finite (NaN/Inf rejected).")
        return v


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


class TemporalDetail(BaseModel):
    state: str = Field(..., description="Categorical operational state: OK, INSUFFICIENT_EVIDENCE, DEGRADED, STREAM_INTERRUPTED")
    window_count: int = Field(..., description="Total number of window inputs processed")
    valid_window_count: int = Field(..., description="Total number of valid windows in active history")
    score_median: float = Field(..., description="Rolling median spoof score")
    score_p95: float = Field(..., description="Rolling 95th percentile spoof score")
    score_volatility: float = Field(..., description="Rolling score standard deviation")
    missing_window_fraction: float = Field(..., description="Fraction of missing windows")
    persistent_spoof_fraction: float = Field(..., description="Fraction of history with positive spoof logit margin")
    confidence: float = Field(..., description="Aggregated evidence confidence [0.0, 1.0]")
    latest_score: float = Field(..., description="Continuous model output score of latest window")


class ProsodyPitchDetail(BaseModel):
    voiced_frames: int = Field(..., description="Number of voiced frames detected")
    mean_hz: float = Field(..., description="Mean fundamental frequency (F0) in Hz")
    median_hz: float = Field(..., description="Median fundamental frequency (F0) in Hz")
    std_hz: float = Field(..., description="Standard deviation of fundamental frequency in Hz")
    min_hz: float = Field(..., description="Minimum fundamental frequency in Hz")
    max_hz: float = Field(..., description="Maximum fundamental frequency in Hz")
    range_hz: float = Field(..., description="Pitch range (max - min) in Hz")
    cv: float = Field(..., description="Pitch coefficient of variation (std / mean)")


class ProsodyEnergyDetail(BaseModel):
    mean_db: float = Field(..., description="Mean RMS energy in dB")
    median_db: float = Field(..., description="Median RMS energy in dB")
    std_db: float = Field(..., description="Standard deviation of RMS energy in dB")
    min_db: float = Field(..., description="Minimum RMS energy in dB")
    max_db: float = Field(..., description="Maximum RMS energy in dB")
    dynamic_range_db: float = Field(..., description="Dynamic range (max - min) in dB")


class ProsodyPausesDetail(BaseModel):
    total_duration_sec: float = Field(..., description="Total audio duration in seconds")
    voiced_duration_sec: float = Field(..., description="Estimated voiced duration in seconds")
    pause_duration_sec: float = Field(..., description="Estimated pause duration in seconds")
    pause_ratio: float = Field(..., description="Ratio of pause frames to total frames (0.0 to 1.0)")
    pause_count: int = Field(..., description="Number of distinct pause segments")
    median_pause_seconds: float = Field(..., description="Median pause duration in seconds")
    max_pause_seconds: float = Field(..., description="Maximum pause duration in seconds")


class ProsodyFeatures(BaseModel):
    pitch: ProsodyPitchDetail = Field(..., description="Fundamental frequency / pitch metrics")
    energy: ProsodyEnergyDetail = Field(..., description="Frame-level RMS energy and dynamics")
    pauses: ProsodyPausesDetail = Field(..., description="Pause distribution and silence metrics")
    speech_rate_proxy: float = Field(..., description="Onset energy peaks per active vocal second")
    estimated_speech_events: int = Field(..., description="Estimated syllable/onset speech event count")
    notes: List[str] = Field(default_factory=list, description="Diagnostic and interpretability notes")


class ProsodyDetail(BaseModel):
    available: bool = Field(..., description="Whether prosody behavioral analysis was successfully computed")
    anomaly_score: Optional[float] = Field(
        None,
        description="Prosody anomaly heuristic score (0.0 to 100.0); non-authoritative behavioral telemetry",
    )
    features: Optional[ProsodyFeatures] = Field(
        None,
        description="Detailed DSP acoustic and behavioral features; absent if unavailable",
    )
    is_authoritative: bool = Field(
        False,
        description="NON-AUTHORITATIVE: strictly False. Never used for security decisions, thresholds, or blocking",
    )
    description: str = Field(
        "NON-AUTHORITATIVE TELEMETRY ONLY - NOT USED FOR SECURITY DECISIONS",
        description="Explicit notice that prosody does not affect authentication or risk tier",
    )


class AnalysisResponse(BaseModel):
    filename: str = Field(..., description="Name of the analyzed audio file")
    aasist: AASISTDetail = Field(..., description="AASIST anti-spoofing detection metrics")
    speaker: SpeakerDetail = Field(..., description="Speaker verification metrics against trusted profile")
    context_risk: float = Field(..., description="Contextual threat prior applied to this analysis")
    context_evidence: Optional[ContextEvidence] = Field(
        None,
        description="Contextual threat evidence and trust provenance (additive telemetry)",
    )
    risk: RiskDetail = Field(..., description="Fused risk score and decision outcome")
    temporal: Optional[TemporalDetail] = Field(
        None,
        description="Temporal evidence aggregation (additive telemetry)",
    )
    prosody: Optional[ProsodyDetail] = Field(
        None,
        description="Prosody and behavioral analysis telemetry (non-authoritative; additive)",
    )
    nes2net: Optional["Nes2NetDetail"] = Field(
        None,
        description="Nes2Net-X shadow telemetry (additive; present only when VEYLIX_TWO_MODEL_POLICY=true)",
    )
    arbitration: Optional["ArbitrationDetail"] = Field(
        None,
        description="Evidence-arbitration shadow telemetry (additive; present only when VEYLIX_TWO_MODEL_POLICY=true)",
    )

    @model_serializer(mode="wrap")
    def _omit_none_shadow_blocks(self, handler) -> Dict[str, Any]:
        """Flag-off shape guarantee.

        AnalysisResponse declares additive fields that are None when not populated.
        FastAPI would otherwise serialize them as "nes2net": null / "arbitration": null /
        "temporal": null / "context_evidence": null / "prosody": null, which differs from
        the baseline response shape. Drop them whenever their value is None so the unpopulated
        payload has exactly the baseline keys; entries populated under streaming, prosody,
        or shadow flags are preserved untouched. Validation is unaffected.
        """
        data = handler(self)
        if data.get("context_evidence") is None:
            data.pop("context_evidence", None)
        if data.get("nes2net") is None:
            data.pop("nes2net", None)
        if data.get("arbitration") is None:
            data.pop("arbitration", None)
        if data.get("temporal") is None:
            data.pop("temporal", None)
        if data.get("prosody") is None:
            data.pop("prosody", None)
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
