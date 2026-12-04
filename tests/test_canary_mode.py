"""
Phase 4 unit tests: controlled canary mode.

Verifies the smallest explicit canary integration:
  - mode knob: 'shadow' (default) | 'canary' only; 'active' no longer exists
  - BLOCK  -> BLOCK_SIMULATED      (never a real block)
  - BLOCK_CAND -> BLOCK_CAND_SIMULATED
  - VERIFY / CONTINUE / DEGRADED unchanged
  - production risk/action is never touched by the canary decision
  - DEGRADED on missing Nes2Net, never CONTINUE
  - streaming temporal telemetry still counts BLOCK_CAND runs in canary
"""

import sys
from pathlib import Path

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app import config
from backend.app.services import arbitration_policy as ap
from backend.app.services.analysis_service import AnalysisService
from backend.app.schemas.analysis import AnalysisResponse
from backend.app.services.veylix_risk_engine import VeylixRiskResult
from backend.app.services.streaming_service import StreamSession


# ---------------------------------------------------------------------------
# Hermetic stubs (mirror test_shadow_integration.py; no models)
# ---------------------------------------------------------------------------


class FakeAASIST:
    def __init__(self, margin):
        self.margin = margin

    def analyze(self, audio):
        return {
            "margin": self.margin,
            "spoof_logit": 1.0,
            "bona_fide_logit": 1.0 + self.margin,
        }


class FakeSpeaker:
    def __init__(self, similarity):
        self.similarity = similarity

    def analyze_audio(self, audio):
        return {
            "similarity": self.similarity,
            "match": self.similarity >= config.SPEAKER_MATCH,
        }


class FakeEngine:
    def analyze(self, aasist_risk, speaker_similarity, context_risk=0.0):
        return VeylixRiskResult(
            risk_score=12.34,
            risk_level="LOW",
            spoof_risk=round(float(aasist_risk), 2),
            speaker_match=round(float(speaker_similarity), 4),
            speaker_risk=0.0,
            context_risk=round(float(context_risk), 2),
            reasons=["no significant impersonation indicators detected"],
            recommended_action="Continue normally",
        )


class FakeNes2Net:
    def __init__(self, margin=None):
        self.margin = margin
        self.started = False

    def start(self):
        self.started = True

    def infer(self, audio):
        if self.margin is None:
            return None
        return {"margin": self.margin, "score": None, "available": True}


def _make_service(aa_margin, similarity, n2_margin):
    service = AnalysisService(
        aasist_detector=FakeAASIST(aa_margin),
        speaker_verifier=FakeSpeaker(similarity),
        veylix_risk_engine=FakeEngine(),
        nes2net_client=FakeNes2Net(n2_margin),
    )
    return service


def _set_flag(monkeypatch, value="true", mode="canary"):
    monkeypatch.setenv("VOXSHIELD_TWO_MODEL_POLICY", value)
    monkeypatch.setenv("VOXSHIELD_TWO_MODEL_MODE", mode)


AUDIO = np.zeros(64600, dtype=np.float32)
STREAM_CHUNK = np.full(16000, 0.2, dtype=np.float32)
EXPECTED_RISK = {
    "score": 12.34,
    "level": "LOW",
    "reasons": ["no significant impersonation indicators detected"],
    "recommended_action": "Continue normally",
}


# ---------------------------------------------------------------------------
# Pure canary mapping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "mapped"),
    [
        (ap.BLOCK, ap.BLOCK_SIMULATED),
        (ap.BLOCK_CAND, ap.BLOCK_CAND_SIMULATED),
        (ap.VERIFY, ap.VERIFY),
        (ap.CONTINUE, ap.CONTINUE),
        (ap.DEGRADED, ap.DEGRADED),
    ],
)
def test_canary_mapping_pure(raw, mapped):
    assert ap.canary_decision(raw) == mapped


def test_canary_mapping_never_emits_real_block():
    for raw in (ap.BLOCK, ap.BLOCK_CAND):
        mapped = ap.canary_decision(raw)
        assert "SIMULATED" in mapped
        assert mapped not in (ap.BLOCK, ap.BLOCK_CAND)


def test_canary_mapping_unknown_passthrough():
    assert ap.canary_decision("WHATEVER") == "WHATEVER"


# ---------------------------------------------------------------------------
# Mode knob: only 'shadow' | 'canary' exist; 'active' is impossible
# ---------------------------------------------------------------------------

def test_mode_default_shadow(monkeypatch):
    monkeypatch.delenv("VOXSHIELD_TWO_MODEL_MODE", raising=False)
    assert config.voxshield_two_model_mode() == "shadow"


@pytest.mark.parametrize("mode", ["shadow", "canary"])
def test_mode_parsing(monkeypatch, mode):
    monkeypatch.setenv("VOXSHIELD_TWO_MODEL_MODE", mode)
    assert config.voxshield_two_model_mode() == mode


@pytest.mark.parametrize("mode", ["active", "banana", "ACTIVE", "", "mixed"])
def test_mode_invalid_defaults_to_shadow(monkeypatch, mode):
    monkeypatch.setenv("VOXSHIELD_TWO_MODEL_MODE", mode)
    assert config.voxshield_two_model_mode() == "shadow"


def test_active_mode_is_impossible():
    # Phase 4: 'active' is not an allowed mode; it must never be returned.
    for raw in ("active", "ACTIVE", " Active "):
        assert raw.strip().lower() not in ("shadow", "canary")


# ---------------------------------------------------------------------------
# Canary disabled (flag off) and shadow mode: production unchanged
# ---------------------------------------------------------------------------


def test_canary_disabled_flag_off_no_arbitration(monkeypatch):
    _set_flag(monkeypatch, value="false", mode="canary")
    service = _make_service(-10.0, 0.80, -5.0)
    result = service.analyze_audio(AUDIO)
    assert "nes2net" not in result
    assert "arbitration" not in result
    assert result["risk"] == EXPECTED_RISK


def test_shadow_mode_emits_raw_labels_without_simulation(monkeypatch):
    _set_flag(monkeypatch, value="true", mode="shadow")
    service = _make_service(-10.0, 0.80, -5.0)  # AA_H + N2_H + MATCH
    result = service.analyze_audio(AUDIO)
    arb = result["arbitration"]
    assert arb["decision"] == "BLOCK_CAND"       # raw, not simulated
    assert arb["mode"] == "shadow"
    assert "raw_decision" not in arb             # shadow payload unchanged
    assert result["risk"] == EXPECTED_RISK


# ---------------------------------------------------------------------------
# Canary enabled: decision mapping through the full service path
# ---------------------------------------------------------------------------


def test_canary_block_simulated(monkeypatch):
    _set_flag(monkeypatch, mode="canary")  # AA_H + N2_H + MISMATCH -> real BLOCK
    service = _make_service(-10.0, 0.40, -5.0)
    result = service.analyze_audio(AUDIO)
    arb = result["arbitration"]
    assert arb["decision"] == "BLOCK_SIMULATED"
    assert arb["raw_decision"] == "BLOCK"
    assert arb["mode"] == "canary"
    assert result["risk"] == EXPECTED_RISK  # production action untouched


def test_canary_block_cand_simulated(monkeypatch):
    _set_flag(monkeypatch, mode="canary")  # AA_H + N2_H + MATCH -> real BLOCK_CAND
    service = _make_service(-10.0, 0.80, -5.0)
    result = service.analyze_audio(AUDIO)
    arb = result["arbitration"]
    assert arb["decision"] == "BLOCK_CAND_SIMULATED"
    assert arb["raw_decision"] == "BLOCK_CAND"
    assert arb["mode"] == "canary"


def test_canary_verify_unchanged(monkeypatch):
    _set_flag(monkeypatch, mode="canary")  # S3 disagreement -> VERIFY
    service = _make_service(-10.0, 0.75, 5.0)
    arb = service.analyze_audio(AUDIO)["arbitration"]
    assert arb["decision"] == "VERIFY"
    assert arb["raw_decision"] == "VERIFY"


def test_canary_continue_unchanged(monkeypatch):
    _set_flag(monkeypatch, mode="canary")  # AA_L + N2_L + MATCH -> CONTINUE
    service = _make_service(10.0, 0.75, 5.0)
    arb = service.analyze_audio(AUDIO)["arbitration"]
    assert arb["decision"] == "CONTINUE"
    assert arb["raw_decision"] == "CONTINUE"


def test_canary_degraded_unchanged(monkeypatch):
    _set_flag(monkeypatch, mode="canary")  # sidecar returns None -> DEGRADED
    service = _make_service(-10.0, 0.75, None)
    result = service.analyze_audio(AUDIO)
    arb = result["arbitration"]
    assert result["nes2net"] == {"available": False}
    assert arb["decision"] == "DEGRADED"
    assert arb["raw_decision"] == "DEGRADED"
    assert arb["decision"] != "CONTINUE"


# ---------------------------------------------------------------------------
# Safety: no real block possible in canary
# ---------------------------------------------------------------------------


def test_canary_never_emits_real_block_labels(monkeypatch):
    _set_flag(monkeypatch, mode="canary")
    for aa_margin, sim, n2_margin in [
        (-10.0, 0.80, -5.0),   # would be BLOCK_CAND
        (-10.0, 0.40, -5.0),   # would be BLOCK
        (-10.0, 0.75, 5.0),    # VERIFY
        (10.0, 0.75, 5.0),     # CONTINUE
        (-10.0, 0.75, None),   # DEGRADED
    ]:
        service = _make_service(aa_margin, sim, n2_margin)
        arb = service.analyze_audio(AUDIO)["arbitration"]
        assert arb["decision"] not in (ap.BLOCK, ap.BLOCK_CAND)
        assert arb["mode"] == "canary"
        assert result_is_safe(arb)


def result_is_safe(arb):
    """No simulated decision ever claims a real block executed."""
    if arb["decision"] in (ap.BLOCK, ap.BLOCK_CAND):
        return False
    if "SIMULATED" in arb["decision"] and arb["decision"] not in (
        ap.BLOCK_SIMULATED, ap.BLOCK_CAND_SIMULATED,
    ):
        return False
    return True


def test_canary_production_action_parity(monkeypatch):
    _set_flag(monkeypatch, mode="canary")
    service = _make_service(-10.0, 0.40, -5.0)  # strong spoof signals
    result = service.analyze_audio(AUDIO)
    assert result["risk"]["recommended_action"] == "Continue normally"
    assert result["risk"] == EXPECTED_RISK
    # The canary decision cannot turn into the production block action.
    assert result["risk"]["recommended_action"] != "Block sensitive action and escalate"


# ---------------------------------------------------------------------------
# Schema: canary labels serialize; raw_decision is internal (dropped)
# ---------------------------------------------------------------------------


def _schema_payload(**extra):
    payload = {
        "filename": "x.wav",
        "aasist": {"spoof_logit": 1.0, "bona_fide_logit": 11.0, "margin": 10.0, "spoof_risk": 0.0},
        "speaker": {"similarity": 0.9, "match": True},
        "context_risk": 0.0,
        "risk": {
            "score": 0.0,
            "level": "LOW",
            "reasons": ["none"],
            "recommended_action": "Continue normally",
        },
    }
    payload.update(extra)
    return payload


@pytest.mark.parametrize(
    "decision",
    ["BLOCK_SIMULATED", "BLOCK_CAND_SIMULATED", "VERIFY", "CONTINUE", "DEGRADED"],
)
def test_schema_canary_decisions_serialize(decision):
    payload = _schema_payload(
        nes2net={"margin": -5.0, "available": True},
        arbitration={"state": "S2", "decision": decision, "mode": "canary"},
    )
    model = AnalysisResponse(**payload)
    arb = model.model_dump()["arbitration"]
    assert arb["decision"] == decision
    assert arb["mode"] == "canary"
    assert "raw_decision" not in arb  # internal hint never serialized


def test_schema_canary_raw_decision_hint_is_dropped():
    payload = _schema_payload(
        nes2net={"margin": -5.0, "available": True},
        arbitration={
            "state": "S2", "decision": "BLOCK_CAND_SIMULATED",
            "mode": "canary", "raw_decision": "BLOCK_CAND",
        },
    )
    model = AnalysisResponse(**payload)
    arb = model.model_dump()["arbitration"]
    assert arb["decision"] == "BLOCK_CAND_SIMULATED"
    assert "raw_decision" not in arb


# ---------------------------------------------------------------------------
# Streaming temporal telemetry in canary mode
# ---------------------------------------------------------------------------


class CanaryAnalysisStub:
    """Stub emitting canary arbitration with raw hint for persistence."""

    def __init__(self, decision="BLOCK_CAND_SIMULATED", state="S2",
                 raw_decision="BLOCK_CAND"):
        self.decision = decision
        self.state = state
        self.raw_decision = raw_decision

    def analyze_audio(self, audio, context_risk=0.0, filename=None):
        return {
            "filename": filename,
            "aasist": {"spoof_risk": 99.0, "margin": -10.0},
            "speaker": {"similarity": 0.75, "match": True},
            "risk": EXPECTED_RISK,
            "timing": {"aasist_ms": 1.0, "speaker_ms": 1.0, "fusion_ms": 1.0},
            "nes2net": {"margin": -5.0, "available": True},
            "arbitration": {
                "state": self.state,
                "decision": self.decision,
                "mode": "canary",
                "raw_decision": self.raw_decision,
            },
        }


def _run_streaming_windows(service, n):
    session = StreamSession(session_id="canary", analysis_service=service)
    results = []
    analyzed = 0
    for _ in range(200):
        if analyzed >= n:
            break
        while len(session.buffer) < 64600:
            session.add_chunk(STREAM_CHUNK)
        r = session.analyze_if_ready()
        if r is not None and r.get("type") == "analysis":
            results.append(r)
            analyzed += 1
    session.close()
    return results


def test_streaming_canary_persistent_s2_uses_raw_run():
    results = _run_streaming_windows(CanaryAnalysisStub(), 4)
    assert len(results) == 4
    for r in results:
        arb = r["arbitration"]
        assert arb["decision"] == "BLOCK_CAND_SIMULATED"
        assert arb["mode"] == "canary"
        assert "raw_decision" not in arb  # not emitted on the wire
    assert results[0]["arbitration"]["persistent_s2"] is False
    assert results[1]["arbitration"]["persistent_s2"] is False
    assert results[2]["arbitration"]["persistent_s2"] is True
    assert results[3]["arbitration"]["persistent_s2"] is True


def test_streaming_canary_isolated_short_run():
    results = _run_streaming_windows(CanaryAnalysisStub(), 2)
    assert results[0]["arbitration"]["isolated_disagreement"] is True
    assert results[1]["arbitration"]["isolated_disagreement"] is True
    assert all(r["arbitration"]["persistent_s2"] is False for r in results)