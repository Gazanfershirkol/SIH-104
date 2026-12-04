"""
Phase 2 unit tests: shadow integration layer.

Verifies the flag-gated additive behavior:
  - flag OFF  -> sidecar never starts, output identical to production
  - flag ON   -> nes2net + arbitration blocks appear (mode stays 'shadow')
  - engine risk/level/reasons/recommended_action are NEVER overwritten
  - DEGRADED never implies CONTINUE
  - S1/S2/S3/S4 parity, boundary + temporal telemetry
  - recorded Session D / Session B replay parity (pure CSV, no model)
"""

import csv
import json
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
from backend.app.services.streaming_service import (
    StreamSession,
    _persistent_s2_count,
    _isolated_disagreement,
)
from backend.app.services.veylix_risk_engine import VeylixRiskResult
from backend.app.schemas.analysis import AnalysisResponse

RESULTS = PROJECT_ROOT / "tests" / "results"
ABC_CSV = RESULTS / "live_two_model_diagnostic.csv"
D_CSV = RESULTS / "live_two_model_diagnostic_sessionD.csv"


# ---------------------------------------------------------------------------
# Stubs (hermetic; no models)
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
        self.calls = 0
        self.started = False

    def start(self):
        self.started = True

    def infer(self, audio):
        self.calls += 1
        if self.margin is None:
            return None
        return {"margin": self.margin, "score": None, "available": True}


def _make_service(aa_margin, similarity, n2_margin):
    aasist = FakeAASIST(aa_margin)
    speaker = FakeSpeaker(similarity)
    engine = FakeEngine()
    nes = FakeNes2Net(n2_margin)
    service = AnalysisService(
        aasist_detector=aasist,
        speaker_verifier=speaker,
        veylix_risk_engine=engine,
        nes2net_client=nes,
    )
    return service, engine, nes


def _set_flag(monkeypatch, value, mode=None):
    if value is None:
        monkeypatch.delenv("VOXSHIELD_TWO_MODEL_POLICY", raising=False)
    else:
        monkeypatch.setenv("VOXSHIELD_TWO_MODEL_POLICY", value)
    if mode is None:
        monkeypatch.delenv("VOXSHIELD_TWO_MODEL_MODE", raising=False)
    else:
        monkeypatch.setenv("VOXSHIELD_TWO_MODEL_MODE", mode)


AUDIO = np.zeros(64600, dtype=np.float32)
# Non-silent streaming chunk: constant amplitude 0.2 -> RMS 0.2, well above
# StreamSession.SPEECH_RMS_THRESHOLD (0.01) so the speech gate passes.
STREAM_CHUNK = np.full(16000, 0.2, dtype=np.float32)
EXPECTED_RISK = {
    "score": 12.34,
    "level": "LOW",
    "reasons": ["no significant impersonation indicators detected"],
    "recommended_action": "Continue normally",
}


# ---------------------------------------------------------------------------
# Flag OFF => sidecar never starts, production output unchanged
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("value", [None, "false", "0", "no", "garbage", "maybe"])
def test_flag_off_no_sidecar_and_unchanged_output(monkeypatch, value):
    _set_flag(monkeypatch, value)
    service, engine, nes = _make_service(-5.0, 0.8, 5.0)
    assert service._shadow_enabled is False
    assert service.nes2net is None
    assert nes.started is False

    result = service.analyze_audio(AUDIO)
    assert "nes2net" not in result
    assert "arbitration" not in result
    assert result["risk"] == EXPECTED_RISK
    # aasist/speaker blocks also unchanged from baseline shape
    assert set(result["aasist"]) == {"spoof_logit", "bona_fide_logit", "margin", "spoof_risk"}
    assert set(result["speaker"]) == {
        "similarity",
        "match",
        "available",
        "status",
    }


@pytest.mark.parametrize("value", ["true", "1", "yes"])
def test_flag_on_enables_shadow(monkeypatch, value):
    _set_flag(monkeypatch, value, mode="shadow")
    assert config.is_two_model_policy_enabled() is True


# ---------------------------------------------------------------------------
# Flag ON shadow => additive fields, engine authoritative
# ---------------------------------------------------------------------------


def test_flag_on_shadow_additive_fields(monkeypatch):
    _set_flag(monkeypatch, "true", mode="shadow")
    service, engine, nes = _make_service(-10.0, 0.75, 5.0)  # S3, VERIFY
    assert service._shadow_enabled is True
    assert service.nes2net is not None

    result = service.analyze_audio(AUDIO)
    assert result["nes2net"] == {"margin": 5.0, "available": True}
    assert result["arbitration"] == {
        "state": "S3",
        "decision": "VERIFY",
        "mode": "shadow",
    }
    assert result["risk"] == EXPECTED_RISK
    assert nes.calls == 1


def test_engine_risk_recommended_action_never_changed(monkeypatch):
    _set_flag(monkeypatch, "true", mode="shadow")
    service, engine, nes = _make_service(-10.0, 0.75, 5.0)
    result = service.analyze_audio(AUDIO)
    assert result["risk"] == EXPECTED_RISK


# ---------------------------------------------------------------------------
# S1/S2/S3/S4 parity through the full service path
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("aa_margin", "similarity", "n2_margin", "state_expected", "decision_expected"),
    [
        (50.0, 0.75, 5.0, "S1", "CONTINUE"),
        (-10.0, 0.75, -5.0, "S2", "BLOCK_CAND"),
        (-10.0, 0.75, 5.0, "S3", "VERIFY"),
        (50.0, 0.75, -5.0, "S4", "VERIFY"),
    ],
)
def test_state_parity(
    monkeypatch,
    aa_margin,
    similarity,
    n2_margin,
    state_expected,
    decision_expected,
):
    _set_flag(monkeypatch, "true", mode="shadow")
    service, _, _ = _make_service(aa_margin, similarity, n2_margin)
    result = service.analyze_audio(AUDIO)
    assert result["arbitration"]["state"] == state_expected
    assert result["arbitration"]["decision"] == decision_expected
    assert result["arbitration"]["mode"] == "shadow"
    assert result["risk"] == EXPECTED_RISK


@pytest.mark.parametrize("similarity", [0.599, 0.60, 0.679, 0.68])
def test_speaker_boundary_through_service(monkeypatch, similarity):
    _set_flag(monkeypatch, "true", mode="shadow")
    service, _, _ = _make_service(-10.0, similarity, -5.0)  # AA_H + N2_H
    result = service.analyze_audio(AUDIO)
    spk = ap.speaker_level(similarity)
    assert result["speaker"]["similarity"] == round(similarity, 4)
    if spk == "MISMATCH":
        assert result["arbitration"]["decision"] == "BLOCK"
    else:
        assert result["arbitration"]["decision"] == "BLOCK_CAND"


# ---------------------------------------------------------------------------
# DEGRADED path
# ---------------------------------------------------------------------------


def test_degraded_no_silent_continue(monkeypatch):
    _set_flag(monkeypatch, "true", mode="shadow")
    service, _, _ = _make_service(-10.0, 0.75, None)  # sidecar returns None
    result = service.analyze_audio(AUDIO)
    assert result["nes2net"] == {"available": False}
    arb = result["arbitration"]
    assert arb["decision"] == "DEGRADED"
    assert arb["decision"] != "CONTINUE"
    assert arb["state"] == ""
    assert arb["mode"] == "shadow"
    assert result["risk"] == EXPECTED_RISK


def test_flag_on_without_start_method_does_not_crash(monkeypatch):
    """A degenerate injected client without start() must degrade, not explode."""
    _set_flag(monkeypatch, "true", mode="shadow")

    class NoStartClient:
        def infer(self, audio):
            return None

    service = AnalysisService(
        aasist_detector=FakeAASIST(-10.0),
        speaker_verifier=FakeSpeaker(0.75),
        veylix_risk_engine=FakeEngine(),
        nes2net_client=NoStartClient(),
    )
    result = service.analyze_audio(AUDIO)
    assert result["arbitration"]["decision"] == "DEGRADED"
    assert result["risk"] == EXPECTED_RISK


# ---------------------------------------------------------------------------
# response_model=AnalysisResponse must serialize the additive blocks.
# (Regression: DEGRADED emits nes2net={"available": False} with no margin; an
#  earlier schema required margin and returned HTTP 500 on /analyze.)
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


BASELINE_KEYS = {"filename", "aasist", "speaker", "context_risk", "risk"}


def test_schema_flag_off_has_no_additive_blocks():
    model = AnalysisResponse(**_schema_payload())
    dumped = model.model_dump()
    assert "nes2net" not in dumped
    assert "arbitration" not in dumped
    assert set(dumped) == BASELINE_KEYS


def test_schema_flag_off_output_keys_equal_baseline():
    baseline = _schema_payload()
    model = AnalysisResponse(**baseline)
    assert set(model.model_dump()) == BASELINE_KEYS


def test_schema_flag_off_serializes_baseline_keys_only():
    model = AnalysisResponse(**_schema_payload())
    as_json = json.loads(model.model_dump_json())
    assert set(as_json) == BASELINE_KEYS
    assert all(key in as_json for key in BASELINE_KEYS)


def test_schema_full_shadow_blocks_roundtrip():
    payload = _schema_payload(
        nes2net={"margin": -5.0, "available": True},
        arbitration={"state": "S2", "decision": "BLOCK_CAND", "mode": "shadow"},
    )
    model = AnalysisResponse(**payload)
    dumped = model.model_dump()
    assert dumped["nes2net"]["margin"] == -5.0
    assert dumped["nes2net"]["available"] is True
    assert dumped["arbitration"]["state"] == "S2"
    assert dumped["arbitration"]["decision"] == "BLOCK_CAND"
    assert dumped["arbitration"]["mode"] == "shadow"
    assert dumped["risk"]["recommended_action"] == "Continue normally"


def test_schema_degraded_no_margin_must_serialize():
    payload = _schema_payload(
        nes2net={"available": False},
        arbitration={"state": "", "decision": "DEGRADED", "mode": "shadow"},
    )
    model = AnalysisResponse(**payload)
    dumped = model.model_dump()
    assert dumped["nes2net"] == {"margin": None, "available": False}
    assert dumped["arbitration"]["decision"] == "DEGRADED"


def test_schema_streaming_telemetry_fields_optional():
    payload = _schema_payload(
        nes2net={"margin": -5.0, "available": True},
        arbitration={
            "state": "S2",
            "decision": "BLOCK_CAND",
            "mode": "shadow",
            "persistent_s2": True,
            "isolated_disagreement": False,
        },
    )
    model = AnalysisResponse(**payload)
    arb = model.model_dump()["arbitration"]
    assert arb["persistent_s2"] is True
    assert arb["isolated_disagreement"] is False


# ---------------------------------------------------------------------------
# Accidentally configured mode=active must remain shadow (Phase 2 gate)
# ---------------------------------------------------------------------------


def test_active_mode_never_activates_blocking(monkeypatch):
    # 'active' is no longer an allowed mode (Phase 4): it downgrades to shadow.
    _set_flag(monkeypatch, "true", mode="active")
    assert config.voxshield_two_model_mode() == "shadow"
    service, _, _ = _make_service(-10.0, 0.80, -5.0)  # AA_H + N2_H + MATCH
    result = service.analyze_audio(AUDIO)
    # Downgraded to shadow output; decision stays raw BLOCK_CAND (no real BLOCK).
    assert result["arbitration"]["mode"] == "shadow"
    assert result["arbitration"]["decision"] == "BLOCK_CAND"
    assert "raw_decision" not in result["arbitration"]
    assert result["risk"] == EXPECTED_RISK


@pytest.mark.parametrize("mode", ["shadow", "canary"])
def test_mode_parsing(monkeypatch, mode):
    _set_flag(monkeypatch, None, mode=mode)
    assert config.voxshield_two_model_mode() == mode


def test_mode_invalid_defaults_to_shadow(monkeypatch):
    _set_flag(monkeypatch, None, mode="banana")
    assert config.voxshield_two_model_mode() == "shadow"


# ---------------------------------------------------------------------------
# Streaming temporal telemetry (pure helpers + end-to-end session)
# ---------------------------------------------------------------------------


class TestTemporalHelpers:
    def test_persistent_count(self):
        assert _persistent_s2_count([]) == 0
        assert _persistent_s2_count(["BLOCK_CAND"]) == 1
        assert _persistent_s2_count(["BLOCK_CAND", "BLOCK_CAND"]) == 2
        assert _persistent_s2_count(["BLOCK_CAND"] * 3) == 3
        assert _persistent_s2_count(["BLOCK_CAND", "BLOCK_CAND", "VERIFY"]) == 0

    def test_isolated_downgraded_short_block_cand(self):
        # BLOCK_CAND run < persistence floor -> telemetry isolated=True
        assert _isolated_disagreement(["BLOCK_CAND"], ["S2"]) is True
        assert _isolated_disagreement(["BLOCK_CAND", "BLOCK_CAND"], ["S2", "S2"]) is True
        # run >= floor -> not isolated
        assert (
            _isolated_disagreement(["BLOCK_CAND"] * 4, ["S2"] * 4) is False
        )
        # VERIFY singletons that are S3/S4 tails -> isolated
        assert _isolated_disagreement(["VERIFY"], ["S3"]) is True
        assert _isolated_disagreement(["VERIFY", "VERIFY"], ["S3", "S3"]) is False
        assert _isolated_disagreement(["VERIFY"], ["S2"]) is False
        assert _isolated_disagreement([], []) is False

    def test_isolated_matches_apply_persistence(self):
        # equivalence: downgraded flag exactly matches apply_persistence verdict
        seq = ["BLOCK_CAND", "VERIFY", "BLOCK_CAND", "BLOCK_CAND", "VERIFY"]
        assert _isolated_disagreement(seq, ["S2", "S4", "S2", "S2", "S4"]) is True
        persisted = ap.apply_persistence(seq)
        assert persisted == ["VERIFY", "VERIFY", "VERIFY", "VERIFY", "VERIFY"]


class FakeShadowAnalysis:
    """AnalysisService stub that always emits an S2/BLOCK_CAND shadow block."""

    def __init__(self, decision="BLOCK_CAND", state="S2"):
        self.decision = decision
        self.state = state

    def analyze_audio(self, audio, context_risk=0.0, filename=None):
        return {
            "filename": filename,
            "aasist": {"spoof_risk": 99.0, "margin": -10.0},
            "speaker": {"similarity": 0.75, "match": True},
            "risk": EXPECTED_RISK,
            "timing": {"aasist_ms": 1.0, "speaker_ms": 1.0, "fusion_ms": 1.0},
            "nes2net": {"margin": -5.0, "available": True},
            "arbitration": {"state": self.state, "decision": self.decision, "mode": "shadow"},
        }


def _run_streaming_windows(service, n):
    """Push chunks and analyze n windows; return list of arbitration dicts."""
    session = StreamSession(session_id="t", analysis_service=service)
    results = []
    analyzed = 0
    for _ in range(200):  # guard against infinite loop
        if analyzed >= n:
            break
        while len(session.buffer) < 64600:
            session.add_chunk(STREAM_CHUNK)
        r = session.analyze_if_ready()
        if r is not None and r.get("type") == "analysis":
            results.append(r["arbitration"])
            analyzed += 1
    session.close()
    return results


class SeqFakeShadow:
    """Sequence-driven fake analysis service (decision, state per call)."""

    def __init__(self, seq):
        self.seq = list(seq)
        self.i = 0

    def analyze_audio(self, audio, context_risk=0.0, filename=None):
        decision, state = self.seq[self.i % len(self.seq)]
        self.i += 1
        return FakeShadowAnalysis(decision, state).analyze_audio(audio, context_risk, filename)


def test_streaming_additive_blocks_present():
    seq = [("BLOCK_CAND", "S2")] * 4
    results = _run_streaming_windows(SeqFakeShadow(seq), 4)
    assert len(results) == 4
    for arb in results:
        assert arb["mode"] == "shadow"
        assert arb["decision"] == "BLOCK_CAND"
        assert "persistent_s2" in arb
        assert "isolated_disagreement" in arb
    # 4th window: run of 4 >= 3 -> persistent_s2 True
    assert results[-1]["persistent_s2"] is True
    assert results[-1]["isolated_disagreement"] is False


def test_streaming_persistent_s2_reaches_floor_at_three():
    seq = [("BLOCK_CAND", "S2")] * 3
    results = _run_streaming_windows(SeqFakeShadow(seq), 3)
    assert results[0]["persistent_s2"] is False
    assert results[1]["persistent_s2"] is False
    assert results[2]["persistent_s2"] is True


def test_streaming_isolated_short_block_cand_runs():
    # two alternating BLOCK_CAND windows -> persistent False, isolated True
    seq = [("BLOCK_CAND", "S2"), ("BLOCK_CAND", "S2")]
    results = _run_streaming_windows(SeqFakeShadow(seq), 2)
    assert results[0]["isolated_disagreement"] is True
    assert results[1]["isolated_disagreement"] is True
    assert all(r["persistent_s2"] is False for r in results)


def test_streaming_isolated_s3_singleton_window():
    seq = [("VERIFY", "S3"), ("BLOCK_CAND", "S2")]
    results = _run_streaming_windows(SeqFakeShadow(seq), 2)
    assert results[0]["isolated_disagreement"] is True  # singleton S3 tail
    assert results[1]["isolated_disagreement"] is True  # run of 1 < floor
    assert all(r["persistent_s2"] is False for r in results)


def test_streaming_no_shadow_block_leaves_output_unchanged():
    service = FakeShadowAnalysis()
    # when analysis has no arbitration key, streaming result must not add keys
    class PlainService:
        def analyze_audio(self, audio, context_risk=0.0, filename=None):
            return {
                "aasist": {"spoof_risk": 1.0, "margin": 10.0},
                "speaker": {"similarity": 0.75, "match": True},
                "risk": EXPECTED_RISK,
                "timing": {"aasist_ms": 1.0, "speaker_ms": 1.0, "fusion_ms": 1.0},
            }

    session = StreamSession(session_id="t2", analysis_service=PlainService())
    got = None
    for _ in range(200):
        while len(session.buffer) < 64600:
            session.add_chunk(STREAM_CHUNK)
        r = session.analyze_if_ready()
        if r is not None and r.get("type") == "analysis":
            got = r
            break
    session.close()
    assert got is not None
    assert "arbitration" not in got
    assert "nes2net" not in got
    assert got["type"] == "analysis"


# ---------------------------------------------------------------------------
# Recorded replays (hermetic CSV, exact policy parity, no model needed)
# ---------------------------------------------------------------------------


def _load_rows(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _replay(rows):
    decisions = []
    state_mismatch = 0
    for row in rows:
        aa = ap.aa_level(float(row["aasist_risk"]))
        n2 = ap.n2_level(float(row["nes2net_margin"]))
        spk = ap.speaker_level(float(row["speaker_similarity"]))
        st = ap.state(aa == "HIGH", n2 == "HIGH")
        if st != row["state"]:
            state_mismatch += 1
        decisions.append(ap.decide(aa, n2, spk))
    persisted = ap.apply_persistence(decisions)
    return decisions, persisted, state_mismatch


@pytest.mark.skipif(not ABC_CSV.exists(), reason="recorded A/B/C csv missing")
def test_replay_abc_all():
    rows = _load_rows(ABC_CSV)
    assert len(rows) == 99
    _, persisted, mismatch = _replay(rows)
    assert mismatch == 0
    from collections import Counter

    counts = Counter(persisted)
    assert counts == Counter({"BLOCK_CAND": 37, "VERIFY": 43, "BLOCK": 19})


@pytest.mark.skipif(not ABC_CSV.exists(), reason="recorded B csv missing")
def test_replay_session_b():
    rows = [r for r in _load_rows(ABC_CSV) if r["session_id"] == "B"]
    assert len(rows) == 34
    _, persisted, mismatch = _replay(rows)
    assert mismatch == 0
    from collections import Counter

    counts = Counter(persisted)
    assert counts == Counter({"BLOCK": 11, "BLOCK_CAND": 17, "VERIFY": 6})


@pytest.mark.skipif(not D_CSV.exists(), reason="recorded session D csv missing")
def test_replay_session_d():
    rows = _load_rows(D_CSV)
    assert len(rows) == 51
    _, persisted, mismatch = _replay(rows)
    assert mismatch == 0
    from collections import Counter

    counts = Counter(persisted)
    assert counts == Counter({"VERIFY": 20, "BLOCK_CAND": 31})