"""
Phase 1 unit tests: pure evidence-arbitration policy + feature flag.

Covers:
  - all 27 evidence combinations (3 AASIST x 3 Nes2Net x 3 speaker)
  - S1/S2/S3/S4 state mapping
  - persistence boundaries (<3, =3, >3)
  - evidence-bin boundaries (risk 49.999/50.0/69.999/70.0,
    margin -2.001/-2.0/-1.999/0.0/0.001, similarity 0.599/0.600/0.679/0.680)
  - feature flag env parsing (true/false/1/0/yes/no/missing/invalid)
"""

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pytest

from backend.app import config
from backend.app.services import arbitration_policy as ap


# ---------------------------------------------------------------------------
# Evidence bins
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("risk", "expected"),
    [
        (49.999, "LOW"),
        (50.0, "MEDIUM"),
        (69.999, "MEDIUM"),
        (70.0, "HIGH"),
        (0.0, "LOW"),
        (99.0, "HIGH"),
    ],
)
def test_aa_level_boundaries(risk, expected):
    assert ap.aa_level(risk) == expected


@pytest.mark.parametrize(
    ("margin", "expected"),
    [
        (-2.001, "HIGH"),
        (-2.0, "HIGH"),
        (-1.999, "MEDIUM"),
        (0.0, "MEDIUM"),
        (0.001, "LOW"),
        (-10.0, "HIGH"),
        (5.0, "LOW"),
    ],
)
def test_n2_level_boundaries(margin, expected):
    assert ap.n2_level(margin) == expected


@pytest.mark.parametrize(
    ("similarity", "expected"),
    [
        (0.599, "MISMATCH"),
        (0.600, "UNCERTAIN"),
        (0.679, "UNCERTAIN"),
        (0.680, "MATCH"),
        (0.0, "MISMATCH"),
        (1.0, "MATCH"),
    ],
)
def test_speaker_level_boundaries(similarity, expected):
    assert ap.speaker_level(similarity) == expected


# ---------------------------------------------------------------------------
# State mapping S1..S4
# ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    ("aa_high", "n2_high", "expected"),
    [
        (False, False, "S1"),
        (True, True, "S2"),
        (True, False, "S3"),
        (False, True, "S4"),
    ],
)
def test_state_mapping(aa_high, n2_high, expected):
    assert ap.state(aa_high, n2_high) == expected


# ---------------------------------------------------------------------------
# All 27 evidence combinations
# ---------------------------------------------------------------------------

ALL_LEVELS = ("LOW", "MEDIUM", "HIGH")
ALL_SPK = ("MATCH", "UNCERTAIN", "MISMATCH")

# Expected decisions (identical to tests/results/evidence_arbitration_policy.csv
# matrix rows; generated from the documented precedence rules).
EXPECTED_27 = {
    ("LOW", "LOW", "MATCH"): "CONTINUE",
    ("LOW", "LOW", "UNCERTAIN"): "VERIFY",
    ("LOW", "LOW", "MISMATCH"): "VERIFY",
    ("LOW", "MEDIUM", "MATCH"): "CONTINUE",
    ("LOW", "MEDIUM", "UNCERTAIN"): "VERIFY",
    ("LOW", "MEDIUM", "MISMATCH"): "VERIFY",
    ("LOW", "HIGH", "MATCH"): "VERIFY",
    ("LOW", "HIGH", "UNCERTAIN"): "VERIFY",
    ("LOW", "HIGH", "MISMATCH"): "VERIFY",
    ("MEDIUM", "LOW", "MATCH"): "CONTINUE",
    ("MEDIUM", "LOW", "UNCERTAIN"): "VERIFY",
    ("MEDIUM", "LOW", "MISMATCH"): "VERIFY",
    ("MEDIUM", "MEDIUM", "MATCH"): "CONTINUE",
    ("MEDIUM", "MEDIUM", "UNCERTAIN"): "VERIFY",
    ("MEDIUM", "MEDIUM", "MISMATCH"): "VERIFY",
    ("MEDIUM", "HIGH", "MATCH"): "VERIFY",
    ("MEDIUM", "HIGH", "UNCERTAIN"): "VERIFY",
    ("MEDIUM", "HIGH", "MISMATCH"): "VERIFY",
    ("HIGH", "LOW", "MATCH"): "VERIFY",
    ("HIGH", "LOW", "UNCERTAIN"): "VERIFY",
    ("HIGH", "LOW", "MISMATCH"): "VERIFY",
    ("HIGH", "MEDIUM", "MATCH"): "VERIFY",
    ("HIGH", "MEDIUM", "UNCERTAIN"): "VERIFY",
    ("HIGH", "MEDIUM", "MISMATCH"): "VERIFY",
    ("HIGH", "HIGH", "MATCH"): "BLOCK_CAND",
    ("HIGH", "HIGH", "UNCERTAIN"): "BLOCK_CAND",
    ("HIGH", "HIGH", "MISMATCH"): "BLOCK",
}


@pytest.mark.parametrize("aa", ALL_LEVELS)
@pytest.mark.parametrize("n2", ALL_LEVELS)
@pytest.mark.parametrize("spk", ALL_SPK)
def test_decide_all_27_combinations(aa, n2, spk):
    expected = EXPECTED_27[(aa, n2, spk)]
    assert ap.decide(aa, n2, spk) == expected


def test_decide_27_matrix_coverage():
    assert len(EXPECTED_27) == 27
    # matrix is exhaustive: 3 x 3 x 3
    assert len(EXPECTED_27) == len(ALL_LEVELS) ** 2 * len(ALL_SPK)


# ---------------------------------------------------------------------------
# Explicit safety semantics (speaker must never override strong spoof)
# ---------------------------------------------------------------------------

def test_speaker_match_never_overrides_both_high():
    assert ap.decide("HIGH", "HIGH", "MATCH") == "BLOCK_CAND"
    assert ap.decide("HIGH", "HIGH", "UNCERTAIN") == "BLOCK_CAND"


def test_speaker_mismatch_never_pasalone_proves_attack():
    assert ap.decide("LOW", "LOW", "MISMATCH") == "VERIFY"
    assert ap.decide("LOW", "MEDIUM", "MISMATCH") == "VERIFY"


# ---------------------------------------------------------------------------
# Persistence (temporal) helper
# ---------------------------------------------------------------------------

def test_persistence_run_shorter_than_3():
    assert ap.apply_persistence(["BLOCK_CAND"], required=3) == ["VERIFY"]
    assert ap.apply_persistence(["BLOCK_CAND", "BLOCK_CAND"], required=3) == [
        "VERIFY",
        "VERIFY",
    ]


def test_persistence_run_equal_3():
    assert ap.apply_persistence(
        ["BLOCK_CAND", "BLOCK_CAND", "BLOCK_CAND"], required=3
    ) == ["BLOCK_CAND", "BLOCK_CAND", "BLOCK_CAND"]


def test_persistence_run_greater_than_3():
    result = ap.apply_persistence(
        ["BLOCK_CAND"] * 4, required=3
    )
    assert result == ["BLOCK_CAND"] * 4
    result = ap.apply_persistence(
        ["BLOCK_CAND"] * 5, required=3
    )
    assert result == ["BLOCK_CAND"] * 5


def test_persistence_preserves_other_decisions():
    seq = ["BLOCK", "VERIFY", "CONTINUE", "BLOCK_CAND", "BLOCK_CAND", "BLOCK"]
    result = ap.apply_persistence(seq, required=3)
    assert result == ["BLOCK", "VERIFY", "CONTINUE", "VERIFY", "VERIFY", "BLOCK"]


def test_persistence_mixed_runs_boundaries():
    # runs of 1 and 2 downgrade; runs of 3+ stay; at both sequence edges.
    seq = (
        ["BLOCK_CAND"]
        + ["VERIFY"]
        + ["BLOCK_CAND", "BLOCK_CAND"]
        + ["CONTINUE"]
        + ["BLOCK_CAND"] * 3
        + ["VERIFY"]
        + ["BLOCK_CAND"] * 2
    )
    expected = (
        ["VERIFY"]
        + ["VERIFY"]
        + ["VERIFY", "VERIFY"]
        + ["CONTINUE"]
        + ["BLOCK_CAND"] * 3
        + ["VERIFY"]
        + ["VERIFY", "VERIFY"]
    )
    assert ap.apply_persistence(seq, required=3) == expected


def test_persistence_empty():
    assert ap.apply_persistence([], required=3) == []


def test_persistence_required_must_be_positive():
    with pytest.raises(ValueError):
        ap.apply_persistence(["BLOCK_CAND"], required=0)


def test_persistence_default_required_uses_config():
    assert config.PERSISTENT_S2_WINDOWS == 3
    assert ap.apply_persistence(["BLOCK_CAND", "BLOCK_CAND"]) == [
        "VERIFY",
        "VERIFY",
    ]
    assert ap.apply_persistence(["BLOCK_CAND"] * 4) == ["BLOCK_CAND"] * 4


# ---------------------------------------------------------------------------
# Feature flag parsing
# ---------------------------------------------------------------------------

def _call(monkeypatch, value=None):
    if value is None:
        monkeypatch.delenv("VOXSHIELD_TWO_MODEL_POLICY", raising=False)
    else:
        monkeypatch.setenv("VOXSHIELD_TWO_MODEL_POLICY", value)
    return config.is_two_model_policy_enabled()


def test_flag_default_is_false():
    assert config.is_two_model_policy_enabled() is False


def test_flag_missing_env_is_false(monkeypatch):
    assert _call(monkeypatch) is False


def test_flag_false_string(monkeypatch):
    assert _call(monkeypatch, "false") is False
    assert _call(monkeypatch, "FALSE") is False


def test_flag_zero(monkeypatch):
    assert _call(monkeypatch, "0") is False


def test_flag_true_string(monkeypatch):
    assert _call(monkeypatch, "true") is True
    assert _call(monkeypatch, "TRUE") is True


def test_flag_one(monkeypatch):
    assert _call(monkeypatch, "1") is True


def test_flag_yes(monkeypatch):
    assert _call(monkeypatch, "yes") is True
    assert _call(monkeypatch, "YES") is True


def test_flag_no(monkeypatch):
    assert _call(monkeypatch, "no") is False


@pytest.mark.parametrize("invalid", ["banana", "maybe", "2", "-1", " enabled ", ""])
def test_flag_invalid_is_false(monkeypatch, invalid):
    assert _call(monkeypatch, invalid) is False


def test_flag_whitespace_trimmed(monkeypatch):
    assert _call(monkeypatch, "  true  ") is True


# ---------------------------------------------------------------------------
# Prototype constants sanity (must not collide with production conventions)
# ---------------------------------------------------------------------------

def test_prototype_constants_present():
    assert config.AA_HIGH_RISK == 70.0
    assert config.AA_MEDIUM_RISK == 50.0
    assert config.N2_HIGH_MARGIN == -2.0
    assert config.N2_MEDIUM_MARGIN == 0.0
    assert config.SPEAKER_MATCH == 0.68
    assert config.SPEAKER_MISMATCH == 0.60
    assert config.PERSISTENT_S2_WINDOWS == 3
    assert config.NES2NET_TIMEOUT_S == 10.0
    assert config.NES2NET_MAX_QUEUE == 2