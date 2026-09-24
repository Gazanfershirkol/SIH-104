"""Focused unit tests for the generic Veylix detector interface contract.

Verifies:
1. Valid construction and immutability of DetectorEvidence.
2. Type and finiteness validation for numeric evidence fields.
3. Non-negative inference_ms validation.
4. Non-empty detector_name validation.
5. Optional versioning fields (detector_version, model_id).
6. Protocol conformance by a simple mock detector.
"""

from __future__ import annotations

import math
from dataclasses import FrozenInstanceError

import numpy as np
import pytest

from backend.app.services.detector_interface import BaseDetector, DetectorEvidence


class DummyConformingDetector:
    """Minimal test detector conforming to the BaseDetector protocol."""

    @property
    def name(self) -> str:
        return "dummy_detector"

    def analyze(self, audio: np.ndarray) -> DetectorEvidence:
        # Simple dummy logic: return static evidence with measured latency
        spoof_logit = 2.5
        bona_logit = -1.0
        return DetectorEvidence(
            detector_name=self.name,
            spoof_score=spoof_logit - bona_logit,
            spoof_logit=spoof_logit,
            bona_fide_logit=bona_logit,
            margin=bona_logit - spoof_logit,
            inference_ms=12.5,
            detector_version="0.1.0",
            model_id="dummy_v1",
        )


class NonConformingDetector:
    """Detector that does not implement the protocol methods."""
    pass


def test_detector_evidence_valid_construction():
    """Verify that DetectorEvidence can be constructed with valid values."""
    evidence = DetectorEvidence(
        detector_name="test_detector",
        spoof_score=3.5,
        spoof_logit=2.0,
        bona_fide_logit=-1.5,
        margin=-3.5,
        inference_ms=45.2,
        detector_version="1.0.0",
        model_id="test_model_v1",
    )
    assert evidence.detector_name == "test_detector"
    assert evidence.spoof_score == 3.5
    assert evidence.spoof_logit == 2.0
    assert evidence.bona_fide_logit == -1.5
    assert evidence.margin == -3.5
    assert evidence.inference_ms == 45.2
    assert evidence.detector_version == "1.0.0"
    assert evidence.model_id == "test_model_v1"


def test_detector_evidence_optional_fields_default_to_none():
    """Verify optional fields default to None if not specified."""
    evidence = DetectorEvidence(
        detector_name="test_detector",
        spoof_score=0.0,
        spoof_logit=1.0,
        bona_fide_logit=1.0,
        margin=0.0,
        inference_ms=0.0,
    )
    assert evidence.detector_version is None
    assert evidence.model_id is None


def test_detector_evidence_immutable():
    """Verify that DetectorEvidence is frozen / immutable."""
    evidence = DetectorEvidence(
        detector_name="test_detector",
        spoof_score=1.0,
        spoof_logit=1.0,
        bona_fide_logit=0.0,
        margin=-1.0,
        inference_ms=10.0,
    )
    with pytest.raises(FrozenInstanceError):
        evidence.spoof_score = 2.0  # type: ignore


def test_detector_evidence_empty_name_rejected():
    """Verify that empty detector_name is rejected."""
    with pytest.raises(ValueError, match="detector_name must be a non-empty string"):
        DetectorEvidence(
            detector_name="",
            spoof_score=1.0,
            spoof_logit=1.0,
            bona_fide_logit=0.0,
            margin=-1.0,
            inference_ms=10.0,
        )


@pytest.mark.parametrize("invalid_name", [None, 123, []])
def test_detector_evidence_non_string_name_rejected(invalid_name):
    """Verify that non-string detector_name is rejected."""
    with pytest.raises(ValueError, match="detector_name must be a non-empty string"):
        DetectorEvidence(
            detector_name=invalid_name,  # type: ignore
            spoof_score=1.0,
            spoof_logit=1.0,
            bona_fide_logit=0.0,
            margin=-1.0,
            inference_ms=10.0,
        )


@pytest.mark.parametrize("bad_val", [float("nan"), float("inf"), float("-inf")])
def test_detector_evidence_non_finite_rejected(bad_val):
    """Verify that non-finite numbers (NaN, Inf) are rejected across numeric fields."""
    with pytest.raises(ValueError, match="spoof_score must be a finite number"):
        DetectorEvidence(
            detector_name="test_detector",
            spoof_score=bad_val,
            spoof_logit=1.0,
            bona_fide_logit=0.0,
            margin=-1.0,
            inference_ms=10.0,
        )

    with pytest.raises(ValueError, match="spoof_logit must be a finite number"):
        DetectorEvidence(
            detector_name="test_detector",
            spoof_score=1.0,
            spoof_logit=bad_val,
            bona_fide_logit=0.0,
            margin=-1.0,
            inference_ms=10.0,
        )

    with pytest.raises(ValueError, match="inference_ms must be a finite number"):
        DetectorEvidence(
            detector_name="test_detector",
            spoof_score=1.0,
            spoof_logit=1.0,
            bona_fide_logit=0.0,
            margin=-1.0,
            inference_ms=bad_val,
        )


def test_detector_evidence_negative_latency_rejected():
    """Verify that negative inference_ms is rejected."""
    with pytest.raises(ValueError, match="inference_ms must be non-negative"):
        DetectorEvidence(
            detector_name="test_detector",
            spoof_score=1.0,
            spoof_logit=1.0,
            bona_fide_logit=0.0,
            margin=-1.0,
            inference_ms=-0.001,
        )


def test_detector_evidence_boolean_spoof_score_rejected():
    """Verify that boolean spoof_score=True raises ValueError."""
    with pytest.raises(ValueError, match="spoof_score must be a finite number"):
        DetectorEvidence(
            detector_name="test_detector",
            spoof_score=True,  # type: ignore
            spoof_logit=1.0,
            bona_fide_logit=0.0,
            margin=-1.0,
            inference_ms=10.0,
        )


def test_detector_evidence_boolean_inference_ms_rejected():
    """Verify that boolean inference_ms=True raises ValueError."""
    with pytest.raises(ValueError, match="inference_ms must be a finite number"):
        DetectorEvidence(
            detector_name="test_detector",
            spoof_score=1.0,
            spoof_logit=1.0,
            bona_fide_logit=0.0,
            margin=-1.0,
            inference_ms=True,  # type: ignore
        )


@pytest.mark.parametrize(
    "field_name",
    ["spoof_score", "spoof_logit", "bona_fide_logit", "margin", "inference_ms"],
)
def test_detector_evidence_boolean_false_rejected(field_name):
    """Verify that boolean False is rejected for all numeric fields."""
    kwargs = {
        "detector_name": "test_detector",
        "spoof_score": 1.0,
        "spoof_logit": 1.0,
        "bona_fide_logit": 0.0,
        "margin": -1.0,
        "inference_ms": 10.0,
    }
    kwargs[field_name] = False
    with pytest.raises(ValueError, match=f"{field_name} must be a finite number"):
        DetectorEvidence(**kwargs)  # type: ignore


def test_base_detector_protocol_conformance():
    """Verify runtime checkability and conformance to BaseDetector protocol."""
    detector = DummyConformingDetector()
    assert isinstance(detector, BaseDetector)

    non_conforming = NonConformingDetector()
    assert not isinstance(non_conforming, BaseDetector)


def test_base_detector_analyze_invocation():
    """Verify analyze returns conforming DetectorEvidence object."""
    detector = DummyConformingDetector()
    dummy_audio = np.zeros(16000, dtype=np.float32)
    evidence = detector.analyze(dummy_audio)

    assert isinstance(evidence, DetectorEvidence)
    assert evidence.detector_name == "dummy_detector"
    assert math.isclose(evidence.margin, evidence.bona_fide_logit - evidence.spoof_logit)
    assert math.isclose(evidence.spoof_score, evidence.spoof_logit - evidence.bona_fide_logit)
    assert evidence.inference_ms >= 0.0
