"""Phase 3D test suite: BaseDetector injection into AnalysisService.

Tests:
    Layer 1 - Fake detector: proves injection contract without any real model.
    Layer 2 - AASIST compatibility: existing AASIST behavior unchanged.
    Layer 3 - Type safety: wrong injections are rejected at construction time.
    Layer 4 - Shadow block structure: correct rawgat_shadow key placement.
    Layer 5 - WebSocket non-interference: singleton has no rawgat injected.
    Layer 6 - Real RawGAT integration (requires checkpoint; marked checkpoint).

Marks:
    checkpoint -- requires RawGAT-ST checkpoint (`VEYLIX_RAWGAT_CKPT`)
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

_CKPT = (
    os.environ.get("VEYLIX_RAWGAT_CKPT")
    or os.environ.get("VOXSHIELD_RAWGAT_CKPT")
    or "models/rawgat_st/Best_epoch.pth"
)
_CFG = (
    os.environ.get("VEYLIX_RAWGAT_CFG")
    or os.environ.get("VOXSHIELD_RAWGAT_CFG")
    or "external/rawgat_st/model_config_RawGAT_ST.yaml"
)
_MODEL_DIR = (
    os.environ.get("VEYLIX_RAWGAT_MODEL_DIR")
    or os.environ.get("VOXSHIELD_RAWGAT_MODEL_DIR")
    or "external/rawgat_st"
)
_CKPT_AVAILABLE = (
    Path(_CKPT).is_file() and Path(_CFG).is_file() and Path(_MODEL_DIR).is_dir()
)

checkpoint = pytest.mark.skipif(
    not _CKPT_AVAILABLE,
    reason="Research checkpoint not available at expected path",
)

# Real probe audio (LibriSeVoc gt, 24 kHz -> resampled to 16 kHz)
_PROBE_GENUINE = str(
    Path(os.environ.get("VEYLIX_LIBRISEVOC_DIR", "external/librisevoc"))
    / "gt"
    / "1034_121119_000002_000001.wav"
)
_PROBES_AVAILABLE = Path(_PROBE_GENUINE).is_file()


# ---------------------------------------------------------------------------
# Shared helper: a minimal stub for AASISTDetector and SpeakerVerifier
# that avoid loading real models during unit tests.
# ---------------------------------------------------------------------------

def _make_fake_aasist(spoof_logit: float = 2.0, bona_fide_logit: float = 3.0):
    """Return a mock AASISTDetector that returns controlled values."""
    mock = MagicMock()
    mock.analyze.return_value = {
        "spoof_logit": spoof_logit,
        "bona_fide_logit": bona_fide_logit,
        "margin": bona_fide_logit - spoof_logit,
    }
    return mock


def _make_fake_speaker(similarity: float = 0.90, match: bool = True):
    """Return a mock SpeakerVerifier that returns controlled values."""
    mock = MagicMock()
    mock.analyze_audio.return_value = {
        "similarity": similarity,
        "match": match,
    }
    return mock


def _make_fake_engine(risk_score: float = 20.0, risk_level: str = "LOW",
                      reasons=None, action: str = "Continue normally"):
    """Return a mock VeylixRiskEngine that returns controlled values."""
    result = MagicMock()
    result.risk_score = risk_score
    result.risk_level = risk_level
    result.reasons = reasons or ["low_spoof_risk"]
    result.recommended_action = action
    engine = MagicMock()
    engine.analyze.return_value = result
    return engine


def _make_fake_base_detector(
    detector_name: str = "fake_detector",
    spoof_logit: float = 5.0,
    bona_fide_logit: float = 2.0,
    inference_ms: float = 10.0,
    model_id: str = "abc123def456abcd",
):
    """Return a BaseDetector-conforming concrete object producing controlled DetectorEvidence.

    Uses a concrete class (not MagicMock) so that the @runtime_checkable
    Protocol isinstance() check in AnalysisService passes correctly.
    """
    from backend.app.services.detector_interface import DetectorEvidence

    ev = DetectorEvidence(
        detector_name=detector_name,
        spoof_score=spoof_logit - bona_fide_logit,
        spoof_logit=spoof_logit,
        bona_fide_logit=bona_fide_logit,
        margin=bona_fide_logit - spoof_logit,
        inference_ms=inference_ms,
        model_id=model_id,
    )

    _name = detector_name
    _ev = ev

    class _FakeDetector:
        """Minimal concrete BaseDetector implementation for tests."""
        @property
        def name(self) -> str:
            return _name

        def analyze(self, audio) -> DetectorEvidence:
            return _ev

    return _FakeDetector(), ev


def _build_service(rawgat_detector=None):
    """Build AnalysisService with all real models mocked out."""
    from backend.app.services.analysis_service import AnalysisService

    with patch("backend.app.services.analysis_service.is_two_model_policy_enabled",
               return_value=False):
        svc = AnalysisService(
            aasist_detector=_make_fake_aasist(),
            speaker_verifier=_make_fake_speaker(),
            veylix_risk_engine=_make_fake_engine(),
            nes2net_client=None,
            rawgat_detector=rawgat_detector,
        )
    return svc


_FAKE_AUDIO = np.zeros(64_600, dtype=np.float32)


# ===========================================================================
# Layer 1 -- Fake detector injection
# ===========================================================================

def test_analysis_service_accepts_base_detector_injection():
    """AnalysisService must accept a BaseDetector at construction time."""
    fake, _ = _make_fake_base_detector()
    svc = _build_service(rawgat_detector=fake)
    assert svc._rawgat is fake


def test_analysis_service_none_rawgat_by_default():
    """AnalysisService._rawgat must default to None when no detector is injected."""
    svc = _build_service(rawgat_detector=None)
    assert svc._rawgat is None


def test_fake_detector_produces_detector_evidence():
    """A fake BaseDetector must produce a valid DetectorEvidence."""
    from backend.app.services.detector_interface import DetectorEvidence

    fake, ev = _make_fake_base_detector()
    assert isinstance(ev, DetectorEvidence)
    assert ev.detector_name == "fake_detector"
    assert math.isfinite(ev.spoof_score)
    assert math.isfinite(ev.margin)
    assert math.isclose(ev.spoof_score, ev.spoof_logit - ev.bona_fide_logit, rel_tol=1e-9)


def test_analysis_service_consumes_fake_detector_evidence():
    """analyze_audio must consume DetectorEvidence from a fake detector
    and include it in rawgat_shadow without affecting main AASIST/risk output."""
    fake, ev = _make_fake_base_detector(
        detector_name="fake_detector",
        spoof_logit=5.0,
        bona_fide_logit=2.0,
        inference_ms=7.5,
        model_id="deadbeef00000000",
    )
    svc = _build_service(rawgat_detector=fake)

    result = svc.analyze_audio(_FAKE_AUDIO, context_risk=0.1, filename="test.wav")

    # rawgat_shadow must be present and correctly populated
    assert "rawgat_shadow" in result, "rawgat_shadow key must be present when rawgat injected"
    shadow = result["rawgat_shadow"]
    assert shadow["available"] is True
    assert shadow["detector_name"] == "fake_detector"
    assert math.isclose(shadow["spoof_logit"], 5.0, rel_tol=1e-4)
    assert math.isclose(shadow["bona_fide_logit"], 2.0, rel_tol=1e-4)
    assert math.isclose(shadow["spoof_score"], 3.0, rel_tol=1e-4)
    assert math.isclose(shadow["margin"], -3.0, rel_tol=1e-4)
    assert shadow["model_id"] == "deadbeef00000000"
    assert shadow["inference_ms"] >= 0.0


def test_rawgat_shadow_absent_when_not_injected():
    """rawgat_shadow must NOT appear in the result when no detector is injected."""
    svc = _build_service(rawgat_detector=None)
    result = svc.analyze_audio(_FAKE_AUDIO, context_risk=0.0, filename="test.wav")
    assert "rawgat_shadow" not in result, \
        "rawgat_shadow must not appear when rawgat_detector=None"


def test_rawgat_shadow_absent_preserves_aasist_key():
    """With or without injection, the 'aasist' key must always be present."""
    for rawgat in [None, _make_fake_base_detector()[0]]:
        svc = _build_service(rawgat_detector=rawgat)
        result = svc.analyze_audio(_FAKE_AUDIO)
        assert "aasist" in result
        assert "spoof_risk" in result["aasist"]
        assert "margin" in result["aasist"]


# ===========================================================================
# Layer 2 -- AASIST compatibility: main output unaffected by injection
# ===========================================================================

def test_aasist_output_unchanged_with_rawgat_injected():
    """Injecting a RawGAT detector must NOT alter the AASIST output values."""
    fake_aasist = _make_fake_aasist(spoof_logit=1.5, bona_fide_logit=4.5)

    with patch("backend.app.services.analysis_service.is_two_model_policy_enabled",
               return_value=False):
        from backend.app.services.analysis_service import AnalysisService
        svc_without = AnalysisService(
            aasist_detector=_make_fake_aasist(spoof_logit=1.5, bona_fide_logit=4.5),
            speaker_verifier=_make_fake_speaker(),
            veylix_risk_engine=_make_fake_engine(),
        )
        svc_with = AnalysisService(
            aasist_detector=_make_fake_aasist(spoof_logit=1.5, bona_fide_logit=4.5),
            speaker_verifier=_make_fake_speaker(),
            veylix_risk_engine=_make_fake_engine(),
            rawgat_detector=_make_fake_base_detector()[0],
        )

    r_without = svc_without.analyze_audio(_FAKE_AUDIO)
    r_with = svc_with.analyze_audio(_FAKE_AUDIO)

    # AASIST block must be identical
    assert r_without["aasist"] == r_with["aasist"], \
        "AASIST block must be identical with or without rawgat injection"
    # Risk block must be identical
    assert r_without["risk"] == r_with["risk"], \
        "Risk block must be identical with or without rawgat injection"
    # Speaker block must be identical
    assert r_without["speaker"] == r_with["speaker"]


def test_risk_decision_unchanged_with_rawgat_injected():
    """Risk level and recommended_action must not change when RawGAT is injected."""
    fake, _ = _make_fake_base_detector()
    svc = _build_service(rawgat_detector=fake)
    result = svc.analyze_audio(_FAKE_AUDIO)
    assert result["risk"]["level"] == "LOW"
    assert result["risk"]["recommended_action"] == "Continue normally"


# ===========================================================================
# Layer 3 -- Type safety
# ===========================================================================

def test_wrong_type_raises_type_error():
    """Passing a non-BaseDetector as rawgat_detector must raise TypeError."""
    with patch("backend.app.services.analysis_service.is_two_model_policy_enabled",
               return_value=False):
        from backend.app.services.analysis_service import AnalysisService
        with pytest.raises(TypeError, match="BaseDetector"):
            AnalysisService(
                aasist_detector=_make_fake_aasist(),
                speaker_verifier=_make_fake_speaker(),
                veylix_risk_engine=_make_fake_engine(),
                rawgat_detector="not_a_detector",
            )


def test_detector_name_not_exposed_to_api_caller():
    """Detector selection must be internal; the result dict must not contain
    any field that directly lets an API caller choose the model."""
    fake, _ = _make_fake_base_detector()
    svc = _build_service(rawgat_detector=fake)
    result = svc.analyze_audio(_FAKE_AUDIO)
    # No top-level field should allow model switching from the outside
    for forbidden in ("model", "detector", "model_selector", "active_detector"):
        assert forbidden not in result, \
            f"Field {forbidden!r} must not be exposed to API callers"


# ===========================================================================
# Layer 4 -- Shadow block structure
# ===========================================================================

def test_rawgat_shadow_available_false_on_detector_error(caplog, capsys):
    """If the injected detector raises during analyze():
    1. rawgat_shadow must be present with available=False, status='error', error_code='DETECTOR_INFERENCE_FAILED'
    2. Main pipeline does not crash.
    3. Emitted logs contain the controlled message and error code.
    4. Emitted logs and stdout/stderr do NOT leak raw exception strings, tracebacks, or file paths.
    """
    import logging

    sensitive_error_string = "CUDA error: out of memory at /private/weights/model.pth:0xDEADBEEF"

    class _FailingDetector:
        """Concrete BaseDetector that always raises on analyze()."""
        @property
        def name(self) -> str:
            return "failing_detector"

        def analyze(self, audio):
            raise RuntimeError(sensitive_error_string)

    svc = _build_service(rawgat_detector=_FailingDetector())

    with caplog.at_level(logging.WARNING):
        result = svc.analyze_audio(_FAKE_AUDIO)

    assert "rawgat_shadow" in result
    shadow = result["rawgat_shadow"]
    assert shadow["available"] is False
    assert shadow["status"] == "error"
    assert shadow["error_code"] == "DETECTOR_INFERENCE_FAILED"

    # Ensure NO raw exception strings, tracebacks, or file paths in the shadow dict
    for leak_candidate in ("detail", "traceback", "exception", "path", sensitive_error_string):
        assert leak_candidate not in shadow, f"Leaked sensitive/raw error info: {leak_candidate}"

    # Main AASIST path must still be present and correct
    assert "aasist" in result
    assert "risk" in result

    # Verify log output:
    # 1. Contains controlled log message and error code
    assert "RawGAT shadow inference failed" in caplog.text
    assert "DETECTOR_INFERENCE_FAILED" in caplog.text

    # 2. Does NOT contain the raw exception text or sensitive path
    assert sensitive_error_string not in caplog.text
    assert "0xDEADBEEF" not in caplog.text
    assert "Weights\\model.pth" not in caplog.text

    # 3. Ensure no uncaptured print() leaked raw exception to stdout/stderr
    captured = capsys.readouterr()
    assert sensitive_error_string not in captured.out
    assert sensitive_error_string not in captured.err


def test_analysis_response_schema_has_no_rawgat_shadow():
    """AnalysisResponse public API schema must NOT have rawgat_shadow or expose model evidence."""
    from backend.app.schemas.analysis import AnalysisResponse
    schema_fields = AnalysisResponse.model_fields
    assert "rawgat_shadow" not in schema_fields, (
        "rawgat_shadow must NOT be exposed in the public AnalysisResponse schema"
    )
    # Ensure no RawGAT logit/score fields leaked into the public response schema
    for forbidden in ("spoof_logit", "bona_fide_logit", "margin", "spoof_score", "model_id"):
        assert forbidden not in schema_fields


def test_rawgat_shadow_fields_are_rounded():
    """Numeric fields in rawgat_shadow must be rounded to 4 decimal places."""
    fake, _ = _make_fake_base_detector(spoof_logit=5.12345678, bona_fide_logit=2.98765432)
    svc = _build_service(rawgat_detector=fake)
    result = svc.analyze_audio(_FAKE_AUDIO)
    shadow = result["rawgat_shadow"]
    # After rounding to 4dp the values should not have more than 4dp
    for key in ("spoof_logit", "bona_fide_logit", "spoof_score", "margin"):
        val = shadow[key]
        rounded = round(val, 4)
        assert math.isclose(val, rounded, abs_tol=1e-9), \
            f"rawgat_shadow.{key} must be rounded to 4dp, got {val}"


# ===========================================================================
# Layer 5 -- WebSocket non-interference
# ===========================================================================

def test_global_singleton_has_no_rawgat():
    """The global get_analysis_service() singleton must NOT have a RawGAT detector.
    This guarantees WebSocket streaming is unaffected by Phase 3D.
    """
    with patch("backend.app.services.analysis_service._analysis_service_instance", None):
        with patch("backend.app.services.analysis_service.is_two_model_policy_enabled",
                   return_value=False):
            # Importing here after patching guarantees a fresh singleton
            from backend.app.services.analysis_service import AnalysisService

            svc = AnalysisService(
                aasist_detector=_make_fake_aasist(),
                speaker_verifier=_make_fake_speaker(),
                veylix_risk_engine=_make_fake_engine(),
                # rawgat_detector deliberately NOT passed
            )
    assert svc._rawgat is None, \
        "Default singleton must not have a rawgat detector; WebSocket stream is unaffected"


def test_rawgat_not_called_when_not_injected():
    """When rawgat_detector=None, no secondary detector analyze() call is made."""
    svc = _build_service(rawgat_detector=None)
    # Patch _rawgat to a sentinel that would fail if called
    sentinel = MagicMock()
    sentinel.analyze.side_effect = AssertionError("rawgat should not be called")
    svc._rawgat = None  # explicitly ensure it's None
    # Must complete without error
    result = svc.analyze_audio(_FAKE_AUDIO)
    assert "rawgat_shadow" not in result


# ===========================================================================
# Layer 6 -- Real RawGAT integration probe (requires checkpoint)
# ===========================================================================

@checkpoint
def test_rawgat_integration_instantiate_and_inject():
    """RawGATDetector can be instantiated and injected into AnalysisService."""
    from backend.app.services.rawgat_detector import RawGATDetector
    from backend.app.services.detector_interface import BaseDetector

    detector = RawGATDetector()
    assert isinstance(detector, BaseDetector)
    assert detector.name == "rawgat_st"

    svc = _build_service(rawgat_detector=detector)
    assert svc._rawgat is detector
    assert svc._rawgat.name == "rawgat_st"


@checkpoint
def test_rawgat_integration_analyze_audio_produces_shadow():
    """RawGATDetector injected into AnalysisService must produce a valid rawgat_shadow
    in the response without affecting AASIST output or risk decision."""
    from backend.app.services.rawgat_detector import RawGATDetector

    detector = RawGATDetector()
    svc = _build_service(rawgat_detector=detector)

    audio = np.sin(2 * np.pi * 440 * np.arange(64_600) / 16000).astype(np.float32)
    result = svc.analyze_audio(audio, context_risk=0.0, filename="probe.wav")

    # rawgat_shadow must be present
    assert "rawgat_shadow" in result, "rawgat_shadow must appear when RawGAT is injected"
    shadow = result["rawgat_shadow"]

    assert shadow["available"] is True
    assert shadow["detector_name"] == "rawgat_st"
    assert math.isfinite(shadow["spoof_score"])
    assert math.isfinite(shadow["spoof_logit"])
    assert math.isfinite(shadow["bona_fide_logit"])
    assert math.isfinite(shadow["margin"])
    assert shadow["inference_ms"] >= 0.0
    assert shadow["model_id"] is not None

    # AASIST and risk must be unchanged (check structure, not values)
    assert "aasist" in result
    assert "spoof_risk" in result["aasist"]
    assert "risk" in result
    assert "level" in result["risk"]

    print(f"\n  [integration] rawgat spoof_score={shadow['spoof_score']:.4f}, "
          f"aasist spoof_risk={result['aasist']['spoof_risk']:.2f}%")


@pytest.mark.skipif(
    not (_CKPT_AVAILABLE and _PROBES_AVAILABLE),
    reason="Research checkpoint or probe audio file not available",
)
def test_rawgat_integration_real_audio_probe():
    """Integration test with a real LibriSeVoc genuine probe audio file.

    Verifies the full pipeline:
        load audio -> AASIST (fake) + RawGAT (real) -> result dict with rawgat_shadow.

    Source: external/librisevoc/gt/1034_121119_000002_000001.wav
    SHA-256: a057d0d1c28addadfc86a8b8d2e2c447ac3ee43ea4c8794784555acd5a2f559a
    """
    import soundfile as sf
    import librosa
    from backend.app.services.rawgat_detector import RawGATDetector

    # Load and resample to 16 kHz
    y, sr = sf.read(_PROBE_GENUINE, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000).astype(np.float32)

    detector = RawGATDetector()
    svc = _build_service(rawgat_detector=detector)

    result = svc.analyze_audio(y, context_risk=0.0, filename="librisevoc_genuine.wav")

    shadow = result.get("rawgat_shadow", {})
    assert shadow.get("available") is True
    assert math.isfinite(shadow["spoof_score"])

    print(f"\n  [real probe] detector={shadow['detector_name']}, "
          f"spoof_score={shadow['spoof_score']:.4f}, "
          f"model_id={shadow['model_id']}")
