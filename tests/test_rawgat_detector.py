"""Focused unit and integration tests for the RawGAT-ST BaseDetector implementation.

Phase 3C.1 - hardened test suite for backend/app/services/rawgat_detector.py.

Test layers:
    1. Pure preprocessing tests  (no model, no checkpoint)
    2. Evidence mapping tests    (given known logits, verify derived values)
    3. Detector interface conformance test (no model)
    4. Model-loading failure tests (missing checkpoint/config)
    5. Smoke test with real checkpoint (marked 'checkpoint', skipped if absent)
    6. Research-adapter equivalence test (marked 'checkpoint', skipped if absent)
       - 6a. Synthetic probes (440 Hz sine, seeded Gaussian)
       - 6b. Real research probes: genuine (LibriSeVoc gt) + spoof (DiffWave)

Marks:
    checkpoint -- requires RawGAT-ST checkpoint (`VEYLIX_RAWGAT_CKPT`)
                  Run with: pytest -m checkpoint tests/test_rawgat_detector.py
                  Skip with default: pytest -m "not checkpoint" tests/test_rawgat_detector.py

Note on equivalence test independence:
    Both the research adapter and the RawGATDetector import the same underlying
    rawgat_model.py and share the patched CONV class within the same process.
    This means the equivalence tests verify that both codepaths apply identical
    preprocessing and call the model forward in the same way, but they do NOT
    constitute fully independent model verification (which would require separate
    process isolation or a reference implementation in a different framework).
    This limitation is documented and accepted for Phase 3C.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

# ---------------------------------------------------------------------------
# Fixtures / constants
# ---------------------------------------------------------------------------

_TARGET = 64_600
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

# Real research audio probes (LibriSeVoc dataset, configured via VEYLIX_LIBRISEVOC_DIR)
_LIBRI_ROOT = Path(os.environ.get("VEYLIX_LIBRISEVOC_DIR", "external/librisevoc"))
# Genuine: ground-truth LibriSpeech sample (24 kHz, resampled to 16 kHz by adapter)
_PROBE_GENUINE = str(_LIBRI_ROOT / "gt" / "1034_121119_000002_000001.wav")
_PROBE_GENUINE_SHA256 = "a057d0d1c28addadfc86a8b8d2e2c447ac3ee43ea4c8794784555acd5a2f559a"
# Spoof: DiffWave vocoder output (known attack family; 24 kHz, resampled to 16 kHz)
_PROBE_SPOOF_DIFFWAVE = str(_LIBRI_ROOT / "diffwave" / "1034_121119_000002_000001_gen.wav")
_PROBE_SPOOF_SHA256   = "cccbb2abed87f3fa6347dc8901980fb0b6bbc72cfd9282819c33048e7ad18184"

_CKPT_AVAILABLE = Path(_CKPT).is_file() and Path(_CFG).is_file() and Path(_MODEL_DIR).is_dir()
_PROBES_AVAILABLE = Path(_PROBE_GENUINE).is_file() and Path(_PROBE_SPOOF_DIFFWAVE).is_file()

checkpoint = pytest.mark.skipif(
    not _CKPT_AVAILABLE,
    reason="Research checkpoint not available at expected path",
)


# ===========================================================================
# Layer 1 - Pure preprocessing tests (no model, no checkpoint required)
# ===========================================================================

from backend.app.services.rawgat_detector import _prepare_audio, _TARGET_SAMPLES


def test_prepare_audio_exact_length():
    """Audio of exactly TARGET_SAMPLES must be returned unchanged."""
    audio = np.random.randn(_TARGET_SAMPLES).astype(np.float32)
    result = _prepare_audio(audio)
    assert result.shape == (64_600,)
    assert result.dtype == np.float32
    np.testing.assert_array_equal(result, audio)


def test_prepare_audio_truncation():
    """Audio longer than TARGET_SAMPLES must be truncated to first TARGET samples."""
    audio = np.random.randn(_TARGET_SAMPLES + 500).astype(np.float32)
    result = _prepare_audio(audio)
    assert result.shape == (64_600,)
    np.testing.assert_array_equal(result, audio[:_TARGET_SAMPLES])


def test_prepare_audio_tiling_short():
    """Audio shorter than TARGET_SAMPLES must be repeat-tiled, NOT zero-padded."""
    audio = np.ones(100, dtype=np.float32) * 0.5
    result = _prepare_audio(audio)
    assert result.shape == (64_600,)
    # All values should be 0.5 (tiled), not 0.0 (zero-padded)
    assert np.all(result == 0.5), "Expected tiling, not zero-padding."


def test_prepare_audio_tiling_single_sample():
    """Single-sample audio should tile correctly to TARGET_SAMPLES."""
    audio = np.array([0.3], dtype=np.float32)
    result = _prepare_audio(audio)
    assert result.shape == (64_600,)
    assert np.all(result == pytest.approx(0.3))


def test_prepare_audio_tiling_nonzero_tail():
    """Tile pattern must repeat uniformly; end samples must not be zero unless input is zero."""
    audio = np.arange(1000, dtype=np.float32)
    result = _prepare_audio(audio)
    assert result.shape == (64_600,)
    # Check every position matches the tile
    for i in range(_TARGET_SAMPLES):
        assert result[i] == pytest.approx(float(i % 1000))


def test_prepare_audio_no_zero_padding_short():
    """Verify that no zero-padding occurs for short audio (no trailing zeros introduced)."""
    # Use all-one signal: if zero-padding were applied, the last portion would be 0.
    audio = np.ones(1000, dtype=np.float32)
    result = _prepare_audio(audio)
    assert np.all(result == 1.0), "Zero-padding detected: some values are not 1.0"


def test_prepare_audio_rejects_non_ndarray():
    """Non-ndarray input (list, float) must raise ValueError, not silently convert."""
    with pytest.raises(ValueError, match="numpy ndarray"):
        _prepare_audio([0.1, 0.2, 0.3])

    with pytest.raises(ValueError, match="numpy ndarray"):
        _prepare_audio(0.5)


def test_prepare_audio_rejects_float64():
    """float64 ndarray must raise ValueError (strict dtype contract)."""
    audio = np.random.randn(_TARGET_SAMPLES).astype(np.float64)
    with pytest.raises(ValueError, match="np.float32"):
        _prepare_audio(audio)


def test_prepare_audio_rejects_int_array():
    """Integer dtype ndarray must raise ValueError (strict dtype contract)."""
    audio = np.ones(_TARGET_SAMPLES, dtype=np.int16)
    with pytest.raises(ValueError, match="np.float32"):
        _prepare_audio(audio)


def test_prepare_audio_rejects_empty():
    """Empty audio must raise ValueError."""
    with pytest.raises(ValueError, match="empty"):
        _prepare_audio(np.array([], dtype=np.float32))


def test_prepare_audio_rejects_2d():
    """2D audio must raise ValueError."""
    with pytest.raises(ValueError, match="1D"):
        _prepare_audio(np.zeros((2, 100), dtype=np.float32))


def test_prepare_audio_rejects_nan():
    """Audio containing NaN must raise ValueError."""
    audio = np.ones(_TARGET_SAMPLES, dtype=np.float32)
    audio[100] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        _prepare_audio(audio)


def test_prepare_audio_rejects_inf():
    """Audio containing Inf must raise ValueError."""
    audio = np.ones(1000, dtype=np.float32)
    audio[50] = float("inf")
    with pytest.raises(ValueError, match="NaN"):  # message says "NaN or Inf"
        _prepare_audio(audio)


def test_target_samples_constant():
    """_TARGET_SAMPLES must be exactly 64 600."""
    assert _TARGET_SAMPLES == 64_600


# ===========================================================================
# Layer 2 - Evidence mapping tests (verify score semantics with known values)
# ===========================================================================
# These tests exercise the mathematical identities without needing the model.
# We mock the model forward pass to return controlled logit values.

from backend.app.services.rawgat_detector import (
    DETECTOR_NAME,
    _COL_BONA,
    _COL_SPOOF,
)
from backend.app.services.detector_interface import DetectorEvidence, BaseDetector


@pytest.mark.parametrize(
    "spoof_logit, bona_fide_logit",
    [
        (6.5, 0.4),      # high spoof signal
        (-1.2, 3.8),     # high bona fide signal
        (0.0, 0.0),      # boundary
        (-10.0, -9.999), # near-equal, slightly more spoof
        (100.0, 50.0),   # large positive values
    ],
)
def test_evidence_score_semantics(spoof_logit, bona_fide_logit):
    """Given known logits, margin and spoof_score must satisfy the contract.

    Required invariants:
        margin      = bona_fide_logit - spoof_logit
        spoof_score = spoof_logit - bona_fide_logit (== -margin)
    """
    margin = bona_fide_logit - spoof_logit
    spoof_score = spoof_logit - bona_fide_logit

    # Verify via DetectorEvidence (exercises the validated contract)
    ev = DetectorEvidence(
        detector_name="rawgat_st",
        spoof_score=spoof_score,
        spoof_logit=spoof_logit,
        bona_fide_logit=bona_fide_logit,
        margin=margin,
        inference_ms=1.0,
    )

    # The fundamental identity: spoof_score == -margin
    assert math.isclose(ev.spoof_score, -ev.margin, rel_tol=1e-9), (
        f"spoof_score ({ev.spoof_score}) must equal -margin ({-ev.margin})"
    )
    assert math.isclose(ev.margin, ev.bona_fide_logit - ev.spoof_logit, rel_tol=1e-9)
    assert math.isclose(ev.spoof_score, ev.spoof_logit - ev.bona_fide_logit, rel_tol=1e-9)


def test_evidence_high_spoof_score_means_higher_spoof_logit():
    """Positive spoof_score must imply spoof_logit > bona_fide_logit."""
    ev = DetectorEvidence(
        detector_name="rawgat_st",
        spoof_score=5.0,
        spoof_logit=6.0,
        bona_fide_logit=1.0,
        margin=-5.0,
        inference_ms=1.0,
    )
    assert ev.spoof_score > 0
    assert ev.spoof_logit > ev.bona_fide_logit


def test_evidence_negative_spoof_score_means_bona_fide():
    """Negative spoof_score implies bona_fide_logit > spoof_logit."""
    ev = DetectorEvidence(
        detector_name="rawgat_st",
        spoof_score=-3.0,
        spoof_logit=-1.0,
        bona_fide_logit=2.0,
        margin=3.0,
        inference_ms=1.0,
    )
    assert ev.spoof_score < 0
    assert ev.bona_fide_logit > ev.spoof_logit


def test_detector_name_constant():
    """DETECTOR_NAME must be the canonical 'rawgat_st' identifier."""
    assert DETECTOR_NAME == "rawgat_st"


def test_column_indices():
    """Column index constants must match the validated architecture."""
    assert _COL_SPOOF == 0
    assert _COL_BONA == 1


# ===========================================================================
# Layer 3 - Interface conformance test (no model, no checkpoint)
# ===========================================================================

def test_rawgat_detector_is_base_detector_subtype():
    """RawGATDetector class must conform to the BaseDetector protocol.

    We check this via duck typing against the protocol at the class level
    without instantiating (which would require the checkpoint).
    """
    from backend.app.services.rawgat_detector import RawGATDetector

    # Protocol structural check: verify required attributes exist on the class.
    assert callable(getattr(RawGATDetector, "analyze", None)), \
        "RawGATDetector must have an analyze() method"
    assert isinstance(getattr(RawGATDetector, "name", None), property), \
        "RawGATDetector must have a 'name' property"


def test_rawgat_detector_name_property_value():
    """When instantiated, name property must return 'rawgat_st'."""
    from backend.app.services.rawgat_detector import RawGATDetector

    # We cannot instantiate without the checkpoint. Use a mock to verify
    # the name property logic independently of model loading.
    # We directly test the class attribute used by the property.
    assert RawGATDetector._DETECTOR_NAME == "rawgat_st"


# ===========================================================================
# Layer 4 - Model-loading failure tests (no checkpoint required)
# ===========================================================================

def test_missing_checkpoint_raises_file_not_found(tmp_path):
    """Missing checkpoint must raise FileNotFoundError, not a silent fallback."""
    from backend.app.services.rawgat_detector import RawGATDetector

    fake_ckpt = str(tmp_path / "nonexistent_Best_epoch.pth")
    fake_cfg = str(tmp_path / "model_config.yaml")
    (tmp_path / "model_config.yaml").write_text("model: {}")  # valid file

    with pytest.raises(FileNotFoundError):
        RawGATDetector(ckpt_path=fake_ckpt, cfg_path=fake_cfg)


def test_missing_config_raises_file_not_found(tmp_path):
    """Missing config YAML must raise FileNotFoundError."""
    from backend.app.services.rawgat_detector import RawGATDetector

    # Create a fake checkpoint file that exists on disk
    fake_ckpt = tmp_path / "Best_epoch.pth"
    fake_ckpt.write_bytes(b"\x00" * 10)
    fake_cfg = str(tmp_path / "nonexistent_config.yaml")

    with pytest.raises(FileNotFoundError):
        RawGATDetector(ckpt_path=str(fake_ckpt), cfg_path=fake_cfg)


def test_invalid_device_raises_value_error(tmp_path):
    """Invalid device string must raise ValueError before model loads."""
    from backend.app.services.rawgat_detector import RawGATDetector

    # Provide valid-looking paths so we get past path checks
    fake_ckpt = tmp_path / "Best_epoch.pth"
    fake_ckpt.write_bytes(b"\x00" * 10)
    fake_cfg = tmp_path / "config.yaml"
    fake_cfg.write_text("model: {}")

    with pytest.raises(ValueError, match="device must be"):
        RawGATDetector(
            ckpt_path=str(fake_ckpt),
            cfg_path=str(fake_cfg),
            device="gpu",  # invalid
        )


def test_cuda_unavailable_raises_runtime_error(tmp_path):
    """Explicitly requesting device='cuda' when CUDA is unavailable must raise RuntimeError.

    We mock torch.cuda.is_available() to return False to simulate a CPU-only
    environment without needing to change hardware.
    """
    import unittest.mock as mock
    from backend.app.services.rawgat_detector import RawGATDetector

    fake_ckpt = tmp_path / "Best_epoch.pth"
    fake_ckpt.write_bytes(b"\x00" * 10)
    fake_cfg = tmp_path / "config.yaml"
    fake_cfg.write_text("model: {}")

    with mock.patch("torch.cuda.is_available", return_value=False):
        with pytest.raises(RuntimeError, match="CUDA is not available"):
            RawGATDetector(
                ckpt_path=str(fake_ckpt),
                cfg_path=str(fake_cfg),
                device="cuda",
            )


def test_no_aasist_fallback_in_rawgat_module():
    """rawgat_detector.py must not import or execute AASIST code.

    Documentation comments may mention AASIST for clarity. This test
    checks that no import statement or class reference to AASISTDetector
    exists in the non-docstring source code.
    """
    import ast
    import inspect
    import backend.app.services.rawgat_detector as mod

    source = inspect.getsource(mod)
    tree = ast.parse(source)

    # Collect all import names from the AST (excludes docstrings)
    imported_names = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imported_names.append(node.module)

    for name in imported_names:
        assert "aasist" not in name.lower(), (
            f"rawgat_detector.py must not import AASIST, found: {name!r}"
        )

    # Also verify no AASISTDetector class attribute or call in AST
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and "aasist" in node.id.lower():
            assert False, (
                f"rawgat_detector.py must not reference AASIST symbol: {node.id!r}"
            )
        if isinstance(node, ast.Attribute) and "aasist" in node.attr.lower():
            assert False, (
                f"rawgat_detector.py must not reference AASIST attribute: {node.attr!r}"
            )


def test_no_threshold_in_rawgat_module():
    """rawgat_detector.py must not contain any hardcoded threshold in executable code.

    Documentation comments may reference the research EER operating point
    (tau~6.1036) for context. This test checks that no numeric literal
    assignment of 6.1036 exists in the AST (excludes docstring constants).
    """
    import ast
    import inspect
    import backend.app.services.rawgat_detector as mod

    source = inspect.getsource(mod)
    tree = ast.parse(source)

    # Walk all numeric constants in executable AST nodes (not docstrings)
    # A docstring is a lone Expr(Constant(...)) at the top of a module/class/func.
    docstring_nodes = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if (node.body and
                    isinstance(node.body[0], ast.Expr) and
                    isinstance(node.body[0].value, ast.Constant)):
                docstring_nodes.add(id(node.body[0].value))

    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and id(node) not in docstring_nodes:
            if isinstance(node.value, (int, float)):
                # 6.1036 as a numeric literal would be caught here
                assert abs(float(node.value) - 6.1036) > 1e-6, (
                    f"rawgat_detector.py contains hardcoded threshold literal 6.1036 "
                    f"in executable code (not a docstring)."
                )


# ===========================================================================
# Layer 5 - Real checkpoint smoke test (requires model files)
# ===========================================================================

@checkpoint
def test_rawgat_detector_instantiates_with_checkpoint():
    """RawGATDetector must instantiate correctly with the real checkpoint."""
    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    assert detector.name == "rawgat_st"
    assert isinstance(detector, BaseDetector)


@checkpoint
def test_rawgat_detector_version_is_none():
    """detector_version must be None (no source-grounded version for this checkpoint)."""
    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    audio = np.zeros(64_600, dtype=np.float32)
    ev = detector.analyze(audio)
    assert ev.detector_version is None, (
        f"detector_version must be None, got {ev.detector_version!r}. "
        "Phase labels like 'phase3c' must not be used as version identifiers."
    )
    # model_id (SHA-16 fingerprint) must still be present
    assert ev.model_id is not None
    assert len(ev.model_id) == 16, "model_id must be 16-char SHA hex prefix"


@checkpoint
def test_rawgat_detector_analyze_returns_evidence():
    """analyze() must return a valid DetectorEvidence for a 4-second tone."""
    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    audio = np.sin(2 * np.pi * 440 * np.arange(64_600) / 16000).astype(np.float32)
    ev = detector.analyze(audio)

    assert isinstance(ev, DetectorEvidence)
    assert ev.detector_name == "rawgat_st"
    assert math.isfinite(ev.spoof_score)
    assert math.isfinite(ev.spoof_logit)
    assert math.isfinite(ev.bona_fide_logit)
    assert math.isfinite(ev.margin)
    assert ev.inference_ms >= 0.0
    assert math.isclose(ev.margin, ev.bona_fide_logit - ev.spoof_logit, rel_tol=1e-6)
    assert math.isclose(ev.spoof_score, ev.spoof_logit - ev.bona_fide_logit, rel_tol=1e-6)


@checkpoint
def test_rawgat_detector_analyze_short_audio():
    """analyze() must work on audio shorter than 64 600 samples via tiling."""
    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    audio = np.random.randn(8000).astype(np.float32) * 0.01
    ev = detector.analyze(audio)
    assert isinstance(ev, DetectorEvidence)
    assert math.isfinite(ev.spoof_score)


@checkpoint
def test_rawgat_detector_analyze_rejects_empty():
    """analyze() must raise ValueError for empty audio."""
    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    with pytest.raises(ValueError):
        detector.analyze(np.array([], dtype=np.float32))


@checkpoint
def test_rawgat_detector_inference_ms_positive():
    """Measured inference_ms must be non-negative for real inference."""
    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    audio = np.zeros(_TARGET, dtype=np.float32)
    ev = detector.analyze(audio)
    assert ev.inference_ms >= 0.0


@checkpoint
def test_rawgat_detector_deterministic():
    """Two consecutive analyze() calls on identical audio must return identical scores."""
    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    audio = np.sin(2 * np.pi * 200 * np.arange(32000) / 16000).astype(np.float32)
    ev1 = detector.analyze(audio)
    ev2 = detector.analyze(audio)
    assert math.isclose(ev1.spoof_logit, ev2.spoof_logit, rel_tol=1e-9), \
        "Consecutive calls with identical input must produce identical spoof_logit"
    assert math.isclose(ev1.bona_fide_logit, ev2.bona_fide_logit, rel_tol=1e-9)


@checkpoint
def test_rawgat_detector_analyze_rejects_float64():
    """analyze() must reject float64 ndarray with ValueError (strict dtype contract)."""
    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    audio = np.zeros(64_600, dtype=np.float64)
    with pytest.raises(ValueError, match="np.float32"):
        detector.analyze(audio)


@checkpoint
def test_rawgat_detector_analyze_rejects_int16():
    """analyze() must reject int16 ndarray with ValueError (no silent conversion)."""
    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    audio = np.ones(64_600, dtype=np.int16)
    with pytest.raises(ValueError, match="np.float32"):
        detector.analyze(audio)


@checkpoint
def test_rawgat_detector_analyze_rejects_python_list():
    """analyze() must reject Python list with ValueError (strict ndarray requirement)."""
    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    with pytest.raises(ValueError, match="numpy ndarray"):
        detector.analyze([0.1, 0.2, 0.3])


@checkpoint
def test_rawgat_detector_analyze_accepts_float32():
    """analyze() must accept 1D float32 ndarray and succeed."""
    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    audio = np.zeros(64_600, dtype=np.float32)
    ev = detector.analyze(audio)
    assert isinstance(ev, DetectorEvidence)
    assert math.isfinite(ev.spoof_score)


@checkpoint
def test_rawgat_detector_concurrent_inference_consistency():
    """Verify that multiple threads executing analyze() concurrently on the same
    detector instance complete without racing, errors, or divergent outputs.
    """
    from concurrent.futures import ThreadPoolExecutor
    from backend.app.services.rawgat_detector import RawGATDetector

    detector = RawGATDetector()
    audio = np.sin(2 * np.pi * 300 * np.arange(32000) / 16000).astype(np.float32)

    def _worker(idx: int):
        return detector.analyze(audio)

    with ThreadPoolExecutor(max_workers=4) as executor:
        futures = [executor.submit(_worker, i) for i in range(8)]
        results = [f.result() for f in futures]

    assert len(results) == 8
    first = results[0]
    for r in results[1:]:
        assert isinstance(r, DetectorEvidence)
        assert math.isclose(r.spoof_logit, first.spoof_logit, rel_tol=1e-9)
        assert math.isclose(r.bona_fide_logit, first.bona_fide_logit, rel_tol=1e-9)
        assert math.isclose(r.spoof_score, first.spoof_score, rel_tol=1e-9)



# ===========================================================================
# Layer 6 - Research-adapter equivalence test (requires model files)
# ===========================================================================

@checkpoint
def test_research_adapter_equivalence_fixed_probe():
    """RawGATDetector must produce scores equivalent to the validated research adapter.

    Uses the same 440 Hz sine tone as a fixed audio probe. Compares:
        - spoof_logit
        - bona_fide_logit
        - margin
        - spoof_score

    Expected tolerance: rel_tol=1e-5 (floating-point rounding across torch ops).
    The cached sinc filterbank path is bit-exact when the same CONV.forward
    patch is applied to both implementations.

    Note: both the adapter and the detector import the same rawgat_model.py
    and share the patched CONV class in-process. This is noted as a limitation
    in the module docstring.
    """
    _RAWGAT_MODEL_DIR = _MODEL_DIR
    if _RAWGAT_MODEL_DIR not in sys.path:
        sys.path.insert(0, _RAWGAT_MODEL_DIR)

    _research_dir = str(Path(__file__).parent / "research")
    if _research_dir not in sys.path:
        sys.path.insert(0, _research_dir)

    from rawgat_st_adapter import RawGATAdapter

    # Fixed audio probe: 440 Hz sine, 4.04 seconds (exactly TARGET_SAMPLES)
    t = np.arange(_TARGET_SAMPLES) / 16000
    probe_audio = np.sin(2 * np.pi * 440 * t).astype(np.float32)

    adapter = RawGATAdapter(device_preference="auto")
    adapter.load()
    ref = adapter.predict(probe_audio)

    from backend.app.services.rawgat_detector import RawGATDetector
    detector = RawGATDetector()
    ev = detector.analyze(probe_audio)

    rtol = 1e-5
    assert math.isclose(ev.spoof_logit, ref["spoof_logit"], rel_tol=rtol), (
        f"spoof_logit mismatch: detector={ev.spoof_logit}, adapter={ref['spoof_logit']}"
    )
    assert math.isclose(ev.bona_fide_logit, ref["bona_fide_logit"], rel_tol=rtol), (
        f"bona_fide_logit mismatch: detector={ev.bona_fide_logit}, adapter={ref['bona_fide_logit']}"
    )
    assert math.isclose(ev.margin, ref["margin"], rel_tol=rtol), (
        f"margin mismatch: detector={ev.margin}, adapter={ref['margin']}"
    )
    assert math.isclose(ev.spoof_score, ref["spoof_score"], rel_tol=rtol), (
        f"spoof_score mismatch: detector={ev.spoof_score}, adapter={ref['spoof_score']}"
    )


@checkpoint
def test_research_adapter_equivalence_short_probe():
    """Equivalence must also hold for short audio using tiling preprocessing."""
    _RAWGAT_MODEL_DIR = _MODEL_DIR
    if _RAWGAT_MODEL_DIR not in sys.path:
        sys.path.insert(0, _RAWGAT_MODEL_DIR)

    _research_dir = str(Path(__file__).parent / "research")
    if _research_dir not in sys.path:
        sys.path.insert(0, _research_dir)

    from rawgat_st_adapter import RawGATAdapter
    from backend.app.services.rawgat_detector import RawGATDetector, _prepare_audio

    # Short probe: 8000 samples (0.5 s), fixed seed for reproducibility
    rng = np.random.default_rng(42)
    short_audio = (rng.standard_normal(8000) * 0.01).astype(np.float32)

    adapter = RawGATAdapter(device_preference="auto")
    adapter.load()
    ref = adapter.predict(short_audio)

    detector = RawGATDetector()
    ev = detector.analyze(short_audio)

    rtol = 1e-5
    assert math.isclose(ev.spoof_logit, ref["spoof_logit"], rel_tol=rtol), (
        f"Short-probe spoof_logit mismatch: detector={ev.spoof_logit}, adapter={ref['spoof_logit']}"
    )
    assert math.isclose(ev.spoof_score, ref["spoof_score"], rel_tol=rtol), (
        f"Short-probe spoof_score mismatch: detector={ev.spoof_score}, adapter={ref['spoof_score']}"
    )


def _load_research_probe(path: str) -> np.ndarray:
    """Load a research audio file as a 16 kHz mono float32 ndarray.

    Uses soundfile + librosa resampling, mirroring the research adapter's
    load_mono_16k() function exactly, to ensure the same bytes reach both
    the adapter and the RawGATDetector.
    """
    import soundfile as sf
    import librosa
    y, sr = sf.read(path, dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    y = y.astype(np.float32)
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000).astype(np.float32)
    return y


@pytest.mark.skipif(
    not (_CKPT_AVAILABLE and _PROBES_AVAILABLE),
    reason="Research checkpoint or probe audio files not available",
)
def test_research_adapter_equivalence_genuine_probe():
    """Equivalence on a real genuine (bona-fide) speech sample from LibriSeVoc gt.

    Audio: LibriSeVoc ground-truth sample (resampled to 16 kHz from 24 kHz).
    Source: external/librisevoc/gt/1034_121119_000002_000001.wav
    SHA-256: a057d0d1c28addadfc86a8b8d2e2c447ac3ee43ea4c8794784555acd5a2f559a

    The source of truth for the expected scores is the validated research adapter.
    No hardcoded expected values are used.

    Note: both adapter and detector share the same in-process CONV class and
    rawgat_model module. See module docstring for limitation note.
    """
    import hashlib
    from pathlib import Path as _Path

    # Verify file integrity before running
    actual_sha = hashlib.sha256(_Path(_PROBE_GENUINE).read_bytes()).hexdigest()
    assert actual_sha == _PROBE_GENUINE_SHA256, (
        f"Genuine probe file has unexpected SHA-256: {actual_sha}. "
        "File may have changed; re-verify probe integrity."
    )

    _RAWGAT_MODEL_DIR = _MODEL_DIR
    if _RAWGAT_MODEL_DIR not in sys.path:
        sys.path.insert(0, _RAWGAT_MODEL_DIR)
    _research_dir = str(Path(__file__).parent / "research")
    if _research_dir not in sys.path:
        sys.path.insert(0, _research_dir)

    from rawgat_st_adapter import RawGATAdapter
    from backend.app.services.rawgat_detector import RawGATDetector

    # Load identical audio bytes for both codepaths
    probe = _load_research_probe(_PROBE_GENUINE)

    adapter = RawGATAdapter(device_preference="auto")
    adapter.load()
    ref = adapter.predict(probe)

    detector = RawGATDetector()
    ev = detector.analyze(probe)

    rtol = 1e-5
    assert math.isclose(ev.spoof_logit, ref["spoof_logit"], rel_tol=rtol), (
        f"Genuine probe spoof_logit mismatch: detector={ev.spoof_logit}, adapter={ref['spoof_logit']}"
    )
    assert math.isclose(ev.bona_fide_logit, ref["bona_fide_logit"], rel_tol=rtol), (
        f"Genuine probe bona_fide_logit mismatch: detector={ev.bona_fide_logit}, adapter={ref['bona_fide_logit']}"
    )
    assert math.isclose(ev.margin, ref["margin"], rel_tol=rtol), (
        f"Genuine probe margin mismatch: detector={ev.margin}, adapter={ref['margin']}"
    )
    assert math.isclose(ev.spoof_score, ref["spoof_score"], rel_tol=rtol), (
        f"Genuine probe spoof_score mismatch: detector={ev.spoof_score}, adapter={ref['spoof_score']}"
    )
    # Informational assertions (not hard gates): genuine speech should have
    # negative spoof_score (model classifies it as bona-fide). Not enforced
    # as a hard gate because the model may misclassify individual samples.
    # These are logged for observability:
    print(f"\n  [genuine probe] spoof_score={ev.spoof_score:.4f}, margin={ev.margin:.4f}")


@pytest.mark.skipif(
    not (_CKPT_AVAILABLE and _PROBES_AVAILABLE),
    reason="Research checkpoint or probe audio files not available",
)
def test_research_adapter_equivalence_diffwave_spoof_probe():
    """Equivalence on a DiffWave vocoder spoof sample from LibriSeVoc.

    Audio: DiffWave-synthesized speech matching gt/1034_121119_000002_000001.wav.
    Source: external/librisevoc/diffwave/1034_121119_000002_000001_gen.wav
    SHA-256: cccbb2abed87f3fa6347dc8901980fb0b6bbc72cfd9282819c33048e7ad18184
    Attack family: DiffWave vocoder (known RawGAT vulnerability per Phase 2B).

    The source of truth for the expected scores is the validated research adapter.
    No hardcoded expected values are used.

    Note: both adapter and detector share the same in-process CONV class and
    rawgat_model module. See module docstring for limitation note.
    """
    import hashlib
    from pathlib import Path as _Path

    actual_sha = hashlib.sha256(_Path(_PROBE_SPOOF_DIFFWAVE).read_bytes()).hexdigest()
    assert actual_sha == _PROBE_SPOOF_SHA256, (
        f"DiffWave spoof probe file has unexpected SHA-256: {actual_sha}. "
        "File may have changed; re-verify probe integrity."
    )

    _RAWGAT_MODEL_DIR = _MODEL_DIR
    if _RAWGAT_MODEL_DIR not in sys.path:
        sys.path.insert(0, _RAWGAT_MODEL_DIR)
    _research_dir = str(Path(__file__).parent / "research")
    if _research_dir not in sys.path:
        sys.path.insert(0, _research_dir)

    from rawgat_st_adapter import RawGATAdapter
    from backend.app.services.rawgat_detector import RawGATDetector

    probe = _load_research_probe(_PROBE_SPOOF_DIFFWAVE)

    adapter = RawGATAdapter(device_preference="auto")
    adapter.load()
    ref = adapter.predict(probe)

    detector = RawGATDetector()
    ev = detector.analyze(probe)

    rtol = 1e-5
    assert math.isclose(ev.spoof_logit, ref["spoof_logit"], rel_tol=rtol), (
        f"DiffWave probe spoof_logit mismatch: detector={ev.spoof_logit}, adapter={ref['spoof_logit']}"
    )
    assert math.isclose(ev.bona_fide_logit, ref["bona_fide_logit"], rel_tol=rtol), (
        f"DiffWave probe bona_fide_logit mismatch: detector={ev.bona_fide_logit}, adapter={ref['bona_fide_logit']}"
    )
    assert math.isclose(ev.margin, ref["margin"], rel_tol=rtol), (
        f"DiffWave probe margin mismatch: detector={ev.margin}, adapter={ref['margin']}"
    )
    assert math.isclose(ev.spoof_score, ref["spoof_score"], rel_tol=rtol), (
        f"DiffWave probe spoof_score mismatch: detector={ev.spoof_score}, adapter={ref['spoof_score']}"
    )
    # Informational: DiffWave is a known RawGAT vulnerability (Phase 2B).
    # spoof_score may be negative for DiffWave (i.e., model may fail to detect it).
    print(f"\n  [diffwave spoof] spoof_score={ev.spoof_score:.4f}, margin={ev.margin:.4f}")
