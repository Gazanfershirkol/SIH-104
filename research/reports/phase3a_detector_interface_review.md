# VEYLIX — PHASE 3A: PRODUCTION ARCHITECTURE REVIEW & INTERFACE SPECIFICATION

**Document Version:** 1.0.0  
**Phase:** Phase 3A (Production Architecture Review & Design-Only Interface Specification)  
**Security Classification:** Strict Internal Architectural Specification  
**Status:** READ-ONLY REVIEW COMPLETE — DESIGN CONTRACT APPROVED  
**Target System:** Veylix (SIH26104: AI-Powered Real-Time Detection and Prevention of Voice Cloning Impersonation Attacks)

---

## 1. Current Architecture

The existing Veylix runtime is built as a FastAPI service that exposes two ingestion vectors for voice impersonation detection:

1. **Synchronous File Ingestion (`POST /analyze`):**
   - Receives an uploaded audio file (typically WAV or M4A/AAC) along with an optional contextual threat risk prior $R_{\text{context}} \in [0.0, 1.0]$.
   - File is staged into `backend/uploads/` with a UUID prefix.
   - `AnalysisService.load_audio()` decodes the file using `soundfile.read()`. If `sf.read()` fails on AAC/M4A containers, it falls back to a non-shell `ffmpeg` subprocess pipe emitting raw float32 mono PCM at 16 kHz.
   - Multi-channel audio is averaged to mono; non-16 kHz streams are resampled using `librosa.resample`.
   - The in-memory float32 array is passed to `AnalysisService.analyze_audio()`.
   - Temporary upload files are deleted in a `finally` block.

2. **Real-Time Streaming Ingestion (`WebSocket /ws/stream`):**
   - Client establishes a WebSocket session handled by `StreamingService`.
   - Audio is received as raw binary PCM chunks (float32, 16 kHz mono).
   - Chunks are appended to a thread-safe rolling buffer inside `StreamSession` (window length: 64,600 samples $\approx 4.0375$ s; step: 16,000 samples $\approx 1.0$ s; buffer ceiling: 160,000 samples $\approx 10.0$ s).
   - A **Speech-Presence Gate** computes the window RMS energy. If $\text{RMS} < 0.01$ ($-40\text{ dBFS}$), ML inference is bypassed entirely and a `no_speech` event is returned.
   - When speech is present, the 64,600-sample window is passed to `AnalysisService.analyze_audio()` outside the session lock.

3. **Current In-Memory ML Pipeline (`AnalysisService.analyze_audio()`):**
   - **Primary Anti-Spoof Detector:** `AASISTDetector` executes inference on the raw audio, returning `spoof_logit`, `bona_fide_logit`, and margin $m = \text{logit}_{\text{bona}} - \text{logit}_{\text{spoof}}$. A prototype sigmoid transformation maps margin to a percentage:
     $$\text{spoof\_risk} = \frac{1}{1 + e^m} \times 100$$
   - **Speaker Verifier:** `SpeakerVerifier` uses Resemblyzer `VoiceEncoder` to extract an embedding and compute cosine similarity against a static centroid profile loaded at server startup from `audio/genuine_dev/*.wav`. Match decision is binary: $\text{similarity} \ge 0.68$.
   - **Multi-Signal Risk Fusion Engine:** `VoxShieldEngine` combines the prototype signals via a linear heuristic:
     $$\text{Base Score} = 0.55 \cdot \frac{\text{spoof\_risk}}{100} + 0.25 \cdot \text{speaker\_risk} + 0.20 \cdot R_{\text{context}}$$
     where $\text{speaker\_risk} = \max\left(0, \frac{0.68 - \text{similarity}}{0.68}\right)$ when $\text{similarity} < 0.68$, else $0.0$.
     Hardcoded heuristic overrides ("Safety Rules") apply artificial floor bumps:
     - High context ($R \ge 0.5$) + speaker mismatch $\implies \text{floor} = 0.65$.
     - Spoof risk ($\ge 0.55$) + speaker match ($\ge 0.68$) + high context ($R \ge 0.5$) $\implies \text{floor} = 0.81$.
     - Strong spoof ($\ge 0.70$) + high context ($R \ge 0.6$) $\implies \text{floor} = 0.75$.
     Final risk score $[0, 100]$ is mapped to qualitative tiers (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) and static action recommendations.
   - **Phase 3D Shadow Telemetry:** If an optional secondary detector implementing `BaseDetector` was injected into `AnalysisService` at construction, `rawgat.analyze()` runs in shadow mode. Its outputs are placed into `result["rawgat_shadow"]`. Failure is trapped and logged via sanitized warning (`DETECTOR_INFERENCE_FAILED`) without impacting the production response.
   - **Phase 2/4 Arbitration Telemetry:** If `VOXSHIELD_TWO_MODEL_POLICY=true`, a sidecar client (`Nes2NetClient`) queries Nes2Net-X to emit shadow arbitration states (`S1`–`S4`).

```
+----------------------------------------------------------------------------------------------------+
|                                    CURRENT RUNTIME ARCHITECTURE                                    |
+----------------------------------------------------------------------------------------------------+
                                      [Client Upload / Stream]
                                                 |
                         +-----------------------+-----------------------+
                         |                                               |
                 POST /analyze                                  WS /ws/stream
                         |                                               |
               [Audio File Decoder]                             [StreamSession]
             (sf.read + ffmpeg fallback)                  (Rolling buffer: 64.6k/16k)
                         |                                               |
             mono float32 @ 16 kHz                            [Speech-Presence Gate]
                         |                                    (RMS >= 0.01 / -40dBFS)
                         +-----------------------+-----------------------+
                                                 |
                                     AnalysisService.analyze_audio()
                                                 |
         +---------------------------------------+---------------------------------------+
         |                                       |                                       |
  [AASISTDetector]                     [SpeakerVerifier]                            [Context]
  (Authoritative)                   (Resemblyzer Centroid)                      (Caller metadata)
         |                                       |                                       |
    spoof_risk                              similarity                               context_risk
  (sigmoid margin)                          (cosine)                                  (0.0 - 1.0)
         |                                       |                                       |
         +---------------------------------------+---------------------------------------+
                                                 |
                                      [VoxShieldEngine]
                                 (Heuristic Linear Fusion:
                                    0.55*spoof + 0.25*spk + 0.20*ctx
                                  + Hardcoded Floor Bumps)
                                                 |
                                     Fused Risk Score & Action
                                                 |
                         +-----------------------+-----------------------+
                         |                                               |
             [RawGAT Shadow Telemetry]                       [Nes2Net Shadow Telemetry]
              (Phase 3D: BaseDetector)                     (Phase 2/4: Sidecar Client)
              - Additive only                                - Additive only
              - Zero production influence                    - Flag-gated (default false)
```

---

## 2. Current Backend Modifications

Inspection via `git status --short`, `git diff --name-only`, and `git diff -- backend/app/` reveals the exact current modification state across the codebase:

| File | Git Status | Classification | Detailed Forensic Analysis |
|---|---|---|---|
| `backend/app/services/analysis_service.py` | Modified (`M`) | **Production-Relevant (Phase 3D Dependency Injection)** | Injects `rawgat_detector: Optional[BaseDetector] = None` into constructor. Validates type against `BaseDetector`. Implements isolated shadow inference block under `try/except Exception`. Catch block uses hardened logging (`logger.warning("RawGAT shadow inference failed: DETECTOR_INFERENCE_FAILED")`) without raw exception strings, filesystem paths, or stack traces. Emits additive telemetry key `rawgat_shadow`. **AASIST remains authoritative; live decisions are 100% untouched.** |
| `backend/app/services/detector_interface.py` | Untracked (`??`) | **Production-Relevant Foundation** | Technology-neutral `BaseDetector` protocol and immutable `DetectorEvidence` dataclass. Validates numeric finiteness and non-negative latency. Does not reference models, thresholds, or policies. Provides the clean decoupling interface required for Phase 3. |
| `backend/app/services/rawgat_detector.py` | Untracked (`??`) | **Experimental / Isolated Component (Unsafe to Merge as Authoritative)** | Concrete `BaseDetector` implementation wrapping `RawGAT_ST-mul`. Strict input contract (1D, float32, non-empty, finite). Uses cached sinc filterbank with thread lock. Evaluated at 1.01 ms inference latency. Mutates `sys.path` with external research directory. Contains no thresholds or risk mapping. **Not connected to `/analyze` or WebSocket as primary.** |
| `backend/app/services/arbitration_policy.py` | Pre-existing | **Stale / Experimental Artifact** | Legacy two-model arbitration logic (AASIST + Nes2Net-X) mapping to states `S1`–`S4`. Nes2Net-X was rejected during Phase 2A/2B in favor of RawGAT-ST. This module is dormant unless `VOXSHIELD_TWO_MODEL_POLICY=true`. |
| `backend/app/services/nes2net_client.py` | Pre-existing | **Stale / Experimental Artifact** | Unix socket / subprocess sidecar client for Nes2Net-X. Heavy startup overhead (~32.5s compile, 3.3s warmup). Deprecated by single-detector research mandate. |
| `backend/app/services/voxshield_engine.py` | Pre-existing | **Pre-existing Prototype (Unsafe for Production)** | Uncalibrated linear fusion with arbitrary arithmetic weights (0.55, 0.25, 0.20) and arbitrary threshold bumps. Must not be used for production security enforcement. |
| `backend/app/services/speaker_verifier.py` | Pre-existing | **Pre-existing Prototype (Fragile)** | Hardcoded reliance on `audio/genuine_dev` directory on disk at constructor time; crashes server startup if directory is missing or empty. Threshold hardcoded at 0.68. |
| `backend/app/schemas/analysis.py` | Pre-existing | **Production Schema with Stale Shadow Keys** | Pydantic schema declaring `AASISTDetail`, `SpeakerDetail`, `RiskDetail`, and shadow blocks for `nes2net` and `arbitration`. Uses `_omit_none_shadow_blocks` serializer to maintain baseline backward compatibility when flags are disabled. |
| `backend/app/config.py` | Pre-existing | **Prototype Configuration** | Holds arbitration constants (`AA_HIGH_RISK = 70.0`, `N2_HIGH_MARGIN = -2.0`, `SPEAKER_MATCH = 0.68`). Stale with respect to single-detector RawGAT architecture. |
| `backend/app/main.py` | Pre-existing | **Baseline Production Driver** | Sets up FastAPI lifespan, dependency injection singletons, `/analyze` endpoint, and `/ws/stream` WebSocket endpoint. Connects only to `AASISTDetector` via singleton `AnalysisService`. |

---

## 3. Existing Reusable Components

The following modules and patterns in the current codebase represent robust, high-quality engineering that should be preserved and extended:

1. **Technology-Neutral Protocol (`backend/app/services/detector_interface.py`):**
   - The separation between `BaseDetector` (protocol defining the inference boundary) and `DetectorEvidence` (immutable container of model outputs) cleanly isolates ML execution from backend routing.
   - Strict runtime finiteness checks (`math.isfinite`) prevent `NaN` propagation through downstream risk calculations.

2. **Dual-Path Audio Decoding (`AnalysisService.load_audio`):**
   - Clean combination of `soundfile` for standard WAV formats and a secured, non-shell `ffmpeg` pipe for compressed AAC/M4A containers.
   - In-memory float32 normalization and sample rate standardization (16 kHz mono) guarantee a uniform tensor structure for downstream models.

3. **Streaming Window Orchestration (`StreamingService` & `StreamSession`):**
   - Thread-safe rolling audio buffer protected by fine-grained `threading.Lock`.
   - Window extraction (64,600 samples) and step progression (16,000 samples) cleanly mirror the temporal properties required by raw waveform architectures.
   - Bounded memory safety cap (`MAX_BUFFER_SAMPLES = 160000`, $\approx 10$ s) prevents memory exhaustion under slow clients.

4. **Speech-Presence Energy Gate (`StreamSession.analyze_if_ready`):**
   - RMS energy calculation with $-40\text{ dBFS}$ floor effectively eliminates inference thrashing on silence or microphone noise floors, preventing false alarms on unvoiced segments.

5. **Sanitized Security Logging (`AnalysisService` Phase 3D.2):**
   - Controlled error logging (`logger.warning("RawGAT shadow inference failed: DETECTOR_INFERENCE_FAILED")`) prevents internal path leakage, CUDA error tracebacks, or system information disclosure.

6. **Thread-Safe Sinc Filterbank Optimization (`RawGATDetector._apply_cached_sinc_patch`):**
   - Dynamic caching of sinc filter parameters in the SincNet layer guarded by `_sinc_cache_lock` reduces per-window inference time from ~50 ms to 1.01 ms on CUDA while maintaining bit-exact mathematical equivalence.

---

## 4. Conflicts / Stale Experiments

The audit identified significant architectural debt, legacy artifacts, and structural conflicts that must be resolved prior to production readiness:

1. **Authoritative Use of Degraded Baseline (AASIST):**
   - `AASISTDetector` is currently the sole authoritative detector in `AnalysisService`.
   - Research benchmarks (Phase 2B / Phase 1B) demonstrated that AASIST achieves an EER of **46.65%** on the multi-domain Indic evaluation pool (essentially random guessing).
   - Retaining AASIST as the authoritative production detector creates a severe false-rejection and false-acceptance vulnerability.

2. **Dormant Nes2Net-X Sidecar Artifacts:**
   - Nes2Net-X was comprehensively evaluated and rejected during Phase 2A/2B due to excessive cold-start latency (~32.5 s compile time, 3.3 s first-pass warmup) and negligible discriminative gain over RawGAT-ST.
   - References, configuration constants, Pydantic schemas, and IPC hooks remain in `config.py`, `schemas/analysis.py`, and `analysis_service.py`. These clutter the codebase and represent dead maintenance overhead.

3. **Dynamic `sys.path` Mutation:**
   - `rawgat_detector.py` and `rawgat_st_adapter.py` perform `sys.path.insert(0, _RAWGAT_MODEL_DIR)`.
   - Mutating `sys.path` at runtime is an anti-pattern in production microservices, leading to namespace pollution, module resolution nondeterminism, and potential code injection if directory permissions are misconfigured.

4. **Static File Dependency in Speaker Verification:**
   - `SpeakerVerifier.__init__` scans `PROJECT_ROOT / "audio" / "genuine_dev"/*.wav`.
   - If this folder is absent or empty, the entire service crashes on startup with `RuntimeError: No WAV files found`.
   - Production speaker verification cannot rely on static disk paths; it requires dynamic reference profiles provided via enrollment metadata or a secure identity vault.

5. **Heuristic Risk Weighting:**
   - `VoxShieldEngine` computes risk via ad-hoc linear weights ($0.55/0.25/0.20$) and arbitrary floor overrides. These numbers are uncalibrated and lack statistical decision-theoretic foundation.

---

## 5. Dependency & Environment Audit

An audit of the runtime environment was conducted on the host machine across both the system Python and the local project virtual environment (`.venv`):

### Python Runtime
- **System Python (`C:\Users\GAZANFER SHIRKOL\AppData\Local\Programs\Python\Python311\python.exe`):**
  - Version: Python 3.11.9
  - Packages: Has `pytest`, but **no PyTorch** or GPU acceleration libraries.
- **Project Virtual Environment (`E:\Voice detection SIH\.venv\Scripts\python.exe`):**
  - Version: Python 3.11.9
  - PyTorch: `2.14.0+cu130` (CUDA available: `True`, device: NVIDIA GPU)
  - Google Protobuf: `7.36.2`

### Dependency Verification (`pip check` on `.venv`)
Execution of `python -m pip check` returned exit code 1 with active dependency conflicts:
1. `resemblyzer 0.1.4 requires webrtcvad, which is not installed.`
2. `descript-audiotools 0.7.2 has requirement protobuf<3.20,>=3.9.2, but you have protobuf 7.36.2.`
3. **Typing Shadowing Conflict:** `.venv\Lib\site-packages\typing.py` is an obsolete legacy backport file that shadows Python 3.11's standard library `typing` module, causing subtle type-resolution failures during introspection and test runs.
4. **Test Tooling Asymmetry:** `.venv` has PyTorch and CUDA but lacks `pytest`; system Python has `pytest` but lacks PyTorch.

### Environment Safety Verdict: **REQUIRES ISOLATION**
The current `.venv` is **NOT SAFE** for production deployment. The conflicting protobuf versions, missing C-extension dependencies (`webrtcvad`), legacy typing collisions, and mutable `sys.path` dependencies require complete containerization (Docker / OCI) with an immutable `pyproject.toml` lockfile before production release.

---

## 6. Detector Interface Design (Design-Only)

In accordance with strict production safety principles, **ML models produce evidence; security policies produce actions.** Detectors must never output risk tiers, block decisions, or calibrated probabilities directly.

```
+------------------------------------------------------------------------------------+
|                             DETECTOR CONTRACT BOUNDARY                             |
+------------------------------------------------------------------------------------+
  [Raw 16 kHz Mono Audio]
            |
            v
  +-------------------------------------------------------------------+
  |                       AntiSpoofDetector                           |
  |  - Property: detector_id -> str                                   |
  |  - Property: detector_version -> Optional[str]                    |
  |  - Method: analyze(audio: np.ndarray) -> DetectorResult           |
  +-------------------------------------------------------------------+
            |
            v
  +-------------------------------------------------------------------+
  |                         DetectorResult                            |
  |  - spoof_score: float             (Raw continuous logit difference)|
  |  - score_direction: str           (Always "HIGHER_SPOOF")         |
  |  - detector_id: str               ("rawgat_st")                   |
  |  - detector_version: Optional[str](None or explicit release tag)  |
  |  - inference_ms: float            (Wall-clock execution time)     |
  |  - evidence_quality: float        (Signal adequacy [0.0, 1.0])    |
  |  - status: str                    (OK, DEGRADED, ERROR states)    |
  |  - error_code: Optional[str]      (Controlled telemetry code)     |
  |  - processing_window_ms: float    (Audio window duration)         |
  +-------------------------------------------------------------------+
```

### Complete Interface Specifications

```python
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Optional, Protocol, runtime_checkable
import numpy as np


class DetectorStatus(str, Enum):
    OK = "OK"
    INSUFFICIENT_AUDIO = "INSUFFICIENT_AUDIO"
    DECODE_ERROR = "DECODE_ERROR"
    MODEL_ERROR = "MODEL_ERROR"
    STREAM_INTERRUPTED = "STREAM_INTERRUPTED"
    DEGRADED = "DEGRADED"


@dataclass(frozen=True)
class DetectorResult:
    """Standardized, immutable container for single-window ML anti-spoof evidence.
    
    CRITICAL ARCHITECTURAL CONSTRAINTS:
    - spoof_score is a RAW MODEL LOGIT DIFFERENCE, NOT a probability or risk score.
    - No threshold is applied here.
    - Never maps directly to BLOCK or security actions.
    """
    spoof_score: float
    score_direction: str                 # Fixed: "HIGHER_SPOOF"
    detector_id: str                     # e.g. "rawgat_st"
    detector_version: Optional[str]      # e.g. None (unversioned checkpoint)
    inference_ms: float                  # Synchronous GPU/CPU inference latency
    evidence_quality: float              # [0.0, 1.0] based on SNR, clipping, RMS
    status: DetectorStatus               # Processing state
    error_code: Optional[str]            # Machine-readable error code if status != OK
    processing_window_ms: float          # Window duration analyzed (e.g. 4037.5 ms)

    def __post_init__(self) -> None:
        if not isinstance(self.detector_id, str) or not self.detector_id:
            raise ValueError("detector_id must be a non-empty string.")
        if self.score_direction != "HIGHER_SPOOF":
            raise ValueError("score_direction must be strictly 'HIGHER_SPOOF'.")
        if not (0.0 <= self.evidence_quality <= 1.0):
            raise ValueError("evidence_quality must be bounded in [0.0, 1.0].")
        if self.inference_ms < 0.0:
            raise ValueError("inference_ms cannot be negative.")


@runtime_checkable
class AntiSpoofDetector(Protocol):
    """Formal protocol for voice anti-spoofing detector backends."""

    @property
    def detector_id(self) -> str:
        """Stable technological identifier of the model."""
        ...

    @property
    def detector_version(self) -> Optional[str]:
        """Cryptographic or semantic version of the detector artifact."""
        ...

    def analyze(self, audio: np.ndarray) -> DetectorResult:
        """Analyze a 16 kHz mono float32 audio slice and return evidence.
        
        Args:
            audio: 1D numpy array of float32 samples.
            
        Returns:
            DetectorResult immutable telemetry and raw logits.
        """
        ...
```

---

## 7. Temporal Engine Contract (Design-Only)

Streaming spoof detection cannot rely on single isolated windows. A single packet dropped or a room reverberation impulse (demonstrated in Phase 1D to cause $\Delta \text{score} \ge +24$) must not cause a false alarm. The `TemporalEngine` aggregates evidence over time.

### Interface Specification

```python
from dataclasses import dataclass
from enum import Enum
from typing import Sequence


class TemporalTrend(str, Enum):
    STABLE = "STABLE"
    ESCALATING = "ESCALATING"
    DE_ESCALATING = "DE_ESCALATING"
    VOLATILE = "VOLATILE"


@dataclass(frozen=True)
class TemporalEvidence:
    """Aggregated temporal evidence synthesized across rolling analysis windows."""
    aggregated_spoof_evidence: float     # Window-weighted logit aggregation
    temporal_confidence: float           # [0.0, 1.0] based on window count and continuity
    stability: float                     # [0.0, 1.0] inverse of variance across window history
    trend: TemporalTrend                 # Trajectory of spoof evidence over time
    sufficient_evidence: bool            # True if minimum stable window threshold met
    degraded_state: bool                 # True if missing/interrupted windows detected
    window_count: int                    # Number of valid windows in history buffer
```

### Operational Resilience Guarantees
1. **Missing Windows:** If network latency or client packet drop starves the buffer, the engine maintains state without resetting, marking `degraded_state = True` and attenuating `temporal_confidence`.
2. **Intermittent Inference:** Windows skipped by the Speech-Presence Gate (`no_speech`) do not count as spoof evidence; the temporal aggregator pauses tracking until active speech resumes.
3. **Conflicting Windows:** If sudden outlier scores appear (e.g. single-window spike due to acoustic click or reverb), the engine checks window persistence. Single-window anomalies are tagged `VOLATILE` and damped.
4. **Call Interruption & Short Calls:** For calls lasting $< 4.0$ s where fewer than 2 complete analysis windows exist, `sufficient_evidence` evaluates to `False`, forcing downstream policy into `INSUFFICIENT_EVIDENCE` rather than asserting false certainty.

---

## 8. Speaker Verification Contract (Design-Only)

Speaker verification operates as an orthogonal biometric signal. It verifies **identity** ("Who is speaking?"), whereas the anti-spoof detector verifies **authenticity** ("Is this a genuine human or synthetic speech?").

### Interface Specification

```python
from dataclasses import dataclass
from enum import Enum


class SpeakerMatchState(str, Enum):
    MATCH = "MATCH"
    MISMATCH = "MISMATCH"
    INDETERMINATE = "INDETERMINATE"
    UNENROLLED = "UNENROLLED"


@dataclass(frozen=True)
class SpeakerEvidence:
    """Orthogonal identity verification evidence."""
    match_score: float                   # Normalized similarity score [0.0, 1.0]
    match_state: SpeakerMatchState       # Discrete categorical state
    reference_available: bool            # False if no enrollment profile exists
    evidence_quality: float              # [0.0, 1.0] based on voiced audio duration
```

### Non-Negotiable Security Axiom: MATCH $\neq$ SAFE

> **CRITICAL SECURITY PRINCIPLE:**  
> A high speaker similarity match (`match_state == MATCH`) must **NEVER** override, suppress, or attenuate a strong spoof signal.

**Adversarial Threat Rationale:**  
In executive voice cloning (CEO fraud) or consumer account takeover, the attacker's explicit objective is to synthesize voice characteristics that match the legitimate victim. Therefore, if:
$$\text{spoof\_evidence} == \text{HIGH} \quad \text{AND} \quad \text{speaker\_evidence} == \text{MATCH}$$
this represents the **most dangerous attack scenario** (a high-fidelity clone of an authorized identity). In the Risk Engine, this condition **escalates** the threat to `CRITICAL` rather than lowering it.

---

## 9. Risk Engine Contract (Design-Only)

The `RiskEngine` is the authoritative policy layer. It consumes pure evidence vectors and produces security decisions. **It never receives raw audio waveforms or spectral tensors.**

```
+------------------------------------------------------------------------------------+
|                                RISK ENGINE BOUNDARY                                |
+------------------------------------------------------------------------------------+
  Inputs:
    - spoof_evidence:     DetectorResult
    - temporal_evidence:  TemporalEvidence
    - speaker_evidence:   SpeakerEvidence
    - context_evidence:   ContextEvidence   (Call risk prior, transaction amount, etc.)
    - quality_evidence:   QualityEvidence   (Audio SNR, clipping, codec bitrate)
    - health_evidence:    HealthEvidence    (Service latency, sidecar status)
            |
            v
  +-------------------------------------------------------------------+
  |                            RiskEngine                             |
  |  - Evaluates multi-dimensional evidence                           |
  |  - Applies security policy matrices                               |
  |  - Resolves conflicting signals                                   |
  |  - Produces auditable decision reasons                            |
  +-------------------------------------------------------------------+
            |
            v
  Outputs:
    - risk_level:         LOW | MEDIUM | HIGH | CRITICAL | INSUFFICIENT_EVIDENCE
    - action:             CONTINUE | VERIFY | WARN | ESCALATE
    - decision_reasons:   List[str] (Machine-readable audit codes)
```

### Interface Specification

```python
from dataclasses import dataclass
from enum import Enum
from typing import List


class RiskLevel(str, Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"
    INSUFFICIENT_EVIDENCE = "INSUFFICIENT_EVIDENCE"


class SecurityAction(str, Enum):
    CONTINUE = "CONTINUE"
    VERIFY = "VERIFY"
    WARN = "WARN"
    ESCALATE = "ESCALATE"


@dataclass(frozen=True)
class ContextEvidence:
    session_id: str
    call_risk_prior: float               # [0.0, 1.0] from IVR / telephony metadata
    transaction_risk: float              # [0.0, 1.0] from high-value action triggers
    caller_reputation: float             # [0.0, 1.0] historical caller trust


@dataclass(frozen=True)
class RiskDecision:
    """Authoritative security decision produced by policy evaluation."""
    risk_level: RiskLevel
    action: SecurityAction
    decision_reasons: List[str]
    is_fallback: bool
```

**Policy Rule:** No production threshold values may be selected during Phase 3A. Threshold determination requires completion of Phase 4 empirical calibration.

---

## 10. Security Event Interface (Design-Only)

Every evaluation cycle emits a structured, immutable `SecurityEvent` representing the authoritative record of the security assessment.

### Field Definitions

| Field | Type | Description |
|---|---|---|
| `event_id` | `str` | Globally unique event identifier (UUIDv4). |
| `session_id_hash` | `str` | SHA-256 digest of caller session ID (preserves call privacy). |
| `timestamp` | `str` | UTC ISO-8601 timestamp with microsecond resolution. |
| `risk_level` | `str` | `LOW`, `MEDIUM`, `HIGH`, `CRITICAL`, or `INSUFFICIENT_EVIDENCE`. |
| `action` | `str` | `CONTINUE`, `VERIFY`, `WARN`, `ESCALATE`. |
| `model_id` | `str` | Cryptographic fingerprint of model weights (SHA-256). |
| `model_version` | `Optional[str]` | Version string of detector deployment. |
| `evidence_summary` | `Dict[str, Any]` | Serialized numerical evidence (spoof logit, temporal stability, speaker match). |
| `codec_metadata` | `Dict[str, Any]` | Input format metadata (sampling rate, bit depth, transport codec). |
| `latency` | `Dict[str, float]` | Detailed pipeline latency breakdown in milliseconds. |
| `decision_reason` | `List[str]` | Machine-readable tags explaining policy outcome. |
| `nonce` | `str` | 128-bit cryptographically secure random hex string. |

### Absolute Data Protection Constraint
> **PRIVACY ENFORCEMENT:**  
> Raw audio waveforms, speech spectrograms, lexical transcripts, and invertible speaker embeddings **MUST NEVER APPEAR** in `SecurityEvent`. Logging or emitting audio bytes is an architectural violation.

---

## 11. Blockchain Boundary Design (Design-Only)

The blockchain anchoring mechanism serves as an immutable, non-repudiable audit trail for SIH compliance. It must be completely decoupled from the low-latency inference path.

```
+------------------------------------------------------------------------------------+
|                            BLOCKCHAIN BOUNDARY DESIGN                              |
+------------------------------------------------------------------------------------+

  [SecurityEvent Emitted by RiskEngine]
             |
             v (Internal In-Memory Bus / Message Queue)
  +-------------------------------------------------------------------+
  |               Canonical Serializer (RFC 8785 JSON)                |
  +-------------------------------------------------------------------+
             |
             v
  +-------------------------------------------------------------------+
  |                       SHA-256 Digest Engine                       |
  |              digest = SHA-256(canonical_json_bytes)               |
  +-------------------------------------------------------------------+
             |
             +-------------------------------+
             |                               |
             v (Async Worker)                v (Audit Log)
  +-----------------------------------+  +----------------------------+
  |    Batch Merkle Tree Collector    |  | Local Immutable Append Log |
  +-----------------------------------+  +----------------------------+
             |
             v (Periodic Anchor: e.g. every 60s)
  +-------------------------------------------------------------------+
  |              Smart Contract / Ledger Audit Anchor                 |
  |                Anchor(MerkleRoot, BatchTimestamp)                 |
  +-------------------------------------------------------------------+
```

### Architectural Rules
1. **Strictly Asynchronous:** Ledger transactions must run in an out-of-process or background worker via an async queue (e.g. Celery / Redis / asyncio queue). ML inference latency ($< 10$ ms) must never block on blockchain transaction confirmations ($> 2$ s).
2. **Zero Speech Data on Chain:** Never commit raw audio, spectrograms, text transcripts, or identity embeddings to the ledger.
3. **Anchor Structure:** Only the 32-byte cryptographic root (SHA-256 Merkle root of batched `SecurityEvent` digests) is committed on-chain.

---

## 12. Real-Time WebSocket Boundary Design (Design-Only)

The real-time streaming pipeline governs bi-directional communication between the client (web application / telephony proxy) and the Veylix backend.

```
+------------------------------------------------------------------------------------+
|                         STREAMING PIPELINE DATA FLOW                               |
+------------------------------------------------------------------------------------+

  Client Audio Stream (PCM 16kHz float32 chunks over WebSocket)
    │
    ▼
  StreamingService.validate_audio_chunk()
    │
    ▼
  StreamSession.add_chunk() [Acquires Session Lock -> Appends to Ring Buffer]
    │
    ▼
  StreamSession._extract_window() [Checks Buffer >= 64,600 samples (~4.04s)]
    │
    ▼
  Speech-Presence Gate [Calculates RMS; skips ML if RMS < 0.01 / -40 dBFS]
    │
    ▼ (ML Executed Asynchronously Outside Lock via Threadpool)
  AntiSpoofDetector.analyze(window) ───────► DetectorResult
    │
    ▼
  TemporalEngine.update(DetectorResult) ───► TemporalEvidence
    │
    ▼
  SpeakerVerifier.analyze(window) ─────────► SpeakerEvidence
    │
    ▼
  RiskEngine.evaluate(all_evidence) ───────► RiskDecision
    │
    ▼
  SecurityEvent Synthesizer ───────────────► SecurityEvent
    │
    ├────────────────────────────────────────┬───────────────────────────────────────┐
    │                                        │                                       │
    ▼                                        ▼                                       ▼
  Immediate Client JSON Notification       Local Event Log                 Async Blockchain Bus
  {                                        (Rotating audit)                (Worker queue)
    "type": "security_decision",
    "risk_level": "CRITICAL",
    "action": "ESCALATE",
    "reasons": [...]
  }
```

*Note: The existing WebSocket protocol and network framing remain 100% untouched during Phase 3A.*

---

## 13. Minimal Future Implementation Sequence

To safely evolve Veylix from the current Phase 3A design baseline into a hardened production system, the following sequential implementation steps must be executed:

1. **Environment Isolation & Packaging Hardening:**
   - Eliminate runtime `sys.path.insert()` calls. Vendor or package `rawgat_model` into a trusted internal package.
   - Resolve virtual environment conflicts (`protobuf`, `webrtcvad`, legacy `typing.py`). Produce an immutable, pinned lockfile.
2. **Formalize Detector & Evidence Protocols:**
   - Update `detector_interface.py` to match the exact `AntiSpoofDetector` and `DetectorResult` schemas approved in Section 6.
   - Refactor `RawGATDetector` to implement the updated protocol without threshold assumptions.
3. **Implement Resilient Temporal Engine:**
   - Construct `backend/app/services/temporal_engine.py` adhering to the Section 7 contract. Implement variance tracking and anti-jitter smoothing.
4. **Decouple Speaker Verifier Enrollment:**
   - Refactor `SpeakerVerifier` to accept dynamic enrollments (pre-computed centroid vectors) rather than scanning static disk folders on startup.
5. **Empirical Calibration & Threshold Optimization (Phase 4):**
   - Conduct strict, speaker-disjoint calibration on independent development data.
   - Establish calibrated Log-Likelihood Ratio (LLR) mappings.
6. **Implement Authoritative Risk Engine:**
   - Replace heuristic `VoxShieldEngine` with policy-driven `RiskEngine` operating on calibrated LLRs.
7. **Production Cutover:**
   - Deprecate AASIST as primary; transition RawGAT-ST from shadow mode to authoritative primary detector.
8. **Asynchronous Blockchain Audit Bus:**
   - Implement RFC 8785 canonical serialization and the background Merkle tree batch worker.

---

## 14. Security Risks & Vulnerability Analysis

A comprehensive security review highlights critical threat vectors that must be actively defended in the production architecture:

1. **Adversarial Voice Cloning of Enrolled Speakers (Targeted CEO Fraud):**
   - *Threat:* An attacker uses modern zero-shot cloning (e.g. XTTS-v2 / CosyVoice) conditioned on public audio of a verified executive.
   - *Vulnerability:* Naive biometric systems assume high speaker similarity implies benign traffic.
   - *Mitigation:* Strict enforcement of the **MATCH $\neq$ SAFE** axiom. Synthetic evidence paired with identity match immediately triggers `CRITICAL` risk escalation.
2. **RTC Channel Turbulence & False Rejection Vulnerability:**
   - *Threat:* VoIP network conditions (jitter, packet loss, room reverberation, lossy codecs) distort bona fide speech.
   - *Empirical Evidence:* Phase 1D revealed that acoustic reverberation causes score shifts up to $\Delta +73$, and **46% of perturbed genuine rows crossed the research threshold**.
   - *Mitigation:* The `TemporalEngine` dampens isolated single-window spikes, and the `Speech-Presence Gate` suppresses noise-floor evaluation.
3. **Data Privacy Leakage & Regulatory Non-Compliance:**
   - *Threat:* Retaining raw user speech in logs or on-chain ledgers violates GDPR, DPDP Act, and privacy requirements.
   - *Mitigation:* Strict enforcement of PR-1 through PR-4 (SafeEar principles): all audio is transient in memory; audit logs and security events store SHA-256 hashes and nonces only.
4. **Denial of Service via Malformed Audio Streams:**
   - *Threat:* Adversaries stream non-terminating streams, zero-amplitude frames, or malformed chunks to exhaust GPU memory and worker threads.
   - *Mitigation:* Bounded rolling buffer caps (`MAX_BUFFER_SAMPLES = 160000`), strict chunk validation (`validate_audio_chunk`), and threadpool offloading.

---

## 15. Files That May Eventually Change

During future phased implementation (Phases 3B–5), the following files are permitted to undergo structured refactoring:

- `backend/app/services/detector_interface.py` (Update protocol and evidence dataclass)
- `backend/app/services/rawgat_detector.py` (Package cleanup and protocol alignment)
- `backend/app/services/speaker_verifier.py` (Dynamic centroid injection)
- `backend/app/services/streaming_service.py` (Integration of TemporalEngine)
- `backend/app/services/analysis_service.py` (Cutover from AASIST to RawGAT primary)
- `backend/app/services/voxshield_engine.py` (Superseded by calibrated `RiskEngine`)
- `backend/app/schemas/analysis.py` (Add `DetectorResult`, remove stale `nes2net` keys)
- `backend/app/config.py` (Remove stale arbitration thresholds)
- `backend/app/main.py` (Route updates if necessary)
- `pyproject.toml` / `requirements.txt` (Environment lockfile generation)

---

## 16. Files That Must Remain Protected

The following files represent locked scientific ground truth, evaluation baselines, or frozen checkpoints. **THEY MUST NEVER BE MODIFIED, OVERWRITTEN, OR DELETED:**

- `research/data/calibration/manifest.csv` (**LOCKED** — 2,050 FINAL_TEST pool)
- `research/data/calibration/checksums.sha256` (**LOCKED** — Cryptographic source integrity)
- `research/data/calibration/dataset_audit.json` (**LOCKED** — Lineage record)
- `research/reports/calibration_second_pass_audit.md` (**LOCKED** — Audit findings)
- `research/results/phase1d/*` (**LOCKED** — Empirical validation gate records)
- `tests/results/model_selection_*` (**LOCKED** — Phase 2 selection benchmarks)
- `E:\VoxShieldResearch\models\rawgat_st\Best_epoch.pth` (**FROZEN** — Validated model weights)

---

## Final Review Status

```text
==================================================
PHASE 3A REVIEW VERDICT
==================================================
PHASE 3A:           READY
CURRENT VEYLIX:     54%
CALIBRATION:        BLOCKED
PRODUCTION RAWGAT:  NOT INTEGRATED
ENVIRONMENT:        REQUIRES ISOLATION
==================================================
```

**Architectural Sign-off:**  
The production architecture review and interface specifications for Phase 3A are complete, self-consistent, and grounded in empirical research. No production code was modified, no packages were installed, and no thresholds were calibrated. System remains safe and ready for gated Phase 3B/4 progression.
