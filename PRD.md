# VEYLIX — Product Requirements Document

- **Document Identifier:** `PRD.md`
- **Product Name:** VEYLIX (formerly VoxShield prototype)
- **Current Milestone:** Phase 0E Pre-Acquisition Specification Closure / Source-of-Truth Foundation
- **Date of Record:** 2026-09-30
- **Document Authority:** Authoritative Product Source of Truth

---

## 1. Product Overview

**Name:** VEYLIX  
**Description:** AI-powered real-time voice integrity security layer for detecting suspicious synthetic and spoofed speech, evaluating acoustic and contextual evidence, and translating continuous risk assessments into deterministic security actions.

### Foundational Distinction of Responsibilities:
VEYLIX explicitly decouples six distinct architectural and semantic layers:
1. **Voice Authenticity / Anti-Spoofing:** Objective acoustic evidence evaluating whether speech is biologically human or synthetically generated/vocoded (Production Core: AASIST; Research Shadow: RawGAT-ST).
2. **Identity Evidence:** Speaker recognition telemetry evaluating biometric match against an enrolled voice profile. *Invariant: Biometric match is NOT proof of authenticity and never overrides spoof detection.*
3. **Contextual Evidence:** Transactional, telephony, or metadata threat priors (e.g. wire transfer requests, caller ID spoofing telemetry). *Invariant: Unauthenticated or public client context priors are strictly non-authoritative.*
4. **Risk Policy (VeylixRiskEngine):** Deterministic, multi-signal evidence fusion combining spoof risk, identity mismatch risk, contextual threat prior, and temporal persistence into calibrated risk scores ($0\text{--}100$) and risk tiers (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`, `INSUFFICIENT EVIDENCE`).
5. **Action & Alerting:** Granular security policy enforcement recommending actionable workflows: `CONTINUE`, `VERIFY`, `WARN / PAUSE`, `ESCALATE`, or `INSUFFICIENT EVIDENCE`.
6. **Auditability & Provenance:** Cryptographically verifiable, metadata-only audit logging and optional asynchronous blockchain hash anchoring. Raw audio is never stored or placed on-chain.

---

## 2. Problem Statement

Modern communication channels (telecom, WebRTC, VoIP, contact centers, and financial banking workflows) face unprecedented threats from generative speech AI:
- **Zero-Shot Voice Cloning:** Attackers clone human voices from minimal reference audio (e.g. 3–5 seconds), bypassing legacy biometric speaker recognition.
- **Neural Speech Synthesis:** Text-to-Speech (TTS) and voice conversion models produce hyper-realistic conversational speech with human-like prosody.
- **Neural Audio Codec (NAC) Artifacts:** Modern codecs (EnCodec, DAC, SoundStream) introduce compression degradation that can mask synthetic artifacts or induce false positives in naïve detectors.
- **Real-Time Communication (RTC) Degradation:** Packet loss, jitter, acoustic reverberation, and low-bitrate Opus compression degrade spectral cues.
- **Fragmented Point Solutions:** Existing solutions provide single, brittle scalar scores without temporal tracking, contextual arbitration, or actionable security workflows.

---

## 3. Product Goals

1. **Deterministic Multi-Signal Defense:** Evaluate streaming and offline speech through decoupled anti-spoofing, speaker verification, and contextual analysis.
2. **Temporal Evidence Stability:** Aggregate rolling 3-second audio windows to prevent false-alarm spikes and track persistent attacks.
3. **Uncompromising Safety Boundary:** Guarantee that identity matches and client-supplied context priors cannot suppress detected synthetic speech evidence.
4. **Research-to-Production Rigor:** Maintain an immutable scientific evaluation baseline, strict license vetting, and gated pre-acquisition controls (Gate 2A = CLOSED).
5. **Privacy-Preserving Operation:** Process audio transiently in-memory with zero long-term raw audio retention.

---

## 4. Target Users & Integration Surfaces

Supported and validated integration surfaces based on repository evidence:
- **Enterprise Contact Centers & Helpdesks:** Real-time caller authentication during high-value phone/VoIP interactions.
- **Financial Institutions & Banking Workflows:** Step-up fraud prevention during wire transfer or credential change requests.
- **Security Operations Centers (SOC):** Audit logging, forensic telemetry, and incident review.
- **WebRTC & Telecom Platforms:** Low-latency streaming defense embedded via WebSocket / Web Audio API.

*Note: These represent target deployment environments supported by current architecture specifications, not a claim of production certification.*

---

## 5. Core Capabilities & Implementation Status

| Feature ID | Capability | Status | Implementation Details / Artifact Reference |
| :--- | :--- | :---: | :--- |
| **FEAT-01** | Offline Audio File Analysis (`POST /analyze`) | **IMPLEMENTED** | [`backend/app/main.py`](backend/app/main.py), [`backend/app/services/analysis_service.py`](backend/app/services/analysis_service.py). Handles WAV, MP3, M4A with 25MB / 120s ceilings. |
| **FEAT-02** | Real-Time WebSocket Streaming (`/ws/stream`) | **IMPLEMENTED** | [`backend/app/services/streaming_service.py`](backend/app/services/streaming_service.py), [`frontend/public/audio-processor.js`](frontend/public/audio-processor.js). Rolling 4.0375s (64,600-sample) window with 1.0s (16,000-sample) hop. |
| **FEAT-03** | AASIST Anti-Spoof Detection | **IMPLEMENTED (PROD)** | Production-authoritative core ([`backend/app/services/aasist_detector.py`](backend/app/services/aasist_detector.py)). Output scaled to 0–100 risk score ($w_0, w_1$ calibrated). |
| **FEAT-04** | RawGAT-ST Shadow Detection | **RESEARCH_ONLY** | [`backend/app/services/rawgat_detector.py`](backend/app/services/rawgat_detector.py). Evaluated in research shadow mode; non-authoritative for production decisions. |
| **FEAT-05** | Speaker Verification Integration | **PARTIAL** | Resemblyzer d-vector embedding similarity. Non-authoritative context; active in offline and live-stream analysis when enrolled recordings exist in `audio/genuine_dev/`, gracefully degrading to `unverified` otherwise (`POST /enroll` remains `PLANNED`). |
| **FEAT-06** | Temporal Evidence Aggregation | **IMPLEMENTED** | Window count, median score, p95 score, volatility, and persistent spoof fractions tracked across streaming sessions. |
| **FEAT-07** | Deterministic Multi-Signal Risk Engine | **IMPLEMENTED** | [`backend/app/services/veylix_risk_engine.py`](backend/app/services/veylix_risk_engine.py). Rule 1 (impersonation), Rule 2 (voice clone), Rule 3 (high-risk spoof). |
| **FEAT-08** | Canonical Action Generation | **IMPLEMENTED** | Emits `Continue normally`, `Request additional verification`, `Pause sensitive action and verify caller`, `Block sensitive action and escalate`. |
| **FEAT-09** | Client Context Authority Stripping | **IMPLEMENTED** | Sprint 2 security hardening. Public WebSocket client context parameters classified `UNTRUSTED_CLIENT` (value forced to 0.0). |
| **FEAT-10** | Step-Up Verification Modal | **IMPLEMENTED** | [`frontend/src/components/VerifyCallerModal.tsx`](frontend/src/components/VerifyCallerModal.tsx). Interactive SMS / TOTP challenge workflow. |
| **FEAT-11** | Temporal Evidence Dashboard | **IMPLEMENTED** | [`frontend/src/components/AIAnalysisCard.tsx`](frontend/src/components/AIAnalysisCard.tsx), [`frontend/src/components/RiskTimeline.tsx`](frontend/src/components/RiskTimeline.tsx). Displays score stability and volatility. |
| **FEAT-12** | Two-Model Arbitration Policy (Canary/Shadow) | **PARTIAL** | [`backend/app/services/arbitration_policy.py`](backend/app/services/arbitration_policy.py). Feature-flagged `VEYLIX_TWO_MODEL_POLICY`. Default disabled. |
| **FEAT-13** | Nes2Net Sidecar Integration | **RESEARCH_ONLY** | [`backend/app/services/nes2net_client.py`](backend/app/services/nes2net_client.py). Research sidecar for canary evaluation; disabled by default. |
| **FEAT-14** | Blockchain Tamper-Evident Hash Anchoring | **PLANNED** | Conceptually specified; non-critical path. Zero on-chain contracts or live networks integrated in current code. |
| **FEAT-15** | Speaker Enrollment API (`POST /enroll`) | **PLANNED** | Architecture specification defines endpoint; not implemented in active `main.py`. |
| **FEAT-16** | Container Runtime Sandbox Enforcement | **SPEC_ONLY** | Specification defined (UID 10001, `--network=none`, GPU ceiling); physical daemon enforcement `RUNTIME_UNVERIFIED`. |
| **FEAT-17** | P0-CAL Indic Calibration Population Rebuild | **BLOCKED** | Gate 2A CLOSED. External candidates blocked (D1 Kathbath license, D6 Sanskrit human sourcing). |

---

## 6. End-to-End User & System Flows

### Flow A: Real-Time Live Stream Analysis
```
Microphone PCM Chunk (16kHz, Float32)
   │
   ▼
Frontend AudioWorklet (audio-processor.js)
   │  Emits 2,048-sample chunks (~128ms @ 16kHz)
   ▼
WebSocket (/ws/stream)
   │  Client auth check; context parameter marked UNTRUSTED_CLIENT
   ▼
StreamingService (Session Buffer)
   │  Accumulates rolling 4.0375s window (64,600 samples), steps every 1.0s (16,000 samples)
   │  Checks RMS energy >= speech_threshold (0.01)
   ├── [RMS < threshold] ──> Emits NoSpeechFrame (`type: "no_speech"`)
   │
   ▼ [RMS >= threshold]
Concurrency Semaphore (Max 4 parallel inferences)
   │
   ├──> AASIST Detector (Production Core) ──> Spoof Risk (0-100)
   ├──> RawGAT-ST Detector (Research Shadow, optional) ──> Shadow Metric
   └──> Speaker Verifier (Contextual, optional) ──> Similarity Score
   │
   ▼
TemporalEngine (Window History)
   │  Updates rolling window history (median, p95, volatility, persistence)
   │  Evaluates state: OK, INSUFFICIENT_EVIDENCE, DEGRADED, STREAM_INTERRUPTED
   ▼
VeylixRiskEngine (Multi-Signal Fusion)
   │  Evaluates safety rules (voice clone, impersonation, high-risk context)
   │  Determines Risk Level: LOW / MEDIUM / HIGH / CRITICAL
   │  Determines Canonical Action: CONTINUE / VERIFY / WARN-PAUSE / ESCALATE
   ▼
WebSocket Client
   │  Emits AnalysisFrame JSON
   ▼
React UI Dashboard
   └─> Updates Risk Timeline, AI Analysis Card, Action Banner, Step-Up Modal
```

### Flow B: Authenticated Offline Audio File Analysis
```
REST Client ──> POST /analyze (Audio File + Optional Context Risk Prior)
   │
   ├──> Authenticates API Key (if VEYLIX_AUTH_ENABLED=true)
   ├──> Validates File Size (<= 25 MB) and Duration (<= 120s)
   ├──> Inspects Context Evidence Provenance (X-Internal-Context-Key -> TRUSTED_INTEGRATION vs UNTRUSTED_CLIENT)
   ├──> Writes transient file to backend/uploads/
   │
   ▼
AnalysisService Coordinator
   │  Executes AASIST and Resemblyzer feature extraction
   │  Runs TemporalEngine & VeylixRiskEngine
   │  Guarantees transient file unlink in finally block
   │
   ▼
Returns AnalysisResponse JSON + Metadata Audit Telemetry
```

---

## 7. Product Requirements & Non-Functional Constraints

### 7.1 Functional Requirements
- **FR-01:** System must process 16 kHz mono WAV, MP3, and AAC audio inputs.
- **FR-02:** Streaming analysis must evaluate speech in rolling 4.0375-second (64,600-sample) windows with 1.0-second (16,000-sample) hop intervals.
- **FR-03:** Frames with RMS energy below $0.01$ must emit `type: "no_speech"` without evaluating spoof models.
- **FR-04:** Multi-signal risk fusion must execute deterministic policy rules:
  - If `spoof_risk >= 55%` AND `speaker_similarity >= 0.68` AND `context_risk >= 0.50`, output risk must be forced to $\ge 81\%$ (`CRITICAL` voice-clone alarm).
  - If `speaker_similarity < 0.68` AND `context_risk >= 0.50`, output risk must be forced to $\ge 65\%$ (`HIGH` impersonation alarm).
  - If `spoof_risk >= 70%` AND `context_risk >= 0.60`, output risk must be forced to $\ge 75\%$ (`HIGH` strong spoof with high-risk context).
- **FR-05:** Public streaming clients must not possess authority to modify context threat priors.

### 7.2 Security Requirements
- **SR-01:** API authentication must support pre-shared bearer keys via `VEYLIX_API_KEY` (or legacy `VOXSHIELD_API_KEY`).
- **SR-02:** In production environments (`VEYLIX_ENV=production`), wildcard CORS (`*`) must be rejected.
- **SR-03:** Concurrency limiters must restrict simultaneous inference invocations to a maximum of 4 parallel jobs (`VEYLIX_MAX_CONCURRENT_INFERENCES`).
- **SR-04:** WebSocket frame payloads must be capped at 640,000 bytes; idle connections must terminate after 30.0 seconds.

### 7.3 Privacy & Data Governance Requirements
- **PR-01:** Raw audio payloads must never be persisted permanently; transient upload files must be deleted immediately post-analysis.
- **PR-02:** Audit logs and events must store only metadata digests (SHA-256 hashes, timestamps, scores, risk levels). No raw waveforms.
- **PR-03:** Blockchain integration (if implemented) must never store raw speech, transcriptions, or personal identity markers.

### 7.4 Performance Requirements
- **PERF-01 (Inference Latency):** AASIST inference per 4.0375s (64,600-sample) window must complete with $p50 \le 80\text{ ms}$ and $p95 \le 150\text{ ms}$ on CUDA hardware.
- **PERF-02 (End-to-End Streaming Lag):** End-to-end WebSocket round-trip latency must remain under 250 ms.
- **PERF-03 (GPU VRAM Ceiling):** Maximum GPU memory usage must remain within supervisory ceiling $\le 4.0\text{ GB}$.

---

## 8. Success Metrics

### 8.1 Production Security & Engineering Metrics
- **Decision Determinism:** 100% of identical input audio frames must produce bit-identical risk levels and canonical actions.
- **False Intervention Rate:** False alarm rate under verified genuine human speech must remain $\le 2.0\%$ under standard telephone/VoIP channel conditions.
- **Input Sanitization Rate:** 100% of malformed, oversized, or silent audio streams must fail safely without uncaught exceptions or container crashes.

### 8.2 Scientific Research Metrics (Separated from Production Claims)
- **Authoritative Benchmark Evaluation Partition (`FINAL_TEST`):**
  - **Manifest:** [`research/data/calibration/manifest.csv`](research/data/calibration/manifest.csv)
  - **Split:** `FINAL_TEST`
  - **Samples:** 2,050
  - **Genuine:** 1,610
  - **Spoof:** 440
  - **Speakers:** 458 distinct speakers
  - **Status:** `LOCKED_IMMUTABLE` (HASH-VERIFIED & IMMUTABILITY-TEST PROTECTED by 4 regression tests in [`tests/governance/test_final_test_immutable.py`](tests/governance/test_final_test_immutable.py))
  - **Threshold Fitting:** `FORBIDDEN` (strict zero-leakage invariant)
  - **Purpose:** Final Benchmark Performance Evaluation
- **External Benchmark Subsets (Separate from FINAL_TEST):**
  - Three 400-sample slices exist under `research/data/external/subsets/` (`asvspoof5_a09_a16_400`, `in_the_wild_400`, `lrlspoof_400`). These are standalone external out-of-distribution benchmarks and are never to be designated as `FINAL_TEST`.
- **Literature vs Local Baseline:**
  - *Literature Claims:* ASVspoof baseline papers report EER $\approx 1\text{--}5\%$ on matched evaluation pools.
  - *VEYLIX Measured Baseline (AASIST on Frozen FINAL_TEST):* EER = 46.65%, ROC-AUC = 0.5566, minDCF = 0.0098.
  - *Research Rule:* Literature metrics must never be quoted as VEYLIX production capability.

---

## 9. Explicit Out-of-Scope Declarations

The following capabilities are explicitly **OUT OF SCOPE** until formal project owner authorization:
1. **Live Autonomous Blocking:** The system recommends `WARN / PAUSE` or `ESCALATE`; it does not terminate telephony trunks or drop carrier connections autonomously.
2. **Production Multi-Model Replacement:** RawGAT-ST is not approved for production deployment. AASIST remains the sole production-authoritative detector.
3. **Live External Dataset Acquisition:** Gate 2A remains strictly CLOSED. Downloading external datasets or ML checkpoints is strictly forbidden.
4. **On-Chain Blockchain Execution:** Blockchain hash anchoring is a non-critical design concept; live chain nodes or contracts are not deployed.
5. **Speech Transcription / Semantic Analysis:** VEYLIX analyzes acoustic and prosodic integrity; natural language understanding (NLP) is not performed.

---

## 10. Current Evidence State

```yaml
system_state:
  gate_2a: CLOSED
  production_detector: AASIST (production-authoritative)
  research_shadow: RawGAT-ST (non-authoritative)
  calibration_dataset:
    manifest: "research/data/calibration/manifest.csv"
    split: "DEV_CALIBRATION"
    samples: 2411
    genuine: 1211
    spoof: 1200
    speakers: 77
    speaker_overlap_with_final_test: "56 / 77 (72.73%)"
    status: "BLOCKED_CONTAMINATED (P0-CAL rebuild in progress)"
  evaluation_partition:
    manifest: "research/data/calibration/manifest.csv"
    split: "FINAL_TEST"
    samples: 2050
    genuine: 1610
    spoof: 440
    speakers: 458
    status: "LOCKED_IMMUTABLE"
    threshold_fitting: "FORBIDDEN"
    purpose: "FINAL BENCHMARK PERFORMANCE EVALUATION"
  external_benchmark_subsets:
    asvspoof5_a09_a16_400: 400 samples (external benchmark slice, not FINAL_TEST)
    in_the_wild_400: 400 samples (external benchmark slice, not FINAL_TEST)
    lrlspoof_400: 400 samples (external benchmark slice, not FINAL_TEST)
  test_evidence_reconciliation:
    active_core_tests: 66
    research_tests: 42
    runtime_security_tests: 19
    untracked_test_items: 54
    repository_wide_discovered_tests: 436
    governance_test_scope_disclaimer: "42/42 research governance tests passing validates the governance/specification test suite only. It does not constitute runtime, legal, artifact-integrity, or scientific-model validation."
  living_documentation_artifacts:
    source_of_truth_documents: 11
    source_of_truth_audit: 1
    total_documentation_artifacts: 12
  physical_acquisition: ZERO
  runtime_container_isolation: RUNTIME_UNVERIFIED (Specification Pass)
```
