# VEYLIX — System Architecture

- **Document Identifier:** `ARCHITECTURE.md`
- **Product Name:** VEYLIX Real-Time Voice Integrity Security Architecture
- **Date of Record:** 2026-09-30
- **Document Authority:** Authoritative System Architecture Specification

---

## 1. System Overview & Core Philosophy

VEYLIX is an asynchronous, multi-signal voice integrity security layer designed to evaluate voice authenticity, detect AI-synthesized speech and voice clones, track temporal stability across speech windows, and generate deterministic security actions.

### Core Architectural Axiom:
$$\text{Authenticity Evidence} \quad \ne \quad \text{Identity Verification} \quad \ne \quad \text{Contextual Threat Prior}$$

The system treats acoustic spoof detection as the primary authority on biological authenticity. Biometric speaker recognition is treated strictly as identity context: a high speaker similarity match against a cloned voice profile increases the threat level rather than clearing the caller.

---

## 2. Logical End-to-End Pipeline

```text
┌─────────────────────────────────────────────────────────────────────────┐
│                          1. AUDIO INGESTION                             │
│   WebRTC / Browser Mic (AudioWorklet)  │  REST Audio File Upload        │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ 16kHz PCM Chunks / Multi-part Form
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   2. API & SECURITY GATEWAY (FastAPI)                   │
│   Auth Check (VEYLIX_API_KEY)  │  Upload Caps (25MB)  │  CORS / Origin  │
│   Public Client Context Stripping (Forced to UNTRUSTED_CLIENT / 0.0)    │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Validated Frame / Buffer
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      3. PREPROCESSING & VAD GATING                      │
│   Target Resampling (16kHz Mono)  │  Rolling 4.0375s Win / 1.0s Hop     │
│   RMS Energy Check (>= 0.01) ──[Low RMS]───► NoSpeechFrame (Bypass ML)  │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Speech Frame (64,600 samples)
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   4. DETECTION & VERIFICATION LAYER                     │
│   ┌───────────────────────────┐    ┌─────────────────────────────────┐  │
│   │ AASIST (Production Core)  │    │ RawGAT-ST (Research Shadow)     │  │
│   │ • Authoritative Spoof Risk│    │ • Non-authoritative shadow log  │  │
│   │ • Calibrated score (0-100)│    │ • Research comparative eval     │  │
│   └─────────────┬─────────────┘    └────────────────┬────────────────┘  │
│                 │                                   │                   │
│   ┌─────────────┴─────────────┐                     │                   │
│   │ Resemblyzer (Contextual)  │                     │                   │
│   │ • Speaker similarity score│                     │                   │
│   │ • Non-authoritative       │                     │                   │
│   └─────────────┬─────────────┘                     │                   │
└─────────────────┼───────────────────────────────────┼───────────────────┘
                  │ Spoof Risk + Speaker Match        │ Shadow Telemetry
                  ▼                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      5. TEMPORAL EVIDENCE ENGINE                        │
│   Session-level FIFO window history (last N windows)                    │
│   Metrics: Median Risk, P95 Risk, Volatility, Persistent Spoof Fraction │
│   State: OK │ INSUFFICIENT_EVIDENCE │ DEGRADED │ STREAM_INTERRUPTED     │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Temporal Result
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                   6. DETERMINISTIC RISK FUSION ENGINE                   │
│   Weighted Fusion: 55% Spoof + 25% Identity Mismatch + 20% Context      │
│   Safety Rule 1: High Context + Speaker Mismatch ──► Force Risk >= 65%  │
│   Safety Rule 2: Spoof Detected + Speaker Match  ──► Force Risk >= 81%  │
│   Safety Rule 3: Strong Spoof + Context >= 60%   ──► Force Risk >= 75%  │
│   Tiers: LOW (0-30) │ MEDIUM (31-60) │ HIGH (61-80) │ CRITICAL (81-100) │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Risk Score + Risk Level
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                      7. CANONICAL ACTION & ALERT                        │
│   Emits Action: Continue / Request Verification / Pause & Verify / Block│
│   Step-Up Verification Challenge Workflow (TOTP / SMS Challenge)       │
└────────────────────────────────────┬────────────────────────────────────┘
                                     │ Result Frame JSON
                                     ▼
┌─────────────────────────────────────────────────────────────────────────┐
│                  8. AUDIT & PROVENANCE (Metadata Only)                  │
│   Structured JSON log: timestamp, session_id, SHA-256, scores, actions  │
│   (Optional Future Hook: Asynchronous Merkle hash anchor to blockchain) │
│   ZERO Raw Audio Stored or Put On-Chain                                 │
└─────────────────────────────────────────────────────────────────────────┘
```

---

## 3. Detailed Component Breakdown

| Layer | Component | Implementation Path | Runtime Role | Production / Research Status | Dependencies |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **Ingestion** | Browser AudioWorklet | [`frontend/public/audio-processor.js`](frontend/public/audio-processor.js) | Captures 16kHz PCM audio; emits 2,048-sample (~128ms) chunks via WebSocket | **PRODUCTION** | Web Audio API |
| **API** | FastAPI Gateway | [`backend/app/main.py`](backend/app/main.py) | REST `/analyze`, WebSocket `/ws/stream`, health checks, auth | **PRODUCTION** | FastAPI, Starlette, Uvicorn |
| **API Config** | Configuration Module | [`backend/app/config.py`](backend/app/config.py) | Environment loader (`VEYLIX_*` with `VOXSHIELD_*` fallbacks) | **PRODUCTION** | `os`, Python standard library |
| **Streaming** | Streaming Service | [`backend/app/services/streaming_service.py`](backend/app/services/streaming_service.py) | Rolling 4.0375s (64,600-sample) window, 1.0s hop, VAD gating | **PRODUCTION** | `numpy`, `asyncio` |
| **Offline** | Analysis Service | [`backend/app/services/analysis_service.py`](backend/app/services/analysis_service.py) | Orchestrates single-file upload analysis and cleanup | **PRODUCTION** | `soundfile`, `librosa` |
| **Detector** | AASIST Detector | [`backend/app/services/aasist_detector.py`](backend/app/services/aasist_detector.py) | Primary production anti-spoof model (AASIST ONNX) | **PRODUCTION CORE** | `onnxruntime-gpu`, `numpy` |
| **Detector** | RawGAT-ST Detector | [`backend/app/services/rawgat_detector.py`](backend/app/services/rawgat_detector.py) | Research shadow detector evaluated asynchronously | **RESEARCH SHADOW** | PyTorch, `PyYAML` |
| **Sidecar** | Nes2Net Client | [`backend/app/services/nes2net_client.py`](backend/app/services/nes2net_client.py) | Subprocess JSON-lines client (`stdin`/`stdout`) for canary sidecar | **RESEARCH / CANARY** | Python `subprocess` (Feature-flagged) |
| **Arbitration**| Two-Model Policy | [`backend/app/services/arbitration_policy.py`](backend/app/services/arbitration_policy.py) | Compares AASIST and Nes2Net canary bins (`BLOCK_SIMULATED`) | **RESEARCH / PROTOTYPE** | Feature-flagged `VEYLIX_TWO_MODEL_POLICY` |
| **Verifier** | Speaker Verifier | [`backend/app/services/speaker_verifier.py`](backend/app/services/speaker_verifier.py) | Resemblyzer d-vector voice similarity | **CONTEXTUAL (NON-AUTH)**| `resemblyzer` |
| **Temporal** | Temporal Engine | [`backend/app/services/temporal_engine.py`](backend/app/services/temporal_engine.py) | Computes rolling median, p95, volatility, persistence | **PRODUCTION** | `numpy`, `statistics` |
| **Risk Engine**| Veylix Risk Engine | [`backend/app/services/veylix_risk_engine.py`](backend/app/services/veylix_risk_engine.py) | Multi-signal fusion, deterministic safety rules, action logic | **PRODUCTION CORE** | Python standard library |
| **UI** | React Dashboard | [`frontend/src/`](frontend/src/) | Live streaming cards, timeline, verification modal | **PRODUCTION** | React 19, Vite, TypeScript |
| **Blockchain** | Hash Anchor | Not implemented | Specification concept: asynchronous SHA-256 anchoring | **PLANNED** | Cryptographic hash functions |

---

## 4. Production-Authoritative vs. Research Boundaries

### 4.1 AASIST (Production-Authoritative Core)
- **Role:** Sole authority for primary anti-spoof decision scores.
- **Output:** Raw logits passed through sigmoid and calibrated scaling ($w_0, w_1$) to output `spoof_risk` ($0\text{--}100$).
- **Lifecycle:** Pre-initialized on FastAPI startup via `lifespan` handler to avoid per-request cold-start latency.

### 4.2 RawGAT-ST (Research Shadow / Non-Authoritative)
- **Role:** Parallel shadow model for scientific comparative evaluation.
- **Boundary:** RawGAT-ST scores are logged for telemetry and research comparison only. They are **never** permitted to modify production risk scores, alter the risk level, or trigger security interventions.

### 4.3 Nes2Net-X Sidecar (Research Canary)
- **Role:** Experimental two-model arbitration canary.
- **Status:** **DISABLED BY DEFAULT** (`VEYLIX_TWO_MODEL_POLICY=false`).
- **Canary Enforcement:** When enabled in `canary` mode, decisions are emitted strictly as `*_SIMULATED` telemetry. No blocking actions are ever executed based on Nes2Net.

### 4.4 Speaker Verification (Contextual Auxiliary)
- **Role:** Evaluates whether the caller sounds like the enrolled speaker.
- **Boundary:** Speaker verification is explicitly non-authoritative for authenticity. If `spoof_risk` is elevated, a high speaker similarity match triggers **Rule 2: Voice Clone Detected** and forces the risk level to `CRITICAL`.

---

## 5. Security & Boundary Hardening

### 5.1 Client Context Authority Stripping (Sprint 2 Hardening)
Public WebSocket clients cannot be trusted to self-report risk priors. Any `context_risk` query parameter provided on `/ws/stream` is automatically classified as:
```json
{
  "source": "UNTRUSTED_CLIENT",
  "is_authoritative": false,
  "value": 0.0,
  "provenance": "Public WebSocket client query parameter rejected for authoritative security decisions."
}
```
Authoritative context risk is only accepted on `/analyze` when explicitly authorized with a distinct `X-Internal-Context-Key` header matching `VEYLIX_INTERNAL_CONTEXT_KEY` (`TRUSTED_INTEGRATION`). Unauthenticated callers, disabled-auth development callers, and ordinary `VEYLIX_API_KEY` holders are classified `UNTRUSTED_CLIENT` with effective value `0.0`.

### 5.2 Concurrency & Resource Throttling
- **Inference Semaphore:** `asyncio.Semaphore(4)` caps concurrent GPU/CPU inferences to 4 simultaneous jobs.
- **Buffer Drain Loop:** WebSocket streaming session uses an asynchronous while loop to drain all ready rolling windows without dropping backlog frames.
- **Payload Limits:** Maximum audio upload size = 25 MB; maximum audio duration = 120s; maximum WebSocket binary frame = 640 KB.

---

## 6. Failure Modes & Degradation Handling

| Failure Scenario | System Reaction | Emitted State | Emitted Action |
| :--- | :--- | :---: | :---: |
| **Silence / Background Noise** | RMS energy $< 0.01$; ML inference bypassed | `INSUFFICIENT_EVIDENCE` | `INSUFFICIENT EVIDENCE` |
| **Inference Timeout / GPU Error** | Exception caught in service layer; fallback triggered | `DEGRADED` | `WARN / PAUSE` |
| **Network Jitter / Frame Drop** | Sequence gap detected in temporal buffer | `STREAM_INTERRUPTED` | `VERIFY` |
| **Unauthenticated API Access** | HTTP 401 Unauthorized / WS closure code 1008 | N/A | Request Blocked |
| **Uncalibrated Model Ingestion** | Pre-acquisition Gate 2A prevents loading | `BLOCKED` | Acquisition Blocked |

---

## 7. Storage & Deployment Boundaries

- **Transient Storage:** Uploaded files temporarily stored in `backend/uploads/` with UUID prefixes; guaranteed deletion in `finally` block post-inference.
- **Zero Raw Audio Retention:** No audio is written to databases, persistent file stores, or external queues.
- **Audit Storage:** Metadata audit entries structured as JSON Lines or database logs containing:
  `{ timestamp, session_id, audio_sha256, duration, spoof_risk, risk_level, recommended_action }`.
- **Blockchain Boundary:** Blockchain integration is strictly asynchronous and decoupled from real-time streaming paths. Only cryptographically blinded audit root hashes may be anchored.
