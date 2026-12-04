# VEYLIX

**Real-Time AI Voice Integrity & Anti-Spoofing Security Layer**  
Smart India Hackathon (SIH) Problem Statement `26104`

> [!IMPORTANT]
> VEYLIX is a research-grade defense prototype designed to detect AI-synthesised speech, voice cloning, and spoofing impersonation attacks. It is **not certified for unattended production deployment** without further domain calibration, container hardening validation, and telephony integration.

---

## Overview

VEYLIX analyzes audio streams and recorded audio files to distinguish bona fide human speech from synthetic/cloned voice attacks and combine detector evidence with non-authoritative speaker context and deterministic policy rules:

- **Production-Authoritative Core (`AASIST` ONNX):** Evaluates fixed `64,600`-sample (`4.0375 s` at `16 kHz`) speech windows and emits raw logits and a heuristic `0–100` `spoof_risk` score ([`backend/app/services/aasist_detector.py`](backend/app/services/aasist_detector.py)).
- **Non-Authoritative Biometric Context (`Resemblyzer`):** Computes cosine speaker similarity against an enrolled centroid ([`backend/app/services/speaker_verifier.py`](backend/app/services/speaker_verifier.py)). **Speaker match is never proof of authenticity**: when spoofing indicators accompany a matching voice profile, risk escalates rather than drops (Safety Rule 2).
- **Zero Client Security Authority:** Public WebSocket streaming clients cannot suppress risk with `?context_risk=...`; client-supplied context values are tagged `UNTRUSTED_CLIENT` and clamped to `0.0` ([`backend/app/main.py`](backend/app/main.py)).
- **Research Isolation (`RawGAT-ST` / `Nes2Net-X`):** Shadow and two-model arbitration paths ([`backend/app/services/rawgat_detector.py`](backend/app/services/rawgat_detector.py), [`backend/app/services/nes2net_client.py`](backend/app/services/nes2net_client.py)) are decoupled from production enforcement and disabled by default.
- **No Raw Audio Persistence:** Uploaded files use transient UUID storage under `backend/uploads/` and are deleted in `finally` blocks post-analysis; streaming buffers stay in RAM.

---

## System Architecture

```mermaid
flowchart TD
    A["Browser Mic\nAudioWorklet 16 kHz Mono Float32\n2,048-sample (~128 ms) chunks"] -->|"Binary WS frames\n<= 640 KB / frame"| B["FastAPI Gateway (/ws/stream)\nAuth · Frame Cap · Idle Timeout\nContext Stripped -> UNTRUSTED_CLIENT"]
    B --> C["StreamingService\nRolling 64,600-sample (4.0375 s) window\n16,000-sample (1.0 s) hop · RMS >= 0.01 gate"]
    C -->|"RMS < 0.01"| NS["type: no_speech"]
    C -->|"RMS >= 0.01"| D["AASIST ONNX (Production Core)\naasist.onnx via onnxruntime-gpu"]
    C -->|"Optional Research Shadow\n(non-authoritative)"| E["RawGAT-ST (PyTorch)\n& Nes2Net-X Subprocess Sidecar"]
    D --> F["TemporalEngine + VeylixRiskEngine\nSafety Rules 1-3 · Match != Safe"]
    C -->|"Contextual only\n(never lowers spoof severity)"| G["Resemblyzer\nd-vector Cosine Similarity"]
    G --> F
    F --> H["Composite Risk Score (0-100)\nLOW · MEDIUM · HIGH · CRITICAL"]
    H -->|"type: analysis JSON"| J["React 19 Dashboard (Vite + TS)\nRisk Timeline · Action Banner · Step-Up Modal"]
    R["REST POST /analyze\n(WAV/MP3/M4A <= 25 MB / <= 120 s)"] --> K["AnalysisService\nTransient UUID Upload + Cleanup"] --> D
```

---

## Technology Stack

| Layer | Technology | Version (`pyproject.toml` / `package.json`) |
| :--- | :--- | :--- |
| Backend Runtime | Python | `>=3.11,<3.13` (`3.11.9` verified) |
| Web / API Framework | FastAPI + Uvicorn + Pydantic v2 | `0.141.1` / `0.52.4` / `2.13.5` |
| Production Anti-Spoof Inference | AASIST (`models/aasist/aasist.onnx`) | `onnxruntime-gpu==1.29.0` |
| Speaker Embedding (Context) | Resemblyzer | `0.1.4` |
| Audio & Numerics | `soundfile`, `librosa`, `numpy`, `scipy` | `0.14.0` / `0.11.0` / `2.4.6` / `1.17.1` |
| Deep Learning Runtime | PyTorch | `2.14.0+cu130` |
| Frontend Dashboard | React + TypeScript + Vite | `^19.2.8` / `~6.0.2` / `^8.2.2` |
| Audio Capture | Web Audio API (`AudioWorkletNode`) | Browser-native (`2,048`-sample Float32 PCM chunks) |

---

## Repository Structure

```text
.
├── backend/
│   └── app/
│       ├── main.py                      # FastAPI gateway (/health, /analyze, /ws/stream)
│       ├── config.py                    # VEYLIX_* env config (with VOXSHIELD_* fallbacks)
│       ├── schemas/analysis.py          # AnalysisResponse & ContextEvidence schemas
│       └── services/
│           ├── aasist_detector.py       # Production AASIST ONNX detector (authoritative)
│           ├── analysis_service.py      # Offline file analysis pipeline & speaker context
│           ├── streaming_service.py     # Session buffer (64,600 win / 16,000 hop) & VAD gate
│           ├── veylix_risk_engine.py    # Deterministic fusion engine & Safety Rules 1-3
│           ├── voxshield_engine.py      # Backwards-compatible VEYLIX shim
│           ├── temporal_engine.py       # Rolling temporal telemetry (median, p95, persistence)
│           ├── prosody_analyzer.py      # Non-authoritative prosody telemetry
│           ├── arbitration_policy.py    # Optional two-model canary telemetry logic
│           ├── rawgat_detector.py       # Research shadow detector (PyTorch; unattached by default)
│           └── nes2net_client.py        # Research sidecar IPC client (stdin/stdout JSON-lines)
├── frontend/
│   ├── public/audio-processor.js        # AudioWorklet resampling mic input to 16 kHz PCM
│   └── src/                             # React 19 UI, RiskTimeline, AIAnalysisCard, VerifyCallerModal
├── models/aasist/
│   ├── aasist.onnx                      # Production ONNX checkpoint (Git LFS pointer)
│   ├── LICENSE                          # MIT — NAVER Corp. 2021
│   ├── meta.yaml                        # Pinned upstream metadata
│   └── README.md                        # Upstream SpeechAntiSpoofingBenchmarks model card
├── docs/                                # Source-of-truth security, governance, provenance, eval docs
├── research/                            # Governance manifests (FINAL_TEST locked), eval results & reports
├── scripts/                             # Standalone validation helper scripts
├── tests/
│   ├── governance/                      # Immutability, role-lock, eligibility & invariant checks (38 tests)
│   └── test_*.py                        # Backend API, security boundary, engine, shadow & pipeline tests
├── pyproject.toml                       # Backend package & optional dependency groups
├── constraints-production-2026-09.txt   # Observed Python runtime dependency constraints
├── pytest.ini                           # Pytest discovery rules (`test_*.py`)
└── .github/workflows/ci.yml             # GitHub Actions CI (`governance-tests`, static compile, frontend build)
```

---

## Setup & Local Development

### Prerequisites

- Python `3.11` (`>=3.11,<3.13`)
- Node.js `20+` and `npm`
- Git LFS (`git lfs install`) to materialize [`models/aasist/aasist.onnx`](models/aasist/aasist.onnx)
- Optional: NVIDIA CUDA runtime for GPU acceleration (`onnxruntime-gpu` falls back to CPU if CUDA is unavailable)

### 1. Clone and Fetch ONNX Weights

```bash
git clone https://github.com/Gazanfershirkol/SIH-104.git
cd SIH-104
git lfs pull   # fetches models/aasist/aasist.onnx (~1.6 MB)
```

### 2. Backend Environment

```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Production runtime dependencies (uses PyTorch cu130 index for +cu130 wheels):
pip install -e . --extra-index-url https://download.pytorch.org/whl/cu130
# Optional extras defined in pyproject.toml:
#   pip install -e ".[test]"     # adds pytest==9.1.1
#   pip install -e ".[shadow]"   # adds PyYAML==6.0.3 for RawGAT shadow experiments
#   pip install -e ".[research]" # full research & audio evaluation stack
```

### 3. Environment Configuration

Configure environment variables (for example in a local `.env` excluded by `.gitignore`):

```bash
VEYLIX_API_KEY=<your-secret-key>
VEYLIX_AUTH_ENABLED=true          # fails closed when enabled without a key
VEYLIX_INTERNAL_CONTEXT_KEY=<distinct-internal-key>  # optional; required for authoritative REST context_risk
VEYLIX_ENV=development            # set to "production" to enforce auth & strip wildcard CORS
# WebSocket resource & Origin controls:
# VEYLIX_MAX_ACTIVE_WS_SESSIONS=64
# VEYLIX_WS_REQUIRE_ORIGIN=false  # set true to reject clients without an Origin header
# Optional research shadow / sidecar configuration (disabled by default):
# VEYLIX_TWO_MODEL_POLICY=false
# VEYLIX_RAWGAT_CKPT=/path/to/Best_epoch.pth
# VEYLIX_RAWGAT_CFG=/path/to/model_config_RawGAT_ST.yaml
# VEYLIX_RAWGAT_MODEL_DIR=/path/to/rawgat_st
```

*(Legacy `VOXSHIELD_*` environment names remain supported as fallbacks via [`backend/app/config.py`](backend/app/config.py).)*

### 4. Run Backend & Frontend

```bash
# Terminal 1: FastAPI backend (default port 8000)
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload

# Terminal 2: React + Vite frontend (default port 5173)
cd frontend
npm ci
npm run dev
```

---

## API Reference

### Health & Status

- `GET /` — Returns basic API status (`{"name": "VEYLIX", "status": "online", ...}`).
- `GET /health` — Returns service health (`{"status": "healthy", "service": "veylix-api"}`).

### WebSocket Streaming — `WS /ws/stream`

- **Auth & Origin:** When `VEYLIX_AUTH_ENABLED=true`, pass `X-API-Key` header or `?api_key=<VEYLIX_API_KEY>`. Present `Origin` headers are validated directly against `VEYLIX_ALLOWED_ORIGINS` (empty/`null`/disallowed origins rejected with `1008`; non-browser clients omitting `Origin` are permitted unless `VEYLIX_WS_REQUIRE_ORIGIN=true`). Active sessions are capped by `VEYLIX_MAX_ACTIVE_WS_SESSIONS` (default `64`, closing excess with `1013`).
- **Upstream Input:** Binary frames of `16 kHz` mono `Float32` PCM audio (`<= 640 KB` per frame; byte length divisible by 4; non-finite `NaN`/`Inf` samples rejected with `INVALID_AUDIO_CHUNK`). Client `?context_risk=` parameters must be finite in `[0.0, 1.0]` and are always tagged `UNTRUSTED_CLIENT` (`0.0`).
- **Windowing:** Sliding window `WINDOW_SAMPLES = 64,600` (`4.0375 s`), step `STEP_SAMPLES = 16,000` (`1.0 s`), speech RMS gate threshold `0.01`.
- **Downstream JSON Frames:**
  - Initial handshake: `{"type": "status", "session_id": "...", "sample_rate": 16000, "channels": 1, "sample_format": "float32"}`
  - Below RMS gate: `{"type": "no_speech", "session_id": "...", "sequence": 1, "rms_energy": ..., "speech_threshold": 0.01, "temporal": {...}}`
  - Evaluated speech window (`type: "analysis"`):

```json
{
  "type": "analysis",
  "session_id": "a1b2c3d4...",
  "sequence": 1,
  "context_risk": 0.0,
  "context_evidence": {
    "value": 0.0,
    "source": "system_default",
    "is_authoritative": false
  },
  "window_start_sample": 0,
  "window_end_sample": 64600,
  "window_duration": 4.0375,
  "audio_duration": 4.0375,
  "aasist": {
    "spoof_risk": 42.1,
    "margin": 0.318
  },
  "speaker": {
    "similarity": 0.74,
    "match": true,
    "available": true,
    "status": "available"
  },
  "risk": {
    "score": 23.16,
    "level": "LOW",
    "reasons": ["No significant impersonation indicators detected"],
    "recommended_action": "Continue normally"
  },
  "timing": { "backend_inference_ms": 58.2 },
  "temporal": { "state": "OK", "window_count": 1 }
}
```

### REST Offline Analysis — `POST /analyze`

- **Auth:** `X-API-Key: <VEYLIX_API_KEY>` header or `?api_key=<VEYLIX_API_KEY>` query parameter when auth is enabled.
- **Request:** `multipart/form-data` with `file` (`<= 25 MB`, `<= 120 s` duration) and optional finite `context_risk` (`0.0–1.0`; accepted as `TRUSTED_INTEGRATION` **only** when authorized with a distinct `X-Internal-Context-Key` matching `VEYLIX_INTERNAL_CONTEXT_KEY` — unauthenticated, non-auth dev callers, and general `X-API-Key` clients are tagged `UNTRUSTED_CLIENT` and clamped to `0.0`).
- **Response:** JSON matching [`AnalysisResponse`](backend/app/schemas/analysis.py) (`filename`, `aasist`, `speaker`, `context_risk`, `risk`, plus optional `context_evidence`, `temporal`, `prosody`, and gated shadow telemetry when enabled).

---

## Risk Tiers & Safety Rules

Defined in [`backend/app/services/veylix_risk_engine.py`](backend/app/services/veylix_risk_engine.py):

| Composite Score | Tier | Recommended Action (`recommended_action`) |
| :---: | :--- | :--- |
| `0–30` | `LOW` | `Continue normally` |
| `31–60` | `MEDIUM` | `Request additional verification` |
| `61–80` | `HIGH` | `Pause sensitive action and verify caller` |
| `81–100` | `CRITICAL` | `Block sensitive action and escalate` |

- **Anti-Dilution Invariant (`MATCH != SAFE`):** When `spoof_risk >= 0.55`, a trusted speaker match and low context risk never pull composite `base_score` below `spoof_risk`.
- **Safety Rule 1 (Impersonation):** `speaker_similarity < 0.68` and `effective_context_risk >= 0.50` -> forces `base_score >= 0.65` (`HIGH`).
- **Safety Rule 2 (Voice Clone):** `spoof_risk >= 0.55`, `speaker_similarity >= 0.68`, and `effective_context_risk >= 0.50` -> forces `base_score >= 0.81` (`CRITICAL`).
- **Safety Rule 3 (Strong Spoof + High Context):** `spoof_risk >= 0.70` and `effective_context_risk >= 0.60` -> forces `base_score >= 0.75` (`HIGH`).

---

## Model Provenance

| Attribute | Value |
| :--- | :--- |
| Production Model | AASIST (`models/aasist/aasist.onnx`, 297,866 / `0.298M` parameters) |
| Upstream Source Code | [`clovaai/aasist`](https://github.com/clovaai/aasist) (MIT) |
| Mirrored Checkpoint Reference | [`SpeechAntiSpoofingBenchmarks/AASIST`](https://huggingface.co/SpeechAntiSpoofingBenchmarks/AASIST/blob/e842653505c2832ac9f46bbf56173b0f54ef82a7/AASIST.pth) |
| License | MIT — NAVER Corp. 2021 ([`models/aasist/LICENSE`](models/aasist/LICENSE)) |
| ONNX SHA-256 | `130e536266b7c537f9a13029e1612a9f392fd1cc827783683b6d1c062a3db5e1` |

> [!WARNING]
> **Literature metrics != VEYLIX field performance.** AASIST's published `0.83%` EER on ASVspoof 2019 LA was measured on clean studio speech. Acoustic channel shift (browser AGC, Opus compression, reverberation) and low-resource / modern synthetic voices produce much higher error rates. See [`docs/RESEARCH.md`](docs/RESEARCH.md) and [`docs/EVALUATION.md`](docs/EVALUATION.md).

---

## Verification & CI

- **Governance & Invariant Checks (`tests/governance/`):** `python -m pytest tests/governance/ -v` runs 38 tests verifying `FINAL_TEST` cryptographic immutability, dataset role locks, calibration eligibility rules, and documentation consistency.
- **Static & Frontend Checks:** [`ci.yml`](.github/workflows/ci.yml) runs `python -m compileall -q backend/app`, `pytest tests/governance/`, and `npm run lint && npm run build` (`tsc -b && vite build`).
- **Audio / Model Integration Tests:** Tests that require local private evaluation audio (`audio/`) or optional external research checkpoints skip or cannot execute in clean clones where those external assets are omitted.

---

## Licensing & Documentation Index

No root repository `LICENSE` file has been added yet; third-party and model licenses apply per component (`MIT` for AASIST ONNX in [`models/aasist/LICENSE`](models/aasist/LICENSE), MIT for FastAPI / React / Resemblyzer). Biometric recordings and private evaluation audio sets are **excluded** from repository commits.

Key engineering documents:

| Document | Scope |
| :--- | :--- |
| [`AGENTS.md`](AGENTS.md) | Agent governance & hard prohibitions |
| [`PRD.md`](PRD.md) | Product requirements & implementation boundaries |
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Pipeline flow, detector segregation & IPC details |
| [`DESIGN_SYSTEM.md`](DESIGN_SYSTEM.md) | UI tokens, components & action banners |
| [`docs/SECURITY.md`](docs/SECURITY.md) | Security boundaries & operational verification state |
| [`docs/DATA_GOVERNANCE.md`](docs/DATA_GOVERNANCE.md) | Frozen partitions (`FINAL_TEST`) & data blockers |
| [`docs/MODEL_PROVENANCE.md`](docs/MODEL_PROVENANCE.md) | 11-field provenance & licensing separation |
| [`docs/EVALUATION.md`](docs/EVALUATION.md) | Evaluation methodology & metrics taxonomy |
| [`docs/DECISIONS.md`](docs/DECISIONS.md) | Architecture Decision Records |
| [`docs/SOURCE_OF_TRUTH_AUDIT.md`](docs/SOURCE_OF_TRUTH_AUDIT.md) | Master consistency reconciliation |
