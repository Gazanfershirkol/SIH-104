# VEYLIX

**AI-Powered Real-Time Voice Integrity Security Layer**
SIH Problem Statement 26104

---

> [!IMPORTANT]
> **Repository:** `Gazanfershirkol/SIH-104` · **Visibility:** Private · **Branch:** `research/single-detector-selection`
>
> VEYLIX is a research prototype submitted for the Smart India Hackathon (SIH) 2024. It is **not certified for production deployment** without further evaluation and system hardening.

---

## What is VEYLIX?

VEYLIX detects AI-synthesised speech, voice clones, and spoofing attacks in real time over WebRTC and WebSocket streams. It decouples six distinct analytical layers — acoustic anti-spoofing, biometric speaker recognition, contextual threat prior, evidence fusion, security action emission, and audit provenance — and merges them into a single, deterministic risk score (0–100) with a recommended security action.

**Core invariants enforced at all times:**
- A biometric speaker match is **never** proof of authenticity. A cloned voice that matches the enrolled target triggers a *higher* risk, not a lower one.
- Client-supplied context parameters are stripped of security authority and classified `UNTRUSTED_CLIENT`.
- Zero raw audio is persisted. Only metadata audit events are logged.

---

## System Architecture

```mermaid
flowchart TD
    A["Browser Mic\n(AudioWorklet 16 kHz PCM)"] -->|"Binary WS frames\n≤640 KB / frame"| B
    B["FastAPI WebSocket Gateway\n/ws/stream\nAuth · Frame-cap · Idle timeout"]
    B --> C["Streaming Service\nSliding window\n4 s / 0.5 s hop"]
    C --> D["AASIST ONNX\n(Production Core)\nSinc-conv + Graph Attention\n64,600 samples → logits"]
    C -->|"Research shadow\n(non-authoritative)"| E["RawGAT-ST\n(Shadow — disabled by default)"]
    D --> F["VeylixRiskEngine\nMulti-signal fusion\nSafety Rules 1–3"]
    E -->|"Optional canary"| F
    C -->|"Speaker d-vector\n(context only)"| G["Resemblyzer\nSpeaker Similarity\n(identity — not authenticity)"]
    G --> F
    F --> H["Risk Score 0–100\nLOW · MEDIUM · HIGH · CRITICAL\nINSUFFICIENT EVIDENCE"]
    H --> I["Action: CONTINUE / VERIFY\nWARN · ESCALATE"]
    H -->|"JSON result frame\nover WebSocket"| J["React Frontend\nRisk Timeline · Alert Modal\nStep-Up Verification UI"]
    B2["REST POST /analyze\n(Offline file upload)"] -->|"WAV/MP3/M4A\n≤25 MB / ≤120 s"| K["Analysis Service\nFull-file window analysis\n+ Resemblyzer embedding"]
    K --> D
```

---

## Stack

| Layer | Technology | Version |
|:---|:---|:---|
| Backend runtime | Python | 3.11.9 |
| API framework | FastAPI + Uvicorn | 0.141.1 / 0.52.4 |
| Data validation | Pydantic v2 | 2.13.5 |
| Anti-spoof model | AASIST ONNX (production) | ONNX Runtime GPU 1.29.0 |
| Speaker encoding | Resemblyzer | 0.1.4 |
| Audio processing | librosa + soundfile + scipy | 0.11.0 / latest / 1.17.1 |
| Deep learning runtime | PyTorch | 2.14.0+cu130 |
| Frontend | React 19 + TypeScript | ~6.0.2 |
| Build tool | Vite | 8.2.2 |
| Audio capture | Web Audio API + AudioWorklet | Browser-native |
| Transport | WebSocket (binary frames) | Starlette native |

---

## Directory Structure

```
Voice detection SIH/
├── backend/
│   └── app/
│       ├── main.py              # FastAPI app, auth, WebSocket, upload endpoints
│       ├── config.py            # Env-var configuration, security settings
│       ├── schemas/             # Pydantic request/response models
│       └── services/
│           ├── aasist_detector.py        # AASIST ONNX inference (production)
│           ├── analysis_service.py       # Offline file analysis pipeline
│           ├── streaming_service.py      # WebSocket streaming + window builder
│           ├── veylix_risk_engine.py     # Multi-signal evidence fusion engine
│           ├── arbitration_policy.py     # Optional two-model canary policy
│           ├── rawgat_detector.py        # RawGAT-ST (research shadow — non-auth.)
│           ├── nes2net_client.py         # Nes2Net research sidecar
│           └── prosody_analyzer.py       # Prosody feature extraction
├── frontend/
│   ├── public/
│   │   └── audio-processor.js   # AudioWorklet (downsampling + PCM emit)
│   └── src/
│       ├── App.tsx
│       ├── components/
│       │   ├── AIAnalysisCard.tsx       # Temporal evidence display
│       │   ├── RiskTimeline.tsx         # Rolling risk graph
│       │   ├── RecommendedAction.tsx    # Action badge
│       │   ├── VerifyCallerModal.tsx    # Step-up verification UI
│       │   ├── PreventionWorkflow.tsx
│       │   ├── LiveAnalysisStatus.tsx
│       │   └── SessionStatus.tsx
│       ├── hooks/
│       │   └── useVeylixStream.ts       # React hook — WebSocket stream lifecycle
│       ├── services/
│       │   ├── audioStreamManager.ts    # AudioContext + AudioWorklet init
│       │   └── websocket.ts             # VeylixWebSocketClient
│       └── types/
│           └── analysis.ts              # Shared TypeScript interfaces
├── models/
│   └── aasist/
│       ├── aasist.onnx          # Git LFS — MIT licence (NAVER Corp.)
│       ├── meta.yaml            # 11-field provenance record
│       └── LICENSE              # MIT — NAVER Corp. 2021
├── research/                    # Research-only: shadow models, calibration, eval
├── tests/
│   ├── governance/              # Immutability + role-lock + source-of-truth tests
│   └── test_*.py                # Backend unit and security-hardening tests
├── docs/                        # Authoritative documentation (untracked — see below)
├── audit/                       # Frozen audit evidence records
├── pyproject.toml               # Python dependency specification
├── pytest.ini                   # Test discovery configuration
└── .github/workflows/ci.yml     # CI: governance tests + frontend lint/build
```

---

## Setup

### Prerequisites

- Python 3.11
- CUDA-capable GPU (NVIDIA; tested on RTX 2050 with CUDA 13.0) — CPU fallback available
- Node.js 20+
- Git LFS installed (`git lfs install`)

### 1. Clone

```bash
git clone https://github.com/Gazanfershirkol/SIH-104.git
cd SIH-104
git lfs pull   # fetches models/aasist/aasist.onnx (~1.6 MB)
```

### 2. Backend

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
source .venv/bin/activate

pip install -e ".[dev]"   # installs from pyproject.toml
```

> [!NOTE]
> `models/aasist/AASIST.pth` (the original PyTorch checkpoint) is excluded from the repository by `.gitignore`. The ONNX file (`aasist.onnx`) served via Git LFS is the only file required for inference. If you need the `.pth` for research purposes, obtain it manually from the [clovaai/aasist](https://huggingface.co/clovaai/aasist) Hugging Face repository at commit `e842653505c2832ac9f46bbf56173b0f54ef82a7`.

### 3. Environment Variables

Create a `.env` file (never committed — covered by `.gitignore`):

```bash
VEYLIX_API_KEY=<your-secret-key>
VEYLIX_ENV=development          # set to "production" to enforce strict CORS
VEYLIX_AUTH_ENABLED=true
# Legacy alias also accepted:
# VOXSHIELD_API_KEY=<your-secret-key>
```

### 4. Start the Backend

```bash
uvicorn backend.app.main:app --host 0.0.0.0 --port 8000 --reload
```

### 5. Frontend

```bash
cd frontend
npm install
npm run dev
```

The dashboard is available at `http://localhost:5173` by default.

---

## API Reference

### WebSocket — Real-Time Streaming

```
ws://localhost:8000/ws/stream?api_key=<VEYLIX_API_KEY>
```

- Send raw binary frames of 16 kHz mono Float32 PCM audio (≤ 640 KB per frame).
- Receive JSON result frames:

```json
{
  "risk_score": 84,
  "risk_level": "CRITICAL",
  "action": "ESCALATE",
  "spoof_logit": 2.14,
  "bona_fide_logit": -1.63,
  "margin": -3.77,
  "window_count": 12,
  "median_risk": 76,
  "p95_risk": 91,
  "volatility": 0.14,
  "frame_type": "result"
}
```

### REST — Offline File Analysis

```
POST /analyze
Authorization: Bearer <VEYLIX_API_KEY>
Content-Type: multipart/form-data

file=<audio_file>   # WAV, MP3, M4A — max 25 MB / 120 s
```

---

## Risk Score & Actions

| Risk Score | Tier | Recommended Action |
|:---:|:---|:---|
| 0–30 | LOW | CONTINUE |
| 31–60 | MEDIUM | VERIFY |
| 61–80 | HIGH | WARN / PAUSE |
| 81–100 | CRITICAL | ESCALATE |
| — | INSUFFICIENT EVIDENCE | Await more audio |

**Safety Rules (always enforced, cannot be suppressed by client):**

| Rule | Trigger | Forced Risk Floor |
|:---|:---|:---:|
| Rule 1 — Impersonation | Spoof detected + context mismatch | ≥ 65% |
| Rule 2 — Voice Clone | Spoof detected + speaker match ≥ 0.68 | ≥ 81% (CRITICAL) |
| Rule 3 — Strong Spoof Evidence | High-confidence spoof signal alone | ≥ 75% |

---

## Model Provenance

| Field | Value |
|:---|:---|
| Model name | AASIST (Anti-Spoofing using Integrated Spectro-Temporal graph attention networks) |
| Architecture | Sinc-conv front-end + RawNet2 encoder + spectro-temporal graph attention |
| Parameters | 0.298 M |
| Training data | ASVspoof 2019 Logical Access (LA) |
| Checkpoint source | `clovaai/aasist` (Hugging Face) |
| Pinned commit | `e842653505c2832ac9f46bbf56173b0f54ef82a7` |
| Served format | ONNX (Git LFS pointer — `models/aasist/aasist.onnx`) |
| License | **MIT** — NAVER Corp. 2021 |
| SHA-256 (ONNX) | `130e536266b7c537f9a13029e1612a9f392fd1cc827783683b6d1c062a3db5e1` |

> [!WARNING]
> **Literature results ≠ VEYLIX results.** AASIST's published EER on the ASVspoof 2019 LA evaluation partition was measured under clean studio conditions. VEYLIX operates on live microphone audio with browser Auto Gain Control, acoustic reverberation, and RTC compression — a significantly harder domain. Do not cite published benchmark numbers as VEYLIX production performance.

---

## Privacy & Data Governance

- **Zero raw audio persistence.** Audio is processed transiently in memory. No audio database exists.
- **Metadata-only audit log:** session ID, timestamp, audio SHA-256, duration, spoof risk score, action — no waveform data.
- Biometric voice data in `audio/genuine_mic/` is classified as sensitive personal data under the **DPDP Act 2023** (India). It is excluded from commits and must not be published or shared without explicit data-subject consent.
- Gate 2A remains **CLOSED**. No external model weights or audio datasets are downloaded automatically.

---

## CI

The `.github/workflows/ci.yml` pipeline runs on every push:

| Job | What it checks |
|:---|:---|
| `governance-tests` | Immutability of `FINAL_TEST` partition, role-lock, source-of-truth invariants (38 tests) |
| `backend-static` | Python standard-library syntax check (`compileall`) |
| `frontend` | `npm ci` → TypeScript type check → ESLint → Vite build |
| `backend-tests` | Disabled (`if: false`) pending GPU runner provisioning |

---

## Known Limitations

- **False positives on live microphone speech.** AASIST was trained on dry studio audio. Browser AGC, codec compression (Opus), and room acoustics create acoustic domain shift that can produce elevated spoof scores on genuine speech.
- **No calibrated probabilities.** Risk scores are derived from AASIST logit margins mapped through a heuristic risk engine — not from a statistically calibrated probability model.
- **Resemblyzer speaker verification is non-authoritative.** It provides identity context only. A matching speaker score does not lower the risk on a detected spoof signal.
- **RawGAT-ST is research-only.** It is never used in production decisions.
- **Container security controls are specification-verified, not runtime-verified.** GPU watchdog, `--network=none`, and UID 10001 enforcement are specified but not tested against an active daemon.
- **No SIP/PBX integration.** No telephony trunk, SMS gateway, or email gateway is implemented.
- **No automatic call termination.** The system emits security actions for operator review — it does not autonomously terminate calls.

---

## Licence

| Component | Licence |
|:---|:---|
| VEYLIX application code | See `LICENSE` (to be added) |
| `models/aasist/aasist.onnx` | MIT — NAVER Corp. 2021 |
| Resemblyzer | MIT |
| FastAPI / Starlette | MIT |
| React | MIT |

> [!CAUTION]
> Audio files in the `audio/` directory (630 files currently tracked in `research/single-detector-selection` branch history) include biometric recordings. These files must **never** be published to a public repository. History cleanup via `git filter-repo` is planned but requires explicit Project Owner authorisation before execution.

---

## Project Documentation

The following authoritative documents govern engineering work on VEYLIX. AI agents must read all twelve before modifying any code (see `AGENTS.md`):

| Document | Purpose |
|:---|:---|
| `AGENTS.md` | Absolute behavioural guardrails for AI agents |
| `PRD.md` | Product requirements and feature status |
| `ARCHITECTURE.md` | End-to-end pipeline and component roles |
| `DESIGN_SYSTEM.md` | Frontend tokens, components, risk-state semantics |
| `docs/RESEARCH.md` | Literature vs. measured results |
| `docs/SECURITY.md` | Threat model and security controls |
| `docs/DATA_GOVERNANCE.md` | Canonical datasets, frozen partitions |
| `docs/MODEL_PROVENANCE.md` | 11-field provenance specification |
| `docs/EVALUATION.md` | Metric taxonomy and evaluation populations |
| `docs/DECISIONS.md` | Architecture Decision Records (ADRs) |
| `audit/SOURCE_EVIDENCE_REGISTER.md` | Primary source evidence register |
| `docs/SOURCE_OF_TRUTH_AUDIT.md` | Master consistency audit |

---

*VEYLIX — SIH Problem Statement 26104*
