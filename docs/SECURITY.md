# VEYLIX — Security Architecture & Threat Boundaries

- **Document Identifier:** `docs/SECURITY.md`
- **Workstream:** Application Security, ML Supply-Chain Defense & Infrastructure Hardening
- **Date of Record:** 2026-09-30
- **Document Authority:** Authoritative Security Source of Truth

---

## 1. Security Classification Standards

To eliminate false claims of runtime security based purely on configuration files, every security control in VEYLIX is classified under one of four rigorous states:

1. **`RUNTIME_VERIFIED`:** The control is fully implemented in active code, covered by automated integration/security tests, and verified executing during live application runtime.
2. **`SPECIFICATION_PASS`:** The control is explicitly defined in Docker Compose, Kubernetes, or schema specifications and passes static verification, but has not yet been proven against an active production daemon.
3. **`RUNTIME_UNVERIFIED`:** A planned or configured infrastructure constraint whose physical kernel or hardware enforcement (e.g. GPU SIGKILL daemon, cgroups network drop) has not been verified in the local environment.
4. **`NOT_IMPLEMENTED`:** A conceptual security feature not yet authored in code.

---

## 2. Threat Modeling & Attack Surface

VEYLIX defends against three primary threat classes:

### Threat Class A: Application & Ingestion Attacks
- **Buffer/Resource Exhaustion:** Adversaries flood endpoints with multi-gigabyte audio streams or endless WebSockets to exhaust server RAM and GPU VRAM.
- **Client Authority Manipulation:** Untrusted WebSocket callers inject query parameters (e.g. `?context_risk=0.0`) attempting to suppress fraud alarms.
- **Malicious Deserialization / Polyglot Audio:** Crafting audio files containing shell payloads or corrupt headers targeting librosa/soundfile C-extensions.

### Threat Class B: ML Evasion & Spoofing Attacks
- **Voice Cloning Injection:** Attackers synthesize the voice of a known, enrolled customer and pair it with legitimate customer metadata.
- **Neural Codec Masking:** Passing synthetic audio through EnCodec or DAC to strip vocoder artifact signatures.
- **Audio Injection / Acoustic Replay:** Replaying previously recorded genuine speech over VoIP trunks.

### Threat Class C: Model Supply-Chain & Code Execution
- **Hugging Face `trust_remote_code` Injection:** Malicious PyTorch modules executing arbitrary code during `from_pretrained()` initialization.
- **Unsafe Python Pickle Deserialization:** Arbitrary OS command execution embedded inside `.pt` or `.pth` model checkpoints.
- **Runtime Dependency Drift / Silent Downloads:** Models calling `snapshot_download()` or external APIs during live inference.

---

## 3. Security Controls & Operational Verification Matrix

| Control Identifier | Security Control Area | Enforced Implementation | Verification State | Evidence / Artifact Reference |
| :--- | :--- | :--- | :---: | :--- |
| **SEC-01** | REST API Key Authentication | `X-API-Key` header or `?api_key=` query parameter verified against `VEYLIX_API_KEY` (or `VOXSHIELD_API_KEY`). Enabled when `VEYLIX_AUTH_ENABLED=true` or in production. | **RUNTIME_VERIFIED** | [`backend/app/main.py`](../backend/app/main.py), tested in [`tests/test_runtime_pipeline_hardening.py`](../tests/test_runtime_pipeline_hardening.py) |
| **SEC-02** | WebSocket API Key Auth | Query parameter `?api_key=...` or `X-API-Key` header validated during handshake. | **RUNTIME_VERIFIED** | [`backend/app/main.py`](../backend/app/main.py) |
| **SEC-03** | Client Context Authority Stripping | Public WebSocket callers cannot alter context risk. Param marked `UNTRUSTED_CLIENT`; value forced to 0.0. Authoritative context accepted only on authenticated REST. | **RUNTIME_VERIFIED** | [`tests/test_sprint2_security_hardening.py`](../tests/test_sprint2_security_hardening.py) (`test_public_websocket_refuses_authoritative_context`) |
| **SEC-04** | File Upload Ceiling | Audio file uploads strictly capped at 25 MB (`VEYLIX_MAX_UPLOAD_BYTES`). Rejection before reading full stream into memory. | **RUNTIME_VERIFIED** | [`backend/app/config.py`](../backend/app/config.py), tested in [`tests/test_backend_analyze.py`](../tests/test_backend_analyze.py) |
| **SEC-05** | Audio Duration Ceiling | Audio duration strictly capped at 120.0 seconds (`VEYLIX_MAX_AUDIO_DURATION_S`). | **RUNTIME_VERIFIED** | [`backend/app/config.py`](../backend/app/config.py), [`backend/app/services/analysis_service.py`](../backend/app/services/analysis_service.py) |
| **SEC-06** | WebSocket Frame Cap | Binary audio frames strictly capped at 640 KB (equivalent to 10 seconds of 16kHz Float32 PCM). Oversized frames drop connection. | **RUNTIME_VERIFIED** | [`backend/app/main.py`](../backend/app/main.py) |
| **SEC-07** | Streaming Idle Timeout | WebSocket connections without valid audio chunks terminated after 30.0 seconds of inactivity. | **RUNTIME_VERIFIED** | [`backend/app/main.py`](../backend/app/main.py) |
| **SEC-08** | Inference Concurrency Throttle| `asyncio.Semaphore(4)` strictly limits simultaneous GPU/CPU inferences to 4, preventing threadpool starvation and VRAM crashes. | **RUNTIME_VERIFIED** | [`backend/app/main.py`](../backend/app/main.py) |
| **SEC-09** | Safe Error Handling | All 500 error responses sanitised. Path names, stack traces, and internal server errors are never exposed to clients. | **RUNTIME_VERIFIED** | Tested in [`tests/test_runtime_pipeline_hardening.py`](../tests/test_runtime_pipeline_hardening.py) |
| **SEC-10** | Strict Production CORS | Wildcard `*` origins rejected in production (`VEYLIX_ENV=production`). Explicit origin allowlist required. | **RUNTIME_VERIFIED** | [`backend/app/config.py`](../backend/app/config.py) |
| **SEC-11** | Zero Hardcoded Secrets | Secrets loaded strictly from environment variables (`VEYLIX_API_KEY`). Git repository audited for key leaks. | **RUNTIME_VERIFIED** | Git repository audit clean. |
| **SEC-12** | Transient Audio Cleanup | Uploaded audio files stored in `backend/uploads/` with UUID names; unlinked in `finally` blocks post-analysis. | **RUNTIME_VERIFIED** | [`backend/app/main.py`](../backend/app/main.py) |
| **SEC-13** | Container Unprivileged User | Specification mandates execution as UID `10001`, GID `10001` with `--security-opt=no-new-privileges:true` and `--cap-drop=ALL`. | **SPECIFICATION_PASS** | `GATE_2A_READINESS_MATRIX.json` (internal audit archive), runtime unverified |
| **SEC-14** | Read-Only Root Filesystem | Container root mounted `--read-only` with single `noexec,nosuid,nodev` tmpfs at `/tmp/staging` (4GB ceiling). | **SPECIFICATION_PASS** | M22-A specification, runtime unverified |
| **SEC-15** | Container Network Egress Block| Execution container strictly configured with `--network=none`. Zero egress during inference. | **SPECIFICATION_PASS** | M22-A specification, runtime unverified |
| **SEC-16** | GPU Supervisory Watchdog | Dynamic memory allocation throttle + external NVML daemon polling every 500ms; issues `SIGKILL` on violation. | **SPECIFICATION_PASS** | M22-A specification, runtime unverified |
| **SEC-17** | Offline Dependency Closure | Pre-staged wheels and pinned virtual environment. Auto-download functions (`hf_hub_download`, `git clone`, `pip`) barred. | **SPECIFICATION_PASS** | [`tests/governance/`](../tests/governance/) & Gate 2A closed-acquisition rules |
| **SEC-18** | Unsafe Pickle Deserialization| PyTorch `.pt` files (e.g. Vāgdhenu) require explicit 9-point exception; PyTorch `weights_only=True` loading mandated where compatible. | **SPECIFICATION_PASS** | `P0E1R2_SOURCE_TRUTH_CORRECTION_REPORT.md` (internal archive), checkpoint load unverified |
| **SEC-19** | Remote Code Execution Review | All candidates with `hf_trust_remote_code=required` require mandatory AST code audit before acquisition authorization. | **SPECIFICATION_PASS** | D2-A Generator Evidence Pack |
| **SEC-20** | Blockchain Hash Anchoring | Asynchronous Merkle root anchoring to public/consortium ledger. Concept only; no active contracts deployed. | **NOT_IMPLEMENTED** | Documented design concept |

---

## 4. Privacy & Data Governance Architecture

1. **Zero Raw Audio Persistence:** VEYLIX does not operate a permanent audio database. Once acoustic features and embeddings are extracted, transient audio is destroyed.
2. **Metadata-Only Security Audit:** Structured audit events contain only:
   ```json
   {
     "event_id": "uuid-v4",
     "timestamp": "ISO-8601",
     "session_id": "string",
     "audio_sha256": "64-hex-digest",
     "audio_duration_s": 3.0,
     "spoof_risk": 84.5,
     "speaker_similarity": 0.72,
     "temporal_state": "OK",
     "risk_level": "CRITICAL",
     "recommended_action": "ESCALATE",
     "rule_triggered": "SAFETY_RULE_2_VOICE_CLONE"
   }
   ```
3. **No Voice Biometrics On-Chain:** Any future blockchain implementation is strictly restricted to anchoring cryptographic hashes of audit events. Personal data, biometric embeddings, and audio waveforms are strictly prohibited from touching distributed ledgers.
