# VEYLIX — Security Architecture & Threat Boundaries

- **Document Identifier:** `docs/SECURITY.md`
- **Workstream:** Application Security, ML Supply-Chain Defense & Infrastructure Hardening
- **Date of Record:** 2026-09-30
- **Document Authority:** Authoritative Security Source of Truth

---

## 1. Security Classification Standards

To eliminate false claims of runtime security based purely on configuration files, every security control in VEYLIX is classified under one of five rigorous states:

1. **`RUNTIME_VERIFIED`:** The control is fully implemented in active code, matches documentation exactly, and is verified by automated runtime tests executed against the application (`TestClient` / service harness). Note: GitHub Actions [`ci.yml`](../.github/workflows/ci.yml) currently disables `backend-tests` (`if: false`) pending a CUDA runner, so runtime verification applies to local execution runs until CI backend tests are enabled.
2. **`PARTIALLY_VERIFIED`:** The control is implemented in active code and covered partially by automated tests or static verification, but lacks full edge-case coverage, environment parity (e.g., auth disabled by default in dev), or crash recovery guarantees.
3. **`IMPLEMENTED_UNVERIFIED`:** The control is implemented in runtime code, but has zero automated test verification.
4. **`SPECIFICATION_PASS`:** The control is explicitly defined in Docker Compose, Kubernetes, or schema specifications and passes static verification, but has not yet been proven against an active production daemon (`RUNTIME_UNVERIFIED`).
5. **`NOT_IMPLEMENTED`:** A conceptual or planned security feature not yet authored in active code.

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
| **SEC-01** | REST API Key Authentication | `X-API-Key` header or `?api_key=` query parameter verified via `secrets.compare_digest` against `VEYLIX_API_KEY` (`VOXSHIELD_API_KEY`). Disabled by default in dev; enabled when `VEYLIX_AUTH_ENABLED=true` or `VEYLIX_ENV=production`. | **PARTIALLY_VERIFIED** | [`backend/app/main.py`](../backend/app/main.py), tested locally in [`tests/test_phase3c_security.py`](../tests/test_phase3c_security.py) & [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py) (skipped in CI; dev auth defaults off). |
| **SEC-02** | WebSocket API Key Auth | Query parameter `?api_key=...` or `X-API-Key` header validated during handshake; closes with `1008` when invalid/missing in production. | **PARTIALLY_VERIFIED** | [`backend/app/main.py`](../backend/app/main.py), negative/missing-key tests in [`tests/test_phase3c_security.py`](../tests/test_phase3c_security.py) & [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py) (frontend client does not pass credentials yet; skipped in CI). |
| **SEC-03** | Client Context Authority Stripping & Fail-Closed Trust | Public WebSocket clients are strictly `UNTRUSTED_CLIENT` (`value=0.0`). On `POST /analyze`, unauthenticated callers, disabled-auth dev callers, and general `VEYLIX_API_KEY` holders are all stripped to `UNTRUSTED_CLIENT` (`value=0.0`). Authoritative REST context requires a distinct configured `VEYLIX_INTERNAL_CONTEXT_KEY` via `X-Internal-Context-Key`. `StreamingService.create_session()`, `StreamSession`, `AnalysisService`, and `VeylixRiskEngine.analyze()` all default fail-closed (`is_internal_trusted=False`). | **RUNTIME_VERIFIED** *(Local)* | [`backend/app/main.py`](../backend/app/main.py), [`backend/app/services/veylix_risk_engine.py`](../backend/app/services/veylix_risk_engine.py), tested in [`tests/test_sprint2_security_hardening.py`](../tests/test_sprint2_security_hardening.py) & [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py) (`TestPhase1TrustBoundary`). |
| **SEC-04** | File Upload Ceiling | Audio file uploads strictly capped at `VEYLIX_MAX_UPLOAD_BYTES` (default 25 MB) using 1 MB chunk reads; oversized uploads raise HTTP `413` and unlink partial temp files. | **PARTIALLY_VERIFIED** | [`backend/app/config.py`](../backend/app/config.py), [`backend/app/main.py`](../backend/app/main.py), tested at patched `1024 B` ceiling in [`tests/test_phase3c_security.py`](../tests/test_phase3c_security.py) (skipped in CI). |
| **SEC-05** | Audio Duration Ceiling | Offline audio duration strictly capped at 120.0 seconds (`VEYLIX_MAX_AUDIO_DURATION_S`) inside `AnalysisService.load_audio()` post-decode. | **IMPLEMENTED_UNVERIFIED** | [`backend/app/config.py`](../backend/app/config.py), [`backend/app/services/analysis_service.py`](../backend/app/services/analysis_service.py) (0 automated duration-rejection tests). |
| **SEC-06** | WebSocket Frame Cap & Alignment | Binary audio frames capped at 640 KB (`VEYLIX_MAX_WS_FRAME_BYTES`) and 4-byte `float32` alignment. Oversized/misaligned frames are rejected with JSON error (`FRAME_TOO_LARGE` / `INVALID_FRAME_ALIGNMENT`) and skipped without entering the session buffer while keeping the socket open. | **RUNTIME_VERIFIED** *(Local)* | [`backend/app/main.py`](../backend/app/main.py), tested in [`tests/test_failure_recovery_backend.py`](../tests/test_failure_recovery_backend.py) & [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py) (`TestPhase3InputValidation`). |
| **SEC-07** | Streaming Idle Timeout & Session Lifetime | WebSocket connections terminate after 30.0s inactivity (`VEYLIX_WS_IDLE_TIMEOUT_S`) or 600s max duration (`VEYLIX_MAX_WS_SESSION_DURATION_S`). | **IMPLEMENTED_UNVERIFIED** | [`backend/app/main.py`](../backend/app/main.py) (0 automated timeout tests). |
| **SEC-08** | Inference Concurrency & Event-Loop Isolation | Shared loop-aware `asyncio.Semaphore(4)` (`VEYLIX_MAX_CONCURRENT_INFERENCES`) throttles both `WS /ws/stream` and `POST /analyze`, executing blocking REST inference off the event loop via `asyncio.to_thread` with guaranteed semaphore release. | **PARTIALLY_VERIFIED** | [`backend/app/main.py`](../backend/app/main.py), REST cap & responsiveness tested locally against stubbed service in [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py) (`TestPhase2RestConcurrency`); mixed REST+WS contention & CI unverified. |
| **SEC-09** | Safe Error Handling | REST `400`/`422`/`500` and WS error frames avoid leaking stack traces or paths. Out-of-range / non-finite `context_risk` (`NaN`/`Inf`/`[0,1]`) returns controlled HTTP `422` (REST) or `1008` closure (WS). | **PARTIALLY_VERIFIED** | [`backend/app/main.py`](../backend/app/main.py), tested in [`tests/test_phase3c_security.py`](../tests/test_phase3c_security.py) (400 path) & [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py) (422/400/500 stubbed paths). |
| **SEC-10** | Strict Production HTTP CORS | Wildcard `*` origins stripped in production (`VEYLIX_ENV=production`) for HTTP `CORSMiddleware`. Explicit allowlist required. | **IMPLEMENTED_UNVERIFIED** | [`backend/app/config.py`](../backend/app/config.py), [`backend/app/main.py`](../backend/app/main.py) (0 automated CORS tests). |
| **SEC-11** | Zero Hardcoded Secrets | Secrets loaded strictly from environment variables (`VEYLIX_API_KEY`, `VEYLIX_INTERNAL_CONTEXT_KEY`). Static repo scan clean (dummy test keys only). | **PARTIALLY_VERIFIED** | Manual/static `git grep` audit; no automated CI secret scanner configured. |
| **SEC-12** | Transient Audio Cleanup | Uploaded audio files stored in `backend/uploads/` with UUID names and unlinked in `finally` blocks; streaming sessions release buffers on close. | **PARTIALLY_VERIFIED** | [`backend/app/main.py`](../backend/app/main.py), happy-path & failure cleanup tested in [`tests/test_phase3c_security.py`](../tests/test_phase3c_security.py) & [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py); no startup orphan sweep after `SIGKILL`. |
| **SEC-12B** | Strict Input Finiteness (`NaN`/`Inf`) | `POST /analyze` & `WS /ws/stream` reject non-finite or out-of-range `context_risk`; `StreamingService.validate_audio_chunk()` & `WS /ws/stream` reject `NaN`, `+Inf`, and `-Inf` `float32` PCM chunks (`INVALID_AUDIO_CHUNK`). | **RUNTIME_VERIFIED** *(Local)* | [`backend/app/schemas/analysis.py`](../backend/app/schemas/analysis.py), [`backend/app/services/streaming_service.py`](../backend/app/services/streaming_service.py), [`backend/app/main.py`](../backend/app/main.py), [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py). |
| **SEC-12C** | WebSocket Active Session Cap | Active WS sessions bounded by `VEYLIX_MAX_ACTIVE_WS_SESSIONS` (default 64); excess connections closed with `1013` before handshake `accept()`. | **RUNTIME_VERIFIED** *(Local)* | [`backend/app/config.py`](../backend/app/config.py), [`backend/app/services/streaming_service.py`](../backend/app/services/streaming_service.py), [`backend/app/main.py`](../backend/app/main.py), [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py). |
| **SEC-12D** | Dedicated WebSocket Origin Policy | `WS /ws/stream` validates `Origin` directly (not via HTTP CORS middleware): rejects empty/`null`/malformed/disallowed origins and ignores wildcard `*`. Non-browser clients omitting `Origin` are permitted by default unless `VEYLIX_WS_REQUIRE_ORIGIN=true` (documented policy). | **RUNTIME_VERIFIED** *(Local)* | [`backend/app/config.py`](../backend/app/config.py), [`backend/app/main.py`](../backend/app/main.py), [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py) (`TestPhase4WebSocketResourceProtection`). |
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

1. **Zero Raw Audio Persistence:** VEYLIX does not operate a permanent audio database. Uploaded temporary files are unlinked in `finally` blocks, and streaming audio buffers are cleared when sessions close. (Note: an unclean `SIGKILL` crash could leave an orphan in `backend/uploads/` as no startup sweep is yet implemented.)
2. **Metadata-Only Logging & Planned Structured Audit Schema (`NOT_IMPLEMENTED`):** Current runtime logging emits unstructured metadata (UUID session IDs, timeout notices, exception class names, and scalar `[VEYLIX_DIAG]` metrics) with zero raw waveforms. A structured cryptographic audit event schema containing `audio_sha256` and `event_id` is specified below as a target design (`NOT_IMPLEMENTED` in active runtime):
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
