# VEYLIX — Architecture Decision Records (ADR) Log

- **Document Identifier:** `docs/DECISIONS.md`
- **Scope:** Immutable Architectural, Research Governance, and Product Decision History
- **Date of Record:** 2026-09-30
- **Document Authority:** Authoritative Decision Log

---

## Decision Index

| Decision ID | Date | Subject / Area | Status |
| :--- | :---: | :--- | :---: |
| **`ADR-001`** | 2026-09-14 | AASIST Production Core vs. RawGAT-ST Research Shadow | **ACTIVE** |
| **`ADR-002`** | 2026-09-09 | Non-Authoritative Speaker Verification & Rule 2 Clone Invariant | **ACTIVE** |
| **`ADR-003`** | 2026-09-23 | Gate 2A Physical Boundary Closure & Pre-Acquisition Lockdown | **ACTIVE** |
| **`ADR-004`** | 2026-09-24 | Disqualification of DEV_CALIBRATION due to 72.73% Speaker Leakage | **ACTIVE** |
| **`ADR-005`** | 2026-09-27 | Permanent Descheduling of Indic Parler-TTS from Calibration Scope | **ACTIVE** |
| **`ADR-006`** | 2026-09-29 | EnCodec-24k Source-of-Truth Reclassification (License Unresolved) | **ACTIVE** |
| **`ADR-007`** | 2026-09-28 | Stripping Public WebSocket Clients of Security Decision Authority | **ACTIVE (Extended by ADR-009)** |
| **`ADR-008`** | 2026-09-30 | Adoption of Vibe-Coding Living Source-of-Truth Documentation Model | **ACTIVE** |
| **`ADR-009`** | 2026-12-03 | Fail-Closed Internal Context Credential, Off-Loop REST Concurrency & WS Hardening | **ACTIVE** |

---

## Detailed Decision Records

### ADR-001: AASIST Production Core vs. RawGAT-ST Research Shadow
- **Date:** 2026-09-14
- **Owner:** Principal Anti-Spoofing Researcher & Software Architect
- **Status:** **ACTIVE (IMMUTABLE)**
- **Context:** Benchmarking on the frozen 2,050-sample `FINAL_TEST` partition (`research/data/calibration/manifest.csv`, split: `FINAL_TEST`, 1,610 genuine / 440 spoof, 458 speakers, status: `LOCKED_IMMUTABLE`, purpose: final benchmark performance evaluation) showed RawGAT-ST achieving $\text{EER} = 38.20\%$ versus AASIST's $\text{EER} = 46.65\%$.
- **Options Considered:**
  1. *Option A:* Promote RawGAT-ST immediately to production-authoritative detector.
  2. *Option B:* Retain AASIST as production-authoritative; evaluate RawGAT-ST strictly as a research shadow.
- **Decision:** Adopt **Option B**. AASIST remains the sole production-authoritative detector. RawGAT-ST is retained strictly as a non-authoritative research shadow.
- **Evidence:** Git commit `406c9e2cdd18c1e274e87675daefabf2563b9342` (`AUDIT_RESEARCH_ALIGNMENT.md`, internal archive). RawGAT-ST runs a separate PyTorch checkpoint (`rawgat_detector.py`) with uncalibrated threshold characteristics and lacks production validation.
- **Impact:** System stability and low latency are preserved; research exploration proceeds in parallel without compromising production guarantees.
- **Reversibility:** Conditional upon formal multi-gate production promotion evidence pack.

---

### ADR-002: Non-Authoritative Speaker Verification & Rule 2 Clone Invariant
- **Date:** 2026-09-09
- **Owner:** Chief Cybersecurity Engineer & Speech Systems Engineer
- **Status:** **ACTIVE**
- **Context:** Legacy biometric systems assume that verifying caller identity (speaker match) proves voice authenticity. In voice cloning attacks, spoofed audio matches the victim's voice profile.
- **Decision:** Biometric speaker similarity is strictly decoupled from authenticity. Speaker verification is designated **NON-AUTHORITATIVE**. If spoof indicators are detected alongside a high speaker match ($\ge 0.68$), the system triggers **Safety Rule 2** and forces risk level to **`CRITICAL`** ($\ge 81\%$).
- **Evidence:** [`backend/app/services/veylix_risk_engine.py`](../backend/app/services/veylix_risk_engine.py), [`tests/test_sprint2_security_hardening.py`](../tests/test_sprint2_security_hardening.py).
- **Impact:** Eliminates the catastrophic blind spot where biometric verification clears voice clones.
- **Reversibility:** Irreversible core security invariant.

---

### ADR-003: Gate 2A Physical Boundary Closure & Pre-Acquisition Lockdown
- **Date:** 2026-09-23
- **Owner:** Research Governance Auditor & Project Owner
- **Status:** **ACTIVE**
- **Context:** Prior to downloading external ML weights and audio datasets, supply-chain vulnerabilities, licensing conflicts, and ethical consent requirements must be completely audited.
- **Decision:** Enforce **Gate 2A = CLOSED**. `MODEL_ARTIFACT_ACQUISITION = ZERO`, `DATASET_ARTIFACT_ACQUISITION = ZERO`, `CHECKPOINT_ACQUISITION = ZERO`, `SYNTHETIC_AUDIO_GENERATION = ZERO`. Only source code repositories and public metadata may be audited (`REMOTE_DOCUMENTATION_LOOKUPS = YES`).
- **Evidence:** Historical Gate 2A governance records (`GATE_2A_READINESS_MATRIX.json`, `P0E1_SPECIFICATION_CLOSURE_REPORT.md` — internal audit archive, excluded from public release candidate).
- **Impact:** Zero untracked weights or contaminated datasets can enter the local repository.
- **Reversibility:** Reversible only via explicit, signed Gate 2A opening authorization.

---

### ADR-004: Disqualification of DEV_CALIBRATION due to 72.73% Speaker Leakage
- **Date:** 2026-09-24
- **Owner:** ML Reproducibility & Data Governance Auditor
- **Status:** **ACTIVE**
- **Context:** An audit of `research/data/calibration/manifest.csv` revealed that `DEV_CALIBRATION` (2,411 samples) shares 56 out of 77 speakers (72.73%) with the locked `FINAL_TEST` partition (2,050 samples).
- **Decision:** **Disqualify and block `DEV_CALIBRATION` from parametric calibration fitting.** Initiate workstream **P0-CAL** to rebuild an untainted, strictly speaker-disjoint calibration population.
- **Evidence:** Historical validation and reconciliation records (`B4_VALIDATION_THREAT_GAP_AUDIT.md`, `PRE_SOURCE_OF_TRUTH_METRIC_RECONCILIATION.md` — internal audit archive, excluded from public release candidate).
- **Impact:** Prevents statistical contamination and overfitted calibration parameters.
- **Reversibility:** Irreversible; `DEV_CALIBRATION` cannot be reused for calibration fitting.

---

### ADR-005: Permanent Descheduling of Indic Parler-TTS from Calibration Scope
- **Date:** 2026-09-27
- **Owner:** Licensing & Research Governance Auditor
- **Status:** **ACTIVE**
- **Context:** `ai4bharat/indic-parler-tts` weights are Apache-2.0, but were trained on GLOBE dataset components carrying ambiguous non-commercial restrictions (`CC V1`, HF Discussion #31).
- **Decision:** Permanently deschedule Indic Parler-TTS from the calibration pipeline under research-only Option B scope.
- **Evidence:** Historical scope decision records (`VEYLIX_PARLER_SCOPE_DECISION.md`, `VEYLIX_ACQUISITION_SCOPE_DECISION.md` — internal audit archive, excluded from public release candidate).
- **Impact:** Eliminates legal risk and cleans up candidate portfolio dependencies.
- **Reversibility:** Reversible only if upstream AI4Bharat maintainers formally clarify commercial training rights.

---

### ADR-006: EnCodec-24k Source-of-Truth Reclassification (License Unresolved)
- **Date:** 2026-09-29
- **Owner:** Supply-Chain & Research Auditor
- **Status:** **ACTIVE**
- **Context:** Previous records definitively asserted EnCodec-24k was licensed `CC-BY-NC-4.0`. An empirical audit showed the upstream GitHub repository is MIT, while the Hugging Face model card exposes no artifact license (`NOT_DECLARED`). Secondary sources assert CC-BY-NC-4.0.
- **Decision:** Reclassify EnCodec-24k: `code_license = MIT`, `model_artifact_license = UNRESOLVED`. Strictly prohibit standard calibration fitting. Retain strictly for acoustic robustness research conditional upon legal resolution.
- **Evidence:** Source-truth correction record (`P0E1R2_SOURCE_TRUTH_CORRECTION_REPORT.md`, internal archive) and [`research/data/external/acquisition_manifest.csv`](../research/data/external/acquisition_manifest.csv) row 15.
- **Impact:** Eliminates guessing and enforces truth-in-licensing invariants.
- **Reversibility:** Reversible upon authoritative artifact license declaration by Meta AI.

---

### ADR-007: Stripping Public WebSocket Clients of Security Decision Authority
- **Date:** 2026-09-28
- **Owner:** Principal Application Security Engineer
- **Status:** **ACTIVE (Extended by ADR-009)**
- **Context:** Untrusted streaming clients could append `?context_risk=0.0` to WebSocket connection URLs, attempting to suppress server-side impersonation alarms.
- **Decision:** Classify all client-supplied WebSocket context risk parameters as `UNTRUSTED_CLIENT` and force their effective security value to `0.0`. (Amended in Sprint 1 / `ADR-009`: authoritative context risk on `/analyze` requires an explicit `X-Internal-Context-Key` matching `VEYLIX_INTERNAL_CONTEXT_KEY`, rather than ordinary `VEYLIX_API_KEY` or dev-mode auth bypass.)
- **Evidence:** [`backend/app/main.py`](../backend/app/main.py), [`tests/test_sprint2_security_hardening.py`](../tests/test_sprint2_security_hardening.py), [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py).
- **Impact:** Hardens the system against client-side parameter tampering.
- **Reversibility:** Irreversible security boundary.

---

### ADR-008: Adoption of Vibe-Coding Living Source-of-Truth Documentation Model
- **Date:** 2026-09-30
- **Owner:** Repository Architect & AI Systems Lead
- **Status:** **ACTIVE**
- **Context:** Rapid autonomous agent development caused context fragmentation, terminology drifting (`VoxShield` vs `VEYLIX`), and metric inconsistencies.
- **Decision:** Adopt the standard living documentation model (`PRD.md`, `AGENTS.md`, `ARCHITECTURE.md`, `DESIGN_SYSTEM.md`, and 6 deep research documents in `docs/`). Mandate that every coding agent read these documents before altering code.
- **Evidence:** Metric reconciliation record (`PRE_SOURCE_OF_TRUTH_METRIC_RECONCILIATION.md`, internal audit archive) and [`tests/governance/`](../tests/governance/).
- **Impact:** Eliminates agent hallucinations, freezes critical scientific invariants, and provides durable context for future development sprints.
- **Reversibility:** Reversible by project consensus.

---

### ADR-009: Fail-Closed Internal Context Credential, Off-Loop REST Concurrency & WS Hardening
- **Date:** 2026-12-03
- **Owner:** Application Security & Backend Engineering
- **Status:** **ACTIVE**
- **Context:** Security audit identified fail-open internal trust defaults (`is_internal_trusted=True`, dev-mode & general `VEYLIX_API_KEY` REST trust), synchronous REST inference bypassing `asyncio.Semaphore(4)`, unvalidated `NaN`/`Inf` inputs, and uncapped WebSocket sessions / missing WS `Origin` validation.
- **Decision:**
  1. Require a distinct configured `VEYLIX_INTERNAL_CONTEXT_KEY` (`X-Internal-Context-Key`) for authoritative REST context; flip `VeylixRiskEngine.analyze()`, `AnalysisService`, `StreamingService.create_session()`, and `StreamSession` defaults to fail-closed (`is_internal_trusted=False`).
  2. Throttle `POST /analyze` via the shared `get_inference_semaphore()` and execute blocking decode/inference via `asyncio.to_thread`.
  3. Enforce finite `[0.0, 1.0]` `context_risk` checks (`422` REST / `1008` WS), reject `NaN`/`Inf` PCM chunks (`INVALID_AUDIO_CHUNK`), cap concurrent WS sessions (`VEYLIX_MAX_ACTIVE_WS_SESSIONS`, `1013`), and validate WS `Origin` headers directly in `verify_ws_origin()`.
- **Evidence:** [`backend/app/main.py`](../backend/app/main.py), [`backend/app/config.py`](../backend/app/config.py), [`tests/test_security_remediation_sprint1.py`](../tests/test_security_remediation_sprint1.py).
- **Impact:** Enforces fail-closed trust boundaries and prevents REST/WS concurrency and validation bypasses without altering `AASIST` production authority, calibration partitions, or detection thresholds.
- **Reversibility:** Security boundaries preserved unless explicitly superseded by owner review.
