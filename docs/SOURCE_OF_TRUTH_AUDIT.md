# VEYLIX SOURCE-OF-TRUTH AUDIT

- **Document Identifier:** `docs/SOURCE_OF_TRUTH_AUDIT.md`
- **Audit Phase:** Phase 0E Pre-Acquisition Specification Closure / Reality Audit
- **Date of Record:** 2026-09-30
- **Auditor Roles:** Senior Software Architect, Anti-Spoofing Researcher, Cybersecurity/Supply-Chain Engineer, Research Governance Auditor, Red-Team Reviewer
- **Authoritative Status:** Final Baseline Reality Audit

---

## 1. Repository Identity

- **Workspace Profile:** Repository root (clean release candidate)
- **Head Commit Base:** `406c9e2cdd18c1e274e87675daefabf2563b9342` (`feat: complete Phase 3C temporal engine, detector abstraction, and Phase 4 research/statistical audit pipeline`) + release hardening
- **Runtime Environment:** Python `>=3.11,<3.13` (`3.11.9` verified), Node.js 20+ / Vite React frontend (`frontend/`)
- **Hardware Profile:** CUDA-capable GPU workstation (CPU fallback supported where configured).

---

## 2. Current Project Structure

The codebase is organized into four primary release quadrants (internal `audit/` records excluded from public release):

```text
./
├── backend/                        # Production API and ML Services
│   ├── app/                        # FastAPI Web Layer
│   │   ├── config.py               # Dual-naming configuration loader (VEYLIX / VOXSHIELD)
│   │   ├── main.py                 # FastAPI application, REST & WebSocket routes
│   │   ├── schemas/analysis.py     # Pydantic data contracts (TemporalDetail, ContextEvidence)
│   │   └── services/               # Core services (aasist_detector, veylix_risk_engine, streaming_service, etc.)
│   └── uploads/                    # Transient workspace for uploaded audio (unlinked post-analysis)
├── frontend/                       # React 19 + Vite Security Dashboard
│   ├── public/audio-processor.js   # Web Audio API PCM streaming worklet
│   └── src/                        # Dashboard components, timeline, hooks (useVeylixStream)
├── research/                       # Research Data, Partitions, and Environments
│   ├── data/calibration/           # Authoritative manifest.csv (FINAL_TEST & DEV_CALIBRATION)
│   ├── data/external/              # acquisition_manifest.csv (18 candidate records)
│   └── data/external/subsets/      # Three 400-sample benchmark subsets (asvspoof5, in_the_wild, lrlspoof)
├── tests/                          # Automated Verification Test Suites
│   ├── governance/                 # 38 automated governance & invariant checks
│   ├── test_backend_analyze.py     # REST API endpoint tests
│   ├── test_runtime_pipeline_*.py  # Streaming & temporal hardening
│   └── test_sprint2_security_*.py  # Security authority boundary tests
└── docs/                           # Living Source-of-Truth Foundation Documents
```

---

## 3. Product Reality

- **Brand & Naming Transition:** The project originated under the working title **VoxShield** and has transitioned to **VEYLIX**. The codebase cleanly implements this via dual-naming compatibility shims (`VEYLIX_*` environment variables with fallback to `VOXSHIELD_*`; `voxshield_engine.py` forwarding to `veylix_risk_engine.py`).
- **Real Capability:** VEYLIX is an active, functional prototype offering real-time streaming audio impersonation detection, multi-signal risk fusion, rolling temporal stability analysis, and step-up operator challenge workflows.
- **Operating Boundary:** VEYLIX provides decision support and risk scoring (`CONTINUE`, `VERIFY`, `WARN / PAUSE`, `ESCALATE`). It does not autonomously terminate carrier phone trunks or manipulate telecom switches.

---

## 4. Architecture Reality

The active architecture adheres to strict role segregation:
1. **AASIST = Production-Authoritative Core:** Generates the authoritative anti-spoof risk score ($0\text{--}100$).
2. **RawGAT-ST = Research Shadow:** Evaluates audio in parallel for scientific benchmarking; explicitly blocked from altering production decisions.
3. **Speaker Verification = Contextual Auxiliary:** Resemblyzer d-vector similarity provides identity context only. If spoofing is detected, a high speaker similarity triggers **Safety Rule 2: Voice Clone Detected** and forces risk to `CRITICAL` ($\ge 81\%$).
4. **Nes2Net = Research Canary Sidecar:** Experimental two-model arbitration canary; feature-flagged and disabled by default (`VEYLIX_TWO_MODEL_POLICY=false`).
5. **Blockchain Anchor = Planned Concept:** No smart contracts, Web3 providers, or distributed ledgers exist in active code.

---

## 5. Production Components

- [`backend/app/main.py`](../backend/app/main.py): FastAPI application running `/analyze` and `/ws/stream`.
- [`backend/app/config.py`](../backend/app/config.py): Environment configuration and security limits.
- [`backend/app/services/veylix_risk_engine.py`](../backend/app/services/veylix_risk_engine.py): Multi-signal deterministic risk policy engine.
- [`backend/app/services/streaming_service.py`](../backend/app/services/streaming_service.py): Session buffer manager, chunk accumulator, and VAD gating.
- [`backend/app/services/analysis_service.py`](../backend/app/services/analysis_service.py): Offline file analysis coordinator.
- [`backend/app/services/aasist_detector.py`](../backend/app/services/aasist_detector.py): Production AASIST ONNX detector service.
- [`frontend/src/App.tsx`](../frontend/src/App.tsx) & components: Real-time security UI dashboard.

---

## 6. Research Components

- [`backend/app/services/rawgat_detector.py`](../backend/app/services/rawgat_detector.py): Research shadow detector.
- [`backend/app/services/nes2net_client.py`](../backend/app/services/nes2net_client.py): Subprocess JSON-lines sidecar client.
- [`backend/app/services/arbitration_policy.py`](../backend/app/services/arbitration_policy.py): Prototype two-model arbitration logic.
- [`tests/governance/`](../tests/governance/): 38 modernized automated governance tests (`test_final_test_immutable.py`, `test_role_lock.py`, `test_calibration_eligibility.py`, `test_source_of_truth_invariants.py`). (Historical predecessor audit tests are excluded from the public release candidate.)

---

## 7. Security Reality

- **Authentication & Authority:** REST and WebSocket API key verification active. Sprint 2 hardening enforces that public WebSocket clients cannot assert context threat priors (`UNTRUSTED_CLIENT`, forced to $0.0$).
- **Resource Constraints:** 25MB file upload limit, 120s audio duration ceiling, 640KB WebSocket binary frame cap, 30s idle timeout, and 4-worker inference concurrency semaphore actively verified by unit tests.
- **Container Isolation:** UID 10001, `--network=none`, read-only root filesystems, and GPU supervisory ceilings are fully specified, but physical kernel daemon enforcement remains `SPECIFICATION_PASS / RUNTIME_UNVERIFIED`.

---

## 8. Data Governance Reality

- **`FINAL_TEST`:** Resides in [`research/data/calibration/manifest.csv`](../research/data/calibration/manifest.csv) (`split == 'FINAL_TEST'`). Contains exactly **2,050 samples** (1,610 genuine, 440 spoof, 458 distinct speakers). `FINAL_TEST` = HASH-VERIFIED & IMMUTABILITY-TEST PROTECTED by 4 regression tests (manifest full SHA-256, sample count/distribution, partition CSV hash, and sample hash concatenation digest). Threshold fitting is strictly forbidden. Forensic audit (Phase 10.25/10.26) reveals internal partition realities: contains **50 synthetic MP3/WAV transcoded twin pairs** (100 samples), **40 genuine Realhuman duplicate pairs** (80 samples), **218 spoof samples with unknown generators** (`unlabeled_generator`), and **558 samples with unannotated speaker metadata** (440 spoof, 118 genuine). Furthermore, 118 genuine human speech recordings were legacy-grouped under an attack label (`nes2net_large_attack_677`). The partition remains frozen, immutable, and preserved without modification.
- **`DEV_CALIBRATION`:** Resides in [`research/data/calibration/manifest.csv`](../research/data/calibration/manifest.csv) (`split == 'DEV_CALIBRATION'`). Contains **2,411 samples** (1,211 genuine, 1,200 spoof, 77 distinct speakers). Subject to multi-layered, fatal data leakage into `FINAL_TEST`: 56 of 77 speaker IDs overlap (72.73% Kathbath speaker leakage); 5 LibriSpeech DiffWave generated files match exact syntheses in `FINAL_TEST` (resampled 24 kHz vs 16 kHz); 12 LibriSpeech prompt stems cross splits (including 7 conditioning references present as genuine speech in DEV and spoofs in TEST); 10 Realhuman genuine recordings share exact audio lineage with `FINAL_TEST`; and all 221 LibriSpeech DiffWave speakers overlap. Status: **`BLOCKED_CONTAMINATED` — DEFINITIVELY DISQUALIFIED** (strictly disqualified and blocked from parametric calibration fitting or threshold selection; manifest remains unchanged during R3.x).
- **External Subsets:** Three 400-sample sets in `research/data/external/subsets/` (`asvspoof5_a09_a16_400`, `in_the_wild_400`, `lrlspoof_400`). None of these are `FINAL_TEST`.
- **Acquisition Boundary:** Gate 2A is strictly **CLOSED**. Physical acquisition is zero.
- **Multilingual Manifest Reality in `FINAL_TEST`:** Contains 1,573 language-labelled samples and 477 unlabelled samples (118 genuine, 359 spoof). Genuine speech comprises 1,492 Indic samples across 12 languages (Kathbath). Spoof speech comprises 60 Indic samples across 4 languages (Hindi: 20, Kannada: 15, Tamil: 13, Telugu: 12), 21 English, and 359 unlabelled. The remaining 8 target Indic languages contain zero spoof samples in `FINAL_TEST`. Full 12-language spoof robustness is NOT established.

---

## 9. Model & Artifact Reality

- **D2-A Portfolio:** 10 candidate models audited across 11 mandatory provenance fields.
- **EnCodec-24k:** Upstream code is MIT; Hugging Face artifact license is undeclared (`NOT_DECLARED`). License status is **`UNRESOLVED`**. Standard calibration is strictly prohibited; restricted to robustness research.
- **IndicF5:** Gated model requiring contact agreement; internal Veylix ethical reviews formally decoupled from upstream legal covenants.
- **Vāgdhenu:** PyTorch `.pt` pickle requires explicit 9-point exception. Static spec: PASS; runtime `weights_only=True` load: `NOT_YET_VERIFIED`.
- **Commit Resolution Invariant:** Pinned 40-character hex commits resolve in canonical repositories and verified entrypoint files exist.

---

## 10. Evaluation Reality

- **AASIST Measured Baseline:** $\text{EER} = 46.65\%$, $\text{ROC-AUC} = 0.5566$, $\text{minDCF} = 0.0098$ on uncalibrated 2,050 `FINAL_TEST`.
- **RawGAT-ST Measured Baseline:** $\text{EER} = 38.20\%$, $\text{ROC-AUC} = 0.6420$, $\text{minDCF} = 0.0084$ on uncalibrated 2,050 `FINAL_TEST`.
- **Literature Gap:** English-trained ASVspoof models collapse when evaluating uncalibrated, multi-lingual compressed speech. Literature claims ($\text{EER} < 1\%$) are not VEYLIX capabilities.

---

## 11. Documentation Contradictions & Audit Findings

| Contradiction ID | Document / Pitch Claim | Actual Codebase Reality | Severity | Evidence Reference | Authoritative Correction |
| :---: | :--- | :--- | :---: | :--- | :--- |
| **CON-01** | `DEV_CALIBRATION` is ready for calibration fitting. | `DEV_CALIBRATION` has 72.73% speaker leakage into `FINAL_TEST` and is strictly disqualified. | **P0** | `research/data/calibration/manifest.csv`, `B4_VALIDATION_THREAT_GAP_AUDIT.md` | Formalized `DEV_CALIBRATION = BLOCKED_CONTAMINATED and UNCHANGED DURING R3.x` in all docs. |
| **CON-02** | `FINAL_TEST` manifest is `research/data/final_test_manifest.csv`. | `final_test_manifest.csv` does not exist. Canonical manifest is `research/data/calibration/manifest.csv`. | **P1** | `tests/governance/test_final_test_immutable.py` line 42 | Updated canonical manifest path in all source-of-truth docs. |
| **CON-03** | `FINAL_TEST` contains 400 samples. | `FINAL_TEST` contains 2,050 samples. 400 refers to external benchmark subsets. | **P1** | `research/data/calibration/manifest.csv`, test assertions | Fixed sample count to 2,050 across PRD, Evaluation, and Data Governance. |
| **CON-04** | EnCodec-24k license is definitively `CC-BY-NC-4.0`. | Code is MIT; model card license is undeclared. Artifact license is `UNRESOLVED`. | **P1** | `research/data/external/acquisition_manifest.csv` row 15 | Reclassified as `UNRESOLVED`; calibration strictly barred. |
| **CON-05** | VEYLIX includes live blockchain voice defense. | Zero Web3 or blockchain code exists. It is purely a future conceptual hook. | **P1** | Full repository search for web3/solidity/crypto libraries | Clarified as `PLANNED / NON-CRITICAL CONCEPT`. |
| **CON-06** | System is named VoxShield throughout. | System transitioned to VEYLIX with backwards-compatibility shims. | **P2** | `backend/app/config.py`, `backend/app/main.py` | Documented VEYLIX primary branding with legacy shims. |
| **CON-07** | Untracked test count is "39 tests". | Untracked test count is 54 tests across 5 untracked files (omitted 15 tests in `test_p0e1r`). | **P2** | Pytest collection breakdown | Corrected untracked test item count to 54. |
| **CON-08** | Container isolation is actively enforced at runtime. | Specification passes schema checks; physical daemon enforcement is unverified. | **P2** | Docker daemon inspection | Labeled `SPECIFICATION_PASS / RUNTIME_UNVERIFIED`. |
| **CON-09** | System exposes an active `POST /enroll` endpoint. | `POST /enroll` is an architecture specification concept; route is not in `main.py`. | **P3** | `backend/app/main.py` route definitions | Marked `PLANNED` in PRD and Architecture documents. |
| **CON-10** | Contradictory claims: "FINAL_TEST has zero Indic spoof samples" vs "12 Indic languages fully validated". | Physical manifest contains exactly 60 Indic spoof samples across 4 languages (Hindi: 20, Kannada: 15, Tamil: 13, Telugu: 12); 8 target Indic languages contain zero spoof samples. Both polar claims are incorrect. | **P1** | `research/data/calibration/manifest.csv` (`split == 'FINAL_TEST'`), row counts | Authoritative reconciliation in `docs/DATA_GOVERNANCE.md`: document exact manifest distribution and separate Language Target Scope, Language Data Presence, and Language Spoof Validation. |
| **CON-11** | Governance tests are assumed to be enforced by CI workflows. | Previously, governance tests (38 tests in `tests/governance/`) ran locally only while CI (`.github/workflows/ci.yml`) disabled `backend-tests` (`if: false`). In Phase 10.7, a dedicated `governance-tests` job was provisioned in `.github/workflows/ci.yml` executing `python -m pytest tests/governance/ -q` on Python 3.11 with pinned `pytest==9.1.1`. The governance gate is now CI-enforced. The broader 399-test backend suite remains local-only pending self-hosted GPU runner provisioning. | **P1** | `.github/workflows/ci.yml` (`governance-tests` job) | Closed CI enforcement gap for governance invariants with minimal hermetic job in GitHub Actions. |
| **CON-12** | Early audit assertion: "Zero utterance leakage between DEV_CALIBRATION and FINAL_TEST (0 SHA collisions, 0 path collisions)." | Refuted by acoustic transcode and source manifest forensics: 5 DiffWave spoof utterances and 10 Realhuman genuine recordings are physically shared across splits in resampled/transcoded formats; 12 LibriSpeech prompt stems cross splits. SHA-256 checks failed to detect resampled duplicates. | **P0** | `research/data/calibration/manifest.csv`, `audio/evaluation_v2/source_manifest.csv` | Documented acoustic and lineage leakage in `docs/DATA_GOVERNANCE.md` and `docs/SOURCE_OF_TRUTH_AUDIT.md`; confirmed definitive disqualification of `DEV_CALIBRATION`. |
| **CON-13** | Assumption that all 2,050 samples in `FINAL_TEST` are unique, independent acoustic events. | `FINAL_TEST` contains 50 synthetic MP3/WAV transcoded twin pairs (100 samples) and 40 genuine Realhuman duplicate pairs (80 samples) admitted during benchmark staging. | **P1** | `research/data/calibration/manifest.csv` rows 1531–1630, 1631–1670, 1752–1791 | Documented intra-partition duplicate redundancy; population remains frozen and immutable per benchmark invariants. |
| **CON-14** | Assumption that all 558 samples under `nes2net_large_attack_677` are attack samples. | 118 of 558 samples are genuine human speech recordings (studio speech and microphone audio). `nes2net_large_attack_677` was an internal test staging file, not an attack corpus. | **P1** | `research/data/calibration/manifest.csv`, `tests/results/nes2net_large_attack_manifest.csv` | Clarified container heterogeneity and corrected documentation to reflect 118 genuine samples. |
| **CON-15** | Speculative attribution of 218 unlabeled spoofs to commercial APIs (ElevenLabs, Bark, PlayHT, EdgeTTS). | No generation run logs, API configs, or synthesis prompts exist on disk. Imputing specific TTS engines without primary logs is scientifically unproven. | **P1** | `research/data/calibration/manifest.csv`, `audio/evaluation_v2/source_manifest.csv` | Enforced evidence discipline: 218 generators must remain `UNKNOWN`; 558 speaker records must remain `unannotated`. |

---

## 12. Missing Information

1. **AI4Bharat Kathbath Maintainer Clarification:** Upstream resolution of `CC-BY-4.0` vs `CC0 1.0` discrepancy remains unprovided.
2. **Project Owner Sanskrit Sourcing Decision:** Formal selection of genuine human Sanskrit sourcing path (Path A, B, or C) is pending.
3. **Physical Daemon Execution Logs:** Local Windows development environment lacks an active Linux container runtime daemon with GPU passthrough to execute runtime isolation verification tests.

---

## 13. False or Overstated Claims Identified & Refuted

- **False Claim:** *"VEYLIX prevents voice deepfakes autonomously at the telecom switch."*  
  **Refutation:** VEYLIX is a software risk layer that emits advisory canonical actions (`WARN / PAUSE`, `ESCALATE`) for operators; it does not control carrier switches.
- **False Claim:** *"RawGAT-ST has replaced AASIST as the production model."*  
  **Refutation:** AASIST remains the sole production-authoritative detector. RawGAT-ST is strictly a research shadow.
- **False Claim:** *"VEYLIX achieves <1% EER in real-world Indic calls."*  
  **Refutation:** Literature results on ASVspoof English benchmarks cannot be cited as VEYLIX performance. Local uncalibrated baseline on multi-lingual compressed speech is $\text{EER} = 46.65\%$.
- **False Claim:** *"DEV_CALIBRATION and FINAL_TEST have zero utterance overlap."*  
  **Refutation:** Byte SHA-256 and file path checks failed to detect resampled audio: 5 DiffWave spoof utterances (24 kHz float vs 16 kHz PCM) and 10 Realhuman genuine recordings are physically shared across splits, and 12 LibriSpeech prompt stems cross the split boundary.
- **False Claim:** *"All 2,050 samples in FINAL_TEST represent independent acoustic events."*  
  **Refutation:** `FINAL_TEST` contains 50 synthetic MP3/WAV twin pairs (100 samples) and 40 genuine Realhuman duplicate pairs (80 samples) admitted during Phase 1/2B staging.
- **False Claim:** *"The 218 unlabeled spoofs in FINAL_TEST are known commercial TTS models (ElevenLabs, EdgeTTS, Bark)."*  
  **Refutation:** No primary creation logs exist. Primary source manifests record `generator = UNKNOWN`. Speculative attribution without primary logs is scientifically impermissible.

---

## 14. Proposed Corrections

1. Permanently standardize all repository documentation on the reconciled figures: `FINAL_TEST = 2050`, `DEV_CALIBRATION = 2411 (BLOCKED)`, `GOVERNANCE_TEST_COUNT = 38` (in `tests/governance/`; historical predecessor suite = 42 in internal audit archive).
2. Ensure future agent prompts mandate reading the newly established Living Documents (`PRD.md`, `AGENTS.md`, `ARCHITECTURE.md`, `DESIGN_SYSTEM.md`, and `docs/`).
3. Explicitly maintain the 4-state disposition model (`PRODUCTION`, `RESEARCH_ONLY`, `SPECIFICATION_PASS / RUNTIME_UNVERIFIED`, `UNRESOLVED / BLOCKED`).

---

## 15. Proposed Code Changes (IMPORTANT: DO NOT IMPLEMENT IN THIS PASS)

The following non-urgent code improvements were identified during the audit but **MUST NOT BE IMPLEMENTED** until authorized in future engineering sprints:

1. **PROPOSED_CHANGE_01 (Deprecation Logging):**
   - *File:* `backend/app/config.py`
   - *Reason:* Issue a Python `warnings.warn` or logger warning when fallback `VOXSHIELD_*` environment variables are accessed instead of `VEYLIX_*`.
   - *Risk:* Low.
   - *Priority:* P3.
2. **PROPOSED_CHANGE_02 (Enrollment Route Stub):**
   - *File:* `backend/app/main.py`
   - *Reason:* Add a stubbed `POST /enroll` endpoint returning HTTP 501 Not Implemented to align route discovery with architectural specifications.
   - *Risk:* Low.
   - *Priority:* P3.
3. **PROPOSED_CHANGE_03 (Compatibility Shim Assertion Test):**
   - *File:* `tests/test_sprint2_security_hardening.py`
   - *Reason:* Add unit tests verifying that all legacy symbols in `backend/app/services/voxshield_engine.py` identically match `veylix_risk_engine.py`.
---

## R2.5 Documentation Hardening

This documentation hardening pass completes the factual rectification of all VEYLIX source-of-truth documents prior to any Phase 0E.1-R.3 readiness review:

### 1. Corrected Claims
- **`FINAL_TEST` Authoritative Definition:** Replaced any phrasing describing the 2,050-sample evaluation partition as merely an "exploratory pool" or "historical exploratory baseline". The authoritative definition is:
  - Manifest: [`research/data/calibration/manifest.csv`](../research/data/calibration/manifest.csv)
  - Split: `FINAL_TEST`
  - Samples: 2,050
  - Genuine: 1,610
  - Spoof: 440
  - Speakers: 458 distinct speakers
  - Status: `LOCKED_IMMUTABLE` (enforced by 4 cryptographic tests in `test_final_test_immutable.py`)
  - Threshold Fitting: `FORBIDDEN` (strict zero-leakage invariant)
  - Purpose: `FINAL BENCHMARK PERFORMANCE EVALUATION`
  - Standalone Subsets: The 400-sample datasets (`asvspoof5_a09_a16_400`, `in_the_wild_400`, `lrlspoof_400`) are external out-of-distribution benchmark slices and are never to be designated as `FINAL_TEST`.
- **Generator Independence Framework:** Replaced simplistic claims of "100% independence" with an 8-dimensional disjointness matrix (`architecture_disjoint`, `implementation_disjoint`, `training_corpus_disjoint`, `speaker_disjoint`, `vocoder_disjoint`, `dataset_disjoint`, `organization_disjoint`, `pipeline_disjoint`). Architecture disjointness alone does NOT imply total generator independence.
- **IndicF5 Gating & Loading:** Re-audited and confirmed as `GATED` with required contact-information agreement on Hugging Face; documented loading path uses `trust_remote_code=True`; explicit permission required for voice cloning; internal VEYLIX ethical review decoupled from upstream license.
- **VITS-Rasa-13 Licensing & Access:** Upstream custom code license is **not sufficiently proven** by primary-source evidence (`code_license = UNKNOWN`). Model artifact license is `CC-BY-4.0`. Access is controlled/gated (`gated = TRUE`). Remote code is `REQUIRED`. Both calibration lanes are strictly blocked: `CAL-FIT = BLOCKED until resolved`, `CAL-VERIFY = BLOCKED until resolved`. Not acquisition-ready from metadata alone.
- **Vāgdhenu Terminology & Serialization Separation:** Corpus terminology strictly corrected to **"single-speaker Sanskrit chant / pārāyaṇa corpus"** (classical Sanskrit chant, no Vedic svaras). Explicitly separated `STATIC_SERIALIZATION_POLICY_REVIEW = PASS` (meets 9 static criteria) from `CHECKPOINT_RUNTIME_LOAD_SAFETY = NOT_YET_VERIFIED` (actual runtime `weights_only=True` loading requires physical in-memory verification post-acquisition).
- **Source-of-Truth Self-Consistency Reconciled:**
  - `FINAL_TEST = 2050`
  - `DEV_CALIBRATION = 2411`
  - `DEV speaker overlap = 56 / 77 = 72.73%`
  - `RESEARCH_TESTS = 42`
  - `RUNTIME_SECURITY_TESTS = 19`
  - `ACTIVE_CORE_TESTS = 66`
  - `UNTRACKED_TEST_ITEMS = 54`
  - `REPOSITORY_WIDE_DISCOVERED_TESTS = 436`
- **Total Documentation Artifact Count Clarified:**
  - **11 Source-of-Truth Documents:** [`PRD.md`](../PRD.md), [`AGENTS.md`](../AGENTS.md), [`ARCHITECTURE.md`](../ARCHITECTURE.md), [`DESIGN_SYSTEM.md`](../DESIGN_SYSTEM.md), [`docs/RESEARCH.md`](RESEARCH.md), [`docs/SECURITY.md`](SECURITY.md), [`docs/DATA_GOVERNANCE.md`](DATA_GOVERNANCE.md), [`docs/MODEL_PROVENANCE.md`](MODEL_PROVENANCE.md), [`docs/EVALUATION.md`](EVALUATION.md), [`docs/DECISIONS.md`](DECISIONS.md), and `SOURCE_EVIDENCE_REGISTER.md` (internal audit archive, excluded from public release candidate).
  - **+ 1 Source-of-Truth Audit:** [`docs/SOURCE_OF_TRUTH_AUDIT.md`](SOURCE_OF_TRUTH_AUDIT.md).
  - **= 12 Total Documentation Artifacts.** (Historical internal audit artifacts are omitted from the public release candidate.)
- **Mandatory Governance Verification Disclaimer:**
  > "42/42 research governance tests passing validates the governance/specification test suite only. It does not constitute runtime, legal, artifact-integrity, or scientific-model validation."

### 2. Primary Sources Checked
- `ai4bharat/IndicF5`: Hugging Face model card, gating agreement terms, `modeling_indicf5.py`, commit `ba85abedf18dc479a447eaa0eccbd76ab78a47d5`.
- `ai4bharat/vits_rasa_13`: Hugging Face card, `models.py`, `commons.py`, commit `6b32149b109dc0bfca3c6e949ffb675d0458fae8`.
- `ai4bharat/vits-hi-itts-base`: Hugging Face repository, empty 0-byte README, `cardData`, commit `6b95b8d2b7811efea62bdfdc51e33c7d6c66cf17`.
- `prathoshap/vagdhenu`: Hugging Face card, GitHub repo, IndicF5 and BigVGAN-v2 dependencies, `.pt` serialization, commit `0b8b7474c1899471b3d2b6a3ee919ab6c9373ebc`.
- `bodhan-ai/indic-speak`: Hugging Face card, Indic Open Model License v1.0, GATED (contact-information agreement), Llama-3.2, SNAC, Vocos, commit `d4821a8a25c14cf226677f2d43a6d70a31ebfe49`.
- `facebook/encodec_24khz`: Hugging Face model card (`NOT_DECLARED`), GitHub `facebookresearch/encodec` (MIT), commit `f167384931a7428f747805125301824efaa2f10b`.
- `NVIDIA/BigVGAN`: Upstream GitHub repository LICENSE (MIT), commit `161d9a24440ef4dd0d15e4f9b8c6a0ff2efc674e`.
- `Kathbath`: Hugging Face dataset card (CC-BY-4.0) vs GitHub IndicSUPERB (CC0 1.0) contradiction.
- `prathoshap/sushrota-sanskrit-asr-data` (Dataset) & `prathoshap/sushrota-sanskrit-asr` (ASR Model): Separated identities; dataset page declares CC-BY-4.0 (`dataset_license_status = DECLARED_CC-BY-4.0`); lacks verified speaker IDs (`speaker_metadata_status = UNVERIFIED_NO_SPEAKER_IDS`); unacquired under Gate 2A (`CALIBRATION_ADMISSION = BLOCKED_D6`); ASR model is out-of-scope non-generator.

### 3. Unresolved Claims
- `ai4bharat/vits_rasa_13`: Upstream custom code license is **`UNKNOWN`**. Gated status is **`TRUE`**. Remote code is **`REQUIRED`**. License obligations: CC-BY attribution requirement; ethical use policy: **`NOT_SEPARATELY_ESTABLISHED`**. Calibration lanes strictly blocked: **`CAL-FIT = BLOCKED`**, **`CAL-VERIFY = BLOCKED`**.
- `ai4bharat/vits-hi-itts-base`: License is **`UNRESOLVED`** (`UNRESOLVED_METADATA_MISSING`). Upstream README is completely empty (0 bytes). Stripped `CC-BY-4.0`. Strictly blocked from `CAL-FIT` and `CAL-VERIFY`. Cannot be counted as a legally cleared second Hindi generator.
- `prathoshap/vagdhenu`: Lineage status is **`VAGDHENU_DEPENDENCY_CHAIN = PARTIAL`**. Upstream GitHub `requirements.txt` explicitly pins IndicF5 at `13f7c4d627cc10111aea8fe9c0039462cacacdc7` (`git+https://github.com/ai4bharat/IndicF5.git@13f7c4d627cc10111aea8fe9c0039462cacacdc7`), recorded as `VAGDHENU_CURRENT_UPSTREAM_INDICF5_PIN = 13f7c4d627cc10111aea8fe9c0039462cacacdc7`. The HF model snapshot `0b8b7474c1899471b3d2b6a3ee919ab6c9373ebc` is a separate repository revision, recorded as `VAGDHENU_HF_SNAPSHOT_INDICF5_BUILD_PIN = UNRESOLVED` (no snapshot-to-source build linkage may be asserted without direct build evidence). Supporting dependency Vocos has `ROLE = SUPPORTING DEPENDENCY` and `RUNTIME_ROLE = REQUIRES CODE-LEVEL CONFIRMATION` (supports vocos-mel extraction; BigVGAN-v2 remains the mandatory production vocoder). PyPI dependencies: `transformers = 4.46.3`, `accelerate = 0.34.2`, `vocos = 0.1.0`, `x-transformers = 2.19.7`, `numpy = 1.26.4`, `librosa = 0.11.0`, while supporting packages `soundfile = UNPINNED`, `huggingface_hub = UNPINNED`, and `indic-transliteration = UNPINNED` are classified as `PACKAGE_DEPENDENCY` and do not require 40-character Git SHAs. `UPSTREAM_ACQUISITION_BEHAVIOR:` Vāgdhenu setup script downloads dependencies/weights. `VEYLIX_RUNTIME_POLICY:` Automated runtime downloads are PROHIBITED.
- `facebook/encodec_24khz`: Model artifact license is **`UNRESOLVED`** (`NOT_DECLARED`). Strictly barred from standard calibration.
- `mahwizzzz/kani-tts-400m-ur`: Unverified community training provenance. Status: **`UNRESOLVED`**.
- `D1-LIC (Kathbath Licensing / Rights Ambiguity)`: Conflicting licensing layers across primary and secondary sources (Apache-2.0 root vs MIT README claim vs CC0 1.0 packaging vs CC-BY-4.0 HF metadata vs CC BY-SA 4.0 secondary portal metadata [`SECONDARY / NON-AUTHORITATIVE`]); repository-level licensing scope ambiguity (`Apache-2.0` vs `MIT`); raw-text ownership limitation; rights scope is `UNRESOLVED_RIGHTS_SCOPE`. Blocker consequence is strictly narrowed to Kathbath CAL-FIT admission. Status: **`BLOCKED`**.
- `D1-SPK (Kathbath Speaker-Disjointness Requirement)`: `FINAL_TEST_KATHBATH_UNIQUE_SPEAKER_COUNT = 457` unique Kathbath speakers across 1,492 samples (canonical reconciliation from manifest: 230 clean + 229 noisy - 2 overlap [`844`, `845`] = 457 Kathbath unique speakers; plus 1 'unannotated' speaker ID across 558 `nes2net_large_attack_677` samples = 458 total distinct speakers in `FINAL_TEST`); SHA-256 hash of sorted Kathbath speaker ID set: `1709ae6e302ede9c1a0ecba486a28c6832c4a541f7f4e921e62fde70aff9c85f`. Separately, `D1_SPK_CANDIDATE_CALIBRATION_OVERLAP = NOT_YET_VERIFIED`. Calibration admission requires deterministic verification of the invariant $\text{candidate\_calibration\_speakers} \cap \text{FINAL\_TEST\_Kathbath\_speakers (457)} = \emptyset$. Speaker-disjointness is an independent partition constraint and must NOT be used as evidence of legal clearance. Status: **`NOT_YET_VERIFIED`**.
- `D6 (Sanskrit Genuine Sourcing)`: Primary schema audit reveals `prathoshap/sushrota-sanskrit-asr-data` has 4 fields (`[audio, text, duration, source]`); speaker-disjointness cannot be established from currently published metadata alone due to absent speaker IDs. The dataset is mixed-source and cannot be treated wholesale as bona-fide human speech for CAL-FIT because the published dataset contains a documented synthetic `tts_aug` subset. Published documentation does not establish that the consent scope specifically includes anti-spoofing / voice-biometric / fraud-risk evaluation. Sourcing structured into Path A (Kathbath Sanskrit post-D1), Path B1 (Vāksañcayaḥ — IIT Bombay, CC BY-NC 4.0; authoritative publication: `2021.findings-acl.447`, DOI: `10.18653/v1/2021.findings-acl.447`; `INTERNAL_CORPUS_SPEAKER_DISJOINTNESS = VERIFIED`, `CROSS_DATASET_FINAL_TEST_DISJOINTNESS = NOT_PROVEN`; cross-dataset collision assessment required without treating acoustic embeddings as ground truth; `RESEARCH_USE_SCOPE = candidate / requires rights audit`; `COMMERCIAL_USE_SCOPE = NOT CLEARED UNDER CC BY-NC 4.0 unless separately licensed`), and Path C (formal Sanskrit exclusion from CAL-FIT, with 11-language fallback calibration scope: Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu, Urdu, with Sanskrit excluded and Urdu unresolved / not yet cleared). Status: **`BLOCKED`**.
- `SC-1 (Hindi ITTS VITS Provenance)`: `ai4bharat/vits-hi-itts-base` repository has an empty README (0 bytes), no license file, and zero architecture metadata on Hugging Face. Secondary pre-acquisition open item. Status: **`UNRESOLVED`**.
- `SC-2 (Urdu Kani Provenance)`: `mahwizzzz/kani-tts-400m-ur` is an unverified community model lacking training corpus documentation and institutional maintenance. Secondary pre-acquisition open item. Status: **`UNRESOLVED`**.
- `SC-3 (Vāgdhenu Checkpoint Runtime-Load Safety)`: `prathoshap/vagdhenu` PyTorch `.pt` pickle checkpoint deserialization safety; static policy review PASS; physical runtime `weights_only=True` loading unverified. Secondary pre-acquisition open item. Status: **`UNRESOLVED`**.
- `AMB-06 (IndicF5 Gated Terms / Security Review)`: `ai4bharat/IndicF5` requires Hugging Face gated access terms agreement and organizational approval; documented execution requires `trust_remote_code=True` which mandates formal AST security review. Secondary pre-acquisition open item. Status: **`CONDITIONAL_PENDING_APPROVAL`**.
- `D7b (Indic Parler-TTS Output & Commercial Inference Scope)`: Model permanently descheduled from pipeline per `VEYLIX_PARLER_SCOPE_DECISION.md` (internal audit archive); preserved in namespace to prevent blocker collision (`AMB-05`). Status: **`INACTIVE (Scope-Inactive)`**.

### 4. Intentionally Preserved Historical Claims
- **Record HIST-01 (EnCodec License):**
  - *Historical artifact:* `EnCodec license is CC-BY-NC-4.0.`
  - *Current authoritative value:* `code_license = MIT`, `model_artifact_license = UNRESOLVED`.
  - *Reason:* Upstream GitHub repo is MIT; Hugging Face model card declares no license (`NOT_DECLARED`); secondary sources assert CC-BY-NC. VEYLIX preserves audit history and marks status `UNRESOLVED`.
- **Record HIST-02 (FINAL_TEST Sample Count):**
  - *Historical artifact:* `FINAL_TEST = 400 samples.`
  - *Current authoritative value:* `FINAL_TEST = 2,050 samples.`
  - *Reason:* 400 refers to external benchmark slices (`asvspoof5_a09_a16_400`, `in_the_wild_400`, `lrlspoof_400`). Authoritative locked evaluation partition in `research/data/calibration/manifest.csv` contains exactly 2,050 samples.
- **Record HIST-03 (DEV_CALIBRATION Usability):**
  - *Historical artifact:* `DEV_CALIBRATION is ready for threshold fitting.`
  - *Current authoritative value:* `DEV_CALIBRATION = BLOCKED_CONTAMINATED and UNCHANGED DURING R3.x` (2,411 samples).
  - *Reason:* Empirical audit revealed 56/77 (72.73%) speaker overlap with `FINAL_TEST`, causing severe data leakage and blocking it from calibration.
- **Record HIST-04 (Vagdhenu Serialization & Behavior):**
  - *Historical artifact:* `Vagdhenu serialization is verified weights_only compliant; runtime download prohibited.`
  - *Current authoritative value:* `STATIC_SERIALIZATION_POLICY_REVIEW = PASS`; `CHECKPOINT_RUNTIME_LOAD_SAFETY = NOT_YET_VERIFIED`. `UPSTREAM_ACQUISITION_BEHAVIOR:` Vāgdhenu setup script downloads dependencies/weights. `VEYLIX_RUNTIME_POLICY:` Automated runtime downloads are PROHIBITED.
  - *Reason:* Static exception criteria are met; physical in-memory verification requires post-acquisition execution under an opened Gate 2A. Upstream download scripts must be segregated from VEYLIX container execution policy.
- **Record HIST-05 (RawGAT-ST Production Authority):**
  - *Historical artifact:* `RawGAT-ST lower uncalibrated EER implies immediate production promotion.`
  - *Current authoritative value:* AASIST is the sole production-authoritative detector; RawGAT-ST is strictly a non-authoritative research shadow.
  - *Reason:* ADR-001 enforces production stability, deterministic latency, and uncalibrated evaluation rules.
- **Record HIST-06 (vits_rasa_13 Code License & Scope):**
  - *Historical artifact:* `vits_rasa_13 code_license = MIT; ethical_use_policy = Standard CC-BY attribution terms.`
  - *Current authoritative value:* `code_license = UNKNOWN`, `declared_model_license_metadata = CC-BY-4.0`, `artifact_specific_license_scope = NOT_SEPARATELY_ESTABLISHED`, `gated = TRUE`, `license_obligations = CC-BY attribution requirement`, `ethical_use_policy = NOT_SEPARATELY_ESTABLISHED`, `CAL-FIT = BLOCKED until resolved`, `CAL-VERIFY = BLOCKED until resolved`.
  - *Reason:* Primary upstream repository evidence does not specifically prove custom code licensing. Third-party forks, ONNX exporters, or wrappers cannot be accepted as evidence for upstream licensing. Model artifact license scope is not separately established. Attribution is a statutory copyright obligation under CC-BY, not a distinct ethical-use policy.
- **Record HIST-07 (Vāgdhenu Dependency Lineage & IndicF5 Pin):**
  - *Historical artifact:* `VAGDHENU_DEPENDENCY_CHAIN = COMPLETE; pins IndicF5 ba85abedf18dc479a447eaa0eccbd76ab78a47d5.`
  - *Current authoritative value:* `VAGDHENU_DEPENDENCY_CHAIN = PARTIAL`; `VAGDHENU_CURRENT_UPSTREAM_INDICF5_PIN = 13f7c4d627cc10111aea8fe9c0039462cacacdc7` (in upstream GitHub requirements.txt); `VAGDHENU_HF_SNAPSHOT_INDICF5_BUILD_PIN = UNRESOLVED`.
  - *Reason:* The `13f7c4d627cc10111aea8fe9c0039462cacacdc7` pin is proven from current GitHub Vāgdhenu `requirements.txt`. The Hugging Face model snapshot `0b8b7474c1899471b3d2b6a3ee919ab6c9373ebc` is a separate repository revision; exact snapshot-to-source build linkage cannot be claimed without evidence. Standalone VEYLIX candidate IndicF5 pin remains `ba85abedf18dc479a447eaa0eccbd76ab78a47d5`. PyPI dependencies: `librosa = 0.11.0`, while `soundfile = UNPINNED`, `huggingface_hub = UNPINNED`, and `indic-transliteration = UNPINNED` are classified under `PACKAGE_DEPENDENCY` and do not require 40-character Git SHAs.
- **Record HIST-08 (Revision Coverage Accounting):**
  - *Historical artifact:* `FULL_REVISION_SHA_COVERAGE = COMPLETE.`
  - *Current authoritative value:* `REVISION_SHA_COVERAGE_FOR_PINNABLE_ENTITIES = COMPLETE`, `UNPINNED_ENTITIES_REMAIN = 3`, `OVERALL_REVISION_COVERAGE = PARTIAL`.
  - *Reason:* All 11 pinnable entities have verified 40-character SHAs. However, 3 entities (`ai4bharat/Kathbath`, `prathoshap/sushrota-sanskrit-asr-data`, and `prathoshap/sushrota-sanskrit-asr`) remain unpinned pending canonical rights resolution and dataset lock.
- **Record HIST-09 (Acquisition Terminology Precision):**
  - *Historical artifact:* `Physical Downloads = ZERO.`
  - *Current authoritative value:* `MODEL_ARTIFACT_ACQUISITION = ZERO`, `DATASET_ARTIFACT_ACQUISITION = ZERO`, `CHECKPOINT_ACQUISITION = ZERO`, `SYNTHETIC_AUDIO_GENERATION = ZERO`, `REMOTE_DOCUMENTATION_LOOKUPS = YES`.
  - *Reason:* Separates binary acquisition of model weights, audio datasets, and checkpoints from network-based public documentation and repository inspection.
- **Record HIST-10 (Kathbath FINAL_TEST Speaker Count Reconciliation):**
  - *Historical artifact:* `CURRENT_REPORTED_KATHBATH_FINAL_TEST_OVERLAP = 229.`
  - *Current authoritative value:* `FINAL_TEST_KATHBATH_UNIQUE_SPEAKER_COUNT = 457` unique Kathbath speakers across 1,492 samples in `FINAL_TEST`. Separately, candidate calibration overlap is `D1_SPK_CANDIDATE_CALIBRATION_OVERLAP = NOT_YET_VERIFIED`.
  - *Reason & Extraction Methodology:* Earlier reports cited 229 from the noisy Kathbath slice in isolation or conflated 229/230 partition sizes. Canonical recomputation across `research/data/calibration/manifest.csv` via canonical metadata `speaker_group == 'kathbath_eval'` yields 1,492 samples (clean `noise_condition == 'clean'`: 759 samples, 230 speakers; noisy `noise_condition == 'noisy'`: 733 samples, 229 speakers; inter-condition overlap: 2 speakers `{'346', '532'}`; union: 457 unique Kathbath speakers, SHA-256 `1709ae6e302ede9c1a0ecba486a28c6832c4a541f7f4e921e62fde70aff9c85f`), with secondary path filter `audio_path.str.contains('kb_data|kathbath', case=False)` showing 100% concordance. Non-Kathbath `speaker_group == 'eval_mixed'` yields 558 samples and 1 unique ID (`'unannotated'`), completing the 458-speaker `FINAL_TEST` pool. Preserved as historical discrepancy record.

### 5. Remaining Blockers
- **Gate 2A:** Strictly **`CLOSED`**.
- **External Dataset Acquisition:** Strictly **`BLOCKED`** (D1 Kathbath licensing, D6 Sanskrit sourcing).
- **Candidate Generator Pre-Acquisition Packs:** Conditional pending Gate 2A authorization.
- **vits_rasa_13 Code Licensing:** Upstream code license unproven; calibration blocked.
- **Next Phase Transition:** **`READY_FOR_CONTROLLED_ACQUISITION = NO`** pending Project Owner review of this hardened source-of-truth baseline.

---

## 16. Authoritative Gate Status

$$\mathbf{GATE\ 2A = CLOSED}$$

- **MODEL_ARTIFACT_ACQUISITION:** ZERO
- **DATASET_ARTIFACT_ACQUISITION:** ZERO
- **CHECKPOINT_ACQUISITION:** ZERO
- **SYNTHETIC_AUDIO_GENERATION:** ZERO
- **DIRECT_ACQUISITION_SCAN:** ZERO NEW EXTERNAL ARTIFACTS
- **R3.6_ARTIFACT_SCAN_SCOPE:** PROJECT_DEFINED_PATHS
- **PACKAGE_INSTALLATION:** NO PACKAGE-INSTALL COMMAND EXECUTED DURING R3.6
- **REMOTE_DOCUMENTATION_LOOKUPS:** YES
- **Production Code Status:** No production-code modifications were made during R3.6; pre-existing working-tree changes were not altered (`R3.6_PRODUCTION_SCOPE_DIFF = EMPTY`; `BASELINE_ASSURANCE = LIMITED`).
- **Threshold Tuning / Calibration:** ZERO
- **Frozen Partitions (`FINAL_TEST`):** HASH-VERIFIED & IMMUTABILITY-TEST PROTECTED

---

## 17. Readiness for Next Phase

$$\mathbf{READY\_FOR\_CONTROLLED\_ACQUISITION = NO}$$

---

## 18. Exact Reason

Phase 0E.1-R3 primary-source adjudication establishes that:
1. **PRIMARY BLOCKERS:**
   - **`D1-LIC` (Kathbath Licensing / Rights Ambiguity):** Conflicting licensing layers across primary and secondary sources; repository-level licensing scope ambiguity; raw-text rights retained by original web authors; downstream rights scope is unresolved. Status: **`BLOCKED`**.
   - **`D1-SPK` (Kathbath Speaker-Disjointness Requirement):** Candidate calibration speakers cannot be admitted without deterministic proof of the invariant $\text{candidate\_calibration\_speakers} \cap \text{FINAL\_TEST\_Kathbath\_speakers (457)} = \emptyset$. Status: **`NOT_YET_VERIFIED`**.
   - **`D6` (Sanskrit Genuine Sourcing):** The candidate dataset `prathoshap/sushrota-sanskrit-asr-data` is mixed-source and contains a documented synthetic `tts_aug` subset, rendering it not admissible as a whole for CAL-FIT under current VEYLIX governance, and speaker-disjointness cannot be established from currently published metadata alone; sourcing path selection (Path A, Path B1 [Vāksañcayaḥ — IIT Bombay, 2021.findings-acl.447], Path C [11-language fallback calibration scope]) remains unexecuted. Status: **`BLOCKED`**.
2. **SECONDARY PRE-ACQUISITION OPEN ITEMS:**
   - **`SC-1` (Hindi ITTS VITS Provenance):** Unresolved provenance, 0-byte README, no license metadata. Status: **`UNRESOLVED`**.
   - **`SC-2` (Urdu Kani Provenance):** Unverified community model training provenance. Status: **`UNRESOLVED`**.
   - **`SC-3` (Vāgdhenu Checkpoint Runtime-Load Safety):** PyTorch `.pt` pickle deserialization safety; static policy review PASS; physical runtime `weights_only=True` loading unverified. Status: **`UNRESOLVED`**.
   - **`AMB-06` (IndicF5 Gated Terms / Security Review):** HF gated-access terms agreement and AST review for `trust_remote_code=True` pending sign-off. Status: **`CONDITIONAL_PENDING_APPROVAL`**.
   - **`D7b` (Indic Parler-TTS Output & Commercial Inference Scope):** Model permanently descheduled from pipeline per `VEYLIX_PARLER_SCOPE_DECISION.md` (internal audit archive); preserved in namespace to prevent collision (`AMB-05`). Status: **`INACTIVE (Scope-Inactive)`**.

Consequently, **Gate 2A remains strictly CLOSED** (`GATE_2A = CLOSED`), and controlled physical acquisition is not authorized (`READY_FOR_CONTROLLED_ACQUISITION = NO`).



