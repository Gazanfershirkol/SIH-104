# VEYLIX — Agent Constitution & Vibe-Coding Governance

- **Document Identifier:** `AGENTS.md`
- **Scope:** All Autonomous Agents, Pair Programmers, and AI Engineering Subagents
- **Date of Record:** 2026-09-30
- **Authority:** Absolute Behavioral Guardrail

---

## 1. Mandatory Pre-Execution Reading Order (11 Source-of-Truth Documents + 1 Audit = 12 Total Artifacts)

Before writing or modifying a single line of code, configuration, or documentation in this repository, **EVERY AI AGENT MUST READ** the authoritative project documentation artifacts in sequence:

1. [`PRD.md`](PRD.md) — What is VEYLIX, product boundaries, and current feature reality.
2. [`AGENTS.md`](AGENTS.md) — This document: behavioral constraints and absolute prohibitions.
3. [`ARCHITECTURE.md`](ARCHITECTURE.md) — How the system connects, detector roles, and pipeline flow.
4. [`DESIGN_SYSTEM.md`](DESIGN_SYSTEM.md) — UI design tokens, components, and risk-state semantics.
5. [`docs/RESEARCH.md`](docs/RESEARCH.md) — Research foundation, literature vs measured results.
6. [`docs/SECURITY.md`](docs/SECURITY.md) — Threat boundaries, egress rules, client authority limits.
7. [`docs/DATA_GOVERNANCE.md`](docs/DATA_GOVERNANCE.md) — Canonical datasets, frozen partitions (`FINAL_TEST`), blockers.
8. [`docs/MODEL_PROVENANCE.md`](docs/MODEL_PROVENANCE.md) — 11-field provenance, commit resolution, license decoupling.
9. [`docs/EVALUATION.md`](docs/EVALUATION.md) — Standardized metrics taxonomy, local baselines.
10. [`docs/DECISIONS.md`](docs/DECISIONS.md) — Architecture Decision Records (ADRs) and frozen decisions.
11. [`docs/SOURCE_OF_TRUTH_AUDIT.md`](docs/SOURCE_OF_TRUTH_AUDIT.md) — Master consistency audit, contradiction resolutions, and gate blockers. (Internal `audit/SOURCE_EVIDENCE_REGISTER.md` is excluded from the public release candidate.)

---

## 2. Hard Prohibitions (Absolute Guardrails)

The following actions are **STRICTLY PROHIBITED** unless accompanied by explicit, signed Project Owner authorization:

- **NO Model Downloads:** Never fetch checkpoints, weights, or tokenizers (`model_download = ZERO`).
- **NO External Dataset Downloads:** Never retrieve audio tarballs, manifests, or audio clips (`dataset_download = ZERO`).
- **NO Synthetic Audio Generation:** Never invoke vocoders, TTS engines, or neural codecs to synthesize speech (`audio_generation = ZERO`).
- **NO Gate 2A Opening:** Gate 2A must remain strictly **CLOSED**.
- **NO Production Detector Replacement:** AASIST is the sole production-authoritative detector. RawGAT-ST must NEVER be promoted to production without a formal multi-gate review.
- **NO Production Threshold / Policy Changes:** Never modify detection thresholds ($\tau$), fusion weights, or decision bins based on exploratory experiments.
- **NO Modification of Frozen Partitions:** [`research/data/calibration/manifest.csv`](research/data/calibration/manifest.csv) (`FINAL_TEST` partition: 2,050 samples, 1,610 genuine, 440 spoof, 458 speakers; purpose: final benchmark performance evaluation) is HASH-VERIFIED & IMMUTABILITY-TEST PROTECTED and immutable. External 400-sample subsets remain separate external benchmark slices and are never to be designated as `FINAL_TEST`.
- **NO Tampering with Historical Audit Evidence:** Never overwrite or forge historical source-of-truth or audit records (note: the internal `audit/` archive is excluded from the public release candidate).
- **NO Guessing or Conflating Facts:**
  - Unknown facts must remain `UNRESOLVED`.
  - Planned features must remain `PLANNED`.
  - Specification tests must remain `SPECIFICATION_PASS / RUNTIME_UNVERIFIED`.
  - Research components must remain `RESEARCH_ONLY`.

---

## 3. General Software Engineering Rules

- **Inspect Before Creating:** Always inspect existing implementations in `backend/app/services/`, `backend/app/`, and `frontend/src/` before creating new abstractions.
- **Preserve Architectural Parity:** Maintain backwards compatibility for legacy naming (e.g. `VOXSHIELD_*` shims forwarding to `VEYLIX_*`).
- **Minimal Dependencies:** Never introduce new third-party PyPI or npm packages without strict necessity and vulnerability verification.
- **Strict Typing:** All Python code must use strict type annotations (`typing`, Pydantic v2); all frontend code must use TypeScript.
- **Test-Driven Verification:** Any code edit must be accompanied by automated tests that execute cleanly via pytest.

---

## 4. Machine Learning & Research Rules

- **Role Segregation:** Production core and research shadow are fundamentally different roles.
  $$\text{AASIST} \equiv \text{Production Core} \quad \ne \quad \text{RawGAT-ST} \equiv \text{Research Shadow}$$
- **Scientific Humility & Truth Invariance:**
  $$\text{Literature Result} \ne \text{VEYLIX Result}$$
  $$\text{Local Exploratory Result} \ne \text{Production Performance Guarantee}$$
  $$\text{Unit Test PASS} \ne \text{Scientific Validation}$$
  $$\text{Specification PASS} \ne \text{Runtime Verification}$$
- **Disjointness Invariant:** Calibration populations (`CAL-FIT`) must be strictly speaker-disjoint and generator-disjoint from evaluation partitions (`FINAL_TEST`).
- **Speaker Verification Invariant:** Biometric speaker match provides identity context only. It is **never** proof that speech is authentic.
- **Governance Scope Invariant:** 42/42 research governance tests passing validates the governance/specification test suite only. It does not constitute runtime, legal, artifact-integrity, or scientific-model validation.

---

## 5. Cybersecurity & Supply-Chain Rules

- **Zero Secret Exposure:** Never hardcode API keys, tokens, passwords, or connection strings.
- **Never Disable Auth for Demos:** Never bypass API key verification, CORS restrictions, or rate limiters to make tests or demos pass.
- **Strict Client Authority Boundary:** Public clients (e.g. WebSocket streamers) have zero authority over security decisions. Client-supplied context parameters must be classified `UNTRUSTED_CLIENT` and stripped of authority.
- **Supply-Chain Integrity:**
  - Pinned Git commits must be 40-character hexadecimal strings resolving in canonical repositories.
  - Never substitute a tag or branch name (`main`, `HEAD`) for a pinned commit.
  - Never infer an artifact license from a source code repository license.
  - Hugging Face `trust_remote_code=True` represents code-execution risk and requires mandatory AST review.
- **Container Isolation:** All model execution specifications must mandate UID 10001, `--network=none`, read-only root filesystems, and supervisory VRAM limits.

---

## 6. Project Owner Approval Boundaries

The following operations require human Project Owner approval and must be escalated:
1. Opening Gate 2A for physical model/dataset acquisition.
2. Promoting RawGAT-ST or any second model to production-authoritative status.
3. Modifying detection thresholds ($\tau$) or risk arbitration weights.
4. Admitting external candidate datasets where licensing is ambiguous (e.g. Kathbath D1, Sanskrit D6).
5. Deploying live blockchain smart contracts or external ledger integrations.

---

*Any violation of this constitution compromises the integrity of VEYLIX and constitutes an immediate audit failure.*
