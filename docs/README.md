# VEYLIX Documentation

VEYLIX is a real-time voice-integrity security layer. This directory (and the root directory) contains the authoritative documentation for the project.

## ACTIVE
*Required reading for active engineering and development.*
- **[`AGENTS.md`](../AGENTS.md):** Absolute behavioral guardrails and prohibitions for AI agents.
- **[`PRD.md`](../PRD.md):** Core product requirements and active scope.
- **[`ARCHITECTURE.md`](../ARCHITECTURE.md):** System architecture, data flow, and pipeline components.
- **[`DESIGN_SYSTEM.md`](../DESIGN_SYSTEM.md):** Frontend UX guidelines, tokens, and component behavior.

## RESEARCH
*Foundational context for why models and thresholds were chosen. Not for day-to-day implementation.*
- **[`RESEARCH.md`](RESEARCH.md):** Literature vs. measured results, model decisions, and acoustic context.

## SECURITY & GOVERNANCE
*Authoritative rules for data handling, licensing, and security boundaries.*
- **[`SECURITY.md`](SECURITY.md):** Threat boundaries, egress rules, client authority limits.
- **[`DATA_GOVERNANCE.md`](DATA_GOVERNANCE.md):** Canonical datasets, frozen partitions (`FINAL_TEST`), and blockers.
- **[`MODEL_PROVENANCE.md`](MODEL_PROVENANCE.md):** 11-field provenance, commit resolution, and license decoupling.

## EVALUATION
*Standardized methodology for validating the product.*
- **[`EVALUATION.md`](EVALUATION.md):** Standardized metrics taxonomy and local baseline expectations.

## HISTORICAL EVIDENCE (FROZEN)
*Immutable records of past architectural decisions and truth audits.*
- **[`DECISIONS.md`](DECISIONS.md):** Architecture Decision Records (ADRs).
- **[`SOURCE_OF_TRUTH_AUDIT.md`](SOURCE_OF_TRUTH_AUDIT.md):** Master consistency audit and contradiction resolutions. (Internal `audit/SOURCE_EVIDENCE_REGISTER.md` is excluded from the clean public release candidate.)
