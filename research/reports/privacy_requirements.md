# VEYLIX — Privacy Requirements (Phase 1C, Step 6, derived from SafeEar principle)

Source grounding: SafeEar (arXiv 2409.09272, ACM CCS 2024) demonstrates that spoof detection can
operate on the ACOUSTIC channel only (prosody, timbre, artifacts) by decoupling semantic vs
acoustic neural-codec tokens; its detector reaches EER down to 2.02% and pushes word-recognition
(WER) on its own audio about >93.93% — i.e., content is effectively unmworld-unusable by our
pipeline if we adopt the same decoupling discipline. Keyword discipline for Veylix: design so
that raw lexical content is never needed for scoring.

Status: REQUIREMENTS DOCUMENT (design contract). Not an implementation step; no new runtime
dependencies introduced.

## 1. Requirement set

| ID | Requirement | Rationale / trace | Status today |
|---|---|---|---|
| PR-1 | Raw audio captured/streamed is TRANSITORY: never written durably by a Veylix component; only in-memory feature windows flow to scoring | SafeEar acoustic-only decoupling; m4a-natural codec resistance must not come with retention | Backend currently not step-verified — needs audit in Phase 3A |
| PR-2 | Spoof-scoring consumes windowed, privacy-reduced features (window, energy shape, spectral/feature stats), NOT lexical transcriptions | SafeEar: content (WER) can be de-corrmed; scoring works on acoustic tokens | Research RawGAT uses feature windows only — aligned; production path unverified |
| PR-3 | Audit events are METADATA-ONLY: timestamp, device/session id hash, decision, latency, codec, bitrate, perturbation stats — never the audio bytes or a recoverable transcript | stop-audit-what-you-scored; raw audio must not persist to satisfy audit | needs Phase 3A design binding |
| PR-4 | No speech content (recognized words, embeddings that can invert to words) is written to any blockchain ledger; ledger rows hold only hashed metadata + decision + nonce | "no content on chain" constraint | blockchain scope deferred (no ledger code this phase) |
| PR-5 | All Indic recordings materialized for calibration/research keep m4a/per-record provenance (sha256, source_dataset, split) and are never re-shared without license drill | ODC-By / IndicSUPERB / Kathbath provenance rules | provenance_report.csv + manifest sha256 exist; licensing drill done Phase 2C (IndicSUPERB Apache-2.0 root LICENSE, README says MIT — errata) |
| PR-6 | Feature extractor for scoring is stateless and window-bound; no cross-call carve-out retains raw samples beyond the window | SafeEar transient principle; FINAL_TEST lock discipline | research adapter stateless; production statelessness unverified |

## 2. Mapping SafeEar evidence → Veylix boundaries
- SafeEar semantic/acoustic decoupling validates that a CALL-CONTENT-needing pipeline is NOT
  required for spoof detection → Veylix may REQUIRE RawGAT windows + derived features and
  explicitly FORBID speech-text dependence in Phase 3A interface spec.
- SafeEar EER ≈ 2.02% is on their task (not ours); do not import their numbers as Veylix
  performance claims. Only the PRINCIPLE (acoustic-only detection, content-unrecoverable) is
  imported here.

## 3. What this does NOT do
- No model import/copy of SafeEar artifact.
- No new dependency added to backend; requirements bind future Phase 3A interface review and
  Phase 5 launch gate.
- No change to threshold / data pool / detector config.