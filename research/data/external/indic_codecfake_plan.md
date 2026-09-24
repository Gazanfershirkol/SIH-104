# Indic-CodecFake (ICF) External Evaluation Plan (research-only)

Scope: establish an Indic genuine-vs-neural-audio-codec (NAC) spoof evidence track for the
locked Indic detector WITHOUT importing the third-party ICF spoofs directly (source-overlap
risk with the Kathbath/IndicSUPERB genuine corpus) and WITHOUT adopting SATYAM (production
constraints). Phase 1C = research design + provenance constraints, no audio materialization.

## 1. What ICF is (verified facts)
- Reference: ACL 2026 Findings, 2026.findings-acl.2159 (Indic-CodecFake + SATYAM paper).
- Real speech corpus = IndicSUPERB (i.e., Kathbath, S3PRL-cloned, 12 Indic languages) — the SAME
  source as Veylix `multilingual_real_600` and `Kathbath_clean_*`/`Kathbath_noisy_*` rows.
- Spoof-side generation: input speech re-synthesized through multiple Neural Audio Codecs (NACs):
  DAC, Encodec, SoundStream, SpeechTokenizer, FunCodec, AudioDec, SNAC, MIMI (≈8 families / 14
  configs). These are the "codec-synthesized speech" fakes.
- Protocols: seen (test-known) = codec NACs present in training (e.g., DAC/Encodec/SoundStream/
  SpeechTokenizer); unseen (test-unknown) = held-out NACs (e.g., FunCodec/AudioDec/MIMI).
- Claim: English-centric SOTA countermeasures generalize poorly to Indic NAC speech.

## 2. Overlap / contamination risk (the critical decision)
- Veylix FINAL_TEST genuine = Kathbath partitions (m4a-native; 1,492 samples) PLUS reviewers'
  multilingual_real_600 (600) and nes2net_large_real_908 (892).
- ICF fakes are NAC re-synthesized utterances derived from IndicSUPERB splits. If ICF's generating
  partitions overlap the Kathbath utterances used as FINAL_TEST genuine, importing ICF fakes could
  (a) leak genuine identities as untrusted audio, and (b) create a trivially-leaked positive class
  (utterance-level twin to FINAL_TEST genuine), zeroing any "generalization" evidence.
- Therefore: raw ICF sample import is REJECTED without a per-utterance disjointness audit against
  FINAL_TEST (sha256 of source audio would not help directly, since NAC output differs; the
  disjointness test is at SOURCE-utterance level: are the Kathbath splits ICF consumed the same
  utterance IDs as our FINAL_TEST genuine?).

## 3. Adopted Veylix route: self-generated NAC spoof track
- Generate our OWN NAC re-synthesized fakes (DAC-32k / Encodec-32k, and optionally
  SpeechTokenizer/SoundStream) from the DEV_CALIBRATION Indic Kathbath rows (unused / excluded
  from FINAL_TEST by path collision) using community codec checkpoints (MIT/Apache-compatible
  where applicable).
- Rationale: exact source-utterance control; zero FINAL_TEST risk; same NAC families as ICF.
- Output: `rtc/nac/` style cohort: parent_sample_id (DEV row), transformation=
  nac_resynth:{dac|encodec|...}, codec=..., bitrate=..., seed=..., seed_label preservation.
- Scoring: run `rawgat_st_adapter` on the NAC fakes vs their genuine parents across the 12 Indic
  languages. Success metric: genuine-vs-NAC-spoof score separation per language (mirrors the
  tamil/hindi penal-ear curve we already see for REAL m4a).
- Roadmap note: this step must also NOT import SATYAM (hyperbolic alm; Whisper semantic +
  TRILLsson prosodic; Bhattacharya distroal) anywhere — constraints forbid a second model and its
  license path is unverified.

## 4. Classification & status
- ICF dataset: REJECTED for direct import (source-overlap proof required first, indefinite).
- ICF literature: REFERENCE ONLY (NAC family taxonomy, seen/unseen protocol design).
- Own NAC generation track: NEXT VALIDATION SOURCE (gated; requires GPU/environment approval —
  E:\VoxShieldResearch NVIDIA env noted in Phase 2B).
- Gap addressed: G6 (0/12 Indic languages have spoofs in DEV) + G5 partial (modern synthesis) for
  the Indic dimension. Remaining gap after: full channel turbulence (RTC), spontaneous domains
  (FSW), and eval-side English modern attacks (ASVspoof5) are all separate dimensions.

## 5. Explicit non-actions
- No ICF/SATYAM dumps; no IndicSUPERB utterance IDs re-scored from FINAL_TEST genuine partitions;
  no auto-download of codec checkpoints (gated next phase). No production-model changes.