# ASVspoof5 External Evaluation Plan (research-only)

Scope: decide how ASVspoof5 can serve Veylix without contaminating the frozen
FINAL_TEST (2,050) pool and without auto-downloading ~142 GB. Phase 1C deliverables only
(protocol-level metadata + documented recommendation). No audio download executed in this phase.

## 1. Verified facts (Zenodo record 14498691 README, Phase 1C)
- Hosting: Zenodo; 142.3 GB uncompressed total. License: ODC-By (Open Data Commons Attribution).
  Data-access set = complete (no gating), but "DO NOT download huge datasets automatically" applies.
- Size/composition:
  - train: 182,357 utterances (FLAC).
  - dev: 142,134 utterances total = 140,950 track-1 utterances (dev TSV; 31,334 bona fide,
    109,616 spoof) + 1,184 track-2 enrollment utterances.
  - eval: 681,872 = 680,774 track-1 + 1,098 track-2.
- Dev speakers: 785 total (392 female / 393 male); 398 target; 387 non-target.
- Attack protocol (disjoint by split):
  - train: A01–A08 (legacy).
  - dev: A09–A16 (zero-shot / few-shot TTS & voice conversion) — the "modern attack" set.
  - eval: A17–A32 with texture-balanced splits; extra constant-Q sets: SWB (spontaneous),
    STD (read), SBD (singing/whispering/emotion) — codec conditions applied (AAC/Opus/MP3-class
    encoders among the k04 codec set).
- TSV schema (TSCV format): SPEAKER_ID | FLAC_FILE_NAME | SPEAKER_GENDER | CODEC | CODEC_Q |
  CODEC_SEED | ATTACK_TAG | ATTACK_LABEL | KEY.
- Source: English, from the MLS (LibriVox) partition of LibriSpeech-adjacent read audiobooks.
  English-only. Lossy codec conditions are applied to the evaluation sets; eval is out-of-domain
  for languages and segments.

## 2. Overlap analysis vs Veylix pools
- FINAL_TEST genuine (1,610) is 100% Indic (12 languages + 118 unlabeled) — zero utterance access
  to MLS English. No direct contamination path. ASVspoof5 dev CANNOT bleed into FINAL_TEST.
- DEV_CALIBRATION English (1,810: LibriSeVoc_gt 600 + vocoded 1,200 + Realhuman_voices 10) derives
  from LibriSpeech/LibriVox-domain source. ASVspoof5 = MLS (also LibriVox-sourced). Speaker sets
  differ by construction (MLS vs LibriSpeech readers), but both trace to LibriVox — treat as
  "shared-domain but distinct-population", never as the same speaker identity. LibriSeVoc_gt
  speakers already appear in DEV_CALIBRATION and partially in FINAL_TEST (G3 FAIL: 56/77 overlap),
  so ASVspoof5 dev is NOT a substitute for fixing G3.

## 3. Veylix gaps ASVspoof5 could address
- G5 (missing modern TTS/VC attacks): dev A09–A16 = zero/few-shot TTS+VC, wider and more modern
  than FINAL_TEST (only diffwave/xtts/identity-clone tails). This is the strongest fit.
- Codec-condition taxonomy: eval codec set (AAC/Opus/MP3-class, bitrate codes CODEC_Q) matches the
  Veylix RTC codec matrix (aac_m4a / opus / mp3) → grounded reference for Step 4 stress harness.
- TSCV metadata schema: direct model for RTC-stress manifest columns (parent_sample_id,
  transformation, codec, bitrate, packet_loss, jitter, noise_snr, reverb, seed).

## 4. What ASVspoof5 CANNOT be used for
- Final threshold calibration of the Indic production task. Language/domain skew (English read,
  MLS speakers, single genre) would produce a threshold miscalibrated for 12-language Indic
  m4a-native real calls. RawGAT τ=6.1036 is research-config only; any production threshold
  decision stays in Phase 3B+ with Indic-calibrated data.
- Speaker-disjoint "clean" calibration cohort for the Indic task: Ind vs MLS speakers are
  disjoint by dataset construction but still not Indic speakers.
- Any claim of "RTC robustness" — no ASVspoof5 channel-perturbed Indic audio exists.

## 5. Recommendation (Phase 1C outcome)
CLASSIFICATION: PARTIALLY IMPLEMENTED → NEXT VALIDATION SOURCE (external generalization probe).
- Use now: protocol TSV metadata (dev/eval) ~20.7 MB as taxonomy schema + codec-condition mapping.
  Fetching the TSV is gated/manual, small, license-clean (ODC-By) — acceptable if a human approves
  download; NOT auto-downloaded this phase.
- Use in a later phase (gated, manual approval, human-supervised):
  1. Dev track-1 sampled subset (speaker-disjoint English) as an EXTERNAL generalization probe for
     RawGAT-ST diagnostic scores (research-only); compare against FINAL_TEST stat distributions.
  2. Eval codec-condition splits as reference for RTC harness parameters.
- Use in threat-matrix only for: A09–A16 attack taxonomy; SWB/STD/SBD segment taxonomy.

## 6. Explicit non-actions (constraints honored)
- No full audio download of train/dev/eval (~142 GB) in Phase 1C.
- No injection of ASVspoof5 audio into FINAL_TEST or DEV_CALIBRATION.
- No production threshold from ASVspoof5.