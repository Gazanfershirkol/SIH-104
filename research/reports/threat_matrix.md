# VEYLIX — Research-Only Threat Matrix & External-Sample Evaluation (Phase 1C, Step 5)

Scope: desk evaluation of SpoofCeleb and "Fake Speech Wild" (In-the-Wild) for small legal
samples; wherever importing is not justified, mark REFERENCE ONLY and fold the dataset's
robustness dimensions into the threat matrix. No downloads executed this phase.

## 1. Desk evaluation of the two external spoof resources

### SpoofCeleb
- Composition: large-scale deepfake set (23 TTS systems, 2.5M+ samples) over real-broadcast
  celebrities. Access: HF-gated; requires manual approval; hundreds of GB.
- Small/legal sample path: none automatic; gated approval + large transfer.
- Veylix relevance: broad modern TTS/VC taxonomy (matches ASVspoof5 A09–A16 direction) but
  English/Bollywood-adjacent, not Indic; Veylix does NO training, so 2.5M-sample scale is
  irrelevant to scoring.
- Verdict: REJECTED for auto-download. REFERENCE ONLY: contributes TTS/VC attack-family taxonomy.

### Fake Speech Wild (Fake Speech In-the-Wild, Fraunhofer AISEC)
- Composition: ~37.9 h (≈20.8 h bona-fide + 17.2 h spoof), 58 celebrity/politician speakers,
  ~31.8K clips (bona-fide ~19.9K / spoof ~11.8K). Urban spontaneous speech, unknown real-world
  codecs, short clips. Reference: arXiv 2203.16263; HF `mueller91/In-The-Wild`.
- License/access: public HF mirror; size several GB; research/non-commercial drill for raw
  service; mirror-specific terms must be re-drilled before use.
- Small/legal sample path: the full release is public (not gated), but multi-GB and not m4a/Indic.
  RawGAT-ST-class models are known to drop steeply out-of-domain on such data (reported
  In-the-Wild EER ≈ 39% for this model family) → high-value generalization stressor, low-value
  calibration.
- Verdict: REFERENCE ONLY for Phase 1C (download gated/manual next phase IF a sampled subset is
  approved). Domain-shift robustness dimensions folded into threat matrix row 5.

## 2. Threat matrix (robustness dimensions the Veylix detector must eventually survive)

| # | Dimension | Source grounding | Covered in FINAL_TEST? | Nearest in-pool evidence | Confidence |
|---|---|---|---|---|---|
| 1 | Modern zero/few-shot TTS & VC | ASVspoof5 dev A09–A16; eval A17–A32 | NO (tail: identity_clone n=5, xtts n=1) | RawGAT RET on 5 vc_xtts samples | LOW |
| 2 | Neural audio codec (NAC) resynthesis | Indic-CodecFake (DAC/Encodec/SpeechTokenizer/SoundStream/FunCodec/AudioDec/SNAC/MIMI) | NO | none yet (Step 3 route = self-generated NAC from DEV rows) | none yet |
| 3 | Legacy English vocoders | LibriSeVoc (wavenet, wavegrad, melgan, parallel_wave_gan, wavernn, diffwave) | YES | tts_diffwave FN 84/221 (weak tail) | MEDIUM |
| 4 | Identity-clone few-shot VC | SASV 2022 baselines | PARTIAL (n=5) | vc_xtts + identity_clone | LOW |
| 5 | Real-world spontaneous speech, short clips, unknown codecs | In-the-Wild / FSW 37.9 h, 58 spk | NO | none (out-of-domain family) | none yet |
| 6 | Channel-coder turbulence (AAC/m4a, Opus, MP3; bitrate; packet loss; jitter; noise; reverb; AGC; echo) | ASVspoof5 eval codec-condition matrix; RTCFake dims; Step 4 spec | PARTIAL (1,492 native m4a resistance is language-skewed — see Phase 2C errata) | real m4a vs wav: hindi −1.10 / kannada −2.31 / tamil +1.79 median shift | MEDIUM |
| 7 | Low-resource Indic language shift | Kathbath 12 languages; FINAL_TEST genuine 1,610 Indic | genuine YES / spoof NO (G6: 0/12) | Phase 2B per-language EER (tamil 10%) | MEDIUM |
| 8 | Recording conditions (clean/noisy, m4a-native vs re-encoded PCM) | Kathbath clean vs noisy; analysis-codec matrix | YES | codec_matrix / language_matrix reports | MEDIUM |
| 9 | Gender/speaker co-variation | ASVspoof5 392F/393M dev speakers; Veylix kathbath_contributor/eval groups | PARTIAL (contributor 600 + eval 1,492 groups) | speaker_overlap.csv | MEDIUM |

Confidence legend: none yet / LOW / MEDIUM / HIGH based on in-pool evidence volume vs the
dimension.

## 3. What the matrix says for engineering (Phase 3A/B boundaries)
- Only dimensions 3, 6(partial), 7(genuine), 8, 9 have in-pool evidence today.
- Dimensions 1, 2, 5, 6(stress) are explicitly UNVALIDATED — the detector has NO evidence of
  robustness there. Any product claim covering them is blocked until Step 3 (own-NAC),
  Step 4 (RTC stress), and a gated ASVspoof5/In-the-Wild probe produce scores.
- The gap matrix (phase1c_gap_matrix.md) maps each dimension to the resource that would
  close it.