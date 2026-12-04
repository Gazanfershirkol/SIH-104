# VEYLIX RESEARCH REPORT: CALIBRATION DATASET READINESS AUDIT

**Phase**: Phase 1 — Calibration Dataset Engineering  
**Date**: September 23, 2026  
**Auditor**: Senior AI/ML & Cybersecurity Research Architecture Team  
**Scope**: Independent Development/Calibration Dataset Pipeline for RawGAT-ST Threshold Calibration  
**Classification**: Research Data Integrity & Security Architecture Gate  

---

## 1. Executive Summary & Verdict

### Final Readiness Decision:
# ❌ CALIBRATION NOT READY (NO)

While the engineering pipeline has successfully established an independent, non-overlapping candidate dataset (`DEV_CALIBRATION`, 2,411 samples) with **0 exact SHA-256 collisions** and **0 audio path collisions** against the locked 2,050 evaluation pool (`FINAL_TEST`), the candidate dataset **CANNOT** be authorized for production threshold selection. 

Critical scientific and forensic impediments remain:
1. **Speaker Disjointness Failed**: 100% of the candidate audio comes from speaker populations (LibriSpeech and Kathbath) that were already sampled in the locked evaluation pool. Overlapping speaker identity between development and evaluation violates basic ML validation rigor.
2. **Severe Codec Confounding**: In `DEV_CALIBRATION`, genuine speech is split between uncompressed WAV and M4A, while spoof speech is 100% uncompressed WAV. Calibrating an operating threshold ($\tau$) on this distribution risks tuning the detector to container/codec artifacts rather than synthetic acoustic cues.
3. **Absence of Modern Zero-Shot Voice Clones**: Modern target threat vectors (ElevenLabs v2/v3, F5-TTS, StyleTTS2, CosyVoice, ChatTTS) are 100% absent from local storage.
4. **Indic Spoof Asymmetry**: Genuine Indic audio covers 12 languages, but Indic spoof audio is completely missing for 8 of those 12 languages.

Under strict Veylix security governance, **no production threshold is calibrated or selected in this phase**. The research EER point ($\tau \approx 6.1036$) remains an exploratory research artifact only.

---

## 2. Dataset Pipeline & Partition Inventory

The canonical manifest (`research/data/calibration/manifest.csv`) establishes the 18-column canonical schema and partitions the audio into strict roles:

```
Total Records in Canonical Manifest: 4,461 rows
├── FINAL_TEST (Locked Phase 2B Evaluation Pool): 2,050 rows
└── DEV_CALIBRATION (Held-Out Candidate Pool):     2,411 rows
```

### Table 1: Partition Breakdown & Balance Summary

| Metric | `FINAL_TEST` (Locked Pool) | `DEV_CALIBRATION` (Candidate Pool) | Total / Overlap Status |
| :--- | :--- | :--- | :--- |
| **Total Audio Samples** | 2,050 | 2,411 | 4,461 |
| **Genuine Samples** | 1,610 (78.5%) | 1,211 (50.2%) | 2,821 |
| **Spoof Samples** | 440 (21.5%) | 1,200 (49.8%) | 1,640 |
| **Class Ratio (Gen:Spf)** | ~3.66 : 1 | ~1.01 : 1 (Balanced) | — |
| **Exact SHA-256 Collisions** | Baseline Reference | **0 (Zero Collision)** | Clean |
| **Exact Path Collisions** | Baseline Reference | **0 (Zero Collision)** | Clean |
| **Audio Format / Codec** | m4a: 1492, wav: 505, mp3: 50, flac: 3 | wav: 1811, m4a: 600 | Codec Asymmetry |
| **Languages** | 12 Indic + English + Unlabeled | English (1810), 12 Indic (50 ea), Kannada (1) | Indic Spoof Gap |
| **Attack Families** | neural vocoder (221), synthetic (186), clone (5), spoof (27), xtts (1) | neural vocoder (1,200) | Attack Type Gap |

---

## 3. Answers to Mandatory Scientific Audit Questions

### Q1: How many independent genuine samples exist?
- In `DEV_CALIBRATION`: **1,211 independent genuine audio recordings** (distinct utterances with unique SHA-256 digests and unique audio paths).
- Composition:
  - 600 ground-truth studio genuine files from LibriSeVoc (`LibriSeVoc_gt`).
  - 300 crowdsourced clean Indic genuine files across 12 languages from Kathbath (`Kathbath_clean`).
  - 300 crowdsourced noisy Indic genuine files across 12 languages from Kathbath (`Kathbath_noisy`).
  - 10 studio genuine recordings from `Realhuman_voices_50` (`real_041.wav` to `real_050.wav`).
  - 1 voice command genuine recording in Kannada.

### Q2: How many independent spoof samples exist?
- In `DEV_CALIBRATION`: **1,200 independent spoof audio recordings** (distinct utterances with unique SHA-256 digests and unique audio paths).
- Composition:
  - 200 DiffWave neural vocoder spoofs (disjoint utterances from the 221 in the locked pool).
  - 200 MelGAN neural vocoder spoofs.
  - 200 Parallel WaveGAN neural vocoder spoofs.
  - 200 WaveGrad neural vocoder spoofs.
  - 200 WaveNet neural vocoder spoofs.
  - 200 WaveRNN neural vocoder spoofs.

### Q3: Are speakers disjoint?
**STATUS: FAILED / NO.**
- **Forensic Evidence**:
  - In `LibriSeVoc`: All 221 speaker IDs in the candidate pool match the 221 speakers sampled in `FINAL_TEST` (where 1 sample per speaker was included in `diffwave_selected`).
  - In `Kathbath`: All 230 speaker IDs in clean Kathbath and 229 speaker IDs in noisy Kathbath match the speakers sampled in `FINAL_TEST`.
  - While every utterance in `DEV_CALIBRATION` is a distinct recording/sentence, the physical vocal tracts and speaker identities **overlap** with `FINAL_TEST`. Tuning a threshold on speakers present in the final evaluation set creates identity-level target leakage.

### Q4: Are generators disjoint?
**STATUS: PARTIALLY DISJOINT.**
- **Overlapping Generators**:
  - `diffwave`: Present in both `FINAL_TEST` (221 samples) and `DEV_CALIBRATION` (200 samples).
- **Novel / Disjoint Generators in Development**:
  - `melgan`: 200 samples (unseen in `FINAL_TEST`).
  - `parallel_wave_gan`: 200 samples (unseen in `FINAL_TEST`).
  - `wavegrad`: 200 samples (unseen in `FINAL_TEST`).
  - `wavenet`: 200 samples (unseen in `FINAL_TEST`).
  - `wavernn`: 200 samples (unseen in `FINAL_TEST`).
- **Deficit**: All novel generators are acoustic neural vocoders. Zero modern zero-shot voice cloning architectures (e.g., ElevenLabs, F5-TTS, StyleTTS2) exist in the candidate pool.

### Q5: Are codecs balanced?
**STATUS: NO (UNBALANCED).**
- **In `DEV_CALIBRATION`**:
  - Genuine: 611 WAV files, 600 M4A files.
  - Spoof: **1,200 WAV files (100% WAV)**, 0 M4A files.
- **Scientific Hazard**:
  - Because all 1,200 spoof samples are uncompressed WAV (24 kHz) and 50% of genuine samples are M4A (16 kHz AAC), threshold calibration risks learning lossy AAC compression artifacts instead of synthetic vocal features.
  - Real-time telephony codecs (Opus, AMR-WB, G.711) are 100% absent.

### Q6: Which Indic languages are represented?
- **Genuine Representation**: 12 Indic languages are represented with exactly 50 samples each (25 clean, 25 noisy):
  1. Bengali
  2. Gujarati
  3. Hindi
  4. Kannada (+1 command sample = 51)
  5. Malayalam
  6. Marathi
  7. Odia
  8. Punjabi
  9. Sanskrit
  10. Tamil
  11. Telugu
  12. Urdu
- **Spoof Representation**:
  - In `DEV_CALIBRATION`: 0 Indic spoof samples exist (all 1,200 candidate spoofs are English LibriSeVoc vocoder speech).
  - In `FINAL_TEST`: Spoofs only exist for Hindi (20), Kannada (15), Tamil (13), and Telugu (12).
  - 8 Indic languages (Bengali, Gujarati, Malayalam, Marathi, Odia, Punjabi, Sanskrit, Urdu) have **zero spoof representations across the entire repository**.

### Q7: Which modern generators are represented?
- **Represented**: Autoregressive and diffusion neural vocoders (DiffWave, MelGAN, Parallel WaveGAN, WaveGrad, WaveNet, WaveRNN).
- **Missing**: Modern transformer-based, diffusion-transformer, and zero-shot voice cloning architectures:
  - ElevenLabs v2 / Multilingual v2 / v3
  - F5-TTS / E2-TTS
  - CosyVoice / CosyVoice-2
  - ChatTTS
  - StyleTTS2
  - VoiceCraft
  - OpenVoice v1/v2

### Q8: Which attack families are represented?
- `DEV_CALIBRATION`: 100% `neural_vocoder` (1,200 samples).
- `FINAL_TEST`: `neural_vocoder` (221), `synthetic` (186), `identity_clone` (5), `vc_xtts` (1), `spoof` (27).
- Missing in Calibration: Targeted identity cloning, cross-lingual voice conversion (VC), replay attacks, and codec-transcoded cloned attacks.

### Q9: What leakage checks were performed?
1. **Exact Cryptographic SHA-256 Collision Check**:
   - Compared all 2,411 `DEV_CALIBRATION` hashes against all 2,050 `FINAL_TEST` hashes.
   - Result: **0 collisions**.
2. **Canonical Audio Path Collision Check**:
   - Compared normalized absolute paths across all partitions.
   - Result: **0 collisions**.
3. **Transcoded Raw Twin Exclusion**:
   - Audited `external/audio_voices/AI_voices_hindi` and `multilingual_100_long_voices_AI` (200 MP3 files).
   - Identified that these 200 files were the raw input files from which `audio/evaluation_v2/synthetic` was generated (which were already ingested into `FINAL_TEST`).
   - Action: **Strictly excluded** all 200 files from `DEV_CALIBRATION` to eliminate utterance/recording twin leakage.
4. **Speaker Identifier Cross-Reference**:
   - Audited speaker IDs across Kathbath and LibriSeVoc.
   - Detected and recorded the speaker overlap between development candidates and final test files.

### Q10: What data still needs to be acquired?
To enable valid production threshold calibration, Veylix must acquire:
1. **External Speaker-Disjoint Benchmark**: ASVspoof 5 development split or an independent Indic dataset partition with strictly unobserved speaker IDs.
2. **Modern Clone Attacks**: 500+ samples from ElevenLabs, F5-TTS, StyleTTS2, and CosyVoice across genuine target speaker prompts.
3. **Multilingual Spoofs**: AI-synthesized speech in Bengali, Marathi, Tamil, Telugu, and Kannada using native phonetic models.
4. **RTC Telephony Transcodes**: Paired genuine and spoof audio processed through Opus (16-32 kbps), AMR-WB, and packet-loss channels to prevent codec-biased threshold selection.

### Q11: Is the dataset sufficient for threshold calibration?
**VERDICT: NO (CALIBRATION NOT READY).**
- **Evidence**:
  - Calibrating an operational operating point ($\tau$) requires optimizing false alarms against detection rates on an independent set that mirrors operational conditions.
  - The current candidate development pool exhibits speaker identity overlap with `FINAL_TEST`, extreme codec skew (WAV-only spoofs vs M4A genuine), zero Indic spoof representation, and total absence of zero-shot clone models.
  - Selecting a threshold under these conditions would calibrate container artifacts and vocoder signatures rather than cloned voice impersonation attacks.

---

## 4. Governance & Technical Integrity Confirmation

- **Production Code Status**: `backend/app/` is **100% UNTOUCHED**.
- **Production Detector**: **AASIST remains the sole authoritative production detector**.
- **Production Decision & Risk Policy**: **UNCHANGED**; multi-signal risk fusion remains active on AASIST margin and speaker verification.
- **RawGAT-ST Runtime Status**: **Isolated BaseDetector shadow integration only**; 0% influence on live `/analyze` or WebSocket traffic.
- **Threshold Policy**: $\tau \approx 6.1036$ remains strictly a research reference point; no production threshold has been chosen or hard-coded.
- **Blockchain Code**: None added.
- **Git State**: No commits created; no changes pushed.
