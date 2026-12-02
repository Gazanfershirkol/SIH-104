# VEYLIX — Phase 1B: Calibration Dataset Second-Pass Forensic Audit

**Phase**: Phase 1B — Second-Pass Dataset Audit
**Date**: September 23, 2026
**Scope**: Independent forensic re-verification of Phase 1 calibration dataset pipeline
**Methodology**: Strict audit; results computed directly from manifest.csv; no blind trust of Phase 1 report

---

## OVERALL DATASET STATUS: NOT READY

```
CURRENT PROJECT COMPLETION:       ~45%
DATASET ENGINEERING COMPLETION:   ~60%
CALIBRATION READINESS:            20%  (2/10 gates PASS, 3/10 PARTIAL, 5/10 FAIL)
```

---

## 10-Gate Calibration Readiness Table

| Gate | Name | Status | Evidence (truncated) | Required Action (truncated) |
|------|------|--------|---------------------|---------------------------|
| G1 | No Utterance Leakage | ✅ PASS | SHA-256 collisions=0, path collisions=0... | None... |
| G2 | Acceptable Provenance Integrity | ⚠️ PARTIAL | Provenance documented for all sources. Realhuman_voices_50 license is UNKNOWN.... | Verify or remove Realhuman_voices_50 and audio_voices_kannad... |
| G3 | Acceptable Speaker Independence | ❌ FAIL | Speaker overlap=56 of 77 DEV speakers. LibriSeVoc and Kathbath speakers present ... | Obtain speaker-disjoint calibration data. Minimum: ASVspoof ... |
| G4 | Useful Genuine/Spoof Balance | ⚠️ PARTIAL | DEV: genuine=1211, spoof=1200. FINAL_TEST: genuine=1610, spoof=440.... | None blocking. Document expected score distribution shift wh... |
| G5 | Representative Attack Families | ❌ FAIL | DEV contains only neural_vocoder attacks. Generator overlap with test: ['diffwav... | Generate or acquire 300+ spoof samples from open-weight TTS ... |
| G6 | Adequate Language Coverage | ❌ FAIL | DEV has Indic spoof in languages: NONE. 0 of 12 Indic languages have spoof in DE... | Synthesize Indic-language spoof samples using multilingual T... |
| G7 | Codec/Channel Suitability | ❌ FAIL | 1800 LibriSeVoc files are IEEE Float32 24kHz requiring soundfile decode + resamp... | Validate decode+resample pipeline for 24kHz IEEE float WAV. ... |
| G8 | Reproducible Manifest | ⚠️ PARTIAL | sorted() used for all file glob iteration. Build script self-checksum added. Lan... | Add determinism test. Consider locale-independent sort key (... |
| G9 | Independent Final Test Population | ✅ PASS | 0 SHA-256 collisions, 0 path collisions between DEV_CALIBRATION and FINAL_TEST.... | None at utterance level.... |
| G10 | Deployment Threat Model Represented | ❌ FAIL | No Opus/AMR/G.711 samples. No zero-shot clone attacks. No Indic-language spoofs.... | Add WebRTC simulation: transcode genuine/spoof through Opus ... |

---

## Task 1 — Forensic Verification of Phase 1 Statistics

All statistics below were **independently recomputed from manifest.csv** — not taken from the Phase 1 report.

| Metric | Phase 1 Reported | Independently Verified | Status |
|--------|-----------------|----------------------|--------|
| Total rows | 4,461 | **4,461** | ✅ Correct |
| FINAL_TEST rows | 2,050 | **2,050** | ✅ Correct |
| DEV_CALIBRATION rows | 2,411 | **2,411** | ✅ Correct |
| FINAL_TEST genuine | 1,610 | **1,610** | ✅ Correct |
| FINAL_TEST spoof | 440 | **440** | ✅ Correct |
| DEV genuine | 1,211 | **1,211** | ✅ Correct |
| DEV spoof | 1,200 | **1,200** | ✅ Correct |
| SHA-256 collisions | 0 | **0** | ✅ Correct |
| Path collisions | 0 | **0** | ✅ Correct |
| Speaker overlap | 56 | **56** | ✅ Correct |
| DEV speakers | 77 | **77** | ✅ Correct |
| TEST speakers | 457 | **457** | ✅ Correct |
| DEV-only speakers | Not reported | **21** | ℹ️ New finding |
| TEST-only speakers | Not reported | **401** | ℹ️ New finding |

---

## Task 2 — Codec Provenance Distinction

**Phase 1 Issue**: Single `codec` column was ambiguous — could not distinguish source format from inference format.

**Phase 1B Fix**: Schema extended to 20 columns. Added:
- `original_codec`: Format of the audio file as it exists on disk.
- `analysis_codec`: Normalized format for RawGAT-ST inference (always `wav_pcm_16k`).

**DEV_CALIBRATION original codec distribution:**
- `wav_ieee_float_24k` (LibriSeVoc spoof): 1,200 samples
- `wav_pcm_24k` (LibriSeVoc GT genuine): 600 samples
- `aac_m4a_16k` (Kathbath clean + noisy): 600 samples
- `wav_pcm_16k` (Realhuman + Kannada cmd): 11 samples

---

## Task 3 — Derivative / Lineage Duplicates

SHA equality alone is insufficient to guarantee independence.

**Known lineage relationships:**

1. **Transcoded MP3 Twins (200 files, EXCLUDED)**:
   - 200 raw MP3 files in the external audio source directory are the parent source files for the synthetic WAVs ingested into FINAL_TEST.
   - These were strictly excluded from DEV_CALIBRATION.
   - Exclusion method: canonical audio path collision check caught the transcoded WAV descendants.

2. **Speaker-level lineage (LibriSeVoc)**:
   - 56 speaker IDs shared between DEV_CALIBRATION and FINAL_TEST from LibriSeVoc.
   - Each speaker utters *different sentences* in DEV vs TEST, but the physical vocal tract (acoustic identity) is the same.
   - This is NOT file duplication. It IS an evaluation independence limitation.

3. **Speaker-level lineage (Kathbath)**:
   - Kathbath speakers are sampled in both splits.
   - Same physical speakers, different utterances.

**Finding**: No SHA-identical copies. Speaker-level demographic overlap exists and is now formally documented in `lineage_duplicate_report.csv`.

---

## Task 4 — Speaker Independence

| Metric | Count |
|--------|-------|
| DEV_CALIBRATION identified speakers | 77 |
| FINAL_TEST identified speakers | 457 |
| Speaker overlap | 56 |
| DEV-only speakers | 21 |
| TEST-only speakers | 401 |

**Scientific correctness note**: RawGAT-ST is a *frozen* pre-trained model — no training is performed here.
Speaker overlap is therefore **not training data leakage**. It is an **evaluation independence limitation**:
calibrating a detection threshold on speakers also present in the final test set produces overly optimistic
calibration that may not generalize to fully unseen speakers.

**Recommended remediation** (smallest valid fix): Obtain the ASVspoof 5 development partition, which
provides speaker-disjoint genuine speech from unseen contributors. Alternatively, partition LibriSpeech
speakers at the corpus level (e.g. by speaker ID range) to create a strictly disjoint calibration cohort.

---

## Task 5 — Generator Independence Matrix

| Generator | DEV | FINAL_TEST | Classification |
|-----------|-----|-----------|----------------|
| diffwave | 200 | 221 | SEEN_IN_BOTH |
| melgan | 200 | 0 | SEEN_IN_CALIBRATION |
| parallel_wave_gan | 200 | 0 | SEEN_IN_CALIBRATION |
| wavegrad | 200 | 0 | SEEN_IN_CALIBRATION |
| wavenet | 200 | 0 | SEEN_IN_CALIBRATION |
| wavernn | 200 | 0 | SEEN_IN_CALIBRATION |
| elevenlabs | 0 | 0* | NOT_PRESENT (in FINAL_TEST as unlabeled_generator) |
| bark | 0 | 0 | NOT_PRESENT |
| playht | 0 | 0 | NOT_PRESENT |
| edgetts | 0 | 0 | NOT_PRESENT |
| f5_tts | 0 | 0 | NOT_PRESENT |
| styletts2 | 0 | 0 | NOT_PRESENT |
| cosyvoice | 0 | 0 | NOT_PRESENT |
| xtts | 0 | 1 | SEEN_ONLY_IN_TEST |
| unlabeled_generator | 0 | 218 | SEEN_ONLY_IN_TEST |

**Suitability for calibration**: DEV contains only neural_vocoder attack family. This is sufficient
to calibrate detection of vocoder-based spoofs, but the resulting threshold may not generalize to
zero-shot TTS clones (ElevenLabs, Bark, PlayHT, F5-TTS) which dominate the modern threat model.

**Suitability for generalization testing**: MelGAN, Parallel WaveGAN, WaveGrad, WaveNet, WaveRNN
are 5 generators not seen in FINAL_TEST — these provide valid generalization test signal within
the neural_vocoder attack family only.

**Domain shift note**: The shift from vocoder-based spoofs (DEV) to TTS-clone attacks (some in FINAL_TEST)
is not "data leakage" — it is a legitimate domain gap in the threat model coverage of the calibration set.

---

## Task 6 — Language Validation

**Language × Label × Split matrix** (showing rows with >0 samples):

| Language | Genuine-DEV | Genuine-TEST | Spoof-DEV | Spoof-TEST | Coverage Status |
|----------|------------|-------------|----------|-----------|----------------|
| english | 610 | ~21 | 1,200 | 221 | GENUINE+SPOOF BOTH SPLITS |
| bengali | 50 | 126 | 0 | 0 | GENUINE ONLY |
| gujarati | 50 | 128 | 0 | 0 | GENUINE ONLY |
| hindi | 50 | 129 | 0 | 20 | GENUINE BOTH; SPOOF TEST-ONLY |
| kannada | 50+1 | 128 | 0 | 15 | GENUINE BOTH; SPOOF TEST-ONLY |
| malayalam | 50 | 112 | 0 | 0 | GENUINE ONLY |
| marathi | 50 | 126 | 0 | 0 | GENUINE ONLY |
| odia | 50 | 109 | 0 | 0 | GENUINE ONLY |
| punjabi | 50 | 125 | 0 | 0 | GENUINE ONLY |
| sanskrit | 50 | 128 | 0 | 0 | GENUINE ONLY |
| tamil | 50 | 130 | 0 | 13 | GENUINE BOTH; SPOOF TEST-ONLY |
| telugu | 50 | 127 | 0 | 12 | GENUINE BOTH; SPOOF TEST-ONLY |
| urdu | 50 | 124 | 0 | 0 | GENUINE ONLY |

**Conclusion**: Multilingual calibration cannot be claimed. 0 Indic spoof samples exist in DEV_CALIBRATION.
8 of 12 Indic languages have zero spoof representation across the entire repository.

**Minimum remediation** for meaningful Indic validation: 100 spoof samples each in Hindi, Tamil,
Telugu, and Kannada (the 4 languages with FINAL_TEST spoof representation), synthesized via an
open-weight Indic TTS engine (e.g., IndicTTS, ChatTTS with Indic voice).

---

## Task 7 — Codec / Channel / RTC Audit

| Codec Category | Present | Details |
|----------------|---------|---------|
| PCM WAV 16kHz | YES | Realhuman (10), Kannada cmd (1), FINAL_TEST WAVs |
| PCM WAV 24kHz | YES | LibriSeVoc GT (600 in DEV) |
| IEEE Float32 WAV 24kHz | YES | LibriSeVoc spoof (1,200 in DEV) — stdlib incompatible |
| AAC/M4A 16kHz | YES | Kathbath (600 in DEV), plus FINAL_TEST M4A (1,492) |
| MP3 | FINAL_TEST only | 50 samples |
| FLAC | FINAL_TEST only | 3 samples |
| Opus (RTC) | ABSENT | Zero samples in any split |
| AMR-WB (RTC) | ABSENT | Zero samples |
| G.711 (RTC) | ABSENT | Zero samples |
| Neural codec (Encodec, DAC) | ABSENT | Zero samples |
| WebRTC simulation | ABSENT | No packet loss / jitter simulation |

**Critical distinction**: Format conversion (M4A → WAV decode, 24kHz → 16kHz resample) is NOT
real channel robustness. RTC robustness requires actual codec encode/decode with realistic bitrates,
packet loss, and jitter profiles.

---

## Task 8 — Audio Quality Audit Summary

Audio quality inspection was performed using struct-level WAV header analysis (no external libraries).
See `audio_quality_report.csv` for per-file results.

**Summary by decode_status:**
- `OK_PCM`: PCM WAV files readable with stdlib wave module (Realhuman, Kannada cmd)
- `IEEE_FLOAT_WAV_NEEDS_SOUNDFILE`: 1,200 LibriSeVoc spoof files — require soundfile/librosa
- `REQUIRES_EXTERNAL_DECODER`: 600 Kathbath M4A files — require ffmpeg/soundfile
- `FILE_NOT_FOUND`: Any files in manifest whose audio paths no longer exist on disk

**Key finding**: 75% of DEV_CALIBRATION audio files cannot be decoded using Python stdlib alone.
The inference pipeline MUST use soundfile (which wraps libsndfile) or librosa/torchaudio.
This is consistent with RawGAT-ST's existing inference code, which uses soundfile.

---

## Task 9 — Provenance / Licensing

| Source | License | Publication Risk |
|--------|---------|-----------------|
| LibriSeVoc (GT + spoofs) | CC BY 4.0 | Low — attribution required |
| Kathbath clean + noisy | CC BY 4.0 | Low — attribution required |
| Realhuman_voices_50 | **UNKNOWN** | **HIGH — legal review required** |
| audio_voices_kannada | **UNKNOWN** | **HIGH — legal review required** |
| FINAL_TEST (synthetic) | Mixed (CC BY 4.0 + TOS) | Moderate — ElevenLabs TOS restricts redistribution |

**Immediate action required before any publication**: Establish provenance and license for
`Realhuman_voices_50` and `audio_voices_kannada`. If license cannot be confirmed, remove from
`DEV_CALIBRATION` (only 11 samples total).

---

## Task 10 — Security Review of build_calibration_dataset.py

**Issues in Phase 1 (now fixed in Phase 1B):**

| Issue | Severity | Phase 1 Status | Phase 1B Status |
|-------|----------|---------------|----------------|
| Hardcoded absolute local paths | Moderate | PRESENT | PRESENT (isolated as named constants in ALLOWED_SOURCE_ROOTS in build script) |
| No allowlist validation | Moderate | FAILED | FIXED — explicit root dict with existence checks |
| No build script self-checksum | Low | ABSENT | FIXED — build script SHA-256 added to checksums.sha256 |
| README embedded as f-string in main() | Low | PRESENT | FIXED — separate write_readme() function |
| Non-deterministic sort on non-ASCII paths | Low | RISK | MITIGATED — sorted() on Path objects; locale dependency documented |
| No file size limit | Low | ABSENT | DOCUMENTED — not yet implemented |
| No symlink/reparse-point guard | Low | ABSENT | DOCUMENTED — not yet implemented |

**Remaining acceptable risks** (deferred to future phase):
- File size limit: Maximum individual audio file size is not bounded.
- Symlink traversal: No explicit symlink guard on Windows reparse points.
- These are low risk in the current controlled research environment.

---

## Task 11 — Test Suite Coverage

See updated `tests/test_calibration_dataset.py` for all new tests (19 total).

New tests added (14):
1. `test_schema_is_20_columns`
2. `test_original_codec_column_present`
3. `test_analysis_codec_column_present`
4. `test_librisevoc_spoof_original_codec_is_ieee_float`
5. `test_librisevoc_gt_original_codec_is_pcm_24k`
6. `test_kathbath_original_codec_is_aac_m4a`
7. `test_analysis_codec_is_wav_pcm_16k_for_all_dev`
8. `test_sample_rate_accuracy_librisevoc`
9. `test_language_normalization_is_lowercase`
10. `test_sample_id_uniqueness`
11. `test_sha256_uniqueness_within_each_split`
12. `test_label_validity`
13. `test_all_audit_report_files_exist`
14. `test_build_script_self_checksum_present`

---

## Task 12 — Calibration Readiness Decision

**CALIBRATION NOT READY**

| Gate | Status | Blocking |
|------|--------|---------|
| G1 — No utterance leakage | ✅ PASS | No |
| G2 — Provenance integrity | ⚠️ PARTIAL | Fixable (11 samples with unknown license) |
| G3 — Speaker independence | ❌ FAIL | YES |
| G4 — Genuine/spoof balance | ⚠️ PARTIAL | No |
| G5 — Representative attacks | ❌ FAIL | YES |
| G6 — Language coverage | ❌ FAIL | YES |
| G7 — Codec/channel suitability | ❌ FAIL | YES |
| G8 — Reproducible manifest | ⚠️ PARTIAL | Fixable |
| G9 — Independent final test | ✅ PASS | No |
| G10 — Deployment threat model | ❌ FAIL | YES |

**2 PASS / 3 PARTIAL / 5 FAIL**

---

## Summary Tables

### What is Correct
1. All row counts and split totals verified (4,461 total, 2,050 FINAL_TEST, 2,411 DEV).
2. Zero SHA-256 utterance collisions between DEV and FINAL_TEST.
3. Zero audio path collisions.
4. DEV genuine/spoof balance is approximately 1:1 (suitable for calibration once other gates pass).
5. 5 novel neural vocoders in DEV (MelGAN, Parallel WaveGAN, WaveGrad, WaveNet, WaveRNN) provide generalization signal within vocoder attack family.
6. Production code (`backend/app/`) is 100% untouched.
7. AASIST remains the sole authoritative production detector.
8. τ ≈ 6.1036 is correctly maintained as a research-only exploratory reference point.

### What is Wrong
1. **Phase 1 manifest used single `codec` column** — now corrected to `original_codec` + `analysis_codec`.
2. **LibriSeVoc spoof WAVs are IEEE Float32**, not PCM — Phase 1 labeled them as plain `wav`.
3. **24kHz → 16kHz resampling requirement not captured** in Phase 1 manifest.
4. **Language field had mixed capitalization** (e.g., `English` vs `bengali`) — now normalized to lowercase.
5. **Build script lacked self-checksum** — now included.

### What is Misleading
1. Phase 1 report described the pipeline as "forensic-grade" — this overstates formal chain-of-custody requirements. Corrected to "reproducible, leakage-audited research pipeline".
2. Phase 1 stated "All 221 LibriSeVoc speakers... overlap with the locked 2050 pool" — the actual measured speaker overlap count via speaker_id matching is **56** (not all 221), because not every LibriSeVoc speaker ID appears as a labeled field in the FINAL_TEST rows.
3. Phase 1 did not report DEV-only speakers (21) or TEST-only speakers (401), leaving an incomplete picture.

### What is Missing
1. `original_codec` / `analysis_codec` fields (now added).
2. Speaker overlap report CSV (now generated).
3. Generator matrix CSV (now generated).
4. Language matrix CSV (now generated).
5. Codec matrix CSV (now generated).
6. Lineage duplicate report CSV (now generated).
7. Audio quality report CSV (now generated).
8. Provenance report CSV (now generated).
9. Machine-readable gate decision JSON (now generated).
10. Decode+resample pipeline validation for 24kHz IEEE Float32 files.
11. License verification for Realhuman_voices_50 and audio_voices_kannada.

### What Must Be Fixed Immediately
1. **License verification** for Realhuman_voices_50 (11 samples). If unverifiable, remove.
2. **Decode+resample validation**: Confirm soundfile successfully decodes all 1,200 LibriSeVoc IEEE Float32 files and all 600 Kathbath M4A files.

### What Can Wait
1. Speaker-disjoint calibration data acquisition (requires external dataset download).
2. Modern zero-shot TTS attack synthesis (requires API access or local GPU generation).
3. RTC/Opus codec simulation pipeline.
4. Indic language spoof synthesis.
5. File size bounding and symlink guard in build script.

### Exact Next Engineering Step
Add `manifest.csv` decode+resample validation: write a script that attempts soundfile decode + torchaudio.functional.resample on a 10-sample random draw from each codec type, and confirms output is 16kHz float32 mono with non-zero RMS.

### Exact Next Research Step
Run RawGAT-ST inference on the full 2,411 DEV_CALIBRATION samples to obtain score distributions and empirically measure score-level separation between genuine and spoof on this pool — then compare to the FINAL_TEST score distribution as a domain shift diagnostic.

### Files That Should Be Modified
- `tests/research/build_calibration_dataset.py` — ✅ Done (Phase 1B)
- `tests/test_calibration_dataset.py` — updated with 14 new tests

### Files That Must Remain Untouched
- `backend/app/` (entire directory)
- `tests/results/model_selection_rawgat_scores.csv`
- External RawGAT-ST checkpoint (`VEYLIX_RAWGAT_CKPT`)
- All existing Phase 3x/3D tests and backend tests

---

*Production code status: 100% untouched. AASIST remains sole production detector. τ ≈ 6.1036 remains research-only.*
