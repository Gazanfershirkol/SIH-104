# Veylix Phase 4A Research Report: Comprehensive Contamination & Leakage Audit

**Phase**: Phase 4A.1 — HF-Backed Validation & Calibration Foundation  
**Date**: September 24, 2026 (Updated Phase 4A.1)  
**Auditor**: Senior Cybersecurity, ML & Anti-Spoofing Architecture Reviewer  
**Scope**: Rigorous contamination assessment across `FINAL_TEST`, candidate `DEV_CALIBRATION`, and candidate external Hugging Face datasets.  
**Machine-Readable Companion**: [`research/data/external/contamination_audit.json`](file:///e:/Voice%20detection%20SIH/research/data/external/contamination_audit.json)  
**Classification**: Research Data Integrity & Scientific Audit Gate  

---

## 1. Executive Summary & Audit Verdict

```
Population Contamination Assessment
├── FINAL_TEST (2,050 samples)      -> UNCOMPROMISED (Cryptographically Verified Immutable)
├── DEV_CALIBRATION (2,411 samples) -> COMPROMISED (72.7% Speaker Overlap with FINAL_TEST)
└── External HF Candidates          -> PRELIMINARY_SOURCE_AUDITED (Pending Material Ingestion Audit)
```

### Audit Findings Summary
1. **FINAL_TEST Hash Integrity**: **CLEAN (0 Exact Hash Collisions)**. All 2,050 samples in `FINAL_TEST` possess distinct SHA-256 digests from `DEV_CALIBRATION`. The partition is protected by an automated cryptographic test (`tests/research/test_final_test_immutable.py`).
2. **Internal Speaker Leakage**: **CRITICAL FAILURE in DEV_CALIBRATION**. 56 of the 77 unique speaker IDs in `DEV_CALIBRATION` (72.7%) overlap directly with speaker IDs in `FINAL_TEST`. This proves that `DEV_CALIBRATION` cannot serve as an independent calibration cohort without target identity leakage.
3. **Generator Overlap**: `diffwave` appears in both `FINAL_TEST` (221 samples) and `DEV_CALIBRATION` (200 samples).
4. **External Source Leakage Risk**:
   - `Kathbath`: **CRITICAL RISK**. `FINAL_TEST` already contains 1,492 Kathbath utterances. Re-sampling Kathbath without blacklisting the 230 known speaker IDs will immediately contaminate the evaluation pool.
   - `LRLspoof`: **Zero physical speaker overlap** (synthetic voices), but **100% spoof asymmetry**. Cannot serve as a calibration set alone.
   - `ASVspoof5`: **Zero hash overlap with Indic FINAL_TEST**. Dev Track 1 (A09–A16) is allocated to `EXTERNAL_VALIDATION`. Eval track is **FORBIDDEN**.
   - `In-The-Wild` & `RTCFake`: Status marked `PRELIMINARY_SOURCE_AUDITED` pending material download.

---

## 2. Forensic Audit of Internal Cohorts: FINAL_TEST vs DEV_CALIBRATION

### Table 1: Internal Population Forensic Comparison

| Dimension | `FINAL_TEST` (Locked Pool) | `DEV_CALIBRATION` (Candidate Pool) | Overlap / Collision Count | Forensic Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Total Utterances** | 2,050 | 2,411 | 0 Shared Paths | PASS (No path collision) |
| **SHA-256 Digests** | 2,050 unique hashes | 2,411 unique hashes | **0 Hash Collisions** | PASS (No exact duplicate audio) |
| **Unique Speaker IDs** | 458 unique IDs | 77 unique IDs | **56 Shared Speaker IDs** | **FAIL (72.7% dev speaker overlap)** |
| **Source Datasets** | `nes2net_large_real_908` (892)<br>`multilingual_real_600` (600)<br>`nes2net_large_attack_677` (558) | `LibriSeVoc_*` (1,800)<br>`Kathbath_clean_*` (300)<br>`Kathbath_noisy_*` (300)<br>`Realhuman_voices_50` (10)<br>`audio_voices_kannada` (1) | Kathbath and LibriSpeech-family present in both | **FAIL (Source domain overlap)** |
| **Generators** | `diffwave` (221)<br>`synthetic` (186)<br>`clone` (5)<br>`spoof` (27)<br>`xtts` (1)<br>`none` (1,610) | `diffwave` (200)<br>`melgan` (200)<br>`parallel_wave_gan` (200)<br>`wavegrad` (200)<br>`wavenet` (200)<br>`wavernn` (200)<br>`none` (1,211) | `diffwave` in both (221 vs 200) | **PARTIAL LEAKAGE** |
| **Acoustic Containers** | AAC/M4A (1,492), WAV (505), MP3 (50), FLAC (3) | WAV (1,811), AAC/M4A (600) | 100% of DEV spoofs are WAV | **FAIL (Acoustic confounding)** |

### Cryptographic Baseline Verification
The `FINAL_TEST` cohort is protected by the following cryptographic assertions:
- `manifest.csv` Full File SHA-256: `9bd458caa4663dce0a64bdf1452f1b374e18f7f1e647843063644e4553b2a5bc`
- `FINAL_TEST` Sorted Partition SHA-256: `197b63b6e0d5e365e809e50370190bbe2e16c68a1d976585d722a10ca4e4dcc4`
- `FINAL_TEST` Sample Hashes Concatenation SHA-256: `fe36061c14046f3d6ee78af1b63a5e714a560e113f1bf84c76f25ab34401f47c`
- Verified by: [`tests/research/test_final_test_immutable.py`](file:///e:/Voice%20detection%20SIH/tests/research/test_final_test_immutable.py)

---

## 3. Disentangling Source Family vs Contamination (Strict Taxonomy)

To avoid conflating distinct levels of data overlap, Veylix enforces a 4-tier taxonomy:

```
Levels of Dataset Overlap
├── 1. Exact Audio Overlap: Identical acoustic waveforms (SHA-256 collision) -> FATAL CONTAMINATION
├── 2. Speaker Identity Overlap: Different sentences spoken by the same vocal tract -> LEAKAGE
├── 3. Source-Corpus Family Overlap: Datasets derived from the same broader parent project (e.g. LibriVox) -> DOMAIN SHIFT RISK
└── 4. Textual / Lexical Overlap: Distinct speakers reading identical sentence prompts -> CONPOUNDING RISK
```

### Clarification on ASVspoof5 vs LibriVox
- **ASVspoof5** uses Multilingual LibriSpeech (MLS) English read audiobooks.
- **LibriSeVoc** (in `DEV_CALIBRATION`) used LibriSpeech read audiobooks.
- **Distinction**: Both trace to the broader LibriVox parent corpus (Source-Corpus Family Overlap). However, shared source family alone is **NOT equivalent to speaker contamination** or audio duplicate contamination. The speaker sets in MLS were constructed separately from LibriSpeech clean partitions. Direct speaker ID overlap must not be asserted without empirical ID matches.

---

## 4. Contamination Audit of External Hugging Face Candidates

| Candidate Dataset | Upstream Split Evaluated | Speaker Overlap Status | Hash Overlap Status | Contamination Status |
| :--- | :--- | :--- | :--- | :--- |
| **Kathbath** | `train`, `valid` | **HIGH RISK**: Must filter against 230 blacklisted IDs | 0 in `train`/`valid` vs FT | `PRELIMINARY_SOURCE_AUDITED` |
| **LRLspoof** | `indic_spoof_probe` | None (synthetic voice models) | None | `PRELIMINARY_SOURCE_AUDITED` |
| **RTCFake** | `paired_eval` | None (Mandarin/English conferencing) | None | `PRELIMINARY_SOURCE_AUDITED` |
| **In-The-Wild** | `celebrity_stratified` | None (58 public figures) | None | `PRELIMINARY_SOURCE_AUDITED` |
| **ASVspoof5 Dev** | `dev_track1_a09_a16` | Disjoint Dev Target Cohort (785 spks) | None vs Indic FT | `PRELIMINARY_SOURCE_AUDITED` |
| **ASVspoof5 Eval** | `eval_track1_all` | Eval partition | Unchecked | **CONTAMINATED_FINAL_TEST (FORBIDDEN)** |

---

## 5. Post-Download Material Verification Protocol

No downloaded subset may receive `CONTAMINATION_STATUS=CLEAN` based solely on metadata. For all future acquired files, the ingestion harness must:

1. **Extract Physical Attributes**:
   - Cryptographic SHA-256 digest
   - Audio duration in seconds (accurate to millisecond)
   - Sample rate (Hz) and channel count
   - Canonical speaker ID, source dataset, source split, codec, and generator
2. **Execute Automated Cross-Audits**:
   - `exact_sha256_comparison`: Check every new hash against all 2,050 hashes in `FINAL_TEST`.
   - `speaker_overlap_check`: Reject any Kathbath sample whose contributor ID matches the 230 blacklisted IDs.
   - `filename_and_metadata_duplicate_check`: Ensure no duplicate utterance IDs or filenames.
   - `near_duplicate_check`: Cross-correlate waveform envelopes on suspicious pairs where practical.
3. **Status Assignment Rule**:
   - **`CONTAMINATION_STATUS=CLEAN`**: Assigned **ONLY** after all four checks execute cleanly on physical disk.
   - **`CONTAMINATION_STATUS=UNKNOWN`**: Mandatory default if speaker metadata is ambiguous, incomplete, or provenance cannot be proven 100% disjoint from `FINAL_TEST`.
