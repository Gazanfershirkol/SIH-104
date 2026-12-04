# VEYLIX — Data Governance & Partition Integrity

- **Document Identifier:** `docs/DATA_GOVERNANCE.md`
- **Workstream:** Dataset Governance, Partition Cryptography & Calibration Population Integrity
- **Date of Record:** 2026-09-30
- **Document Authority:** Authoritative Data Governance Source of Truth

---

## 1. Governance Axioms & Role Segregation

Every audio sample in VEYLIX must be assigned exactly one authoritative role:

| Dataset Role Token | Semantic Meaning | Permitted Operations | Prohibited Operations |
| :--- | :--- | :--- | :--- |
| **`FINAL_TEST`** | Primary frozen benchmark evaluation pool. | Out-of-sample performance evaluation (EER, minDCF, ROC-AUC). | **Threshold fitting ($\tau$), temperature scaling, retraining, fine-tuning.** |
| **`DEV_CALIBRATION`**| Historical candidate calibration pool. | Historical diagnostic baseline review. | **Parametric calibration (currently BLOCKED_CONTAMINATED and UNCHANGED DURING R3.x due to 72.73% speaker leakage).** |
| **`CAL_FIT`** | Future clean training split for score calibration. | Logistic regression, isotonic regression, threshold fitting. | **Inclusion in evaluation metrics; speaker overlap with `FINAL_TEST`.** |
| **`CAL_VERIFY`** | Future clean validation split for calibration. | Post-fitting threshold and temperature verification. | **Threshold fitting; speaker overlap with `CAL_FIT` or `FINAL_TEST`.** |
| **`STRESS_TEST`** | External out-of-distribution acoustic robustness. | Codec degradation, noise stress, Opus transcoding probes. | **Parametric calibration fitting; decision threshold tuning.** |
| **`BENCHMARK_SUBSET`**| Standalone standardized external test slices. | Cross-dataset generalisation evaluation. | **Threshold fitting; training.** |

---

## 2. Authoritative Reconciled Evaluation Partitions

### 2.1 FINAL_TEST (Authoritative Evaluation Benchmark)
- **Manifest:** [`research/data/calibration/manifest.csv`](../research/data/calibration/manifest.csv)
- **Split:** `FINAL_TEST`
- **Samples:** Exactly **2,050 samples**
- **Genuine:** **1,610 samples**
- **Spoof:** **440 samples**
- **Speakers:** **458 distinct speakers**
- **Status:** **`LOCKED_IMMUTABLE`** (`FINAL_TEST` = HASH-VERIFIED & IMMUTABILITY-TEST PROTECTED)
- **Threshold Fitting:** **`FORBIDDEN`** (Strict zero-leakage invariant; optimization of thresholds $\tau$, temperature scaling, retraining, or fine-tuning is strictly prohibited)
- **Purpose:** **FINAL BENCHMARK PERFORMANCE EVALUATION**
- **Cryptographic Guards:** Validated by [`tests/governance/test_final_test_immutable.py`](../tests/governance/test_final_test_immutable.py):
  - `EXPECTED_MANIFEST_FULL_SHA256 = "9bd458caa4663dce0a64bdf1452f1b374e18f7f1e647843063644e4553b2a5bc"`
  - `EXPECTED_FINAL_TEST_PARTITION_SHA256 = "197b63b6e0d5e365e809e50370190bbe2e16c68a1d976585d722a10ca4e4dcc4"`
  - `EXPECTED_FINAL_TEST_CONCAT_HASH = "fe36061c14046f3d6ee78af1b63a5e714a560e113f1bf84c76f25ab34401f47c"`
- **Internal Composition & Lineage Audit (Phase 10.25/10.26 Forensic Findings):**
  - **Intra-Partition Synthetic MP3/WAV Twin Pairs (50 pairs = 100 samples):** Samples `final_test_1530`–`1579` (`audio/evaluation/synthetic/bn_21.mp3` through `te_20.mp3`) are exact bit-transcoded twin pairs of `final_test_1580`–`1629` (`audio/evaluation/synthetic_wav/bn_21.wav` through `te_20.wav`). Both versions were admitted during Phase 1/2B assembly, creating 50 duplicate spoof evaluation events.
  - **Intra-Partition Genuine Duplicate Pairs (40 pairs = 80 samples):** Samples `final_test_1630`–`1669` (`audio/evaluation/genuine/real_001.wav` through `real_040.wav`) and samples `final_test_1751`–`1790` (`audio/evaluation_v2/genuine/realhuman_001.wav` through `realhuman_040.wav`) derive from the exact same 40 studio recordings from `Realhuman_voices_50` (evidenced by `audio/evaluation_v2/source_manifest.csv` (local research asset, excluded from Git)), creating 40 duplicate genuine evaluation events.
  - **Unlabeled Generators (218 spoof samples):** Across the 440 spoof samples, exactly 218 carry `generator == unlabeled_generator` across 8 sub-directories (`identity_clone_eval` [5], `synthetic_eval` [5], `spoof_dev` [20], `spoof` [2], `spoof_sequences` [5], `evaluation/synthetic` [50], `evaluation/synthetic_wav` [50], `evaluation_v2/synthetic` [81]). Because no generation scripts, API run logs, or synthesis configs exist, their architectures cannot be proven and **must remain `UNKNOWN`**; speculative attribution to commercial or open-weight models is strictly prohibited.
  - **Unannotated Speakers (558 samples):** All 558 non-Kathbath samples (`source_dataset == 'nes2net_large_attack_677'`) carry `speaker_id == unannotated` (440 spoof, 118 genuine). Because no verified contributor consent or speaker identity registries exist for these samples, they **must remain `unannotated`**.
  - **Legacy Container Misattribution (`nes2net_large_attack_677`):** The 558 samples grouped under `nes2net_large_attack_677` include 118 genuine human recordings (studio genuine, genuine microphone recordings `genuine_mic_1`–`5`, and baseline genuine clips). The container name is a legacy staging artifact from [`tests/results/nes2net_large_attack_manifest.csv`](../tests/results/nes2net_large_attack_manifest.csv) and does not denote that these 118 genuine files are spoof attacks.
  - **Frozen Benchmark Invariant:** Despite these documented internal redundancies and metadata limitations, `FINAL_TEST` is cryptographically immutable and is **strictly preserved without filtering, deduplication, re-weighting, or threshold fitting**.

### 2.2 DEV_CALIBRATION (BLOCKED_CONTAMINATED and UNCHANGED DURING R3.x — DISQUALIFIED)
- **Canonical Manifest Path:** [`research/data/calibration/manifest.csv`](../research/data/calibration/manifest.csv) (`split == 'DEV_CALIBRATION'`)
- **Total Sample Count:** Exactly **2,411 samples**
- **Ground Truth Distribution:** **1,211 genuine / 1,200 spoof**
- **Distinct Speaker Count:** **77 speakers**
- **Contamination Finding (Comprehensive Cross-Split Audit):**
  `DEV_CALIBRATION` is subject to multi-layered, fatal data leakage into `FINAL_TEST`:
  1. **Kathbath Speaker Overlap (56 speakers):** 56 of 77 speaker IDs in `DEV_CALIBRATION` (72.73%) directly overlap with Kathbath speaker IDs in `FINAL_TEST`.
  2. **DiffWave Exact Utterance Leakage (5 utterances):** 5 LibriSpeech DiffWave generated files in `DEV_CALIBRATION` (`dev_cal_librisevoc_diffwave_0001`, `0008`, `0016`, `0041`, `0081`) match the exact underlying synthesis of 5 files in `FINAL_TEST` (`final_test_1801`–`1805`). The byte SHA-256 differed solely because DEV is 24 kHz IEEE Float32 and TEST is 16 kHz PCM.
  3. **LibriSpeech Conditioning Prompt Overlap (12 prompts):** 12 base LibriSpeech prompt stems (`<speaker>_<chapter>_<utterance>`) are shared across splits. 7 stems present as DiffWave spoofs in `FINAL_TEST` (`final_test_1806`–`1812`) exist as **genuine bona-fide human reference speech** in `DEV_CALIBRATION` (`LibriSeVoc_gt` samples `dev_cal_librisevoc_gt_0216`, `0280`, `0410`, `0453`, `0479`, `0506`, `0584`).
  4. **Realhuman Genuine Utterance Overlap (10 utterances):** Samples `dev_cal_realhuman_001`–`010` (`real_041.wav`–`050.wav`) share the exact recording lineage with `final_test_1791`–`1800` (`realhuman_041.wav`–`050.wav`), previously masked by the `unannotated` label in `FINAL_TEST`.
  5. **LibriSpeech Speaker Overlap (221 speakers):** All 221 speaker IDs represented in `FINAL_TEST` DiffWave spoofs overlap with LibriSpeech speakers in `DEV_CALIBRATION`.
  6. **Acoustic Confounding:** 100% of DEV spoofs (1,200/1,200) are uncompressed 24 kHz WAV, while genuine speech mixes AAC M4A and WAV, creating a channel artifact confounder.
- **Status:** **`BLOCKED_CONTAMINATED` — DEFINITIVELY DISQUALIFIED** (Historical candidate pool; strictly disqualified from parametric calibration fitting or threshold selection; manifest remains unchanged during R3.x).
- **Consequence:** Fitting calibration parameters or decision thresholds ($\tau$) on `DEV_CALIBRATION` violates evaluation independence, produces severe identity leakage, and yields invalid, over-optimistic performance estimates on `FINAL_TEST`. This structural contamination necessitated the **P0-CAL Calibration Population Rebuild** workstream under Gate 2A.

### 2.3 Standalone 400-Sample External Benchmark Subsets
The repository maintains three independent 400-sample test sets under [`research/data/external/subsets/`](../research/data/external/subsets/):
1. **`asvspoof5_a09_a16_400_manifest.csv`:** 400 samples (200 genuine, 200 spoof from ASVspoof 5 A09/A16 track).
2. **`in_the_wild_400_manifest.csv`:** 400 samples (200 genuine, 200 spoof from social media and unconstrained media).
3. **`lrlspoof_400_manifest.csv`:** 400 samples (400 spoof samples from low-resource language generators).

*Clarification: None of these 400-sample files are `FINAL_TEST`. They are external out-of-distribution benchmark slices.*

### 2.4 FINAL_TEST Multilingual Coverage — Physical Manifest Evidence

The evaluation partition `FINAL_TEST` in canonical manifest [`research/data/calibration/manifest.csv`](../research/data/calibration/manifest.csv) contains **2,050 total samples** (1,610 genuine, 440 spoof, 458 distinct speakers). An exact row-level audit of the physical manifest establishes the following multilingual distribution:

- **Total Samples in `FINAL_TEST`:** Exactly **2,050 samples**
- **Language-Labelled Samples:** Exactly **1,573 samples** (1,492 Indic genuine + 60 Indic spoof + 21 English spoof)
- **Unlabelled Language Samples:** Exactly **477 samples** (118 genuine + 359 spoof; 23.27% of partition)

#### Physical Manifest Multilingual Distribution Table

| Language | ISO Code | FINAL_TEST Genuine | FINAL_TEST Spoof | Total Samples | Linguistic Presence & Spoof Status |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Bengali** | `bn` | 126 | 0 | 126 | Genuine Presence Only (Zero Spoof) |
| **Gujarati** | `gu` | 128 | 0 | 128 | Genuine Presence Only (Zero Spoof) |
| **Hindi** | `hi` | 129 | 20 | 149 | Evaluated (Partial Spoof Coverage: 20 spoofs) |
| **Kannada** | `kn` | 128 | 15 | 143 | Evaluated (Partial Spoof Coverage: 15 spoofs) |
| **Malayalam** | `ml` | 112 | 0 | 112 | Genuine Presence Only (Zero Spoof) |
| **Marathi** | `mr` | 126 | 0 | 126 | Genuine Presence Only (Zero Spoof) |
| **Odia** | `or` | 109 | 0 | 109 | Genuine Presence Only (Zero Spoof) |
| **Punjabi** | `pa` | 125 | 0 | 125 | Genuine Presence Only (Zero Spoof) |
| **Sanskrit** | `sa` | 128 | 0 | 128 | Genuine Presence Only (Zero Spoof; D6 Exploratory) |
| **Tamil** | `ta` | 130 | 13 | 143 | Evaluated (Partial Spoof Coverage: 13 spoofs) |
| **Telugu** | `te` | 127 | 12 | 139 | Evaluated (Partial Spoof Coverage: 12 spoofs) |
| **Urdu** | `ur` | 124 | 0 | 124 | Genuine Presence Only (Zero Spoof) |
| **Subtotal (12 Indic Languages)** | — | **1,492** | **60** | **1,552** | **4 Languages With Spoof / 8 Languages Zero Spoof** |
| **English** | `en` | 0 | 21 | 21 | Spoof Only (Out-of-Domain Baseline) |
| **Unlabelled** | `[unlabeled]` | 118 | 359 | 477 | Unlabelled Baseline (23.27% of partition) |
| **Total `FINAL_TEST` Partition** | — | **1,610** | **440** | **2,050** | **Frozen Authoritative Benchmark Partition** |

#### Authoritative Indic Spoof Accounting
The physical manifest establishes exactly **60 labelled Indic spoof samples** concentrated across **4 languages**:
$$\text{Indic Spoof Count} = 20\text{ (Hindi)} + 15\text{ (Kannada)} + 13\text{ (Tamil)} + 12\text{ (Telugu)} = 60\text{ samples}$$

The remaining **8 target Indic languages** currently contain **zero spoof samples** in `FINAL_TEST`:
$$\text{Bengali (0)} = \text{Gujarati (0)} = \text{Malayalam (0)} = \text{Marathi (0)} = \text{Odia (0)} = \text{Punjabi (0)} = \text{Sanskrit (0)} = \text{Urdu (0)} = 0\text{ spoofs}$$

Total spoof accounting:
$$\text{Total Spoof (440)} = 60\text{ (Indic)} + 21\text{ (English)} + 359\text{ (Unlabelled)} = 440\text{ samples}$$

Total genuine accounting:
$$\text{Total Genuine (1,610)} = 1,492\text{ (12 Indic Languages via Kathbath)} + 118\text{ (Unlabelled)} = 1,610\text{ samples}$$

#### Orthogonal Multilingual Concepts (Anti-Conflation Axioms)
To avoid governance ambiguity and preserve scientific integrity, VEYLIX strictly distinguishes three independent dimensions of multilingual status:

1. **Language Target Scope:**
   - *Definition:* The set of languages VEYLIX intends to support as part of its system architecture and deployment requirements for Indian telecommunications.
   - *Authoritative Record:* Canonical 12-language P0-CAL scope (`hi`, `bn`, `te`, `ta`, `mr`, `gu`, `kn`, `ml`, `pa`, `or`, `as`, `ur` as governed by [`research/data/canonical_language_scope.json`](../research/data/canonical_language_scope.json)).
   - *Governance Boundary:* Architectural target intent; does not constitute dataset presence or model validation.

2. **Language Data Presence:**
   - *Definition:* The languages physically represented in the repository's evaluation data by genuine, bona-fide human speech recordings.
   - *Authoritative Record:* Exactly 12 Indic languages have confirmed genuine physical presence ($n = 1,492$ samples from Kathbath) in `FINAL_TEST`.
   - *Governance Boundary:* Demonstrates acoustic diversity for authentic human speech; does not constitute anti-spoof attack resistance.

3. **Language Spoof Validation:**
   - *Definition:* The languages that contain paired, labelled synthetic/cloned speech attacks and empirical anti-spoof evaluation evidence (EER, minDCF, false-alarm/miss trade-offs).
   - *Authoritative Record:* Currently restricted to **4 Indic languages** (Hindi, Kannada, Tamil, Telugu; total $n = 60$) and English ($n = 21$). The remaining 8 target Indic languages contain **zero spoof samples**.
   - *Governance Boundary:* Full 12-language spoof robustness is **NOT established**.

#### Authoritative Multilingual Claim Guardrails
The repository strictly enforces the following evidentiary phrasing rules:

- **PROHIBITED FALSE STATEMENT:**
  > *"FINAL_TEST has zero Indic spoof samples."*
  > *(Strictly FALSE: The physical manifest contains exactly 60 labelled Indic spoof samples).*

- **PROHIBITED UNSUPPORTED STATEMENT:**
  > *"All 12 Indic languages are fully validated"* or *"Supports all 12 languages without qualification."*
  > *(Strictly UNSUPPORTED: 8 of the 12 target Indic languages have zero spoof samples, precluding empirical anti-spoof validation).*

- **AUTHORITATIVE EVIDENCE-SAFE FORMULATION:**
  > *"FINAL_TEST contains 60 labelled Indic spoof samples across Hindi, Kannada, Tamil and Telugu. The remaining eight target Indic languages currently contain zero spoof samples in FINAL_TEST. Indic evaluation reflects current spoof coverage across Hindi, Kannada, Tamil and Telugu; broader 12-language spoof validation remains incomplete."*

---

## 3. Disjointness Invariants for P0-CAL Rebuild

To ensure future calibration is scientifically valid, the P0-CAL rebuild enforces four mandatory disjointness constraints:

1. **Speaker Disjointness:**
   $$\text{Speakers}(\text{CAL\_FIT}) \cap \text{Speakers}(\text{CAL\_VERIFY}) \cap \text{Speakers}(\text{FINAL\_TEST}) = \emptyset$$
   *Zero speaker identity overlap permitted across splits.*
2. **Generator Disjointness:**
   $$\text{Generators}(\text{CAL\_FIT}) \cap \text{Generators}(\text{CAL\_VERIFY}) = \emptyset$$
   *Candidate generators fitted in `CAL_FIT` must not be used to verify calibration in `CAL_VERIFY`.*
3. **Acoustic Environment / Channel Disjointness:**
   Calibration audio must span verified hardware device classes (M18-A) without collapsing into single-microphone artifacts.
4. **License Integrity:**
   Audio distributed under Non-Commercial (`NC`) licenses (e.g. `CC-BY-NC-4.0`, AudioDec) or unresolved licenses (EnCodec) is **strictly excluded** from standard calibration fitting.

---

## 4. Active Pre-Acquisition Governance Blockers & Open Items

Physical acquisition of new external speech data remains governed by **Gate 2A = CLOSED**:

### 4.1 Primary Acquisition Blockers

| Blocker ID | Affected Component | Root Cause Description | Governance Impact | Operative Status |
| :--- | :--- | :--- | :--- | :---: |
| **D1-LIC** | Kathbath Dataset | Web evidence confirms official dataset packaging and labels are CC0 ("no rights reserved"). AI4Bharat disclaims ownership of the underlying raw IndicCorp text. VEYLIX calibration claims audio-only/label-only use (which does not require the underlying text rights). | Kathbath audio-only CAL-FIT admission is legally cleared. | **CONDITIONALLY_RESOLVED / SCOPE_QUALIFIED** |
| **D1-SPK** | Kathbath Speakers | `FINAL_TEST_KATHBATH_UNIQUE_SPEAKER_COUNT = 457` distinct known Kathbath speaker IDs, plus 1 'unannotated' speaker record, yielding a 458 total speaker count field. The unannotated record cannot participate in ID-based proof until its identity is resolved. Calibration admission requires deterministic proof of the invariant: `candidate speaker IDs INTERSECT 457 known FINAL_TEST Kathbath speaker IDs = EMPTY`. Speaker-disjointness is an independent partition constraint and does not constitute legal clearance. | Zero Kathbath candidate speakers may be admitted to CAL-FIT without verified disjointness against the 457 known IDs. | **NOT_YET_VERIFIED** |
| **D6** | Sanskrit Genuine Sourcing | Candidate `prathoshap/sushrota-sanskrit-asr-data` has 4-field schema (`[audio, text, duration, source]`); speaker-disjointness cannot be established from currently published metadata alone. The dataset is mixed-source and cannot be treated wholesale as bona-fide human speech for CAL-FIT because the published dataset contains a documented synthetic `tts_aug` subset. Published documentation does not establish that the consent scope specifically includes anti-spoofing / voice-biometric / fraud-risk evaluation. Sourcing paths: Path A (Kathbath Sanskrit post-D1), Path B1 (Vāksañcayaḥ — IIT Bombay, CC BY-NC 4.0; internal corpus speaker-disjoint splits are explicitly distinguished from cross-dataset disjointness against FINAL_TEST, which remains unproven), and Path C (formal Sanskrit exclusion from CAL-FIT). | Genuine human Sanskrit speech cannot be admitted to CAL-FIT under current metadata. Requires formal Project Owner Path decision. | **OWNER_DECISION_REQUIRED** |

### 4.2 Secondary Pre-Acquisition Open Items

| Item ID | Affected Component | Description | Governance Impact | Operative Status |
| :--- | :--- | :--- | :--- | :---: |
| **SC-1** | Hindi ITTS VITS | `ai4bharat/vits-hi-itts-base` repository contains an empty README (0 bytes), no license file, and zero architecture metadata on Hugging Face (explicitly distinguished from `ai4bharat/vits_rasa_13`). | Generator cannot be admitted to CAL-VERIFY. | **UNRESOLVED / BLOCKED** |
| **SC-2** | Kani TTS Urdu | `mahwizzzz/kani-tts-400m-ur` (Apache-2.0). Declared training dataset is `mahwizzzz/UAT` (20,444 rows samples, Hugging Face). While suitable for VEYLIX spoof-generation use, UAT speaker/consent provenance, exact audio sourcing, and specific dataset licensing remain unresolved. | Supply-chain integrity partially evidenced; calibration fitting barred until external clarification of UAT provenance. | **UNRESOLVED / PARTIALLY_EVIDENCED** |
| **SC-3** | Vāgdhenu Checkpoint | `prathoshap/vagdhenu` PyTorch `.pt` pickle checkpoint deserialization safety; static policy review PASS; physical runtime `weights_only=True` load in sandbox unverified. Safetensors not available. | Cannot be loaded in runtime calibration environment without physical sandbox verification. | **RUNTIME_VERIFICATION_REQUIRED** |
| **AMB-06** | IndicF5 Gated Terms | `ai4bharat/IndicF5` Hugging Face repository requires gated access terms agreement and organizational approval; documented execution requires `trust_remote_code=True` which mandates formal AST security review. | Physical acquisition blocked until Project Owner Gate approval is granted and terms accepted. | **OWNER_DECISION_REQUIRED** |
| **D7b** | Indic Parler-TTS | Commercial output restrictions under GLOBE 'CC V1' data remain unresolved upstream (HF Discussion #31). | Model permanently descheduled from acquisition pipeline (`VEYLIX_PARLER_SCOPE_DECISION.md`, internal archive). Preserved in namespace to prevent blocker collision. | **INACTIVE** |
### 4.3 Orthogonal Governance Dimensions & Calibration Configuration

Readiness is modeled across orthogonal state dimensions rather than a single sequential lifecycle:
- **`LANGUAGE_SCOPE_STATUS`:** Target, candidate, or excluded language scope (`IN_SCOPE`, `FALLBACK_SCOPE`, `DEFERRED`, `OUT_OF_SCOPE`). Owned canonically by `language_scope.scope_status`.
- **`GENERATOR_STATUS`:** Generator architecture and pipeline qualification (`CANDIDATE`, `SPECIFICATION_REVIEWED`, `ACQUIRED`, `RUNTIME_VERIFIED`, `BLOCKED`, `NOT_APPLICABLE`). Owned canonically by `generator.specification_status`.
- **`GENERATOR_RIGHTS_STATUS`:** Evidence-oriented generator intellectual property review status (`UNREVIEWED`, `RESEARCH_USE_CLEARED`, `COMMERCIAL_USE_CLEARED`, `AMBIGUOUS`, `BLOCKED`, `NOT_APPLICABLE`). Owned canonically by `generator.rights_status`.
- **`SOURCE_STATUS`:** Genuine speech corpus candidate qualification (`CANDIDATE`, `AUDITED`, `APPROVED`, `BLOCKED`).
- **`SOURCE_RIGHTS_STATUS`:** Evidence-oriented genuine source dataset licensing status (`UNREVIEWED`, `RESEARCH_USE_CLEARED`, `COMMERCIAL_USE_CLEARED`, `AMBIGUOUS`, `BLOCKED`). Owned canonically by `genuine_reference_population.rights_status`.
- **`ATTACK_RIGHTS_STATUS`:** Evidence-oriented attack speech corpus / replay recording licensing and permission status (`UNREVIEWED`, `RESEARCH_USE_CLEARED`, `COMMERCIAL_USE_CLEARED`, `AMBIGUOUS`, `BLOCKED`). Owned canonically by `attack_population.rights_status`.
- **`INTENDED_USE_SCOPE`:** Explicit operational scope declared before acquisition (`RESEARCH_ONLY`, `DUAL_USE_EVALUATION`, `COMMERCIAL_INFERENCE`). Owned canonically by `intended_use.scope`.
- **`INTERNAL_SPEAKER_DISJOINTNESS_STATUS`:** Speaker/data disjointness between internal corpus splits (`NOT_CHECKED`, `VERIFIED`, `LEAKAGE_DETECTED`, `NOT_ESTABLISHABLE`, `NOT_APPLICABLE`). Owned canonically by `genuine_reference_population.internal_speaker_disjointness_status`.
- **`CROSS_DATASET_SPEAKER_DISJOINTNESS_STATUS`:** Speaker/data disjointness of genuine reference speakers against frozen `FINAL_TEST`. Values: `NOT_CHECKED`, `VERIFIED`, `LEAKAGE_DETECTED`, `NOT_ESTABLISHABLE`. Owned canonically by `genuine_reference_population.cross_dataset_speaker_disjointness_status`.
- **`ATTACK_IDENTITY_DISJOINTNESS_STATUS`:** Speaker identity disjointness of cloned, target, or source identities in attack populations against frozen `FINAL_TEST`. Values: `NOT_CHECKED`, `VERIFIED`, `LEAKAGE_DETECTED`, `NOT_ESTABLISHABLE`, `NOT_APPLICABLE`. Owned canonically by `attack_population.attack_identity_status`.
*(Rule: Internal dataset split separation is NOT proof of cross-dataset `FINAL_TEST` separation. Furthermore, acoustic embeddings are NOT ground-truth speaker identity).*
- **`GENERATOR_DISJOINTNESS_STATUS`:** Generator architecture and model family disjointness of calibration attacks against frozen `FINAL_TEST` generator families. Values: `NOT_CHECKED`, `VERIFIED`, `LEAKAGE_DETECTED`, `NOT_ESTABLISHABLE`, `NOT_APPLICABLE`. Owned canonically by `attack_population.generator_disjointness_status`.
*(Invariant: $\text{calibration\_generator\_family} \cap \text{FINAL\_TEST\_generator\_families} = \emptyset$. Rule: Do NOT infer generator independence from speaker disjointness; generator disjointness is a separate, orthogonal research-integrity property. For generators that are intentionally shared under a registered robustness experiment, mark the configuration explicitly instead of silently treating it as independent).*
- **`SAMPLE_OVERLAP_STATUS`:** Exact sample content and source path overlap verification between candidate calibration pools (both genuine reference and attack) and frozen `FINAL_TEST`. Values: `NOT_CHECKED`, `VERIFIED_ZERO`, `OVERLAP_DETECTED`, `NOT_ESTABLISHABLE`. Owned canonically by `genuine_reference_population.sample_overlap_status` and `attack_population.sample_overlap_status`.
*(Invariant: $\text{candidate\_sample\_sha\_set} \cap \text{FINAL\_TEST\_sample\_sha\_set} = \emptyset$, plus verification of canonical source/path identifiers where available. Rule: DO NOT claim data independence from SHA-256 alone. Speaker disjointness, generator disjointness, sample/content overlap, and provenance independence are separate, orthogonal dimensions).*
- **`ACQUISITION_STATUS`:** Physical byte acquisition under Gate 2A (`PRE_ACQUISITION_SPEC`, `GATE_2A_LOCKED`, `ACQUISITION_AUTHORIZED`, `ACQUIRED_STAGED`, `INGESTED`; current: `ACQUIRED = ZERO`).
- **`RUNTIME_VALIDATION_STATUS`:** Offline isolated container load safety verification (`UNTESTED`, `CONTAINER_ISOLATED`, `AST_VERIFIED`, `RUNTIME_LOAD_VERIFIED`, `FAILED`, `NOT_APPLICABLE`). Owned canonically by `generator.runtime_status`.
- **`EVALUATION_PROTOCOL_STATUS`:** Protocol readiness status for calibration/evaluation (`UNREVIEWED`, `PROTOCOL_FROZEN`, `REJECTED`). Owned canonically by `evaluation.protocol_status`.
- **`EVALUATION_STATUS`:** Out-of-sample benchmark evaluation status on `FINAL_TEST` (`UNBENCHMARKED`, `SHADOW_EVALUATED`, `BENCHMARKED_LOCKED`). Owned canonically by `evaluation.evaluation_status`.
- **`CALIBRATION_ELIGIBILITY`:** Prerequisite qualification status for parametric calibration (`BLOCKED`, `ELIGIBLE_FOR_FIT`). Derived strictly from the 10 prerequisite rules. Owned canonically by `calibration.eligibility`.
- **`CALIBRATION_STATUS`:** Parametric calibration lifecycle status (`NOT_STARTED`, `FITTING`, `CALIBRATED`, `INVALIDATED`). Owned canonically by `calibration.lifecycle_status`.

#### Normalized Calibration Configuration Governance (`CALIBRATION_CONFIGURATION`)
`CALIBRATABLE` is not a language-level property. Calibration readiness cannot be inferred from candidate availability. Calibration configurations for anti-spoofing explicitly separate genuine reference speech from structured spoof/attack populations, never merging them into a generic source population.

Every datum in the calibration schema has **EXACTLY ONE CANONICAL OWNER**. Aggregate summary fields are explicitly designated as `DERIVED`:

- **A. `language_scope`:**
  - `language`: Target language ISO 639-1 code (e.g. `hi`, `bn`, `ta`).
  - `scope_status`: Language inclusion within target scope, candidate scope, or excluded scope (`ACTIVE_SCOPE`, `FALLBACK_SCOPE_APPROVED`, `EXCLUDED`, `UNSUPPORTED`).
- **B. `genuine_reference_population`:**
  - `population_id`: Unique identifier for the bona-fide human speech corpus and partition.
  - `provenance_status`: Verified authentic human provenance (`BONA_FIDE_HUMAN`, `UNVERIFIED`). Mandatory `BONA_FIDE_HUMAN` for genuine reference speech.
  - `speaker_status`: Authoritative speaker identity attribution and partition annotation (`VERIFIED_DISCRETE_SPEAKERS`, `UNVERIFIED_NO_SPEAKER_IDS`, `SYNTHETIC_METADATA_ONLY`).
  - `internal_speaker_disjointness_status`: Disjointness between internal corpus splits (`NOT_CHECKED`, `VERIFIED`, `LEAKAGE_DETECTED`, `NOT_ESTABLISHABLE`).
  - `cross_dataset_speaker_disjointness_status`: Verified speaker disjointness against frozen `FINAL_TEST` (`NOT_CHECKED`, `VERIFIED`, `LEAKAGE_DETECTED`, `NOT_ESTABLISHABLE`).
  - `sample_overlap_status`: Exact sample content and path overlap verification against `FINAL_TEST` (`NOT_CHECKED`, `VERIFIED_ZERO`, `OVERLAP_DETECTED`, `NOT_ESTABLISHABLE`).
  - `rights_status` *(Canonical Owner for Source Dataset Rights)*: Evidence-oriented rights clearance evaluated against `intended_use.scope` (`UNREVIEWED`, `RESEARCH_USE_CLEARED`, `COMMERCIAL_USE_CLEARED`, `AMBIGUOUS`, `BLOCKED`).
  - `artifact_status`: Checksum-verified audio packaging and hash lock (`UNVERIFIED`, `HASH_LOCKED`, `CORRUPTED`).
  - `artifact_sha256`: Concrete hex SHA-256 digest of reference audio packaging (mandatory if `artifact_status == HASH_LOCKED`).
  - `artifact_size`: Byte size of reference audio packaging (mandatory if `artifact_status == HASH_LOCKED`).
  - `artifact_identifier`: File/manifest identifier (e.g. tarball name or relative path).
- **C. `attack_population`:**
  - `population_id`: Unique identifier for the structured spoof/attack population or generated split.
  - `attack_mechanism` *(Canonical Owner)*: Declared spoof/attack mechanism (`TTS`, `VC`, `NAC_RESYNTHESIS`, `REPLAY`, `OTHER`).
  - `generator_id`: Pinned generator model identifier resolving to canonical generator record, or `NOT_APPLICABLE` (for physical acoustic replay without a generative DSP step).
  - `generator_family`: Architectural model family of generator (e.g. `VITS`, `F5_TTS`, `FASTSPEECH2`, `DIFFUSION`, `ACOUSTIC_REPLAY`, `OTHER`).
  - `generator_disjointness_status`: Generator family disjointness against `FINAL_TEST` generator families (`NOT_CHECKED`, `VERIFIED`, `LEAKAGE_DETECTED`, `NOT_ESTABLISHABLE`, `NOT_APPLICABLE`).
  - `sample_overlap_status`: Exact sample content and path overlap verification against `FINAL_TEST` (`NOT_CHECKED`, `VERIFIED_ZERO`, `OVERLAP_DETECTED`, `NOT_ESTABLISHABLE`).
  - `lineage_overlap_status`: Attack reference conditioning and derived waveform lineage disjointness against `FINAL_TEST` (`NOT_CHECKED`, `VERIFIED_ZERO`, `LEAKAGE_DETECTED`, `NOT_ESTABLISHABLE`).
  - `rights_status` *(Canonical Owner for Attack Population Rights)*: Evidence-oriented rights clearance for attack speech corpus/recordings (`UNREVIEWED`, `RESEARCH_USE_CLEARED`, `COMMERCIAL_USE_CLEARED`, `AMBIGUOUS`, `BLOCKED`). Evaluates replay recording rights or generated attack corpus licensing.
  - `attack_provenance`: Structured provenance specification:
    - `provenance_type`: Categorical lineage type (`SYNTHETIC_TTS`, `VOICE_CONVERSION`, `NEURAL_CODEC_RESYNTHESIS`, `ACOUSTIC_REPLAY`, `OTHER`).
    - `source_ids`: Target/source speaker or audio IDs used for cloning/conversion, or `NOT_APPLICABLE`.
    - `conditioning_speaker_ids`: Reference conditioning speaker IDs for TTS/prompt synthesis, or `NOT_APPLICABLE`.
    - `derived_from_sample_ids`: Waveform/sample IDs used to derive or transcode attacks, or `NOT_APPLICABLE`.
    - `derived_from_waveforms`: Hashes of raw waveforms used for derivation, or `NOT_APPLICABLE`.
    - `source_dataset_lineage`: Upstream source corpus path lineage, or `NOT_APPLICABLE`.
    - `generator_revision`: Immutable commit/hash of generator, or `NOT_APPLICABLE`.
    - `inference_config`: Generation parameters / temperature / steps, or `NOT_APPLICABLE`.
    - `environment_id`: Execution environment or recording room acoustic ID, or `NOT_APPLICABLE`.
    - `seed`: Pseudo-random generation seed, or `NOT_APPLICABLE`.
    - `vocoder_revision`: Neural vocoder checkpoint revision, or `NOT_APPLICABLE`.
    - `output_artifact_sha256`: Digest of generated output before ingestion.
    - `playback_device`: Replay physical playback hardware, or `NOT_APPLICABLE`.
    - `transducer`: Loudspeaker / transducer model, or `NOT_APPLICABLE`.
    - `microphone`: Re-recording microphone model, or `NOT_APPLICABLE`.
    - `recording_environment`: Acoustic space specification (e.g. anechoic, office), or `NOT_APPLICABLE`.
    - `recording_chain`: ADC / pre-amp capture specifications, or `NOT_APPLICABLE`.
  - `attack_identity_status` *(Canonical Owner)*: Identity disjointness of cloned, target, or source speakers against `FINAL_TEST` when applicable (`NOT_CHECKED`, `VERIFIED`, `LEAKAGE_DETECTED`, `NOT_ESTABLISHABLE`, `NOT_APPLICABLE`). *(Rule: Never treat acoustic embeddings/x-vectors as ground-truth speaker identity).*
  - `artifact_status`: Checksum-verified audio packaging and hash lock (`UNVERIFIED`, `HASH_LOCKED`, `CORRUPTED`).
  - `artifact_sha256`: Concrete hex SHA-256 digest of attack audio packaging (mandatory if `artifact_status == HASH_LOCKED`).
  - `artifact_size`: Byte size of attack audio packaging (mandatory if `artifact_status == HASH_LOCKED`).
  - `artifact_identifier`: File/manifest identifier.
  *(Conditional Rules & Research-Integrity Invariants:
    - `IF attack_mechanism in {TTS, VC, NAC_RESYNTHESIS, OTHER}`: `generator_id` MUST resolve to the canonical generator record.
    - `IF attack_mechanism == REPLAY and no generative DSP is used`: `generator_id = NOT_APPLICABLE`.
    - Canonical generator tuple must be internally consistent: `generator_id` $\leftrightarrow$ `canonical_model_id` $\leftrightarrow$ `model_artifact_revision` $\leftrightarrow$ `source_repository` $\leftrightarrow$ `source_repository_commit`.
    - `calibration_generator_family` $\cap$ `FINAL_TEST_generator_families` = $\emptyset$ (unless explicitly declared under a registered robustness experiment).
    - `candidate_sample_sha_set` $\cap$ `FINAL_TEST_sample_sha_set` = $\emptyset$, corroborated with canonical source/path identifier checks.
    - Attack-Reference & Conditioning Invariant: `FINAL_TEST` speakers must never be used as VC cloning sources, TTS conditioning material, or prompt references; `FINAL_TEST` waveforms must never be derived into attack artifacts.
    - Research-Integrity Rule: Do not infer generator disjointness from speaker disjointness; do not infer data independence from SHA-256 alone.
    - Spoof attack populations are NOT required to be bona-fide human).*
- **D. `generator`:**
  - `canonical_model_id`: Canonical identifier for the model family or `NOT_APPLICABLE`.
  - `generator_family`: Architectural model family (e.g. `VITS`, `F5_TTS`, `FASTSPEECH2`, `DIFFUSION`), or `NOT_APPLICABLE`.
  - `underlying_model_lineage`: Foundation architecture / base checkpoint lineage identity (e.g. `coqui_vits_foundation_v1`), or `NOT_APPLICABLE`.
  - `model_artifact_revision`: Immutable model-artifact revision (prefer 40-character repository commit SHA; mutable tags like `main`, `latest`, or unpinned labels are not sufficient; if a tag was requested: `requested_revision = tag`, `resolved_immutable_revision = 40-char SHA` or equivalent immutable ID; never conflate `MODEL_ARTIFACT` revision with `SOURCE_REPOSITORY` commit) or `NOT_APPLICABLE`.
  - `source_repository`: Source code repository URI or `NOT_APPLICABLE`.
  - `source_repository_commit`: Git commit SHA (40-char hex) only when source code is actually pinned to Git; else `UNPINNED` or `NOT_APPLICABLE`.
  - `specification_status`: Identity, specification, architecture, and lineage review status (`UNREVIEWED`, `SPECIFICATION_REVIEWED`, `REJECTED`, `NOT_APPLICABLE`).
  - `rights_status` *(Canonical Owner for Generator Rights)*: Evidence-oriented rights clearance for model/weights (`UNREVIEWED`, `RESEARCH_USE_CLEARED`, `COMMERCIAL_USE_CLEARED`, `AMBIGUOUS`, `BLOCKED`, `NOT_APPLICABLE`).
  - `runtime_status`: Offline isolated container execution and checkpoint load safety status (`UNTESTED`, `RUNTIME_LOAD_VERIFIED`, `FAILED`, `NOT_APPLICABLE`).
  - `artifact_status`: Checksum-verified model weights hash lock (`HASH_LOCKED`, `UNVERIFIED`, `NOT_APPLICABLE`).
  - `artifact_sha256`: Concrete hex SHA-256 digest of model checkpoint weights (mandatory if `artifact_status == HASH_LOCKED`).
  - `artifact_size`: Byte size of model checkpoint weights (mandatory if `artifact_status == HASH_LOCKED`).
  - `artifact_identifier`: Checkpoint file name / weights bundle identifier.
- **E. `stress_transforms`:**
  - `stress_transforms`: Ordered list of acoustic channel/codec perturbation stages (`NONE`, `OPUS`, `AMR_WB`, `G711`, `NEURAL_CODEC`, `CHANNEL_DEGRADATION`, `REVERBERATION`, `OTHER`). Examples: `[]`, `[OPUS]`, `[OPUS, CHANNEL_DEGRADATION]`, `[AMR_WB, REVERBERATION]`.
  *(Orthogonality Invariant: Stress transforms and attack mechanisms are orthogonal dimensions. Both may coexist in the same configuration. Multi-stage degradation lists are permitted. Examples of valid combinations: `TTS + []`, `TTS + [OPUS]`, `VC + [AMR_WB]`, `REPLAY + [CHANNEL_DEGRADATION]`, `TTS + [OPUS, CHANNEL_DEGRADATION]` where protocol permits them).*
- **F. `intended_use`:**
  - `scope`: Declared operational boundary (`RESEARCH_ONLY`, `DUAL_USE_EVALUATION`, `COMMERCIAL_INFERENCE`).
  - `rights_verification` *(Derived)*: Sole intended-use rights gate. Derived evaluation of **applicable** rights dimensions: `generator.rights_status` (when applicable) + `genuine_reference_population.rights_status` + `attack_population.rights_status` against `intended_use.scope` (`VERIFIED`, `UNVERIFIED`, `BLOCKED`). For REPLAY with no generator: `generator.rights_status = NOT_APPLICABLE`, and the derivation evaluates only the applicable genuine reference and attack population rights. All applicable rights dimensions must clear `intended_use.scope`.
- **G. `evaluation`:**
  - `protocol_status`: Non-test evaluation protocol qualification status (`UNREVIEWED`, `PROTOCOL_FROZEN`, `REJECTED`). Requires calibration/evaluation populations identified, metrics frozen, and acceptance criteria frozen.
  - `evaluation_status`: Out-of-sample benchmark evaluation status on `FINAL_TEST` (`UNBENCHMARKED`, `SHADOW_EVALUATED`, `BENCHMARKED_LOCKED`).
  - `final_test_consumption_status`: Workflow status on frozen `FINAL_TEST` (`UNCONSUMED`, `BENCHMARK_CONSUMED_LOCKED`).
  *(Downstream Workflow Invariants:
    - `FINAL_TEST_USAGE_POLICY = BENCHMARK_ONLY`
    - `FINAL_TEST_THRESHOLD_TUNING = FORBIDDEN`
    - `FINAL_TEST_PRE_CALIBRATION_CONSUMPTION = FORBIDDEN`
    - Final benchmark execution advances `final_test_consumption_status` from `UNCONSUMED` to `BENCHMARK_CONSUMED_LOCKED`. This transition is downstream and does NOT alter or invalidate `CALIBRATION_ELIGIBILITY`.
    - Downstream sequence: `CALIBRATION_ELIGIBILITY` $\longrightarrow$ `FIT` $\longrightarrow$ `FREEZE CONFIGURATION` $\longrightarrow$ `FINAL_TEST` $\longrightarrow$ `FINAL BENCHMARK`).*
- **H. `calibration`:**
  - `eligibility` *(Derived Prerequisite State)*: Prerequisite qualification state derived from the 10 prerequisites (`BLOCKED`, `ELIGIBLE_FOR_FIT`).
  - `lifecycle_status`: Parametric calibration lifecycle outcome (`NOT_STARTED`, `FITTING`, `CALIBRATED`, `INVALIDATED`).

#### Explicitly Marked Derived Fields (No Duplicate Storage)
- **`attack_mechanism_mirror`:** `DERIVED` from canonical `attack_population.attack_mechanism`.
- **`speaker_integrity_status`:** `DERIVED` from `genuine_reference_population.cross_dataset_speaker_disjointness_status` and `attack_population.attack_identity_status`.
- **`generator_disjointness_verified`:** `DERIVED` from canonical `attack_population.generator_disjointness_status`.
- **`sample_overlap_cleared`:** `DERIVED` from `genuine_reference_population.sample_overlap_status` and `attack_population.sample_overlap_status`.
- **`attack_lineage_overlap_verified_zero`:** `DERIVED` from canonical `attack_population.lineage_overlap_status`.
- **`artifact_integrity_status`:** `DERIVED` from `genuine_reference_population.artifact_status`, `attack_population.artifact_status`, and `generator.artifact_status`.
- **`intended_use_rights_verified`:** `DERIVED` from applicable dimensions of `generator.rights_status`, `genuine_reference_population.rights_status`, `attack_population.rights_status`, and `intended_use.scope`.

#### Exact Derived Calibration Eligibility Predicate (10 Prerequisites)
`CALIBRATION_ELIGIBILITY` is strictly a derived property and prerequisite state. It cannot depend on its own outcome or on `calibration.lifecycle_status`. `FINAL_TEST` is strictly downstream and does NOT determine calibration eligibility.

- **`BLOCKED`:** One or more prerequisites failed, unverified, or unresolved.
- **`ELIGIBLE_FOR_FIT`:** Derived status; achieved if and only if **EXACTLY 10 prerequisites** pass:
  1. **Language scope valid:** Target language is in active scope or approved fallback scope (`language_scope.scope_status in {ACTIVE_SCOPE, FALLBACK_SCOPE_APPROVED}`).
  2. **Generator specification/provenance valid:** Generator identity, specification, architecture, and lineage reviewed (`generator.specification_status == SPECIFICATION_REVIEWED` or `NOT_APPLICABLE` for non-generative attacks such as replay). *(Rights are evaluated separately under Item 5; no rights duplication).*
  3. **Genuine reference population qualified:** Bona-fide human provenance proven (`genuine_reference_population.provenance_status == BONA_FIDE_HUMAN`), speaker metadata verified (`genuine_reference_population.speaker_status == VERIFIED_DISCRETE_SPEAKERS`), audio packaging hash-locked (`genuine_reference_population.artifact_status == HASH_LOCKED` with `artifact_sha256` present), and sample overlap verified zero (`genuine_reference_population.sample_overlap_status == VERIFIED_ZERO`). *(Rights are evaluated separately under Item 5; no rights duplication).*
  4. **Attack population qualified:** Attack mechanism classified (`attack_population.attack_mechanism`), structured provenance documented per conditional mechanism rules, audio integrity verified (`attack_population.artifact_status == HASH_LOCKED` with `artifact_sha256` present), and sample overlap verified zero (`attack_population.sample_overlap_status == VERIFIED_ZERO`). Spoof attack populations are not required to be bona-fide human.
  5. **Intended-use rights verified:** Sole intended-use rights gate: All applicable rights dimensions (`generator.rights_status` [when applicable] + `genuine_reference_population.rights_status` + `attack_population.rights_status`) clear `intended_use.scope` (`intended_use.rights_verification == VERIFIED`). For replay without a generator, `generator.rights_status == NOT_APPLICABLE` and only applicable rights are evaluated.
  6. **Genuine cross-dataset speaker disjointness verified:** Zero speaker leakage between genuine reference population and `FINAL_TEST` (`genuine_reference_population.cross_dataset_speaker_disjointness_status == VERIFIED`).
  7. **Attack identity and generator disjointness verified when applicable:** Zero cloning/source/target identity leakage against `FINAL_TEST` (`attack_population.attack_identity_status in {VERIFIED, NOT_APPLICABLE}`) and zero generator family overlap with `FINAL_TEST` (`attack_population.generator_disjointness_status in {VERIFIED, NOT_APPLICABLE}`).
  8. **Artifact integrity and zero sample/lineage overlap verified:** All reference audio, attack audio, and generator weights (where applicable) are hash-locked with concrete SHA-256 digests present (`genuine_reference_population.artifact_status == HASH_LOCKED` with `artifact_sha256`; `attack_population.artifact_status == HASH_LOCKED` with `artifact_sha256`; `generator.artifact_status in {HASH_LOCKED, NOT_APPLICABLE}` with `artifact_sha256` when applicable); candidate sample SHA sets, paths, and IDs have zero overlap with `FINAL_TEST` (`sample_overlap_cleared == VERIFIED_ZERO`); and attack conditioning and derived waveforms have zero lineage overlap with `FINAL_TEST` (`attack_lineage_overlap_verified_zero == VERIFIED_ZERO`).
  9. **Runtime prerequisites verified when applicable:** Generator and neural inference pipeline verified in isolated container (`generator.runtime_status in {RUNTIME_LOAD_VERIFIED, NOT_APPLICABLE}`). *(Not required for pure acoustic replay when no generator exists).*
  10. **Evaluation protocol ready (`EVALUATION_PROTOCOL_READY`):** Calibration/evaluation populations identified, metrics frozen, acceptance criteria frozen, and non-test evaluation protocol validated (`evaluation.protocol_status == PROTOCOL_FROZEN`).

*(Lifecycle Distinction: `CALIBRATION_ELIGIBILITY` is a prerequisite state (`BLOCKED` | `ELIGIBLE_FOR_FIT`). `CALIBRATION_STATUS` is a separate lifecycle outcome (`NOT_STARTED` | `FITTING` | `CALIBRATED` | `INVALIDATED`). Parametric calibration fitting cannot commence unless `CALIBRATION_ELIGIBILITY == ELIGIBLE_FOR_FIT` under an authorized and opened Gate 2A. `FINAL_TEST` consumption for benchmark evaluation occurs strictly downstream and does not retroactively alter `CALIBRATION_ELIGIBILITY`).*

#### Fallback Calibration Language Scope
Under Path C (formal Sanskrit exclusion), the calibration scope is defined as the:
> **11-language fallback calibration scope, subject to independent per-language generator, data-source, rights, provenance, and speaker-disjointness clearance:**
> Bengali (`bn`), Gujarati (`gu`), Hindi (`hi`), Kannada (`kn`), Malayalam (`ml`), Marathi (`mr`), Odia (`or`), Punjabi (`pa`), Tamil (`ta`), Telugu (`te`), Urdu (`ur`).

- **Sanskrit (`sa`):** Excluded from CAL-FIT under Path C (`TARGET_LANGUAGE` only; not `CALIBRATABLE`).
- **Urdu (`ur`):** Unresolved / not yet cleared (`TARGET_LANGUAGE` and candidate identified, but training provenance unresolved under SC-2; not `SOURCE_CLEARED` or `CALIBRATABLE`).
- **Operational Reality:** No language is currently `ACQUIRED`, `RUNTIME_VALIDATED`, or `CALIBRATABLE` (`ACQUIRED = ZERO`). The 11 languages represent an intended fallback scope, not implemented or operational calibration sets.

---

## 5. Historical vs Current Reconciliation Records

To preserve historical audit evidence while establishing unambiguous current truth:

### Record DATA-H01: FINAL_TEST Sample Count
- **Historical artifact:**
  `FINAL_TEST = 400 samples` (referenced in exploratory planning notes).
- **Current authoritative value:**
  `FINAL_TEST = 2,050 samples` (1,610 genuine, 440 spoof, 458 distinct speakers).
- **Reason:**
  400 refers to external benchmark subsets in `research/data/external/subsets/` (`asvspoof5_a09_a16_400`, `in_the_wild_400`, `lrlspoof_400`). The authoritative locked benchmark partition in `research/data/calibration/manifest.csv` contains exactly 2,050 samples.

### Record DATA-H02: DEV_CALIBRATION Usability
- **Historical artifact:**
  `DEV_CALIBRATION is ready for calibration fitting.`
- **Current authoritative value:**
  `DEV_CALIBRATION = BLOCKED_CONTAMINATED and UNCHANGED DURING R3.x` (2,411 samples: 1,211 genuine, 1,200 spoof, 77 speakers).
- **Reason:**
  Empirical verification demonstrated 56 of 77 speakers (72.73%) in `DEV_CALIBRATION` overlap with `FINAL_TEST`, causing severe speaker contamination and disqualifying it from parametric calibration fitting.

### Record DATA-H03: Kathbath FINAL_TEST Speaker Count Reconciliation
- **Historical artifact:**
  `Kathbath FINAL_TEST speaker overlap = 229` (noisy subset) or `230` (clean subset).
- **Current authoritative value:**
  `FINAL_TEST_KATHBATH_UNIQUE_SPEAKER_COUNT = 457` unique Kathbath speakers across 1,492 samples in `FINAL_TEST`. Separately, candidate calibration overlap is `D1_SPK_CANDIDATE_CALIBRATION_OVERLAP = NOT_YET_VERIFIED`.
- **Reason & Extraction Methodology:**
  1. *Primary Metadata Extraction:* In canonical evaluation manifest [`research/data/calibration/manifest.csv`](../research/data/calibration/manifest.csv), column `speaker_group == 'kathbath_eval'` yields exactly 1,492 samples. Within this group, `noise_condition == 'clean'` yields 759 samples (230 unique speakers) and `noise_condition == 'noisy'` yields 733 samples (229 unique speakers). Inter-condition overlap is exactly 2 speakers (`{'346', '532'}`), yielding $230 + 229 - 2 = 457$ unique Kathbath speakers (SHA-256 `1709ae6e302ede9c1a0ecba486a28c6832c4a541f7f4e921e62fde70aff9c85f`).
  2. *Secondary Consistency Check:* Path matching `audio_path.str.contains('kb_data|kathbath', case=False)` yields the exact same 1,492 samples (100% equivalence with canonical metadata).
  3. *Total Population Accounting:* Non-Kathbath samples (`speaker_group == 'eval_mixed'`, 558 samples) carry 1 unique speaker ID (`'unannotated'`), constituting the full 458-speaker `FINAL_TEST` pool (SHA-256 `ee9d1771d45a76be23badcdfb3010adc00edeb7f58716e270479de1ef6b45811`).
  *Invariant:* Candidate calibration speakers must satisfy $\text{candidate\_calibration\_speakers} \cap \text{FINAL\_TEST\_Kathbath\_speakers (457)} = \emptyset$. The population count (457) must not be confused with candidate calibration overlap.

### Record DATA-H04: FINAL_TEST Multilingual & Indic Spoof Evidence Reconciliation
- **Historical artifact:**
  1. Early exploratory reports claiming *"zero local Indic spoof audio exists"* or *"0 of 559 spoof evaluation samples are Indic"*.
  2. Pitch/marketing assertions claiming *"12-language Indic anti-spoof validation"* or *"all 12 languages supported"*.
- **Current authoritative value:**
  Canonical manifest [`research/data/calibration/manifest.csv`](../research/data/calibration/manifest.csv) (`split == 'FINAL_TEST'`) contains exactly **60 labelled Indic spoof samples** across 4 languages (Hindi: 20, Kannada: 15, Tamil: 13, Telugu: 12). The remaining 8 target Indic languages have zero spoof samples. Genuine Indic speech comprises **1,492 samples** across 12 languages (Kathbath).
- **Reason:**
  Early manual reports overlooked the 60 Indic spoof rows in `eval_mixed` / `FINAL_TEST` or over-generalized the absence of spoof samples in 8 languages to mean all 12 had zero. Conversely, system target scope was conflated with demonstrated spoof validation. Both errors are resolved by grounding claims strictly in physical manifest rows, explicitly separating Language Target Scope, Language Data Presence, and Language Spoof Validation.

### Record DATA-H05: Cross-Split Utterance & Lineage Overlap (DiffWave & Realhuman)
- **Historical artifact:**
  `Zero utterance leakage between DEV_CALIBRATION and FINAL_TEST (0 SHA-256 collisions, 0 path collisions).`
- **Current authoritative value:**
  `ACOUSTIC_UTTERANCE_LEAKAGE_DETECTED`. Exactly 5 DiffWave spoof utterances and 10 Realhuman genuine utterances are physically shared across splits in resampled or transcoded formats, and 12 base LibriSpeech prompts (including 7 conditioning references) cross the split boundary.
- **Reason:**
  Early leakage checks evaluated only exact file path strings and byte SHA-256 hashes. Resampling from 24 kHz IEEE Float32 to 16 kHz PCM WAV altered byte hashes without breaking underlying utterance identity. Primary provenance manifests (`audio/evaluation_v2/source_manifest.csv` (local research asset, excluded from Git) and LibriSeVoc file naming conventions) conclusively prove shared acoustic origin.

### Record DATA-H06: Intra-FINAL_TEST Twin & Duplicate Redundancy
- **Historical artifact:**
  `FINAL_TEST comprises 2,050 fully independent audio samples.`
- **Current authoritative value:**
  `INTRA_PARTITION_REDUNDANCY_DOCUMENTED`. Contains 50 synthetic MP3/WAV transcoded twin pairs (100 samples) and 40 genuine Realhuman duplicate pairs (80 samples).
- **Reason:**
  During Phase 1/2B benchmark staging, both MP3 and WAV versions of 50 synthetic Indic clips were ingested, and normalized `realhuman_001`–`040` clips were ingested alongside unnormalized `real_001`–`040` clips. The population is frozen and immutable, but redundancy must be accounted for in scientific reporting.

### Record DATA-H07: nes2net_large_attack_677 Container Misattribution
- **Historical artifact:**
  `All 558 samples in nes2net_large_attack_677 are spoof attacks.`
- **Current authoritative value:**
  `CONTAINER_HETEROGENEOUS`. Contains 440 spoof samples and 118 genuine human speech recordings (including genuine microphone recordings `genuine_mic_1`–`5`).
- **Reason:**
  `nes2net_large_attack_677` was an internal test staging container ([`tests/results/nes2net_large_attack_manifest.csv`](../tests/results/nes2net_large_attack_manifest.csv)), not an external attack corpus. Labeling genuine human speech as part of an "attack" dataset was a legacy metadata misnomer.

### Record DATA-H08: Unannotated Speakers and Unlabeled Generators Reality
- **Historical artifact:**
  `Evaluation spoof samples are generated by specific commercial APIs (ElevenLabs, Bark, PlayHT, EdgeTTS).`
- **Current authoritative value:**
  `GENERATOR_STATUS = UNKNOWN (218 samples); SPEAKER_STATUS = UNANNOTATED (558 samples)`.
- **Reason:**
  No generation run logs, API configs, prompt texts, or speaker registries exist for these samples. Primary manifest `audio/evaluation_v2/source_manifest.csv` (local research asset, excluded from Git) explicitly marks `generator = UNKNOWN`. Imputing specific TTS engines based on hearsay or filename patterns violates research integrity.



