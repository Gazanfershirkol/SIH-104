# Veylix Phase 4A Research Report: Hugging Face Dataset Audit & Sampling Policy

**Phase**: Phase 4A.1 — HF-Backed Validation & Calibration Foundation  
**Date**: September 24, 2026 (Updated Phase 4A.1)  
**Auditor**: Senior AI/ML & Speech Anti-Spoofing Research Team  
**Scope**: In-depth audit of Hugging Face external candidate datasets for Veylix external validation, stress testing, and calibration pipelines.  
**Classification**: Research Governance & Dataset Forensic Audit  

---

## 1. Executive Summary & Download Policy

The primary objective of Phase 4A.1 is to establish an external data evaluation framework that prevents contamination, respects data licensing, enforces speaker disjointness, and separates calibration from final evaluation.

### Strict Download Policy
1. **Zero Blind Bulk Downloads**: Downloading hundreds of gigabytes (e.g., ASVspoof5 at 142 GB, LRLspoof multi-part archives, or Kathbath at 1,684 hours) without a targeted sampling plan is strictly prohibited.
2. **Metadata-First Inspection**: Every candidate source is inspected at the repository and manifest level prior to downloading raw waveforms.
3. **Representative Sampling Plans**: Subsets must be sampled to maintain balance across:
   - Target languages (specifically Indic vs English)
   - Attack families and synthesis generators
   - Acoustic channels and lossy codecs
   - Speaker disjointness (guaranteeing 0% overlap with `FINAL_TEST`)
4. **Strict Provenance Integrity**: Every acquired file must be recorded with its cryptographic SHA-256 digest, original source URL/repository, upstream split, speaker identifier, and generator metadata. Renaming that obscures upstream lineage is strictly forbidden.
5. **Hard Stop Condition**: No dataset may be downloaded or materialized where license terms are conflicting/unresolved, access is unauthorized, split semantics are ambiguous, or provenance is unclear.

---

## 2. In-Depth Audit of Hugging Face Sources

```
Candidate Datasets Evaluated
├── 1. LRLspoof      [lab260/LRLspoof]           -> PRELIMINARY_SOURCE_AUDITED (MIT, Spoof-only, 66 languages)
├── 2. Kathbath      [ai4bharat/Kathbath]        -> PRELIMINARY_SOURCE_AUDITED (LICENSE_STATUS=CONFLICTING_METADATA)
├── 3. RTCFake       [JunXueTech/RTCFake]        -> PRELIMINARY_SOURCE_AUDITED (CC-BY-NC-4.0, ACCESS_STATUS=PENDING)
├── 4. In-The-Wild   [mueller91/In-The-Wild]     -> PRELIMINARY_SOURCE_AUDITED (CC-BY-SA-4.0, 58 public figures)
├── 5. ASVspoof5     [jungjee/asvspoof5]         -> Dev: PRELIMINARY_SOURCE_AUDITED; Eval: FORBIDDEN
└── 6. NAC Synthesis [Internal Architecture]     -> VEYLIX-GENERATED-NAC-RESYNTHESIS (CALIBRATION-NAC & EXTERNAL-NAC)
```

---

### Dataset 1: LRLspoof

| Attribute | Specification / Audit Record |
| :--- | :--- |
| **Canonical Dataset Name** | LRLspoof (Low-Resource Language Spoofing Corpus) |
| **Hugging Face Repository** | [`lab260/LRLspoof`](https://huggingface.co/datasets/lab260/LRLspoof) |
| **Original Paper** | *"When Spoof Detectors Travel: Evaluation Across 66 Languages in the Low-Resource Language Spoofing Corpus"* (arXiv:2603.02364, Interspeech 2026) |
| **Original Source** | Synthetic speech synthesized using 24 open-source and commercial TTS systems conditioned on text from 66 low-resource languages. |
| **License** | **MIT License** |
| **Access Restrictions** | Publicly accessible on Hugging Face; stored as multi-part tarball (`lrl_spoof.tar.gz.part_*`). |
| **Dataset Size** | Over 1.3 million utterances; hundreds of gigabytes uncompressed. |
| **Languages** | 66 low-resource languages, including Indic languages (e.g., Assamese, Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Tamil, Telugu, Urdu). |
| **Speaker Metadata** | Synthetic voices mapped to TTS voice profiles; limited physical speaker metadata. |
| **Generator Metadata** | Explicitly recorded per sample; 24 TTS architectures documented. |
| **Attack Metadata** | Pure text-to-speech (TTS) synthesis; absence of acoustic replay or voice conversion attacks. |
| **Split Structure** | Organized hierarchically by language and model: `<language>/<tts_model>/<utterance>.wav`. |
| **Intended Veylix Use** | **EXTERNAL_VALIDATION** (Indic spoof coverage probe). |
| **Redistribution Permitted** | **Yes** (permitted under MIT License terms). |
| **Local Copies Retained** | **Yes** (research storage permitted). |
| **Contamination Status** | **`PRELIMINARY_SOURCE_AUDITED`**: Spoof-only corpus. Must NOT be used for standalone calibration. |

---

### Dataset 2: Kathbath

| Attribute | Specification / Audit Record |
| :--- | :--- |
| **Canonical Dataset Name** | Kathbath (IndicSUPERB ASR & Speech Benchmark) |
| **Hugging Face Repository** | [`ai4bharat/Kathbath`](https://huggingface.co/datasets/ai4bharat/Kathbath) |
| **Original Paper** | *"IndicSUPERB: A Speech Processing Universal Performance Benchmark for Indian Languages"* (arXiv:2208.11761) |
| **Original Source** | AI4Bharat crowdsourced speech collected across 203 Indian districts reading sentences from IndicCorp. |
| **License** | **`LICENSE_STATUS=CONFLICTING_METADATA`**: Hugging Face metadata card specifies `CC-BY-4.0`, whereas README packaging text references `CC0` ("no rights reserved"). Ingestion is **BLOCKED** until legal resolution. |
| **Access Restrictions** | **Gated Dataset**: Users must accept AI4Bharat access agreement and share contact details on Hugging Face. |
| **Dataset Size** | ~1,684 hours of audio (~120+ GB in compressed format). |
| **Languages** | 12 Indian languages: Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Sanskrit, Tamil, Telugu, Urdu. |
| **Speaker Metadata** | Rich contributor metadata: unique contributor ID, gender, age group, state, district. |
| **Generator Metadata** | **None** (100% genuine human speech). |
| **Attack Metadata** | **None** (bona fide human speech). |
| **Split Structure** | Official splits: `train`, `valid`, `test_known`, `test_unknown`. |
| **Intended Veylix Use** | **CALIBRATION** (candidate genuine cohort). |
| **Redistribution Permitted** | **Pending Legal Resolution**. |
| **Local Copies Retained** | **Yes** (permitted for internal academic research). |
| **Contamination Status** | **`PRELIMINARY_SOURCE_AUDITED`**: `FINAL_TEST` already contains 1,492 samples from 230 Kathbath speakers. Ingestion must enforce strict automated exclusion against this 230-speaker blacklist. |

---

### Dataset 3: RTCFake

| Attribute | Specification / Audit Record |
| :--- | :--- |
| **Canonical Dataset Name** | RTCFake |
| **Hugging Face Repository** | [`JunXueTech/RTCFake`](https://huggingface.co/datasets/JunXueTech/RTCFake) |
| **Original Paper** | *"RTCFake: Speech Deepfake Detection in Real-Time Communication"* (ICASSP / ACL Findings) |
| **Original Source** | Speech transmitted across real-world conferencing platforms (Zoom, Teams, Tencent Meeting) with paired studio/clean reference audio. |
| **License** | **Creative Commons Attribution-NonCommercial 4.0 International (CC-BY-NC-4.0)** |
| **Access Restrictions** | **`ACCESS_STATUS=PENDING`**: Access on Hugging Face is currently restricted to registered participants of the RTC-SDD challenge. Not publicly downloadable without challenge registration approval. |
| **Dataset Size** | ~400–600 hours depending on challenge track partition (~80–120 GB). |
| **Languages** | Primarily English and Mandarin Chinese. |
| **Speaker Metadata** | Speaker IDs indexed across conferencing sessions; paired speaker identities. |
| **Generator Metadata** | Multi-generator coverage: VITS, FastSpeech2, DiffSinger, Tacotron2. |
| **Attack Metadata** | Real RTC distortions: Opus lossy compression, AEC, NS, PLC, network jitter. |
| **Split Structure** | `train`, `dev`, `eval` partitions with paired clean vs RTC-transmitted tags. |
| **Intended Veylix Use** | **STRESS_TEST** (real RTC channel robustness and degradation measurement). |
| **Redistribution Permitted** | **Non-Commercial Only** (CC-BY-NC-4.0). Cannot be packaged into commercial Veylix binaries. |
| **Local Copies Retained** | **Yes** (for internal research evaluation once access is granted). |
| **Contamination Status** | **`PRELIMINARY_SOURCE_AUDITED`**: Disjoint from Indic speakers. Status: **ACCESS PENDING**. |

---

### Dataset 4: In-The-Wild

| Attribute | Specification / Audit Record |
| :--- | :--- |
| **Canonical Dataset Name** | In-The-Wild Audio Deepfake Dataset |
| **Hugging Face Repository** | [`mueller91/In-The-Wild`](https://huggingface.co/datasets/mueller91/In-The-Wild) |
| **Original Paper** | *"Does Audio Deepfake Detection Generalize to Real-World Scenarios?"* (Müller et al., Interspeech 2022) |
| **Original Source** | Real-world media extractions from online social video and streaming platforms containing bona fide and deepfake speech from 58 public figures. |
| **License** | **Creative Commons Attribution-ShareAlike 4.0 International (CC-BY-SA-4.0)** |
| **Access Restrictions** | Publicly accessible on Hugging Face. |
| **Dataset Size** | 31.4 GB total; ~31,779 audio files (~20.8 hours bona fide, ~17.2 hours deepfake). |
| **Languages** | Predominantly English (~98%). |
| **Speaker Metadata** | 58 identified public figures. |
| **Generator Metadata** | Unconstrained real-world voice clones (commercial and open-source). |
| **Attack Metadata** | Voice cloning, text-to-speech, audio splicing, social media re-encoding. |
| **Split Structure** | Flat structure categorized by speaker and label (`bona-fide` vs `spoof`). |
| **Intended Veylix Use** | **EXTERNAL_VALIDATION** (unconstrained domain-shift probe). |
| **Redistribution Permitted** | **Yes** (under CC-BY-SA-4.0 ShareAlike conditions). |
| **Local Copies Retained** | **Yes**. |
| **Contamination Status** | **`PRELIMINARY_SOURCE_AUDITED`**: Disjoint from Kathbath Indic speakers and LibriSpeech readers. |

---

### Dataset 5: ASVspoof5

| Attribute | Specification / Audit Record |
| :--- | :--- |
| **Canonical Dataset Name** | ASVspoof 5 (Track 1 & Track 2) |
| **Hugging Face Repository** | [`jungjee/asvspoof5`](https://huggingface.co/datasets/jungjee/asvspoof5) / Master Zenodo Record 14498691 |
| **Original Paper** | *"ASVspoof 5: Crowdsourced Speech Data, Deepfakes, and Adversarial Attacks at Scale"* (Wang et al., ASVspoof 2024 Workshop) |
| **Original Source** | Multilingual LibriSpeech (MLS) English partition, augmented with crowdsourced reading and 32 modern spoofing algorithms. |
| **License** | **Open Data Commons Attribution License (ODC-By 1.0)** |
| **Access Restrictions** | Openly accessible; master archive is ~142.3 GB uncompressed. |
| **Dataset Size** | Train: 182,357 files; Dev Track 1: 140,950 files; Eval Track 1: 680,774 files. |
| **Languages** | English (read audiobooks from LibriVox / MLS). |
| **Speaker Metadata** | ~2,000 speakers; Dev contains 785 target speakers; strict speaker-disjoint splits. |
| **Generator Metadata** | Train = A01–A08; Dev = A09–A16 (modern zero-shot / few-shot TTS & VC); Eval = A17–A32. |
| **Attack Metadata** | Modern TTS/VC, adversarial perturbations, k04 lossy codecs (Opus, AAC, MP3). |
| **Split Structure** | TSCV protocol schema: `SPEAKER_ID | FILE_NAME | GENDER | CODEC | CODEC_Q | SEED | ATTACK_TAG | LABEL | KEY`. |
| **Intended Veylix Use** | **Dev Track 1 (A09–A16)**: `EXTERNAL_VALIDATION`. **Eval Track**: `FORBIDDEN_LOCKED`. |
| **Redistribution Permitted** | **Yes** (under ODC-By with attribution). |
| **Local Copies Retained** | **Yes**. |
| **Contamination Status** | Dev A09–A16: **`PRELIMINARY_SOURCE_AUDITED`**. Eval: **`CONTAMINATED_FINAL_TEST` (FORBIDDEN)**. |

---

## 3. Disentangling Source Family vs Contamination

It is critical to distinguish different types of overlap when auditing ASVspoof5 and LibriSpeech:

1. **Speaker Overlap**: Different utterances spoken by the exact same physical person. (Must be zero between calibration and evaluation).
2. **Exact Audio Overlap**: Identical waveforms with matching SHA-256 hashes. (Zero allowed).
3. **Source-Corpus Family Overlap**: Both ASVspoof5 (MLS) and LibriSpeech derive from the volunteer-read LibriVox audiobook archive. This represents a shared acoustic recording domain (amateur microphones, quiet rooms, read speech style), but does **NOT** constitute speaker contamination unless physical speaker IDs match.
4. **Textual Overlap**: Shared underlying literary texts.

---

## 4. Dedicated Neural Audio Codec (NAC) Resynthesis Plan

In accordance with Phase 4A.1 requirements, Veylix establishes a dedicated Neural Audio Codec resynthesis evaluation track labeled:
$$\text{VEYLIX-GENERATED-NAC-RESYNTHESIS}$$

This track generates controlled codec resynthesis pairs from verified bona fide audio to benchmark detector response to neural audio codec artifacts (Descript DAC, Meta EnCodec, SoundStream, Mimi, SpeechTokenizer).

### Architectural Grouping: Seen vs Unseen Codecs
To measure out-of-domain generalization without data leakage, NAC families are partitioned into two strictly separated groups:

```
NAC Architecture Partitioning
├── CALIBRATION-NAC (Seen Codecs)    -> DAC (16 kHz / 32 kHz), EnCodec (24 kHz / 16 kHz)
└── EXTERNAL-NAC (Unseen Codecs)    -> SoundStream, Mimi, SpeechTokenizer
```

1. **`CALIBRATION-NAC`**:
   - Resynthesized from verified disjoint candidate calibration parents.
   - Purpose: Allow calibration algorithms to encounter known neural audio codec compression artifacts.
2. **`EXTERNAL-NAC`**:
   - Resynthesized from held-out evaluation parents using entirely distinct codec architectures.
   - Purpose: Prove whether countermeasures detect unseen neural compression without memorizing specific codebook artifacts.

---

## 5. Dataset Role Lock & Enforcement Matrix

| Dataset & Subset | Declared Role | Sample Target | License Status | Access Status | Acquisition Approval |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Kathbath** (`train_valid_clean_disjoint`) | `CALIBRATION` | 600 | `CONFLICTING_METADATA` | Gated | **BLOCKED_LICENSE_RESOLUTION** |
| **LRLspoof** (`indic_spoof_probe`) | `EXTERNAL_VALIDATION` | 500 | `MIT` | Available | **APPROVED_FOR_ACQUISITION** |
| **In-The-Wild** (`celebrity_stratified`) | `EXTERNAL_VALIDATION` | 400 | `CC-BY-SA-4.0` | Available | **APPROVED_FOR_ACQUISITION** |
| **RTCFake** (`paired_clean_vs_rtc`) | `STRESS_TEST` | 400 | `CC-BY-NC-4.0` | Pending Challenge | **BLOCKED_ACCESS_PENDING** |
| **ASVspoof5** (`dev_track1_a09_a16`) | `EXTERNAL_VALIDATION` | 400 | `ODC-By-1.0` | Available | **APPROVED_FOR_ACQUISITION** |
| **ASVspoof5** (`eval_track1_all`) | `FINAL_TEST` | 0 | `ODC-By-1.0` | Forbidden | **STRICTLY_REJECTED** |
| **VEYLIX-NAC** (`calibration_nac_seen`) | `CALIBRATION` | 300 | `Apache-2.0 / MIT` | Internal | **APPROVED_FOR_GENERATION** |
| **VEYLIX-NAC** (`external_nac_unseen`) | `EXTERNAL_VALIDATION` | 300 | `Apache-2.0 / MIT` | Internal | **APPROVED_FOR_GENERATION** |

> **Hard Stop Rule**: Datasets with status `BLOCKED_LICENSE_RESOLUTION` or `BLOCKED_ACCESS_PENDING` must NOT be downloaded or ingested until their status transition to `APPROVED_FOR_ACQUISITION`.
