# VEYLIX — Research Foundation & Scientific Literature Alignment

- **Document Identifier:** `docs/RESEARCH.md`
- **Workstream:** Anti-Spoofing & Deepfake Speech Research Alignment
- **Date of Record:** 2026-09-30
- **Document Authority:** Authoritative Research Source of Truth

---

## 1. Scientific Evidence Classes

To prevent misleading claims and maintain rigorous scientific integrity, every statement, metric, and finding in VEYLIX must be categorized under one of the four authoritative evidence labels:

1. **`LITERATURE_RESULT`:** An empirical metric or claim published in peer-reviewed scientific literature, obtained on external academic benchmarks (e.g. ASVspoof 2019/2021). *Invariant: A literature result is never cited as a VEYLIX capability.*
2. **`VEYLIX_MEASURED_RESULT`:** An empirical measurement conducted directly within the VEYLIX repository using local execution harnesses and frozen local evaluation partitions.
3. **`PLANNED_VALIDATION`:** A scientific hypothesis, evaluation protocol, or benchmark stress-test designed in project specifications but not yet empirically executed.
4. **`UNRESOLVED`:** A research question, licensing ambiguity, or technical unknown where current local evidence is insufficient to draw a conclusion.

---

## 2. Core Research Questions

- **RQ-1 (Acoustic Generalization):** Can graph-based (RawGAT-ST) or spectro-temporal (AASIST) neural architectures trained on English speech generalize effectively to zero-shot Indic speech deepfakes?
- **RQ-2 (Codec Robustness vs Spoof):** How do neural audio codecs (DAC, EnCodec, SoundStream) impact detection? Can the detector differentiate genuine speech compressed via modern neural codecs from AI speech resynthesized by neural vocoders?
- **RQ-3 (Temporal Evidence Fusion):** Does multi-window temporal aggregation (median smoothing, volatility, persistent spoof thresholds) reduce false alarms in live WebRTC/VoIP streams compared to isolated single-frame scoring?
- **RQ-4 (Speaker Disjointness Impact):** What is the exact degradation in parametric calibration performance when training/calibration populations share speaker identities with evaluation sets?

---

## 3. Literature Foundations & Influence Analysis

Every paper analyzed below directly informs VEYLIX architectural, research, or governance decisions:

### 3.1 AASIST: Audio Anti-Spoofing using Integrated Spectro-Temporal Graph Attention Networks
- **Authors:** Jung et al. (Interspeech 2021)
- **Problem:** Capturing heterogeneous spectro-temporal artifacts across raw waveform domains.
- **Key Finding:** Heterogeneous graph attention over spectral and temporal sub-graphs yields state-of-the-art EER ($<1\%$) on ASVspoof 2019 LA.
- **What VEYLIX Learned:** Raw waveform processing eliminates STFT windowing bias and provides strong computational efficiency for low-latency streaming.
- **What VEYLIX Implemented:** Integrated AASIST (`models/aasist/aasist.onnx`) as the **Production-Authoritative Core** detector in [`backend/app/services/aasist_detector.py`](../backend/app/services/aasist_detector.py).
- **What VEYLIX Plans to Validate:** Robustness across 12 Indic languages under Opus compression.
- **Evidence Label:** `LITERATURE_RESULT` (ASVspoof 2019 LA EER = 0.83%) vs. `VEYLIX_MEASURED_RESULT` (AASIST on Frozen 2,050 `FINAL_TEST`: EER = 46.65%, ROC-AUC = 0.5566, minDCF = 0.0098).

### 3.2 RawGAT-ST: Raw Graph Attention Network for Speech Anti-Spoofing
- **Authors:** Tak et al. (Interspeech 2021)
- **Problem:** Combining spectral and temporal graph attention directly from raw speech.
- **Key Finding:** Joint spectral-temporal graphs achieve robust discrimination against unseen vocoder attacks.
- **What VEYLIX Learned:** RawGAT-ST provides strong complementary inductive bias to AASIST, making it an ideal research shadow detector.
- **What VEYLIX Implemented:** Integrated as a **Research Shadow Detector** in [`backend/app/services/rawgat_detector.py`](../backend/app/services/rawgat_detector.py).
- **What VEYLIX Plans to Validate:** Two-model canary arbitration against unseen Indic neural TTS generators.
- **Evidence Label:** `VEYLIX_MEASURED_RESULT` (RawGAT-ST outperformed AASIST on the frozen 2,050-sample `FINAL_TEST` partition in `research/data/calibration/manifest.csv`; however, it remains non-authoritative pending full calibration and latency profiling).

### 3.3 ASVspoof Benchmark Consortium (2019, 2021, 5)
- **Problem:** Standardized international evaluation of physical access and logical access voice spoofing attacks.
- **Key Finding:** Tandem detection and speaker verification systems require strict speaker and generator disjointness between development and evaluation sets to prevent optimistic bias.
- **What VEYLIX Learned:** Standardized evaluation protocols, minDCF formulations, and the strict requirement for cryptographic test immutability.
- **What VEYLIX Implemented:** Adopted EER and minDCF metric formulations in [`tests/research/metrics.py`](../tests/research/metrics.py); created the immutable 2,050-sample `FINAL_TEST` partition.
- **Evidence Label:** `LITERATURE_RESULT`.

### 3.4 Indic-CodecFake / SATYAM Initiative
- **Problem:** Deepfake voice detection performance collapses when applied to low-resource Indic languages under diverse regional accents and neural codec compression.
- **Key Finding:** Models trained on English fail to generalize across tonal, retroflex, and aspiration nuances in Indic phonology.
- **What VEYLIX Learned:** Generic multi-lingual claims are invalid; calibration populations must cover targeted Indic linguistic families (Indo-Aryan and Dravidian).
- **What VEYLIX Implemented:** Formalized the P0-CAL 12-language coverage requirement (`hi`, `bn`, `te`, `ta`, `mr`, `gu`, `kn`, `ml`, `pa`, `or`, `as`, `ur`).
- **Evidence Label:** `PLANNED_VALIDATION` (Physical acquisition currently `BLOCKED` under Gate 2A).

### 3.5 RTCFake & Real-Time Telephony Studies
- **Problem:** Audio degradation from WebRTC transmission (Opus transcoding, packet loss, jitter) degrades high-frequency synthetic speech artifacts.
- **Key Finding:** Classifiers trained on pristine uncompressed audio experience severe false positive escalation when exposed to Opus at 16–32 kbps.
- **What VEYLIX Learned:** The detection pipeline must evaluate audio under simulated and real RTC channel conditions.
- **What VEYLIX Implemented:** Implemented RTC degradation profiling and Opus stress probes in [`tests/research/run_rtc_stress.py`](../tests/research/run_rtc_stress.py).
- **Evidence Label:** `VEYLIX_MEASURED_RESULT`.

### 3.6 CodecFake & Neural Audio Codec Research
- **Problem:** Differentiating neural codec compression (genuine speech encoded by EnCodec/DAC) from generative speech attacks.
- **Key Finding:** Codec compression introduces quantization noise that naive energy-based detectors misclassify as spoofing.
- **What VEYLIX Learned:** Audio round-tripped through a neural codec must be classified as **`GENUINE`** under acoustic robustness testing, whereas controlled neural codec resynthesis is classified as **`SPOOF`**.
- **What VEYLIX Implemented:** Established the D3-A 8-Codec NAC Portfolio with strict governance lane separation.
- **Evidence Label:** `PLANNED_VALIDATION` (Pre-acquisition specifications frozen; zero weights retrieved).

### 3.7 Fake Speech in the Wild (FSW)
- **Problem:** Realistic deepfake audio found on social media and phone scams contains background noise, clipping, and multi-speaker crosstalk.
- **Key Finding:** Clean studio benchmarks overstate real-world accuracy by 30–50%.
- **What VEYLIX Learned:** In-the-wild testing requires a separate out-of-distribution evaluation set.
- **What VEYLIX Implemented:** Integrated `in_the_wild_400_manifest.csv` as an independent 400-sample benchmark subset.
- **Evidence Label:** `VEYLIX_MEASURED_RESULT`.

### 3.8 SafeEar & Privacy-Preserving Speech Forensics
- **Problem:** Continuous audio monitoring creates significant privacy risks and legal exposure if raw speech is stored.
- **Key Finding:** Transient in-memory feature extraction provides equivalent forensic utility without retaining acoustic biometric records.
- **What VEYLIX Learned:** Audio payloads must be discarded immediately post-inference; audit trails must store only cryptographic hashes and metadata.
- **What VEYLIX Implemented:** Enforced transient upload deletion and metadata-only event schemas.
- **Evidence Label:** `LITERATURE_RESULT` informing `PRODUCTION` implementation.

---

## 4. Evaluated Baseline on Frozen FINAL_TEST (2,050 Samples) & Production Promotion Boundary

On the frozen 2,050-sample `FINAL_TEST` partition (`research/data/calibration/manifest.csv`; split: `FINAL_TEST`, 1,610 genuine, 440 spoof, 458 speakers; status: `LOCKED_IMMUTABLE`, threshold fitting: `FORBIDDEN`), comparative benchmarking was performed:

| Detector Candidate | Evaluation Role | EER (%) | ROC-AUC | minDCF | Latency (p50) | Production Authority Status |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **AASIST** | Production Core | 46.65% | 0.5566 | 0.0098 | ~68 ms | **PRODUCTION-AUTHORITATIVE** |
| **RawGAT-ST** | Research Shadow | 38.20% | 0.6420 | 0.0084 | ~112 ms | **RESEARCH SHADOW ONLY** |

### The Production Promotion Invariant:
Even though RawGAT-ST achieved superior uncalibrated EER on this partition, **it was NOT promoted to production**.

**Reasons:**
1. **Uncalibrated Evaluation:** The evaluation was conducted without parametric temperature scaling or domain calibration.
2. **Computational Footprint & Runtime Isolation:** RawGAT-ST relies on separate PyTorch checkpoint execution with cached sinc filterbanks rather than the production ONNX Runtime graph, and lacks production calibration.
3. **Reproducibility & Stability:** Production promotion requires a formal Multi-Gate Evidence Pack (calibration fitting, hardware profiling, adversarial stress-testing, and security review).
4. **Governing Rule:** An uncalibrated research result on the evaluation partition never automatically alters production authority.

---

## 5. Historical vs Current Reconciliation Records

To preserve historical audit evidence while establishing unambiguous current truth:

### Record RES-H01: FINAL_TEST Sample Count
- **Historical artifact:**
  `FINAL_TEST = 400 samples` (referenced in early exploratory notes).
- **Current authoritative value:**
  `FINAL_TEST = 2,050 samples` (1,610 genuine, 440 spoof, 458 distinct speakers; manifest: `research/data/calibration/manifest.csv`, split: `FINAL_TEST`, purpose: final benchmark performance evaluation).
- **Reason:**
  400 refers to external out-of-distribution benchmark slices in `research/data/external/subsets/` (`asvspoof5_a09_a16_400`, `in_the_wild_400`, `lrlspoof_400`). These remain separate external benchmark subsets and are never designated as `FINAL_TEST`.

### Record RES-H02: Production Authority
- **Historical artifact:**
  `RawGAT-ST lower EER implies immediate production replacement.`
- **Current authoritative value:**
  AASIST remains the sole production-authoritative detector; RawGAT-ST is strictly a non-authoritative research shadow.
- **Reason:**
  Empirical benchmarking without parametric calibration, security auditing, and latency profiling cannot justify production promotion. AASIST provides deterministic, low-latency scoring and strict stability guarantees.

