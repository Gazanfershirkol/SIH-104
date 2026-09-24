# Veylix Phase 4A Research Specification: External Validation & Calibration Plan

**Phase**: Phase 4A.1 — HF-Backed Validation & Calibration Foundation  
**Date**: September 24, 2026 (Updated Phase 4A.1)  
**Auditor**: Principal ML Systems Architect & Voice Anti-Spoofing Researcher  
**Scope**: Definitive scientific blueprint for external data populations, formal 22-column manifest schema, metric calculation pipeline, score-direction standardization, and dedicated validation tracks.  
**Classification**: Research Methodology & Experimental Standard  

---

## 1. Primary Objective & Architectural Boundaries

Phase 4A.1 establishes a scientifically defensible external-validation and calibration foundation for Veylix. It enforces strict separation across four distinct audio populations, standardizes detector score representations with real-audio regression fixtures, and prevents target data leakage.

### Authoritative Boundaries (Strict Constraints)
- **Authoritative Detector**: AASIST is production-authoritative.
- **Secondary Detector**: RawGAT-ST is research/shadow only (local exploratory EER $\approx 20.45\%$ on exploratory pool; published numbers are not Veylix performance).
- **Threshold Policy**: $\tau \approx 6.1036$ is research-only; **DO NOT** use as a production threshold.
- **Locked Evaluation**: `FINAL_TEST` (2,050 samples) remains **STRICTLY LOCKED**. Cryptographically protected by [`tests/research/test_final_test_immutable.py`](file:///e:/Voice%20detection%20SIH/tests/research/test_final_test_immutable.py).
- **Production Decision Logic**: Zero modification to production detector or decision code.

---

## 2. Population Readiness & Role Locking

Every approved dataset subset is locked to exactly one mutually exclusive role in [`research/data/external/acquisition_manifest.csv`](file:///e:/Voice%20detection%20SIH/research/data/external/acquisition_manifest.csv). Fences in evaluation code actively refuse to evaluate a subset outside its role.

```
Veylix Audio Population Architecture & Readiness
├── A. CALIBRATION          -> NOT READY (Speaker-disjoint Indic candidates & NAC fakes under construction)
├── B. FINAL_TEST           -> LOCKED (2,050 samples, Cryptographically Protected)
├── C. EXTERNAL_VALIDATION  -> READY FOR ACQUISITION (In-The-Wild, ASV5 Dev A09-A16, LRLspoof)
└── D. STRESS_TEST          -> READY FOR ACQUISITION / ACCESS PENDING (RTCFake challenge registration pending)
```

### Table 1: Population Governance & Enforcement Rules

| Population | Declared Role | Allowed Actions | Strictly Prohibited Actions | Enforcement Mechanism |
| :--- | :--- | :--- | :--- | :--- |
| **A. CALIBRATION** | `CALIBRATION` | Sweep operating points ($\tau$), fit Platt scaling, tune temporal parameters. | Must NOT use any sample, speaker, or generator from `FINAL_TEST`. | [`tests/research/test_role_lock.py`](file:///e:/Voice%20detection%20SIH/tests/research/test_role_lock.py) |
| **B. FINAL_TEST** | `FINAL_TEST` | Run frozen authoritative evaluation benchmark. | **NO threshold tuning, NO fusion tuning, NO temporal tuning, NO training.** | [`tests/research/test_final_test_immutable.py`](file:///e:/Voice%20detection%20SIH/tests/research/test_final_test_immutable.py) |
| **C. EXTERNAL_VALIDATION**| `EXTERNAL_VALIDATION` | Measure out-of-domain generalization and modern attack resistance. | **MUST NOT be used to tune thresholds, fusion weights, or temporal engine.** | [`tests/research/test_role_lock.py`](file:///e:/Voice%20detection%20SIH/tests/research/test_role_lock.py) |
| **D. STRESS_TEST** | `STRESS_TEST` | Measure score shift ($\Delta s$), EER degradation under lossy RTC channels. | Must NOT be treated as clean calibration audio. | [`tests/research/test_role_lock.py`](file:///e:/Voice%20detection%20SIH/tests/research/test_role_lock.py) |

---

## 3. Detector Score-Direction Standardization & Real-Audio Validation

### Mathematical Transformation
All detectors in Veylix conform to the **Canonical `spoof_score` Standard**:

$$\text{Higher } \text{spoof\_score} \implies \text{Stronger Evidence of Spoof / AI-Generated Speech}$$
$$\text{Lower } \text{spoof\_score} \implies \text{Stronger Evidence of Bona Fide / Genuine Speech}$$

For AASIST (production-authoritative):
1. Raw ONNX execution returns two logits:
   $$\mathbf{z} = [z_0, z_1] = [\text{spoof\_logit}, \ \text{bona\_fide\_logit}]$$
2. Margin definition:
   $$\text{margin} = z_1 - z_0 = \text{bona\_fide\_logit} - \text{spoof\_logit}$$
   *(High positive margin indicates confident bona fide; negative margin indicates confident spoof)*
3. Canonical spoof score transformation:
   $$\text{spoof\_score} = -\text{margin} = z_0 - z_1 = \text{spoof\_logit} - \text{bona\_fide\_logit}$$

### Real-Audio Empirical Regression Fixtures
In accordance with Phase 4A.1, score direction is verified on physical audio waveforms via [`tests/test_score_direction.py`](file:///e:/Voice%20detection%20SIH/tests/test_score_direction.py):

| Fixture Description | Relative Path | Format | Model Output Logits | Margin | Canonical `spoof_score` | Invariance Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Known Genuine Audio** | `audio/genuine/benchmark_genuine.flac` | FLAC (16 kHz) | $z_0 = -6.879, \ z_1 = +4.459$ | $+11.338$ | **$-11.338$** | PASS ($\text{score} < 0$) |
| **Known Spoof Audio** | `audio/spoof/benchmark_spoof.flac` | FLAC (16 kHz) | $z_0 = +3.268, \ z_1 = -5.031$ | $-8.299$ | **$+8.299$** | PASS ($\text{score} > 0$) |

$$\text{Empirical Separation Margin}: \quad \Delta s = (+8.299) - (-11.338) = +19.637 \text{ logits}$$
$$\text{Direction Invariant}: \quad \text{spoof\_score}(\text{spoof}) > \text{spoof\_score}(\text{genuine}) \quad \text{CONFIRMED}$$

---

## 4. Evaluation Metric Pipeline Standards

Status: **`Metric pipeline: PASS WITH FINDINGS`**  
*(Code contracts implemented and verified on unit tests; full batch EER/AUC execution will be confirmed once external subsets are materialized).*

### Core Pipeline Specifications
1. **Equal Error Rate (EER)**: Linear interpolation on ROC threshold sweep.
2. **ROC-AUC**: Trapezoidal integration across all discrete operating points.
3. **minDCF**: $P_{\text{target}} = 0.01$, $C_{\text{miss}} = 1.0$, $C_{\text{fa}} = 1.0$.
4. **Bootstrap 95% Confidence Intervals**: 2,000 stratified bootstrap iterations.
5. **Subgroup Stratification**: Reported by language, attack family, generator family, codec, and channel condition. Any subgroup with $N < 30$ must be flagged `[LOW_SAMPLE_COUNT]`.

---

## 5. Dedicated Validation Tracks

---

### Track A: Veylix-Generated Neural Audio Codec (NAC) Resynthesis
Instead of claiming an exact reproduction of external benchmarks, Veylix establishes the `VEYLIX-GENERATED-NAC-RESYNTHESIS` track:
- **`CALIBRATION-NAC` (Seen Codecs)**: DAC (16 kHz / 32 kHz) and EnCodec (24 kHz / 16 kHz) resynthesized from disjoint calibration candidate parents.
- **`EXTERNAL-NAC` (Unseen Codecs)**: SoundStream, Mimi, and SpeechTokenizer resynthesized from held-out parents to benchmark out-of-domain codec defense.

---

### Track B: Temporal Engine & Stream Validation
- **Unit/Replay Validation**: Testing `TemporalEngine` on isolated spoof spikes, consecutive bursts, alternating sequences, missing frames, and recovery times.
- **Real-Audio Stream Validation**: Streaming audio chunks through AASIST into `TemporalEngine` to measure detection delay, false escalations, and evidence stability.

---

### Track C: Real RTC VoIP Distortion Validation
- Paired audio evaluation using `RTCFake` (`clean_sample` vs `rtc_transcoded_sample`).
- Measures pure channel degradation ($\Delta \text{EER}$, score drift $\Delta s$) separated from temporal smoothing effects.
