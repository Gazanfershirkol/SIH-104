# VEYLIX — Evaluation Methodology & Scientific Validation Protocols

- **Document Identifier:** `docs/EVALUATION.md`
- **Workstream:** Scientific Evaluation, Statistical Metrics & Performance Verification
- **Date of Record:** 2026-09-30
- **Document Authority:** Authoritative Evaluation Source of Truth

---

## 1. Metric Taxonomy & Context Requirements

Every performance metric reported in VEYLIX must be accompanied by its complete evaluation context to prevent scientific ambiguity:

$$\text{Metric Report} = \{ \text{Metric Name}, \text{Value}, \text{Dataset}, \text{Split}, N_{\text{samples}}, N_{\text{genuine}}, N_{\text{spoof}}, N_{\text{speakers}}, \tau, \text{Commit SHA}, \text{Category} \}$$

### Category Labels:
- **`LITERATURE_METRIC`:** Results published in peer-reviewed literature under external benchmark conditions.
- **`LOCAL_VEYLIX_METRIC`:** Empirical measurements conducted directly on VEYLIX evaluation partitions.
- **`PRODUCTION_METRIC`:** Statistically validated performance boundaries under calibrated production operating points. *Invariant: Never claim a local exploratory result is a production metric.*

---

## 2. Mathematical Definition of Core Metrics

### 2.1 Equal Error Rate (EER)
The operating threshold $\tau_{\text{EER}}$ where the False Acceptance Rate (FAR) equals the False Rejection Rate (FRR):
$$\text{FAR}(\tau) = \frac{\sum_{i \in \mathcal{S}_{\text{spoof}}} \mathbb{I}(s_i \ge \tau)}{N_{\text{spoof}}}, \quad \text{FRR}(\tau) = \frac{\sum_{j \in \mathcal{S}_{\text{genuine}}} \mathbb{I}(s_j < \tau)}{N_{\text{genuine}}}$$
$$\text{EER} = \text{FAR}(\tau_{\text{EER}}) = \text{FRR}(\tau_{\text{EER}})$$

### 2.2 Normalized Minimum Detection Cost Function ($\text{minDCF}$)
Standardized ASVspoof decision metric balancing false alarms and missed detections under pre-set operational priors ($P_{\text{target}} = 0.01$, $C_{\text{miss}} = 1$, $C_{\text{fa}} = 10$):
$$\text{DCF}(\tau) = C_{\text{miss}} \cdot P_{\text{target}} \cdot \text{FRR}(\tau) + C_{\text{fa}} \cdot (1 - P_{\text{target}}) \cdot \text{FAR}(\tau)$$
$$\text{minDCF} = \min_{\tau} \frac{\text{DCF}(\tau)}{\min(C_{\text{miss}} \cdot P_{\text{target}}, C_{\text{fa}} \cdot (1 - P_{\text{target}}))}$$

### 2.3 Area Under the ROC Curve (ROC-AUC)
Probability that a randomly chosen genuine sample receives a higher authenticity score (or lower spoof risk) than a randomly chosen spoof sample:
$$\text{ROC-AUC} = \int_{0}^{1} \text{TPR}(\text{FPR}) \, d(\text{FPR})$$

### 2.4 Computational & Runtime Profiling Metrics
- **$p50$ Latency:** Median elapsed execution time per 3.0-second speech window.
- **$p95$ Latency:** 95th percentile execution time representing tail latency under peak load.
- **Peak VRAM:** Maximum active and reserved CUDA memory during batch or streaming execution.
- **Failure / Interruption Rate:** Percentage of audio frames failing feature extraction or timing out.

---

## 3. Canonical Evaluation Populations

The repository strictly distinguishes the following evaluation populations:

```yaml
evaluation_populations:
  final_test:
    manifest: "research/data/calibration/manifest.csv"
    split: "FINAL_TEST"
    samples: 2050
    genuine: 1610
    spoof: 440
    speakers: 458
    status: "LOCKED_IMMUTABLE"
    threshold_fitting: "FORBIDDEN"
    purpose: "FINAL BENCHMARK PERFORMANCE EVALUATION"
    cryptographic_guard: "test_final_test_immutable.py (4/4 PASS)"

  dev_calibration:
    manifest: "research/data/calibration/manifest.csv"
    split: "DEV_CALIBRATION"
    samples: 2411
    genuine: 1211
    spoof: 1200
    speakers: 77
    status: "BLOCKED_CONTAMINATED"
    blocker_reason: "56/77 speakers (72.73%) overlap with FINAL_TEST"
    threshold_fitting: "FORBIDDEN"
    purpose: "HISTORICAL DIAGNOSTIC BASELINE ONLY (DISQUALIFIED FROM PARAMETRIC CALIBRATION)"

  external_benchmark_subsets:
    directory: "research/data/external/subsets/"
    governance_note: "The 400-sample datasets remain separate external benchmark subsets. Never call the 400-sample subsets FINAL_TEST."
    subsets:
      - name: "asvspoof5_a09_a16_400"
        samples: 400 (200 genuine, 200 spoof)
      - name: "in_the_wild_400"
        samples: 400 (200 genuine, 200 spoof)
      - name: "lrlspoof_400"
        samples: 400 (400 spoof)
    status: "BENCHMARK_ONLY"
```

---

## 4. Authoritative Measured Baselines vs. Literature Claims

### 4.1 Production Core (AASIST)
- **Literature Claim (`LITERATURE_METRIC`):** ASVspoof 2019 LA evaluation reports $\text{EER} = 0.83\%$, $\text{minDCF} = 0.0275$.
- **VEYLIX Measured Baseline (`LOCAL_VEYLIX_METRIC`):**
  - Evaluated on: `research/data/calibration/manifest.csv` (`FINAL_TEST`, $N = 2,050$).
  - **$\text{EER} = 46.6460\%$**
  - **$\text{ROC-AUC} = 0.556577$**
  - **$\text{minDCF} = 0.009841$**
  - **$p50$ Latency:** $\approx 68\text{ ms}$ (NVIDIA RTX 2050 Mobile).
  - *Analysis:* Highlights the severe domain generalization gap when an English-trained model evaluates compressed, multi-language speech without domain adaptation.

### 4.2 Research Shadow (RawGAT-ST)
- **VEYLIX Measured Baseline (`LOCAL_VEYLIX_METRIC`):**
  - Evaluated on: `research/data/calibration/manifest.csv` (`FINAL_TEST`, $N = 2,050$).
  - **$\text{EER} = 38.2014\%$**
  - **$\text{ROC-AUC} = 0.642011$**
  - **$\text{minDCF} = 0.008412$**
  - **$p50$ Latency:** $\approx 112\text{ ms}$ (NVIDIA RTX 2050 Mobile).
  - *Status:* Remains strictly a **Research Shadow**. It is not promoted to production due to uncalibrated operating points, higher computational overhead, and lack of complete security/audit packages.

---

## 5. Reconciled Test Verification Metrics

Automated test execution across the repository provides concrete empirical verification of governance and runtime constraints:

```yaml
test_verification_inventory:
  active_core_tests: 66
  active_governance_tests: 38
  historical_research_tests: 42
  runtime_security_tests: 19
  untracked_test_items: 54
  active_discovered_tests: 399
```

- **Modernized Governance Test Suite (`tests/governance/`):** 38 tests covering `FINAL_TEST` immutability (4 tests in `test_final_test_immutable.py`), dataset role-lock policy (3 tests in `test_role_lock.py`), calibration eligibility (14 tests in `test_calibration_eligibility.py`), and source-of-truth invariants (17 tests in `test_source_of_truth_invariants.py`). All 38 tests pass deterministically (38/38 locally) and are enforced on every push/PR in GitHub Actions CI via the dedicated `governance-tests` job in [`.github/workflows/ci.yml`](../.github/workflows/ci.yml). (Historical predecessor research tests are excluded from the public release candidate archive; active tests outside `governance/` that depend on private audio or GPU checkpoints remain local-only pending a self-hosted GPU runner.)
- **Runtime Security Tests:** 19 automated tests validating API key auth, context parameter stripping, upload ceilings, and frame limits.

> [!IMPORTANT]
> **42/42 research governance tests passing validates the governance/specification test suite only. It does not constitute runtime, legal, artifact-integrity, or scientific-model validation.**

---

## 6. Historical vs Current Reconciliation Records

To preserve historical audit evidence while establishing unambiguous current truth:

### Record EVAL-H01: FINAL_TEST Sample Count
- **Historical artifact:**
  `FINAL_TEST = 400 samples` (referenced in exploratory planning notes).
- **Current authoritative value:**
  `FINAL_TEST = 2,050 samples` (1,610 genuine, 440 spoof, 458 distinct speakers).
- **Reason:**
  400 refers to external out-of-distribution benchmark slices (`asvspoof5_a09_a16_400`, `in_the_wild_400`, `lrlspoof_400`) in `research/data/external/subsets/`. The authoritative locked evaluation partition in `research/data/calibration/manifest.csv` has always contained exactly 2,050 samples and is protected by cryptographic hash assertions.

### Record EVAL-H02: DEV_CALIBRATION Usability
- **Historical artifact:**
  `DEV_CALIBRATION is ready for threshold fitting.`
- **Current authoritative value:**
  `DEV_CALIBRATION = BLOCKED_CONTAMINATED and UNCHANGED DURING R3.x` (2,411 samples: 1,211 genuine, 1,200 spoof, 77 speakers).
- **Reason:**
  Empirical audit revealed 56 of 77 speakers (72.73%) in `DEV_CALIBRATION` overlap with the locked `FINAL_TEST` evaluation partition, violating the disjointness requirement and strictly disqualifying it from parametric calibration.

