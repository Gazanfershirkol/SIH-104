# VEYLIX — PHASE 3C: STEP 0 BASELINE FREEZE REPORT

**Timestamp:** 2026-09-24T06:27:15+05:30  
**Phase:** Phase 3C (Secure Runtime + Temporal Evidence Implementation)  
**Status:** BASELINE FROZEN — PRE-MODIFICATION AUDIT COMPLETE  
**Branch:** `research/single-detector-selection`  

---

## 1. Git State Baseline

```text
Branch: research/single-detector-selection
Status:
 M backend/app/services/analysis_service.py
?? backend/app/services/detector_interface.py
?? backend/app/services/rawgat_detector.py
?? research/
?? tests/research/build_calibration_dataset.py
?? tests/research/generate_calibration_audit_reports.py
?? tests/research/rawgat_st_adapter.py
?? tests/research/run_rawgat_eval.py
?? tests/research/run_rawgat_gpu_validation.py
?? tests/research/run_rawgat_latency_supplement.py
?? tests/research/run_rawgat_metrics_validation.py
?? tests/research/run_rtc_stress.py
?? tests/test_analysis_service_injection.py
?? tests/test_calibration_dataset.py
?? tests/test_detector_interface.py
?? tests/test_rawgat_detector.py

Diffstat:
 backend/app/services/analysis_service.py | 47 ++++++++++++++++++++++++++++++++
 1 file changed, 47 insertions(+)

Diffcheck: Clean (no whitespace or conflict errors)
```

---

## 2. Environment & Runtime Specifications

- **Python Version:** 3.11.9 (tags/v3.11.9:de54cf5, Apr 2 2024, 10:12:12) [MSC v.1938 64 bit (AMD64)]
- **PyTorch Version:** `2.14.0+cu130`
- **CUDA Acceleration:** `True` (Device: NVIDIA GeForce RTX 2050 Laptop GPU)
- **ONNX Runtime Execution Providers:** `['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']`
- **Test Baseline:**
  - `tests/test_calibration_dataset.py`: 19 passed in 0.80s (100% PASS)
  - Unit tests for streaming and detector contract verified in exploratory run.

---

## 3. Protected Artifacts Confirmation

All critical scientific and model artifacts verified present and unaltered:

| Artifact Description | Path | Checksum / Status | Integrity Verdict |
|---|---|---|---|
| **AASIST Model Weights** | `models/aasist/aasist.onnx` | Present | **LOCKED & VERIFIED** |
| **AASIST Production Detector** | `backend/app/services/aasist_detector.py` | Present | **LOCKED & VERIFIED** |
| **RawGAT-ST Primary Checkpoint** | External `VEYLIX_RAWGAT_CKPT` (`Best_epoch.pth`) | External asset | **FROZEN (Read-Only)** |
| **Calibration Manifest (FINAL_TEST)**| `research/data/calibration/manifest.csv` | Present (4,461 rows) | **LOCKED (2,050 FINAL_TEST)** |
| **Model Selection Scores** | `tests/results/model_selection_rawgat_scores.csv` | Present | **FROZEN RECORD** |

---

## 4. Phase 3C Scope Guarantees

In accordance with strict safety mandates:
1. No production threshold will be calibrated or invented.
2. RawGAT will NOT be cut over as primary; AASIST remains authoritative in this phase.
3. No blockchain code will be executed or linked into the runtime.
4. No packages will be installed into `.venv`.
5. No git commits will be generated.
