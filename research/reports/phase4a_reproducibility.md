# Veylix Phase 4A Research Report: Reproducibility Standard & Environment Audit

**Phase**: Phase 4A.1 — HF-Backed Validation & Calibration Foundation  
**Date**: September 24, 2026 (Updated Phase 4A.1)  
**Auditor**: Senior Reproducible-Experiments & ML Systems Engineer  
**Scope**: Experimental provenance, cryptographic artifact digests, software runtime specifications, and deterministic execution protocols.  
**Classification**: Research Governance & Reproducibility Standard  

---

## 1. Executive Summary & Verdict

Status: **`Reproducibility: PASS WITH FINDINGS`**  
*(Finding: Experimental environment, models, schemas, and cryptographic immutability controls are fully pinned and passing; full end-to-end experiment logging will transition to PASS upon execution of physical external subset evaluations).*

---

## 2. Cryptographic Provenance & Artifact Digests

### Table 1: Authoritative File & Checksum Inventory

| Artifact Category | Canonical Path | Cryptographic SHA-256 Digest | Status / Role |
| :--- | :--- | :--- | :--- |
| **Git Baseline Commit** | Repository HEAD | `77548f0a57c8c4a9a9060c4a8578329640e5bf52` | Verified AASIST baseline commit |
| **AASIST Production Model** | `models/aasist/aasist.onnx` | `130e536266b7c537f9a13029e1612a9f392fd1cc827783683b6d1c062a3db5e1` | Production Authoritative |
| **Runtime Configuration** | `backend/app/config.py` | `5e226d5dd1bb083fed41f6caa2442aa28fdfbd64b5784d0f401b11f7dae63834` | Production Runtime Settings |
| **Temporal Evidence Engine** | `backend/app/services/temporal_engine.py` | `656da1cf602fb6f967c1623ec2a72d63e43cd77a7fc98c11644852301d95b982` | Additive Telemetry Layer |
| **Detector Interface** | `backend/app/services/detector_interface.py` | `a3592d6621237eeeef50db5e2b639f875faee131c9494269c16e5a5486b78183` | Technology-Neutral Contract |
| **22-Field Manifest Schema**| `research/data/external/metadata/manifest_schema.json` | `cd59ae41997689d8e7483232a5f1c895f114e24d9ec8aac07efc911c44bcea2a` | Formal Manifest Specification |
| **Acquisition Manifest** | `research/data/external/acquisition_manifest.csv` | Created in Phase 4A.1 | Approved External Subsets |
| **Contamination Audit JSON**| `research/data/external/contamination_audit.json` | Updated Phase 4A.1 | Machine-Readable Audit Output |
| **Locked Evaluation Pool** | `research/data/calibration/manifest.csv` | Full file SHA-256: `9bd458caa4663dce0a64bdf1452f1b374e18f7f1e647843063644e4553b2a5bc` | Locked Reference |
| **FINAL_TEST Partition** | 2,050 rows sorted by `sample_id` | Partition SHA-256: `197b63b6e0d5e365e809e50370190bbe2e16c68a1d976585d722a10ca4e4dcc4` | Immutable Partition Hash |
| **FINAL_TEST Concatenation** | Merkle-style hash concatenation | Concat SHA-256: `fe36061c14046f3d6ee78af1b63a5e714a560e113f1bf84c76f25ab34401f47c` | Sample Integrity Hash |

---

## 3. Host Software Environment

### Table 2: Python Runtime & Dependency Manifest

| Component | Verified Version | Environment Details & Architecture |
| :--- | :--- | :--- |
| **Operating System** | Windows 11 Enterprise (x86_64) | PowerShell 5.1 / UTF-8 runner |
| **Python Interpreter** | Python 3.11.9 (`.\.venv\Scripts\python.exe`) | Isolated virtualenv |
| **PyTorch** | `torch 2.6.0+cu124` | CUDA 12.4 enabled, cuDNN bundled |
| **ONNX Runtime** | `onnxruntime-gpu 1.20.1` | Providers: `CUDAExecutionProvider`, `CPUExecutionProvider` |
| **Audio Processing** | `soundfile 0.13.1`, `librosa 0.10.2.post1`, `numpy 1.26.4` | 16 kHz resample standard |
| **External Audio Backend**| FFmpeg 7.x (CLI binary) | 16 kHz mono f32le fallback transcoder |
| **Web & API Framework** | `fastapi 0.115.8`, `uvicorn 0.34.0`, `pydantic 2.10.6` | Production REST/WebSocket server |

---

## 4. Standardized Execution Commands & Verification Tests

### 1. Cryptographic Immutability of FINAL_TEST
```powershell
.\.venv\Scripts\python.exe tests/research/test_final_test_immutable.py
```
*(Status: 4/4 tests PASS, 0.090s)*

### 2. Real-Audio Score Direction Regression
```powershell
.\.venv\Scripts\python.exe tests/test_score_direction.py
```
*(Status: 5/5 tests PASS, 3.969s — verified on benchmark_genuine.flac and benchmark_spoof.flac)*

### 3. Dataset Role Lock Enforcement
```powershell
.\.venv\Scripts\python.exe tests/research/test_role_lock.py
```
*(Status: 3/3 tests PASS, 0.024s)*

### 4. Production Code Diff vs Baseline
```powershell
git diff --stat 77548f0 -- backend/
```
*(Confirms core detector aasist_detector.py and engine voxshield_engine.py are 100% untouched relative to 77548f0; 412 insertions/49 deletions reflect Phase 3C security middleware and temporal telemetry)*
