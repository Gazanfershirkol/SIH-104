# Phase 4B: Experiment Reproducibility Guide

## 1. Overview & Reproducibility Standard

All experiments, data selections, hashes, and quantitative metrics reported in Phase 4B are 100% deterministic and fully reproducible from the repository source code without human intervention.

This guide provides the exact steps, environment specifications, pinned revisions, seeds, and execution commands required to regenerate the entire artifact tree.

---

## 2. Environment & Dependencies

- **Operating System**: Windows 11 (build 26100)
- **Python Runtime**: Python 3.11.9
- **Primary Dependencies**:
  - `torch` == 2.6.0+cu124
  - `torchaudio` == 2.6.0+cu124
  - `onnxruntime-gpu` == 1.20.1
  - `soundfile` == 0.13.1
  - `pandas` == 2.2.3
  - `numpy` == 2.2.3
  - `requests` == 2.32.3
  - `fsspec` == 2025.2.0

---

## 3. Dataset Pinned Revisions & Seeds

| Dataset | Hugging Face Repository | Git Commit SHA | Selection Seed | Materialization Output Directory |
| :--- | :--- | :--- | :---: | :--- |
| **In-The-Wild** | `mueller91/In-The-Wild` | `eee168f92c367f8c82ff2cf42b6f61e362fd6211` | `2026` | `research/data/external/raw/in_the_wild/` |
| **ASVspoof5** | `jungjee/asvspoof5` | `5d4b1565bc0e3e79343af0b5eacc0ea395405d59` | `2026` | `research/data/external/raw/asvspoof5/` |
| **LRLspoof** | `lab260/LRLspoof` | `793f667a579756602193bb5b783ba16e80bcb7e6` | `2026` | `research/data/external/raw/lrlspoof/` |

---

## 4. Frozen Manifest Checksums

The manifests located in `research/data/external/subsets/` are cryptographically verified by `research/data/external/subsets/manifest_checksums.sha256` (repo-relative path-normalized checksums):

```
52240c841ba5535d181d8a61fc725a9da3e4c739f7f9da766136537e6fdf6062  in_the_wild_400_manifest.csv
9a7cbd82122956cee1cc39a4f7b0373441b59cf90df71a84429b095ceafd3e23  asvspoof5_a09_a16_400_manifest.csv
de18e89cb55a1180ca61135df8a90a931ac6c47df68febec0619b153cbe1fac9  lrlspoof_400_manifest.csv
```

---

## 5. Step-by-Step Reproduction Pipeline

### Step 5.1: Verify Pre-Conditions & Evaluation Pool Immutability
Verify that the `FINAL_TEST` evaluation pool and score direction assertions pass before running any pipeline code:
```powershell
python -m pytest tests/governance/test_final_test_immutable.py
python -m pytest tests/test_score_direction.py
python -m pytest tests/governance/test_role_lock.py
```
*Expected: All tests pass with OK.*

### Step 5.2: Execute Range-Streaming Materialization
Materialize the 1,200 audio files from Hugging Face:
```powershell
# Materialize In-The-Wild (400 samples)
.\.venv\Scripts\python.exe research/scripts/materialize_in_the_wild.py

# Materialize ASVspoof5 Dev Track 1 (400 samples)
.\.venv\Scripts\python.exe research/scripts/materialize_asvspoof5.py

# Materialize LRLspoof (400 samples)
.\.venv\Scripts\python.exe research/scripts/materialize_lrlspoof.py
```

### Step 5.3: Generate Manifests & Run Contamination Audit
Verify that zero samples collide with `FINAL_TEST`:
```powershell
.\.venv\Scripts\python.exe research/scripts/generate_manifests_and_audit.py
```
*Expected output: `[ALL] Collisions: 0 | AUDITED_CLEAN_ZERO_FINAL_TEST_OVERLAP`.*

### Step 5.4: Execute Side-by-Side Model Evaluation
Run AASIST and RawGAT-ST over all 1,200 samples and compute 2,000-iteration bootstrap confidence intervals:
```powershell
.\.venv\Scripts\python.exe research/scripts/run_phase4b_evaluation.py
```
*Outputs generated:*
- `research/results/phase4b/aasist_scores/in_the_wild.csv`
- `research/results/phase4b/aasist_scores/asvspoof5.csv`
- `research/results/phase4b/aasist_scores/lrlspoof.csv`
- `research/results/phase4b/rawgat_scores/in_the_wild.csv`
- `research/results/phase4b/rawgat_scores/asvspoof5.csv`
- `research/results/phase4b/rawgat_scores/lrlspoof.csv`
- `research/results/phase4b/summary.json`

---

## 6. Execution Benchmarks

Total pipeline runtime on standard development workstation (NVIDIA RTX 3050 Mobile / Broadband):
- **Materialization**: ~17 minutes (predominantly network transfer).
- **Contamination Audit**: ~3 seconds.
- **Model Inference & Bootstrap**: ~2.5 minutes (1,200 samples $\times$ 2 models + 4,000 bootstrap iterations).
- **Total End-to-End Execution**: < 20 minutes.
