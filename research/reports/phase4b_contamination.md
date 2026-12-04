# Phase 4B: External Dataset Contamination & Immutability Audit

## 1. Contamination Audit Protocol

To maintain complete scientific validity and prevent data leakage, an automated, cross-corpus cryptographic audit was conducted immediately following physical materialization. 

The audit compared the SHA-256 digests of all **1,200 materialized external audio files** against:
1. The **2,050 samples** comprising the locked `FINAL_TEST` evaluation pool (`research/data/calibration/manifest.csv`).
2. The full **4,461 samples** of the candidate calibration pool (`DEV_CALIBRATION` + `FINAL_TEST`).

Script reference: `research/scripts/generate_manifests_and_audit.py`.

---

## 2. Hash Collision Audit Results

| Dataset Subgroup | Materialized Samples | Unique Hashes | Collisions with `FINAL_TEST` (2,050 samples) | Collisions with Full Calibration Pool (4,461 samples) | Contamination Status | Audit Verdict |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **In-The-Wild** | 400 | 400 | **0** | **0** | `AUDITED_CLEAN_ZERO_FINAL_TEST_OVERLAP` | **PASS** |
| **ASVspoof5** (Dev A09–A16) | 400 | 400 | **0** | **0** | `AUDITED_CLEAN_ZERO_FINAL_TEST_OVERLAP` | **PASS** |
| **LRLspoof** (Spoof-Only) | 400 | 400 | **0** | **0** | `AUDITED_CLEAN_ZERO_FINAL_TEST_OVERLAP` | **PASS** |
| **Consolidated External** | **1,200** | **1,200** | **0** | **0** | `AUDITED_CLEAN_ZERO_FINAL_TEST_OVERLAP` | **PASS** |

### Findings:
- Exactly zero SHA-256 collisions were found between the materialized external evaluation subsets and the internal evaluation data.
- Zero collisions exist against the developer calibration candidate set.
- All 1,200 external samples are cryptographically distinct from any sample previously observed by or stored in Veylix.

---

## 3. Evaluation Pool Immutability Verification

Automated regression suite `tests/governance/test_final_test_immutable.py` verifies immutability before and after materialization (historically executed via `tests/research/test_final_test_immutable.py`).

### Cryptographic Baseline Verification
- **Full Manifest SHA-256**: `9bd458caa4663dce0a64bdf1452f1b374e18f7f1e647843063644e4553b2a5bc` (MATCH)
- **FINAL_TEST Partition Hash**: `197b63b6e0d5e365e809e50370190bbe2e16c68a1d976585d722a10ca4e4dcc4` (MATCH)
- **FINAL_TEST Concatenation Digest**: `fe36061c14046f3d6ee78af1b63a5e714a560e113f1bf84c76f25ab34401f47c` (MATCH)
- **Sample Distribution**: 2,050 total (1,610 genuine, 440 spoof) (MATCH)

```
tests/governance/test_final_test_immutable.py:
  test_final_test_partition_content_hash ... ok
  test_final_test_sample_count_and_distribution ... ok
  test_final_test_sample_hashes_concatenation ... ok
  test_manifest_file_checksum ... ok

Ran 4 tests in 0.134s: OK
```

The frozen `FINAL_TEST` evaluation pool remains 100% immutable and uncorrupted.
