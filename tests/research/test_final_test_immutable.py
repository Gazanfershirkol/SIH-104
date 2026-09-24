"""Automated cryptographic immutability test for Veylix FINAL_TEST evaluation pool.

Enforces Phase 4A.1 mandate:
- FINAL_TEST manifest/checksum has not changed
- Stores explicit FINAL_TEST manifest hash and Merkle-style partition hash
- Verifies sample count (2,050) and label distribution (1,610 genuine, 440 spoof)
- Prevents accidental tampering or leakage into final evaluation data.
"""

from __future__ import annotations

import hashlib
import sys
import unittest
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# Cryptographic Integrity Constants
EXPECTED_MANIFEST_FULL_SHA256 = (
    "9bd458caa4663dce0a64bdf1452f1b374e18f7f1e647843063644e4553b2a5bc"
)
EXPECTED_FINAL_TEST_PARTITION_SHA256 = (
    "197b63b6e0d5e365e809e50370190bbe2e16c68a1d976585d722a10ca4e4dcc4"
)
EXPECTED_FINAL_TEST_CONCAT_HASH = (
    "fe36061c14046f3d6ee78af1b63a5e714a560e113f1bf84c76f25ab34401f47c"
)
EXPECTED_FINAL_TEST_COUNT = 2050
EXPECTED_FINAL_TEST_GENUINE_COUNT = 1610
EXPECTED_FINAL_TEST_SPOOF_COUNT = 440


class TestFinalTestImmutability(unittest.TestCase):
    """Test suite verifying that the locked evaluation pool remains 100% immutable."""

    @classmethod
    def setUpClass(cls):
        cls.manifest_path = PROJECT_ROOT / "research" / "data" / "calibration" / "manifest.csv"
        cls.checksums_path = PROJECT_ROOT / "research" / "data" / "calibration" / "checksums.sha256"

        if not cls.manifest_path.exists():
            raise FileNotFoundError(f"Manifest missing: {cls.manifest_path}")

        cls.manifest_bytes = cls.manifest_path.read_bytes()
        cls.df = pd.read_csv(cls.manifest_path)
        cls.ft = cls.df[cls.df["split"] == "FINAL_TEST"].sort_values("sample_id")

    def test_manifest_file_checksum(self):
        """Verify the exact SHA-256 of research/data/calibration/manifest.csv matches baseline."""
        computed_sha256 = hashlib.sha256(self.manifest_bytes).hexdigest()
        self.assertEqual(
            computed_sha256,
            EXPECTED_MANIFEST_FULL_SHA256,
            "manifest.csv has been modified! Full file SHA-256 does not match frozen baseline.",
        )

    def test_final_test_sample_count_and_distribution(self):
        """Verify FINAL_TEST has exactly 2,050 samples (1,610 genuine, 440 spoof)."""
        self.assertEqual(
            len(self.ft),
            EXPECTED_FINAL_TEST_COUNT,
            f"FINAL_TEST count changed: expected {EXPECTED_FINAL_TEST_COUNT}, got {len(self.ft)}",
        )

        genuine_count = int((self.ft["label"] == "genuine").sum())
        spoof_count = int((self.ft["label"] == "spoof").sum())

        self.assertEqual(genuine_count, EXPECTED_FINAL_TEST_GENUINE_COUNT)
        self.assertEqual(spoof_count, EXPECTED_FINAL_TEST_SPOOF_COUNT)

    def test_final_test_partition_content_hash(self):
        """Verify deterministic CSV partition serialization hash of FINAL_TEST rows."""
        ft_csv_bytes = self.ft.to_csv(index=False).encode("utf-8")
        computed_partition_hash = hashlib.sha256(ft_csv_bytes).hexdigest()
        self.assertEqual(
            computed_partition_hash,
            EXPECTED_FINAL_TEST_PARTITION_SHA256,
            "FINAL_TEST partition contents have been modified!",
        )

    def test_final_test_sample_hashes_concatenation(self):
        """Verify sequential concatenation digest of all 2,050 sample SHA-256 hashes."""
        concat_hashes = "".join(self.ft["sha256"].str.lower().tolist()).encode("utf-8")
        computed_concat_hash = hashlib.sha256(concat_hashes).hexdigest()
        self.assertEqual(
            computed_concat_hash,
            EXPECTED_FINAL_TEST_CONCAT_HASH,
            "One or more sample SHA-256 digests in FINAL_TEST were altered!",
        )


if __name__ == "__main__":
    unittest.main()
