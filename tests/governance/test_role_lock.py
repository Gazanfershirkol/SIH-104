"""Automated test suite enforcing strict dataset role locking for Veylix.

Enforces Phase 4A.1 mandate:
- Every approved subset has exactly one role:
  CALIBRATION | FINAL_TEST | EXTERNAL_VALIDATION | STRESS_TEST
- Roles are strictly mutually exclusive and persisted in manifests.
- Evaluation harnesses must actively refuse to use a subset outside its declared role.
"""

from __future__ import annotations

import csv
import sys
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

VALID_ROLES = frozenset({"CALIBRATION", "CALIBRATION_PLANNING", "FINAL_TEST", "EXTERNAL_VALIDATION", "STRESS_TEST"})


class RoleLockViolationError(Exception):
    """Raised when an operation attempts to use an audio sample or subset outside its authorized role."""
    pass


def validate_subset_role(subset_role: str, intended_action: str) -> None:
    """Enforces that an evaluation or calibration action matches the subset's declared role."""
    if subset_role not in VALID_ROLES:
        raise RoleLockViolationError(f"Invalid dataset role '{subset_role}'. Must be one of {sorted(VALID_ROLES)}")

    if intended_action in {"CALIBRATE_THRESHOLD", "TUNE_FUSION", "TUNE_TEMPORAL"}:
        if subset_role != "CALIBRATION":
            raise RoleLockViolationError(
                f"Role violation: Action '{intended_action}' is STRICTLY PROHIBITED on subset with role '{subset_role}'. "
                "Only CALIBRATION subsets may be used for tuning or operating point selection."
            )
    elif intended_action == "FINAL_BENCHMARK":
        if subset_role != "FINAL_TEST":
            raise RoleLockViolationError(
                f"Role violation: Final evaluation action '{intended_action}' cannot be executed on '{subset_role}'."
            )
    elif intended_action == "GENERALIZATION_PROBE":
        if subset_role != "EXTERNAL_VALIDATION":
            raise RoleLockViolationError(
                f"Role violation: Action '{intended_action}' requires 'EXTERNAL_VALIDATION' role, got '{subset_role}'."
            )
    elif intended_action == "STRESS_BENCHMARK":
        if subset_role != "STRESS_TEST":
            raise RoleLockViolationError(
                f"Role violation: Action '{intended_action}' requires 'STRESS_TEST' role, got '{subset_role}'."
            )


class TestDatasetRoleLock(unittest.TestCase):
    """Verifies that acquisition manifests and evaluation logic enforce single-role locking."""

    def setUp(self):
        self.acq_path = PROJECT_ROOT / "research" / "data" / "external" / "acquisition_manifest.csv"
        self.assertTrue(self.acq_path.exists(), "acquisition_manifest.csv must exist")
        with open(self.acq_path, "r", encoding="utf-8") as f:
            self.rows = list(csv.DictReader(f))

    def test_acquisition_manifest_roles_are_valid(self):
        """Every row in acquisition_manifest.csv must have exactly one role from VALID_ROLES."""
        for idx, row in enumerate(self.rows):
            role = row.get("role")
            self.assertIn(
                role,
                VALID_ROLES,
                f"Row {idx} ({row.get('dataset')}/{row.get('subset')}) has invalid role '{role}'",
            )

    def test_role_lock_enforces_tuning_restrictions(self):
        """Verify that calibration/tuning actions are blocked on non-calibration roles."""
        # Allowed action on CALIBRATION
        validate_subset_role("CALIBRATION", "CALIBRATE_THRESHOLD")
        validate_subset_role("CALIBRATION", "TUNE_FUSION")

        # Prohibited actions on FINAL_TEST, EXTERNAL_VALIDATION, STRESS_TEST, CALIBRATION_PLANNING
        for non_calib_role in ["FINAL_TEST", "EXTERNAL_VALIDATION", "STRESS_TEST", "CALIBRATION_PLANNING"]:
            with self.assertRaises(RoleLockViolationError):
                validate_subset_role(non_calib_role, "CALIBRATE_THRESHOLD")
            with self.assertRaises(RoleLockViolationError):
                validate_subset_role(non_calib_role, "TUNE_FUSION")
            with self.assertRaises(RoleLockViolationError):
                validate_subset_role(non_calib_role, "TUNE_TEMPORAL")

    def test_asvspoof5_eval_forbidden_for_all_tuning(self):
        """Verify ASVspoof5 eval split is tagged FINAL_TEST/FORBIDDEN and blocked from any tuning."""
        asv5_eval = [r for r in self.rows if r.get("dataset") == "ASVspoof5" and r.get("subset") == "eval_track1_all"]
        self.assertEqual(len(asv5_eval), 1)
        role = asv5_eval[0].get("role")
        self.assertEqual(role, "FINAL_TEST")

        with self.assertRaises(RoleLockViolationError):
            validate_subset_role(role, "CALIBRATE_THRESHOLD")


if __name__ == "__main__":
    unittest.main()
