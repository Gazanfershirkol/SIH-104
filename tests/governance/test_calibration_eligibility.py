"""Adversarial and negative test suite for VEYLIX calibration eligibility enforcement.

Phase 0E.1-R3.6.1 Forensic Verification:
Covers all 12 targeted adversarial test cases + negative checks:
1. test_speaker_leakage_blocks_eligibility
2. test_generator_family_leakage_blocks_eligibility
3. test_exact_generator_revision_leakage_blocks_eligibility
4. test_underlying_generator_lineage_leakage_blocks_eligibility
5. test_sample_sha_overlap_blocks_eligibility
6. test_path_and_source_id_overlap_blocks_eligibility
7. test_final_test_derived_attack_reference_leakage_blocks_eligibility
8. test_not_checked_status_fails_closed_to_blocked
9. test_not_establishable_status_fails_closed_to_blocked
10. test_rights_ambiguity_or_blocked_blocks_eligibility
11. test_replay_with_not_applicable_generator_rights_proceeds
12. test_fully_clean_disjoint_configuration_achieves_eligible_for_fit
13. test_missing_fields_fail_closed_to_blocked
14. test_intentional_robustness_exception_registration_honored
"""

from __future__ import annotations

import sys
import unittest
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict

_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = _DIR.parents[1]
for _p in (str(PROJECT_ROOT), str(_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:
    from tests.governance.calibration_eligibility import (
        BenchmarkReferenceData,
        CalibrationEligibility,
        evaluate_calibration_eligibility,
    )
except ModuleNotFoundError:
    try:
        from calibration_eligibility import (
            BenchmarkReferenceData,
            CalibrationEligibility,
            evaluate_calibration_eligibility,
        )
    except ModuleNotFoundError:
        from tests.research.calibration_eligibility import (
            BenchmarkReferenceData,
            CalibrationEligibility,
            evaluate_calibration_eligibility,
        )


def _get_clean_reference_benchmark() -> BenchmarkReferenceData:
    """Deterministic synthetic benchmark fixtures representing frozen FINAL_TEST."""
    return BenchmarkReferenceData(
        speaker_ids={"ft_spk_001", "ft_spk_002", "ft_spk_003", "ft_spk_457"},
        sample_ids={"ft_sample_0001", "ft_sample_0002", "ft_sample_2050"},
        sample_shas={
            "1111111111111111111111111111111111111111111111111111111111111111",
            "2222222222222222222222222222222222222222222222222222222222222222",
        },
        sample_paths={
            "data/final_test/spk_001_clean.wav",
            "data/final_test/spk_002_noisy.wav",
        },
        generator_families={"ASVSPOOF_BASELINE_TTS", "LRL_VITS_BASE"},
        generator_revisions={"aaaa0000bbbb1111cccc2222dddd3333eeee4444"},
        generator_lineages={"coqui_vits_foundation_v1"},
    )


def _get_clean_calibration_config() -> Dict[str, Any]:
    """Deterministic clean, fully qualified calibration configuration."""
    return {
        "language_scope": {
            "language": "hi",
            "scope_status": "ACTIVE_SCOPE",
        },
        "genuine_reference_population": {
            "population_id": "clean_human_hi_pool_01",
            "provenance_status": "BONA_FIDE_HUMAN",
            "speaker_status": "VERIFIED_DISCRETE_SPEAKERS",
            "internal_speaker_disjointness_status": "VERIFIED",
            "cross_dataset_speaker_disjointness_status": "VERIFIED",
            "sample_overlap_status": "VERIFIED_ZERO",
            "rights_status": "RESEARCH_USE_CLEARED",
            "artifact_status": "HASH_LOCKED",
            "artifact_sha256": "abcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcdefabcd",
            "artifact_size": 1048576,
            "artifact_identifier": "clean_human_hi_pool_01.tar.gz",
            "speaker_ids": {"cal_spk_101", "cal_spk_102", "cal_spk_103"},
            "sample_ids": {"cal_sample_0101", "cal_sample_0102"},
            "sample_shas": {
                "3333333333333333333333333333333333333333333333333333333333333333",
                "4444444444444444444444444444444444444444444444444444444444444444",
            },
            "sample_paths": {"data/cal_fit/human_spk101.wav", "data/cal_fit/human_spk102.wav"},
        },
        "attack_population": {
            "population_id": "clean_attack_hi_pool_01",
            "attack_mechanism": "TTS",
            "generator_id": "indicf5_hi_cal",
            "generator_family": "INDIC_F5_TTS",
            "generator_disjointness_status": "VERIFIED",
            "sample_overlap_status": "VERIFIED_ZERO",
            "lineage_overlap_status": "VERIFIED_ZERO",
            "attack_identity_status": "VERIFIED",
            "rights_status": "RESEARCH_USE_CLEARED",
            "artifact_status": "HASH_LOCKED",
            "artifact_sha256": "8888888888888888888888888888888888888888888888888888888888888888",
            "artifact_size": 2097152,
            "artifact_identifier": "clean_attack_hi_pool_01.tar.gz",
            "attack_provenance": {
                "provenance_type": "SYNTHETIC_TTS",
                "source_ids": ["cal_spk_101"],
                "conditioning_speaker_ids": ["cal_spk_102"],
                "derived_from_sample_ids": ["cal_sample_0101"],
                "derived_from_waveforms": ["3333333333333333333333333333333333333333333333333333333333333333"],
                "source_dataset_lineage": ["data/cal_fit/human_spk101.wav"],
                "generator_revision": "6fb7e24b4ec015a812df5dc8f5db99712a149a4e",
            },
            "sample_ids": {"cal_atk_sample_001", "cal_atk_sample_002"},
            "sample_shas": {
                "5555555555555555555555555555555555555555555555555555555555555555",
                "6666666666666666666666666666666666666666666666666666666666666666",
            },
            "sample_paths": {"data/cal_fit/atk_spk101.wav", "data/cal_fit/atk_spk102.wav"},
        },
        "generator": {
            "canonical_model_id": "ai4bharat/IndicF5",
            "generator_family": "INDIC_F5_TTS",
            "underlying_model_lineage": "indicf5_dit_flow_matching",
            "model_artifact_revision": "6fb7e24b4ec015a812df5dc8f5db99712a149a4e",
            "source_repository": "https://huggingface.co/ai4bharat/IndicF5",
            "source_repository_commit": "6fb7e24b4ec015a812df5dc8f5db99712a149a4e",
            "specification_status": "SPECIFICATION_REVIEWED",
            "rights_status": "RESEARCH_USE_CLEARED",
            "runtime_status": "RUNTIME_LOAD_VERIFIED",
            "artifact_status": "HASH_LOCKED",
            "artifact_sha256": "9999999999999999999999999999999999999999999999999999999999999999",
            "artifact_size": 4194304,
            "artifact_identifier": "model.safetensors",
            "robustness_exception_registered": False,
        },
        "stress_transforms": {
            "stress_transforms": ["OPUS"],
        },
        "intended_use": {
            "scope": "RESEARCH_ONLY",
        },
        "evaluation": {
            "protocol_status": "PROTOCOL_FROZEN",
            "evaluation_status": "UNBENCHMARKED",
            "final_test_consumption_status": "UNCONSUMED",
        },
    }


class TestCalibrationEligibilityGate(unittest.TestCase):
    """Adversarial and forensic test cases verifying the eligibility gate."""

    def setUp(self):
        self.benchmark_ref = _get_clean_reference_benchmark()
        self.config = _get_clean_calibration_config()

    def test_1_speaker_leakage_blocks_eligibility(self):
        """1. Speaker leakage into FINAL_TEST must fail closed to BLOCKED."""
        cfg = deepcopy(self.config)
        cfg["genuine_reference_population"]["speaker_ids"].add("ft_spk_001")
        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res.gate_details["speaker_disjointness_verified"])
        self.assertTrue(any("Speaker leakage detected" in r for r in res.reasons))

    def test_2_generator_family_leakage_blocks_eligibility(self):
        """2. Generator-family match with FINAL_TEST must fail closed to BLOCKED."""
        cfg = deepcopy(self.config)
        cfg["generator"]["generator_family"] = "LRL_VITS_BASE"
        cfg["attack_population"]["generator_family"] = "LRL_VITS_BASE"
        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res.gate_details["generator_disjointness_verified"])
        self.assertTrue(any("Generator family leakage detected" in r for r in res.reasons))

    def test_3_exact_generator_revision_leakage_blocks_eligibility(self):
        """3. Exact generator revision/commit matching FINAL_TEST must fail closed to BLOCKED."""
        cfg = deepcopy(self.config)
        cfg["generator"]["model_artifact_revision"] = "aaaa0000bbbb1111cccc2222dddd3333eeee4444"
        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res.gate_details["generator_disjointness_verified"])
        self.assertTrue(any("Exact generator revision leakage" in r for r in res.reasons))

    def test_4_underlying_generator_lineage_leakage_blocks_eligibility(self):
        """4. Different family but shared underlying foundation lineage must fail closed to BLOCKED."""
        cfg = deepcopy(self.config)
        cfg["generator"]["generator_family"] = "NOVEL_WRAPPED_TTS"
        cfg["generator"]["underlying_model_lineage"] = "coqui_vits_foundation_v1"
        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res.gate_details["generator_disjointness_verified"])
        self.assertTrue(any("Underlying generator lineage leakage" in r for r in res.reasons))

    def test_5_sample_sha_overlap_blocks_eligibility(self):
        """5. Candidate sample SHA matching FINAL_TEST must fail closed to BLOCKED."""
        cfg = deepcopy(self.config)
        cfg["genuine_reference_population"]["sample_shas"].add(
            "1111111111111111111111111111111111111111111111111111111111111111"
        )
        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res.gate_details["sample_overlap_verified_zero"])
        self.assertTrue(any("sample SHA-256 overlap" in r for r in res.reasons))

    def test_6_path_and_source_id_overlap_blocks_eligibility(self):
        """6. Canonical path or source-ID matching FINAL_TEST must fail closed to BLOCKED."""
        cfg = deepcopy(self.config)
        cfg["attack_population"]["sample_paths"].add("data/final_test/spk_002_noisy.wav")
        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res.gate_details["sample_overlap_verified_zero"])
        self.assertTrue(any("canonical path overlap detected" in r for r in res.reasons))

    def test_7_final_test_derived_attack_reference_leakage_blocks_eligibility(self):
        """7. FINAL_TEST speaker used as VC cloning reference or conditioning material must BLOCK."""
        cfg = deepcopy(self.config)
        # FINAL_TEST speaker ft_spk_457 used as cloning source
        cfg["attack_population"]["attack_provenance"]["source_ids"] = ["ft_spk_457"]
        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res.gate_details["attack_lineage_overlap_verified_zero"])
        self.assertTrue(any("FINAL_TEST speaker used as VC cloning reference" in r for r in res.reasons))

        # FINAL_TEST waveform used as derivation waveform
        cfg2 = deepcopy(self.config)
        cfg2["attack_population"]["attack_provenance"]["derived_from_waveforms"] = [
            "2222222222222222222222222222222222222222222222222222222222222222"
        ]
        res2 = evaluate_calibration_eligibility(cfg2, self.benchmark_ref)
        self.assertEqual(res2.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res2.gate_details["attack_lineage_overlap_verified_zero"])
        self.assertTrue(any("FINAL_TEST waveform used to derive attack audio" in r for r in res2.reasons))

    def test_8_not_checked_status_fails_closed_to_blocked(self):
        """8. Any dimension left as NOT_CHECKED must fail closed to BLOCKED."""
        cfg = deepcopy(self.config)
        cfg["genuine_reference_population"]["sample_overlap_status"] = "NOT_CHECKED"
        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res.gate_details["genuine_reference_qualified"])

    def test_9_not_establishable_status_fails_closed_to_blocked(self):
        """9. Any dimension evaluated as NOT_ESTABLISHABLE must fail closed to BLOCKED."""
        cfg = deepcopy(self.config)
        cfg["genuine_reference_population"]["cross_dataset_speaker_disjointness_status"] = "NOT_ESTABLISHABLE"
        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res.gate_details["genuine_reference_qualified"])
        self.assertFalse(res.gate_details["speaker_disjointness_verified"])

    def test_10_rights_ambiguity_or_blocked_blocks_eligibility(self):
        """10. Unresolved rights, AMBIGUOUS, or BLOCKED status must fail closed to BLOCKED."""
        cfg = deepcopy(self.config)
        cfg["genuine_reference_population"]["rights_status"] = "AMBIGUOUS"
        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res.gate_details["intended_use_rights_verified"])

        cfg_comm = deepcopy(self.config)
        cfg_comm["intended_use"]["scope"] = "COMMERCIAL_INFERENCE"
        # Rights are only RESEARCH_USE_CLEARED, should fail commercial scope
        res_comm = evaluate_calibration_eligibility(cfg_comm, self.benchmark_ref)
        self.assertEqual(res_comm.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res_comm.gate_details["intended_use_rights_verified"])

    def test_11_replay_with_not_applicable_generator_rights_proceeds(self):
        """11. Physical acoustic replay with generator.rights_status=NOT_APPLICABLE proceeds."""
        cfg = deepcopy(self.config)
        cfg["attack_population"]["attack_mechanism"] = "REPLAY"
        cfg["attack_population"]["generator_id"] = "NOT_APPLICABLE"
        cfg["attack_population"]["generator_disjointness_status"] = "NOT_APPLICABLE"
        cfg["attack_population"]["attack_provenance"] = {
            "provenance_type": "ACOUSTIC_REPLAY",
            "playback_device": "genelec_8010a",
            "transducer": "moving_coil",
            "microphone": "shure_sm58",
            "recording_environment": "semi_anechoic",
            "recording_chain": "focusrite_scarlett_2i2",
        }
        cfg["generator"]["canonical_model_id"] = "NOT_APPLICABLE"
        cfg["generator"]["generator_family"] = "NOT_APPLICABLE"
        cfg["generator"]["specification_status"] = "NOT_APPLICABLE"
        cfg["generator"]["rights_status"] = "NOT_APPLICABLE"
        cfg["generator"]["runtime_status"] = "NOT_APPLICABLE"
        cfg["generator"]["artifact_status"] = "NOT_APPLICABLE"

        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.ELIGIBLE_FOR_FIT)
        self.assertTrue(res.gate_details["intended_use_rights_verified"])
        self.assertTrue(res.gate_details["generator_specification"])
        self.assertTrue(res.gate_details["generator_disjointness_verified"])

    def test_12_fully_clean_disjoint_configuration_achieves_eligible_for_fit(self):
        """12. A pristine, verified, disjoint configuration successfully achieves ELIGIBLE_FOR_FIT."""
        res = evaluate_calibration_eligibility(self.config, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.ELIGIBLE_FOR_FIT, f"Failed with: {res.reasons}")
        self.assertEqual(len(res.reasons), 0)
        self.assertTrue(all(res.gate_details.values()))

    def test_13_missing_fields_fail_closed_to_blocked(self):
        """13. Missing fields (e.g. empty config or stripped sections) fail closed to BLOCKED."""
        res_empty = evaluate_calibration_eligibility({}, self.benchmark_ref)
        self.assertEqual(res_empty.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res_empty.gate_details["language_scope"])

        cfg_incomplete = deepcopy(self.config)
        del cfg_incomplete["generator"]["artifact_status"]
        res_inc = evaluate_calibration_eligibility(cfg_incomplete, self.benchmark_ref)
        self.assertEqual(res_inc.status, CalibrationEligibility.BLOCKED)
        self.assertFalse(res_inc.gate_details["artifact_integrity_verified"])

    def test_14_intentional_robustness_exception_registration_honored(self):
        """14. Benchmark robustness exception registered explicitly allows evaluation without silent pass."""
        cfg = deepcopy(self.config)
        # Deliberately using same family as FINAL_TEST
        cfg["generator"]["generator_family"] = "LRL_VITS_BASE"
        cfg["attack_population"]["generator_family"] = "LRL_VITS_BASE"
        cfg["generator"]["robustness_exception_registered"] = True

        res = evaluate_calibration_eligibility(cfg, self.benchmark_ref)
        self.assertEqual(res.status, CalibrationEligibility.ELIGIBLE_FOR_FIT)
        self.assertTrue(res.gate_details["generator_disjointness_verified"])


if __name__ == "__main__":
    unittest.main()
