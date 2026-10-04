"""Canonical calibration eligibility predicate and governance gate enforcement for VEYLIX.

Phase 0E.1-R3.6.1 Research-Integrity Enforcement:
- Enforces strict qualification for parametric calibration fitting (`ELIGIBLE_FOR_FIT` vs `BLOCKED`).
- Fails closed on any unknown, missing, unreviewed, or leaked dimensions.
- Enforces multi-dimensional disjointness and zero-overlap across:
    1. Speaker disjointness (genuine and attack target/conditioning identities)
    2. Generator disjointness (family, exact revision, model commit, and underlying architecture lineage)
    3. Sample overlap (exact SHA-256 digests, recording/source IDs, canonical paths)
    4. Attack-reference and conditioning lineage (VC source/target, TTS reference conditioning, derived waveforms)
- Implements replay rights semantics where generator rights are NOT_APPLICABLE.
- Requires concrete 64-char hex digests for all HASH_LOCKED artifacts.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Set

HEX_64_PATTERN = re.compile(r"^[0-9a-f]{64}$")
COMMIT_40_PATTERN = re.compile(r"^[0-9a-f]{40}$")


class CalibrationEligibility(str, Enum):
    ELIGIBLE_FOR_FIT = "ELIGIBLE_FOR_FIT"
    BLOCKED = "BLOCKED"


@dataclass
class BenchmarkReferenceData:
    """Authoritative frozen evaluation benchmark references (e.g. FINAL_TEST partition)."""
    speaker_ids: Set[str] = field(default_factory=set)
    sample_ids: Set[str] = field(default_factory=set)
    sample_shas: Set[str] = field(default_factory=set)
    sample_paths: Set[str] = field(default_factory=set)
    generator_families: Set[str] = field(default_factory=set)
    generator_revisions: Set[str] = field(default_factory=set)
    generator_lineages: Set[str] = field(default_factory=set)


@dataclass
class CalibrationEligibilityResult:
    status: CalibrationEligibility
    reasons: List[str]
    gate_details: Dict[str, bool]


def _is_valid_sha256(val: Optional[str]) -> bool:
    if not val or not isinstance(val, str):
        return False
    return bool(HEX_64_PATTERN.match(val.lower()))


def _is_valid_commit(val: Optional[str]) -> bool:
    if not val or not isinstance(val, str):
        return False
    return bool(COMMIT_40_PATTERN.match(val.lower()))


def evaluate_calibration_eligibility(
    config: Dict[str, Any],
    benchmark_ref: Optional[BenchmarkReferenceData] = None,
) -> CalibrationEligibilityResult:
    """Evaluate the 10 calibration eligibility prerequisites against a configuration.

    Fails closed: Any missing field, unreviewed status, or detected leakage results
    in CalibrationEligibility.BLOCKED with explicit diagnostic reasons.
    """
    reasons: List[str] = []
    gate_details: Dict[str, bool] = {}

    if not isinstance(config, dict):
        return CalibrationEligibilityResult(
            status=CalibrationEligibility.BLOCKED,
            reasons=["Configuration must be a dictionary."],
            gate_details={"valid_config_type": False},
        )

    # -------------------------------------------------------------------------
    # 1. Language Scope
    # -------------------------------------------------------------------------
    lang_scope = config.get("language_scope") or {}
    lang_status = lang_scope.get("scope_status")
    if lang_status in {"ACTIVE_SCOPE", "FALLBACK_SCOPE_APPROVED"}:
        gate_details["language_scope"] = True
    else:
        gate_details["language_scope"] = False
        reasons.append(f"Language scope invalid: got '{lang_status}', expected ACTIVE_SCOPE or FALLBACK_SCOPE_APPROVED.")

    # -------------------------------------------------------------------------
    # 2. Generator Specification & Lineage Identity
    # -------------------------------------------------------------------------
    gen = config.get("generator") or {}
    attack_pop = config.get("attack_population") or {}
    attack_mech = attack_pop.get("attack_mechanism")

    if attack_mech == "REPLAY" and gen.get("specification_status") == "NOT_APPLICABLE":
        gate_details["generator_specification"] = True
    else:
        gen_spec = gen.get("specification_status")
        gen_id = gen.get("canonical_model_id")
        gen_rev = gen.get("model_artifact_revision")
        gen_repo = gen.get("source_repository")
        gen_commit = gen.get("source_repository_commit")

        if gen_spec == "SPECIFICATION_REVIEWED" and gen_id and gen_rev and gen_repo:
            if gen_commit and (_is_valid_commit(gen_commit) or gen_commit == "UNPINNED"):
                gate_details["generator_specification"] = True
            else:
                gate_details["generator_specification"] = False
                reasons.append(f"Generator commit invalid: '{gen_commit}'. Must be 40-char hex commit or UNPINNED.")
        else:
            gate_details["generator_specification"] = False
            reasons.append(f"Generator specification invalid: spec='{gen_spec}', id='{gen_id}', rev='{gen_rev}'.")

    # -------------------------------------------------------------------------
    # 3. Genuine Reference Population Qualification
    # -------------------------------------------------------------------------
    genuine = config.get("genuine_reference_population") or {}
    gen_prov = genuine.get("provenance_status")
    gen_spk = genuine.get("speaker_status")
    gen_int_spk = genuine.get("internal_speaker_disjointness_status")
    gen_cross_spk = genuine.get("cross_dataset_speaker_disjointness_status")
    gen_art_status = genuine.get("artifact_status")
    gen_art_sha = genuine.get("artifact_sha256")
    gen_art_size = genuine.get("artifact_size")
    gen_sample_overlap = genuine.get("sample_overlap_status")

    genuine_valid = True
    if gen_prov != "BONA_FIDE_HUMAN":
        genuine_valid = False
        reasons.append(f"Genuine reference provenance must be BONA_FIDE_HUMAN, got '{gen_prov}'.")
    if gen_spk != "VERIFIED_DISCRETE_SPEAKERS":
        genuine_valid = False
        reasons.append(f"Genuine reference speaker_status must be VERIFIED_DISCRETE_SPEAKERS, got '{gen_spk}'.")
    if gen_int_spk != "VERIFIED":
        genuine_valid = False
        reasons.append(f"Genuine reference internal_speaker_disjointness must be VERIFIED, got '{gen_int_spk}'.")
    if gen_cross_spk != "VERIFIED":
        genuine_valid = False
        reasons.append(f"Genuine reference cross_dataset_speaker_disjointness must be VERIFIED, got '{gen_cross_spk}'.")
    if gen_art_status != "HASH_LOCKED" or not _is_valid_sha256(gen_art_sha) or not (isinstance(gen_art_size, int) and gen_art_size > 0):
        genuine_valid = False
        reasons.append(f"Genuine reference artifact must be HASH_LOCKED with valid SHA-256 and size, got status='{gen_art_status}', sha='{gen_art_sha}'.")
    if gen_sample_overlap != "VERIFIED_ZERO":
        genuine_valid = False
        reasons.append(f"Genuine reference sample_overlap_status must be VERIFIED_ZERO, got '{gen_sample_overlap}'.")

    gate_details["genuine_reference_qualified"] = genuine_valid

    # -------------------------------------------------------------------------
    # 4. Attack Population Qualification & Structured Provenance
    # -------------------------------------------------------------------------
    atk_art_status = attack_pop.get("artifact_status")
    atk_art_sha = attack_pop.get("artifact_sha256")
    atk_art_size = attack_pop.get("artifact_size")
    atk_sample_overlap = attack_pop.get("sample_overlap_status")
    atk_lineage_overlap = attack_pop.get("lineage_overlap_status")
    atk_prov = attack_pop.get("attack_provenance")

    attack_valid = True
    if attack_mech not in {"TTS", "VC", "NAC_RESYNTHESIS", "REPLAY", "OTHER"}:
        attack_valid = False
        reasons.append(f"Invalid attack_mechanism: '{attack_mech}'.")

    if atk_art_status != "HASH_LOCKED" or not _is_valid_sha256(atk_art_sha) or not (isinstance(atk_art_size, int) and atk_art_size > 0):
        attack_valid = False
        reasons.append(f"Attack artifact must be HASH_LOCKED with valid SHA-256 and size, got status='{atk_art_status}', sha='{atk_art_sha}'.")

    if atk_sample_overlap != "VERIFIED_ZERO":
        attack_valid = False
        reasons.append(f"Attack population sample_overlap_status must be VERIFIED_ZERO, got '{atk_sample_overlap}'.")

    if atk_lineage_overlap != "VERIFIED_ZERO":
        attack_valid = False
        reasons.append(f"Attack population lineage_overlap_status must be VERIFIED_ZERO, got '{atk_lineage_overlap}'.")

    if not isinstance(atk_prov, dict) or not atk_prov.get("provenance_type"):
        attack_valid = False
        reasons.append("Attack population attack_provenance must be a structured dictionary with provenance_type.")

    gate_details["attack_population_qualified"] = attack_valid

    # -------------------------------------------------------------------------
    # 5. Intended-Use Rights Verification (Replay Semantics Supported)
    # -------------------------------------------------------------------------
    intended_use = config.get("intended_use") or {}
    declared_scope = intended_use.get("scope")
    gen_rights = gen.get("rights_status")
    source_rights = genuine.get("rights_status")
    atk_rights = attack_pop.get("rights_status")

    if declared_scope not in {"RESEARCH_ONLY", "DUAL_USE_EVALUATION", "COMMERCIAL_INFERENCE"}:
        gate_details["intended_use_rights_verified"] = False
        reasons.append(f"Invalid intended_use.scope: '{declared_scope}'.")
    else:
        allowed_cleared = {"RESEARCH_USE_CLEARED", "COMMERCIAL_USE_CLEARED"} if declared_scope in {"RESEARCH_ONLY", "DUAL_USE_EVALUATION"} else {"COMMERCIAL_USE_CLEARED"}

        rights_valid = True
        if source_rights not in allowed_cleared:
            rights_valid = False
            reasons.append(f"Genuine reference rights '{source_rights}' do not clear declared scope '{declared_scope}'.")

        if atk_rights not in allowed_cleared:
            rights_valid = False
            reasons.append(f"Attack population rights '{atk_rights}' do not clear declared scope '{declared_scope}'.")

        # Generator rights special case for pure acoustic replay
        if attack_mech == "REPLAY" and gen_rights == "NOT_APPLICABLE":
            pass  # Non-generative replay does not require generator rights
        else:
            if gen_rights not in allowed_cleared:
                rights_valid = False
                reasons.append(f"Generator rights '{gen_rights}' do not clear declared scope '{declared_scope}'.")

        gate_details["intended_use_rights_verified"] = rights_valid

    # -------------------------------------------------------------------------
    # 6. Genuine Cross-Dataset Speaker Disjointness
    # -------------------------------------------------------------------------
    speaker_disjoint_valid = True
    if gen_cross_spk != "VERIFIED":
        speaker_disjoint_valid = False

    if benchmark_ref and benchmark_ref.speaker_ids:
        gen_speakers = set(genuine.get("speaker_ids") or [])
        leaked_speakers = gen_speakers.intersection(benchmark_ref.speaker_ids)
        if leaked_speakers:
            speaker_disjoint_valid = False
            reasons.append(f"Speaker leakage detected: {len(leaked_speakers)} genuine speakers overlap with FINAL_TEST: {sorted(list(leaked_speakers))[:5]}")

    gate_details["speaker_disjointness_verified"] = speaker_disjoint_valid

    # -------------------------------------------------------------------------
    # 7. Generator Disjointness (Family, Revision, Lineage, Robustness Exception)
    # -------------------------------------------------------------------------
    gen_disjoint_status = attack_pop.get("generator_disjointness_status")
    atk_id_status = attack_pop.get("attack_identity_status")

    gen_disjoint_valid = True
    if attack_mech == "REPLAY" and gen_disjoint_status == "NOT_APPLICABLE":
        pass
    elif gen.get("robustness_exception_registered") is True:
        # Explicit registered benchmark robustness exception
        pass
    else:
        if gen_disjoint_status != "VERIFIED":
            gen_disjoint_valid = False
            reasons.append(f"Generator disjointness must be VERIFIED, got '{gen_disjoint_status}'.")

        if benchmark_ref:
            # Check family
            gen_family = gen.get("generator_family") or attack_pop.get("generator_family")
            if gen_family and gen_family in benchmark_ref.generator_families:
                gen_disjoint_valid = False
                reasons.append(f"Generator family leakage detected: '{gen_family}' is present in FINAL_TEST generator families.")

            # Check revision
            gen_rev = gen.get("model_artifact_revision")
            if gen_rev and gen_rev in benchmark_ref.generator_revisions:
                gen_disjoint_valid = False
                reasons.append(f"Exact generator revision leakage detected: commit '{gen_rev}' is in FINAL_TEST revisions.")

            # Check commit
            gen_commit = gen.get("source_repository_commit")
            if gen_commit and gen_commit in benchmark_ref.generator_revisions:
                gen_disjoint_valid = False
                reasons.append(f"Source repository commit leakage detected: '{gen_commit}' in FINAL_TEST revisions.")

            # Check underlying model lineage
            gen_lineage = gen.get("underlying_model_lineage")
            if gen_lineage and gen_lineage in benchmark_ref.generator_lineages:
                gen_disjoint_valid = False
                reasons.append(f"Underlying generator lineage leakage detected: '{gen_lineage}' shares lineage with FINAL_TEST.")

    if atk_id_status not in {"VERIFIED", "NOT_APPLICABLE"}:
        gen_disjoint_valid = False
        reasons.append(f"Attack identity status must be VERIFIED or NOT_APPLICABLE, got '{atk_id_status}'.")

    gate_details["generator_disjointness_verified"] = gen_disjoint_valid

    # -------------------------------------------------------------------------
    # 8. Sample & Content Overlap (Dual-Key: SHA + ID + Path)
    # -------------------------------------------------------------------------
    sample_overlap_valid = True
    if gen_sample_overlap != "VERIFIED_ZERO" or atk_sample_overlap != "VERIFIED_ZERO":
        sample_overlap_valid = False

    if benchmark_ref:
        # Check SHAs
        gen_shas = set(genuine.get("sample_shas") or [])
        atk_shas = set(attack_pop.get("sample_shas") or [])
        if gen_shas.intersection(benchmark_ref.sample_shas):
            sample_overlap_valid = False
            reasons.append("Genuine reference sample SHA-256 overlap detected with FINAL_TEST.")
        if atk_shas.intersection(benchmark_ref.sample_shas):
            sample_overlap_valid = False
            reasons.append("Attack sample SHA-256 overlap detected with FINAL_TEST.")

        # Check sample IDs
        gen_ids = set(genuine.get("sample_ids") or [])
        atk_ids = set(attack_pop.get("sample_ids") or [])
        if gen_ids.intersection(benchmark_ref.sample_ids):
            sample_overlap_valid = False
            reasons.append("Genuine reference sample ID overlap detected with FINAL_TEST.")
        if atk_ids.intersection(benchmark_ref.sample_ids):
            sample_overlap_valid = False
            reasons.append("Attack sample ID overlap detected with FINAL_TEST.")

        # Check relative paths
        gen_paths = set(genuine.get("sample_paths") or [])
        atk_paths = set(attack_pop.get("sample_paths") or [])
        if gen_paths.intersection(benchmark_ref.sample_paths):
            sample_overlap_valid = False
            reasons.append("Genuine reference canonical path overlap detected with FINAL_TEST.")
        if atk_paths.intersection(benchmark_ref.sample_paths):
            sample_overlap_valid = False
            reasons.append("Attack canonical path overlap detected with FINAL_TEST.")

    gate_details["sample_overlap_verified_zero"] = sample_overlap_valid

    # -------------------------------------------------------------------------
    # 9. Attack-Reference & Conditioning Lineage Overlap
    # -------------------------------------------------------------------------
    lineage_overlap_valid = True
    if atk_lineage_overlap != "VERIFIED_ZERO":
        lineage_overlap_valid = False

    if benchmark_ref and isinstance(atk_prov, dict):
        # Target/source speaker used for VC or cloning
        src_spks = set(atk_prov.get("source_ids") or [])
        if src_spks.intersection(benchmark_ref.speaker_ids):
            lineage_overlap_valid = False
            reasons.append("Attack source/target identity leakage: FINAL_TEST speaker used as VC cloning reference.")

        # Conditioning speaker IDs for TTS/prompt
        cond_spks = set(atk_prov.get("conditioning_speaker_ids") or [])
        if cond_spks.intersection(benchmark_ref.speaker_ids):
            lineage_overlap_valid = False
            reasons.append("Attack conditioning leakage: FINAL_TEST speaker used as TTS/prompt conditioning material.")

        # Derived from sample IDs
        derived_samples = set(atk_prov.get("derived_from_sample_ids") or [])
        if derived_samples.intersection(benchmark_ref.sample_ids):
            lineage_overlap_valid = False
            reasons.append("Attack derivation leakage: FINAL_TEST sample ID used to derive attack audio.")

        # Derived from waveforms (SHA digests)
        derived_waves = set(atk_prov.get("derived_from_waveforms") or [])
        if derived_waves.intersection(benchmark_ref.sample_shas):
            lineage_overlap_valid = False
            reasons.append("Attack waveform derivation leakage: FINAL_TEST waveform used to derive attack audio.")

        # Source dataset lineage
        src_lineage = set(atk_prov.get("source_dataset_lineage") or [])
        if src_lineage.intersection(benchmark_ref.sample_paths):
            lineage_overlap_valid = False
            reasons.append("Attack dataset lineage leakage: derived audio traces back to FINAL_TEST paths.")

    gate_details["attack_lineage_overlap_verified_zero"] = lineage_overlap_valid

    # -------------------------------------------------------------------------
    # 10. Artifact Integrity State & Runtime Prerequisites & Evaluation Protocol
    # -------------------------------------------------------------------------
    gen_model_art_status = gen.get("artifact_status")
    gen_model_art_sha = gen.get("artifact_sha256")
    gen_model_art_size = gen.get("artifact_size")

    art_integrity_valid = True
    if attack_mech == "REPLAY" and gen_model_art_status == "NOT_APPLICABLE":
        pass
    else:
        if gen_model_art_status != "HASH_LOCKED" or not _is_valid_sha256(gen_model_art_sha) or not (isinstance(gen_model_art_size, int) and gen_model_art_size > 0):
            art_integrity_valid = False
            reasons.append(f"Generator weights artifact must be HASH_LOCKED with valid SHA-256 and size, got status='{gen_model_art_status}', sha='{gen_model_art_sha}'.")

    if not gate_details.get("genuine_reference_qualified") or not gate_details.get("attack_population_qualified"):
        art_integrity_valid = False

    gate_details["artifact_integrity_verified"] = art_integrity_valid

    # Runtime prerequisites
    runtime_status = gen.get("runtime_status")
    if attack_mech == "REPLAY" and runtime_status in {"RUNTIME_LOAD_VERIFIED", "NOT_APPLICABLE"}:
        gate_details["runtime_prerequisites_verified"] = True
    elif runtime_status == "RUNTIME_LOAD_VERIFIED":
        gate_details["runtime_prerequisites_verified"] = True
    else:
        gate_details["runtime_prerequisites_verified"] = False
        reasons.append(f"Runtime status must be RUNTIME_LOAD_VERIFIED (or NOT_APPLICABLE for replay), got '{runtime_status}'.")

    # Evaluation protocol
    eval_cfg = config.get("evaluation") or {}
    proto_status = eval_cfg.get("protocol_status")
    if proto_status in {"PROTOCOL_FROZEN", "PASS"}:
        gate_details["evaluation_protocol_ready"] = True
    else:
        gate_details["evaluation_protocol_ready"] = False
        reasons.append(f"Evaluation protocol must be PROTOCOL_FROZEN or PASS, got '{proto_status}'.")

    # -------------------------------------------------------------------------
    # Final Qualification Determination (ALL 10 Gates Must Pass)
    # -------------------------------------------------------------------------
    all_gates_pass = all(gate_details.values()) and len(reasons) == 0

    if all_gates_pass:
        return CalibrationEligibilityResult(
            status=CalibrationEligibility.ELIGIBLE_FOR_FIT,
            reasons=[],
            gate_details=gate_details,
        )
    else:
        return CalibrationEligibilityResult(
            status=CalibrationEligibility.BLOCKED,
            reasons=reasons,
            gate_details=gate_details,
        )
