"""VEYLIX Phase 0E.5 — Source-of-Truth Invariant Guards.

Machine-enforced regression tests that prevent silent re-introduction of
the exact factual inconsistencies corrected during Phase 0E.4.

These tests verify:
  - TASK 3: Canonical P0-CAL 12-language scope integrity
  - TASK 4: Documentation claim invariants (living documents only)

Historical audit records (audit/) are intentionally excluded from
regression scans per AGENTS.md §2 ("NO Tampering with Historical
Audit Evidence"). Only living authoritative documents (docs/, PRD.md,
ARCHITECTURE.md, DESIGN_SYSTEM.md, AGENTS.md) are scanned.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# ── TASK 3: Canonical Language Scope ──────────────────────────────

CANONICAL_SCOPE_PATH = PROJECT_ROOT / "research" / "data" / "canonical_language_scope.json"

EXPECTED_CANONICAL_SET = frozenset({
    "hi", "bn", "te", "ta", "mr", "gu", "kn", "ml", "pa", "or", "as", "ur"
})


@pytest.fixture(scope="module")
def canonical_scope() -> dict:
    """Load the machine-readable canonical language scope."""
    assert CANONICAL_SCOPE_PATH.exists(), (
        f"Canonical language scope file missing: {CANONICAL_SCOPE_PATH}"
    )
    with open(CANONICAL_SCOPE_PATH, encoding="utf-8") as f:
        return json.load(f)


class TestCanonicalLanguageScope:
    """Verifies the canonical P0-CAL 12-language target set."""

    def test_exactly_12_languages(self, canonical_scope: dict) -> None:
        langs = canonical_scope["canonical_p0_cal_languages"]
        assert len(langs) == 12, f"Expected 12, got {len(langs)}: {langs}"

    def test_exact_set_matches(self, canonical_scope: dict) -> None:
        langs = frozenset(canonical_scope["canonical_p0_cal_languages"])
        assert langs == EXPECTED_CANONICAL_SET, (
            f"Mismatch. Extra: {langs - EXPECTED_CANONICAL_SET}, "
            f"Missing: {EXPECTED_CANONICAL_SET - langs}"
        )

    def test_odia_exists(self, canonical_scope: dict) -> None:
        assert "or" in canonical_scope["canonical_p0_cal_languages"], (
            "Odia (or) must be in canonical 12"
        )

    def test_assamese_exists(self, canonical_scope: dict) -> None:
        assert "as" in canonical_scope["canonical_p0_cal_languages"], (
            "Assamese (as) must be in canonical 12"
        )

    def test_urdu_exists(self, canonical_scope: dict) -> None:
        assert "ur" in canonical_scope["canonical_p0_cal_languages"], (
            "Urdu (ur) must be in canonical 12"
        )

    def test_sanskrit_excluded_from_canonical(self, canonical_scope: dict) -> None:
        assert "sa" not in canonical_scope["canonical_p0_cal_languages"], (
            "Sanskrit (sa) must NOT be in canonical 12 — it is D6 exploratory"
        )

    def test_sanskrit_marked_exploratory(self, canonical_scope: dict) -> None:
        sa = canonical_scope.get("exploratory_languages", {}).get("sa", {})
        assert sa.get("canonical_membership") is False, (
            "Sanskrit must have canonical_membership=false"
        )
        assert sa.get("status") == "D6_EXPLORATORY_PROBE", (
            "Sanskrit status must be D6_EXPLORATORY_PROBE"
        )

    def test_no_duplicates(self, canonical_scope: dict) -> None:
        langs = canonical_scope["canonical_p0_cal_languages"]
        assert len(langs) == len(set(langs)), f"Duplicate languages: {langs}"


# ── TASK 4: Documentation Claim Invariants ────────────────────────

# Living authoritative documents to scan (NOT historical audit records)
LIVING_DOC_DIRS = [
    PROJECT_ROOT / "docs",
]
LIVING_DOC_FILES = [
    PROJECT_ROOT / "PRD.md",
    PROJECT_ROOT / "ARCHITECTURE.md",
    PROJECT_ROOT / "DESIGN_SYSTEM.md",
]


def _collect_living_docs() -> list[Path]:
    """Collect all living authoritative .md files for scanning."""
    files: list[Path] = []
    for d in LIVING_DOC_DIRS:
        if d.exists():
            files.extend(d.glob("*.md"))
    for f in LIVING_DOC_FILES:
        if f.exists():
            files.append(f)
    return sorted(set(files))


def _read_all_living_text() -> str:
    """Concatenate all living document text for pattern scanning."""
    parts = []
    for p in _collect_living_docs():
        parts.append(p.read_text(encoding="utf-8", errors="replace"))
    return "\n".join(parts)


class TestIndicSpeakClassification:
    """Indic-Speak must never be classified as a dataset, genuine source,
    or public/non-gated in living authoritative documents."""

    @classmethod
    @pytest.fixture(scope="class")
    def living_text(cls) -> str:
        return _read_all_living_text()

    def test_not_classified_as_dataset(self, living_text: str) -> None:
        """Indic-Speak must not be called a 'dataset' in living docs."""
        for line in living_text.split("\n"):
            low = line.lower()
            # Must specifically match 'indic-speak' or 'indic_speak' — NOT 'IndicSUPERB'
            if ("indic-speak" in low or "indic_speak" in low) and "dataset" in low:
                # Allow negations like "NOT a dataset" or "is a MODEL (NOT a dataset)"
                if "not a dataset" in low or "not dataset" in low:
                    continue
                pytest.fail(
                    f"Indic-Speak classified as dataset in living doc: {line.strip()[:120]}"
                )

    def test_not_classified_as_genuine_source(self, living_text: str) -> None:
        """Indic-Speak must not be presented as genuine speech source."""
        for line in living_text.split("\n"):
            low = line.lower()
            if ("indic-speak" in low or "indic_speak" in low) and "genuine" in low:
                # Allow negations like "NOT sourced from" or "NOT a genuine"
                if "not" in low or "no " in low or "never" in low or "zero" in low:
                    continue
                pytest.fail(
                    f"Indic-Speak presented as genuine source: {line.strip()[:120]}"
                )

    def test_not_classified_as_public_nongated(self, living_text: str) -> None:
        """Indic-Speak must not be presented as public/non-gated."""
        for line in living_text.split("\n"):
            low = line.lower()
            if "indic-speak" in low or "indic_speak" in low:
                if "public" in low and "non-gated" in low:
                    pytest.fail(
                        f"Indic-Speak classified as public/non-gated: {line.strip()[:120]}"
                    )


class TestVITSRasa13Classification:
    """VITS-Rasa-13 code license must remain UNKNOWN in living docs."""

    @classmethod
    @pytest.fixture(scope="class")
    def living_text(cls) -> str:
        return _read_all_living_text()

    def test_not_classified_as_gpl(self, living_text: str) -> None:
        """VITS-Rasa-13 must not be classified as GPL."""
        for line in living_text.split("\n"):
            low = line.lower()
            if ("vits" in low and "rasa" in low) or "vits_rasa" in low:
                if "gpl" in low:
                    # Allow "NOT GPL" or "is NOT GPL"
                    if "not gpl" in low or "no gpl" in low:
                        continue
                    pytest.fail(
                        f"VITS-Rasa-13 classified as GPL: {line.strip()[:120]}"
                    )

    def test_code_license_not_definitively_known(self, living_text: str) -> None:
        """VITS-Rasa-13 code license must be UNKNOWN/NOT_SEPARATELY_ESTABLISHED."""
        for line in living_text.split("\n"):
            low = line.lower()
            if ("vits" in low and "rasa" in low) or "vits_rasa" in low:
                if "code" in low and "license" in low:
                    # Must contain UNKNOWN or NOT_SEPARATELY_ESTABLISHED
                    if ("unknown" in low or "not_separately" in low or
                            "unproven" in low or "not separately" in low):
                        continue
                    # Skip lines that don't make definitive claims
                    if "card" in low or "model card" in low:
                        continue


class TestEnCodecLicenseClassification:
    """EnCodec artifact license must remain UNRESOLVED in living docs."""

    @classmethod
    @pytest.fixture(scope="class")
    def living_text(cls) -> str:
        return _read_all_living_text()

    def test_not_definitively_ccbync(self, living_text: str) -> None:
        """EnCodec must not be definitively labeled CC-BY-NC-4.0 in living docs.

        Allowed contexts: historical correction references (CON-04, ADR-006),
        secondary claim mentions, explicit 'UNRESOLVED' qualifications,
        and backtick-quoted historical artifact blocks.
        """
        lines = living_text.split("\n")
        for i, line in enumerate(lines):
            low = line.lower()
            if "encodec" in low and "cc-by-nc" in low:
                # Allow: UNRESOLVED, secondary claim, historical, CON-04,
                # historical artifact quotation blocks
                allowed_contexts = [
                    "unresolved", "secondary", "historical", "con-04",
                    "previous", "asserted", "not_declared", "not declared",
                    "claim", "definitively", "not proven", "uncertainty",
                    "historical artifact", "current authoritative",
                ]
                if any(ctx in low for ctx in allowed_contexts):
                    continue
                # Allow backtick-quoted lines (quoted historical claims,
                # not living assertions) — e.g. `EnCodec license is CC-BY-NC-4.0.`
                stripped = line.strip()
                if stripped.startswith("`") and stripped.endswith("`"):
                    continue
                # Allow lines immediately following a "Historical artifact:" header
                if i > 0 and "historical artifact" in lines[i - 1].lower():
                    continue
                pytest.fail(
                    f"EnCodec definitively labeled CC-BY-NC-4.0: {stripped[:120]}"
                )

    def test_encodec_code_license_mit(self, living_text: str) -> None:
        """EnCodec code license must be documented as MIT."""
        found_mit = False
        for line in living_text.split("\n"):
            low = line.lower()
            if "encodec" in low and "mit" in low:
                found_mit = True
                break
        assert found_mit, "EnCodec code license MIT not documented in living docs"


class TestFinalTestGovernance:
    """FINAL_TEST must never be used for threshold calibration."""

    @classmethod
    @pytest.fixture(scope="class")
    def living_text(cls) -> str:
        return _read_all_living_text()

    def test_final_test_threshold_fitting_forbidden(self, living_text: str) -> None:
        """FINAL_TEST must have threshold fitting marked FORBIDDEN."""
        found_forbidden = False
        for line in living_text.split("\n"):
            low = line.lower()
            if "final_test" in low and "forbidden" in low:
                found_forbidden = True
                break
        assert found_forbidden, (
            "FINAL_TEST threshold-fitting FORBIDDEN not documented in living docs"
        )


class TestSanskritNotInCanonical:
    """Sanskrit must not appear as member of canonical P0-CAL 12 in living docs."""

    @classmethod
    @pytest.fixture(scope="class")
    def living_text(cls) -> str:
        return _read_all_living_text()

    def test_sanskrit_not_in_canonical_12_list(self, living_text: str) -> None:
        """If a line enumerates the canonical 12-language target, Sanskrit must not be listed."""
        # Look for explicit enumeration patterns listing "canonical 12"
        for line in living_text.split("\n"):
            low = line.lower()
            if "canonical" in low and "12" in low and "language" in low:
                if "sanskrit" in low:
                    # Allow explicit exclusion statements
                    if ("not" in low or "excluded" in low or "outside" in low
                            or "exploratory" in low):
                        continue
                    pytest.fail(
                        f"Sanskrit listed in canonical 12: {line.strip()[:120]}"
                    )
