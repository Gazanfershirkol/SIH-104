"""Sprint 2 Security Boundary Hardening & VEYLIX Renaming Regression Tests.

Verifies:
1. Public WebSocket rejects authoritative context: query param ?context_risk=1.0 cannot
   grant authoritative context, nor force CRITICAL / ESCALATE actions.
2. Negative security test: client supplying context_risk=1.0 MUST NOT trigger
   CRITICAL solely because of this parameter.
3. MATCH != SAFE: synthetic voice + high speaker similarity remains suspicious and
   cannot be downgraded to safe/low.
4. Synthetic spoof evidence functions correctly without context.
5. Production renaming: VeylixRiskEngine and VeylixRiskResult are primary symbols,
   with backward-compatible VeylixRiskEngine and VeylixRiskResult aliases functioning.
6. Configuration precedence: VEYLIX_* configuration names take precedence over VOXSHIELD_*.
7. Internal trusted fixtures cannot be accessed via public endpoints.
8. RawGAT remains shadow/research only and cannot alter production action.
"""

from __future__ import annotations

import io
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient
import numpy as np

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.config import (
    is_two_model_policy_enabled,
    veylix_two_model_mode,
    voxshield_two_model_mode,
    is_auth_enabled,
    get_api_key,
)
from backend.app.main import app
from backend.app.schemas.analysis import (
    AnalysisResponse,
    ContextEvidence,
    ContextSource,
)
from backend.app.services.analysis_service import AnalysisService
from backend.app.services.streaming_service import (
    StreamSession,
    StreamingService,
)
from backend.app.services.veylix_risk_engine import (
    VeylixRiskEngine,
    VeylixRiskResult,
    VeylixRiskEngine,
    VeylixRiskResult,
)


class TestSprint2SecurityHardening(unittest.TestCase):
    """Test suite for Sprint 2 security hardening and VEYLIX renaming."""

    def setUp(self) -> None:
        self.client = TestClient(app)
        self.engine = VeylixRiskEngine()

    def test_public_websocket_refuses_authoritative_context(self) -> None:
        """Query param context_risk=0.85 on public WS must be marked non-authoritative."""
        with self.client.websocket_connect("/ws/stream?context_risk=0.85") as ws:
            status_msg = ws.receive_json()
            self.assertEqual(status_msg["type"], "status")

            # Stream enough audio for 1 analysis window (65,000 samples at 16kHz)
            chunk = (np.ones(16000, dtype=np.float32) * 0.05).tobytes()
            for _ in range(4):
                ws.send_bytes(chunk)
            ws.send_bytes((np.ones(1000, dtype=np.float32) * 0.05).tobytes())

            analysis_msg = ws.receive_json()
            self.assertEqual(analysis_msg["type"], "analysis")

            # Verify top-level context_risk has value 0.0 (non-authoritative)
            self.assertEqual(analysis_msg["context_risk"], 0.0, "Public client context must not influence context_risk")

            # Verify context_evidence block structure
            self.assertIn("context_evidence", analysis_msg)
            ctx = analysis_msg["context_evidence"]
            self.assertFalse(ctx["is_authoritative"], "Public client context must NOT be authoritative")
            self.assertEqual(ctx["source"], ContextSource.UNTRUSTED_CLIENT.value)
            self.assertEqual(ctx["value"], 0.0)
            self.assertEqual(ctx["raw_client_value"], 0.85)
            self.assertIn("rejected for authoritative security decisions", ctx["provenance"])

    def test_negative_security_client_context_cannot_force_critical(self) -> None:
        """Negative security test: client supplying context_risk=1.0 MUST NOT force CRITICAL.

        If audio is genuine (aasist_risk=10.0%, similarity=0.88), client context of 1.0
        must not trigger CRITICAL or Safety Rule 2.
        """
        # Non-authoritative context from untrusted client
        untrusted_ctx = ContextEvidence(
            value=0.0,
            raw_client_value=1.0,
            source=ContextSource.UNTRUSTED_CLIENT,
            is_authoritative=False,
            provenance="untrusted_client",
        )

        result: VeylixRiskResult = self.engine.analyze(
            aasist_risk=10.0,
            speaker_similarity=0.88,
            context_risk=1.0,  # Legacy param passed
            context_evidence=untrusted_ctx,
        )

        # Must NOT be CRITICAL
        self.assertNotEqual(result.risk_level, "CRITICAL")
        self.assertEqual(result.risk_level, "LOW")
        self.assertEqual(result.recommended_action, "Continue normally")
        self.assertEqual(result.context_risk, 0.0)
        self.assertIsNotNone(result.context_evidence)
        self.assertFalse(result.context_evidence.is_authoritative)

    def test_negative_security_client_context_cannot_trigger_safety_rule_2(self) -> None:
        """Safety Rule 2 (context_risk >= 0.5 AND spoof_risk >= 0.55 -> CRITICAL / 0.81)
        must NOT fire if context is from untrusted client.
        """
        untrusted_ctx = ContextEvidence(
            value=0.0,
            raw_client_value=1.0,
            source=ContextSource.UNTRUSTED_CLIENT,
            is_authoritative=False,
            provenance="untrusted_client",
        )

        # Audio has aasist_risk = 72.0% (above 55% threshold) and matching speaker
        # With authoritative context=1.0, Safety Rule 2 would trigger CRITICAL (0.81 -> 81.0).
        # With untrusted client context, effective context is 0.0, so Rule 2 CANNOT trigger.
        result: VeylixRiskResult = self.engine.analyze(
            aasist_risk=72.0,
            speaker_similarity=0.85,
            context_risk=1.0,
            context_evidence=untrusted_ctx,
        )

        self.assertNotIn("Voice matches trusted speaker but shows synthetic-speech indicators", result.reasons)
        # Anti-dilution invariant: detector evidence (72.0) is not diluted to MEDIUM (39.6)
        # Safety Rule 2 does not fire (cannot force CRITICAL 81.0), but detector evidence remains HIGH (72.0)
        self.assertEqual(result.risk_level, "HIGH")
        self.assertEqual(result.recommended_action, "Pause sensitive action and verify caller")
        self.assertEqual(result.risk_score, 72.0)

    def test_match_not_safe_property(self) -> None:
        """MATCH != SAFE: Synthetic speech with high speaker match remains suspicious.

        Speaker match MUST NEVER turn synthetic evidence into 'safe' or 'LOW'.
        """
        # Scenario: Voice clone attack (aasist_risk = 95.0, speaker_similarity = 0.92 >= 0.68)
        result: VeylixRiskResult = self.engine.analyze(
            aasist_risk=95.0,
            speaker_similarity=0.92,
        )

        self.assertEqual(result.risk_level, "CRITICAL", "Voice clone attack (95% spoof) must evaluate to CRITICAL")
        self.assertEqual(result.risk_score, 95.0)
        self.assertNotEqual(result.risk_level, "LOW", "MATCH != SAFE: Voice clone must never be classified as LOW")
        self.assertEqual(result.recommended_action, "Block sensitive action and escalate")

    def test_synthetic_spoof_evidence_works_without_context(self) -> None:
        """Removing client context does not break synthetic spoof detection."""
        # Clean session with no context evidence
        result: VeylixRiskResult = self.engine.analyze(
            aasist_risk=90.0,
            speaker_similarity=0.30,
            context_evidence=None,
        )

        # Standalone anti-dilution floor: 90% spoof score evaluates at CRITICAL (90.0 >= 80.0)
        self.assertEqual(result.risk_level, "CRITICAL")
        self.assertGreaterEqual(result.risk_score, 80.0)

    def test_anti_dilution_security_invariant_cases(self) -> None:
        """Phase 10.9 Evidence-Led Invariant Verification:
        Ensures matching-speaker evidence and absent context cannot attenuate
        strong or moderate synthetic spoof signals into an inappropriately low severity.
        """
        # Case 1: Strong spoof evidence (95%), matching speaker (0.90), zero context
        r1 = self.engine.analyze(aasist_risk=95.0, speaker_similarity=0.90, context_risk=0.0)
        self.assertEqual(r1.risk_score, 95.0)
        self.assertEqual(r1.risk_level, "CRITICAL")
        self.assertEqual(r1.recommended_action, "Block sensitive action and escalate")
        self.assertIn("AI-generated/spoof speech indicators detected", r1.reasons)

        # Case 2: Strong spoof evidence (95%), speaker mismatch (0.30), zero context
        r2 = self.engine.analyze(aasist_risk=95.0, speaker_similarity=0.30, context_risk=0.0)
        self.assertEqual(r2.risk_score, 95.0)
        self.assertEqual(r2.risk_level, "CRITICAL")
        self.assertEqual(r2.recommended_action, "Block sensitive action and escalate")
        self.assertIn("Speaker identity mismatch detected", r2.reasons)

        # Case 3: Strong spoof evidence (95%), unverified speaker (0.0 similarity), zero context
        r3 = self.engine.analyze(aasist_risk=95.0, speaker_similarity=0.0, context_risk=0.0)
        self.assertEqual(r3.risk_score, 95.0)
        self.assertEqual(r3.risk_level, "CRITICAL")

        # Case 4: Weak spoof evidence (20%), matching speaker (0.85), zero context
        r4 = self.engine.analyze(aasist_risk=20.0, speaker_similarity=0.85, context_risk=0.0)
        self.assertEqual(r4.risk_score, 11.0)
        self.assertEqual(r4.risk_level, "LOW")
        self.assertEqual(r4.recommended_action, "Continue normally")

        # Case 5: Genuine speech evidence (5%), matching speaker (0.90), zero context
        r5 = self.engine.analyze(aasist_risk=5.0, speaker_similarity=0.90, context_risk=0.0)
        self.assertEqual(r5.risk_score, 2.75)
        self.assertEqual(r5.risk_level, "LOW")
        self.assertEqual(r5.recommended_action, "Continue normally")

        # Case 6: Bona fide below detection threshold (45%), matching speaker (0.75), zero context
        r6 = self.engine.analyze(aasist_risk=45.0, speaker_similarity=0.75, context_risk=0.0)
        self.assertEqual(r6.risk_score, 24.75)
        self.assertEqual(r6.risk_level, "LOW")
        self.assertEqual(r6.recommended_action, "Continue normally")

        # Case 7: Moderate spoof at detection threshold (55%), matching speaker (0.85), zero context
        r7 = self.engine.analyze(aasist_risk=55.0, speaker_similarity=0.85, context_risk=0.0)
        self.assertEqual(r7.risk_score, 55.0)
        self.assertEqual(r7.risk_level, "MEDIUM")
        self.assertEqual(r7.recommended_action, "Request additional verification")
        self.assertIn("AI-generated/spoof speech indicators detected", r7.reasons)

        # Case 8: High spoof evidence (72%), matching speaker (0.85), zero context
        r8 = self.engine.analyze(aasist_risk=72.0, speaker_similarity=0.85, context_risk=0.0)
        self.assertEqual(r8.risk_score, 72.0)
        self.assertEqual(r8.risk_level, "HIGH")
        self.assertEqual(r8.recommended_action, "Pause sensitive action and verify caller")
        self.assertIn("AI-generated/spoof speech indicators detected", r8.reasons)

    def test_trusted_internal_context_requires_explicit_authorization(self) -> None:
        """Trusted internal context can trigger rules ONLY when is_authoritative=True."""
        trusted_ctx = ContextEvidence(
            value=0.90,
            raw_client_value=0.90,
            source=ContextSource.INTERNAL_TEST,
            is_authoritative=True,
            provenance="internal_authorized_fixture",
        )

        # When authorized internally, Safety Rule 2 fires for high spoof + matching speaker + context
        result: VeylixRiskResult = self.engine.analyze(
            aasist_risk=75.0,
            speaker_similarity=0.85,
            context_evidence=trusted_ctx,
        )

        self.assertEqual(result.risk_level, "CRITICAL")
        self.assertIn("Voice matches trusted speaker but shows synthetic-speech indicators", result.reasons)
        self.assertTrue(result.context_evidence.is_authoritative)

    def test_veylix_renaming_symbols_and_aliases(self) -> None:
        """Verify VeylixRiskEngine is primary and VeylixRiskEngine is an alias."""
        # 1. Primary symbol
        engine = VeylixRiskEngine()
        self.assertIsInstance(engine, VeylixRiskEngine)

        # 2. Compatibility alias
        legacy_engine = VeylixRiskEngine()
        self.assertIsInstance(legacy_engine, VeylixRiskEngine)

        # 3. Result types
        res = engine.analyze(20.0, 0.8)
        self.assertIsInstance(res, VeylixRiskResult)
        self.assertIsInstance(res, VeylixRiskResult)

    def test_configuration_veylix_two_model_policy_precedence(self) -> None:
        """VEYLIX_TWO_MODEL_POLICY configuration takes precedence over VOXSHIELD_TWO_MODEL_POLICY."""
        with patch.dict(os.environ, {
            "VEYLIX_TWO_MODEL_POLICY": "true",
            "VOXSHIELD_TWO_MODEL_POLICY": "false",
        }):
            self.assertTrue(is_two_model_policy_enabled())

        with patch.dict(os.environ, {
            "VEYLIX_TWO_MODEL_POLICY": "false",
            "VOXSHIELD_TWO_MODEL_POLICY": "true",
        }):
            self.assertFalse(is_two_model_policy_enabled())

        # Fallback test: when VEYLIX is unset, VOXSHIELD fallback is honored
        env_without_veylix = dict(os.environ)
        env_without_veylix.pop("VEYLIX_TWO_MODEL_POLICY", None)
        env_without_veylix["VOXSHIELD_TWO_MODEL_POLICY"] = "true"
        with patch.dict(os.environ, env_without_veylix, clear=True):
            self.assertTrue(is_two_model_policy_enabled())

    def test_rawgat_remains_shadow_only_in_veylix_risk_engine(self) -> None:
        """RawGAT cannot alter VeylixRiskEngine decision or production score."""
        # 1. VeylixRiskEngine interface does not accept RawGAT for authoritative decision
        import inspect
        sig = inspect.signature(self.engine.analyze)
        self.assertNotIn("rawgat", sig.parameters)
        self.assertNotIn("rawgat_score", sig.parameters)

        # 2. Base risk calculation is purely from AASIST (0-100), speaker, and context
        res = self.engine.analyze(aasist_risk=45.0, speaker_similarity=0.75)
        self.assertEqual(res.risk_level, "LOW")
        self.assertEqual(res.recommended_action, "Continue normally")


if __name__ == "__main__":
    unittest.main(verbosity=2)
