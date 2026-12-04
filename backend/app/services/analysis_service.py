import logging
import math
import shutil
import subprocess
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple

logger = logging.getLogger(__name__)

import numpy as np
import soundfile as sf

from ..config import (
    get_max_audio_duration_s,
    is_two_model_policy_enabled,
    veylix_two_model_mode,
    voxshield_two_model_mode,
)
from . import arbitration_policy
from .aasist_detector import AASISTDetector
from .detector_interface import BaseDetector, DetectorEvidence
from .nes2net_client import Nes2NetClient
from .speaker_verifier import SpeakerVerifier
from .veylix_risk_engine import VeylixRiskEngine
from ..schemas.analysis import ContextEvidence, ContextSource


# PHASE 2+4: arbitration output is SHADOW/CANARY ONLY. There is no "active"
# mode; BLOCK* in canary is simulated. Even an invalid VEYLIX_TWO_MODEL_MODE
# downgrades to "shadow". No real application block is ever executed.


class AnalysisService:
    """
    Orchestration service for VEYLIX audio analysis pipeline.
    Loads models once at startup and reuses them for all incoming requests.
    """

    def __init__(
        self,
        aasist_detector: Optional[AASISTDetector] = None,
        speaker_verifier: Optional[SpeakerVerifier] = None,
        veylix_risk_engine: Optional[VeylixRiskEngine] = None,
        nes2net_client: Optional[Nes2NetClient] = None,
        rawgat_detector: Optional[BaseDetector] = None,
        voxshield_engine: Optional[VeylixRiskEngine] = None,
    ):
        print("Initializing AnalysisService (VEYLIX)...")
        self.aasist = aasist_detector or AASISTDetector()
        if speaker_verifier is not None:
            self.speaker = speaker_verifier
        else:
            try:
                self.speaker = SpeakerVerifier()
            except Exception as exc:
                logger.warning(
                    "SpeakerVerifier instantiation failed (%s); falling back to unverified instance",
                    type(exc).__name__,
                )
                self.speaker = SpeakerVerifier(profile_dir=None)
        self.engine = veylix_risk_engine or voxshield_engine or VeylixRiskEngine()

        # Evidence-arbitration feature flag (Phase 2 shadow integration).
        # Sidecar NEVER starts unless the flag is truthy.
        self._shadow_enabled = bool(is_two_model_policy_enabled())
        self.nes2net: Optional[Nes2NetClient] = None
        if self._shadow_enabled:
            print("[VEYLIX_SHADOW] two-model policy flag ON (phase 2 shadow)")
            self.nes2net = nes2net_client if nes2net_client is not None else Nes2NetClient()
            if self.nes2net is not None and hasattr(self.nes2net, "start"):
                try:
                    self.nes2net.start()
                    print("[VEYLIX_SHADOW] Nes2Net-X sidecar ready")
                except Exception as exc:  # degrade, never crash startup
                    print(f"[VEYLIX_SHADOW] sidecar start failed: {exc}")
        else:
            self.nes2net = None

        # Phase 3D: optional secondary detector (server-side only; NOT API-client-controlled).
        # When set, its DetectorEvidence is appended as rawgat_shadow telemetry.
        # It does NOT replace AASIST, does NOT affect the risk decision, and is NOT
        # wired into the WebSocket stream. Detector choice is internal and trusted.
        if rawgat_detector is not None and not isinstance(rawgat_detector, BaseDetector):
            raise TypeError(
                "rawgat_detector must be a BaseDetector implementation, "
                f"got {type(rawgat_detector).__name__!r}."
            )
        self._rawgat: Optional[BaseDetector] = rawgat_detector

        print("AnalysisService initialized successfully.")

    @staticmethod
    def load_audio(audio_path: Path | str) -> Tuple[np.ndarray, int]:
        """
        Load audio file, convert to mono float32, and resample to 16,000 Hz if needed.
        Validates that usable audio data exists.

        AAC/M4A containers are not decodable by libsndfile, so when sf.read fails
        AND the file has an AAC-family extension, a safe ffmpeg subprocess fallback
        (argument array, no shell, fixed timeout, stdout-only output -> no temp
        files) produces the identical float32 mono 16 kHz PCM stream that the
        decoding stage of the rest of this pipeline expects. The decoded PCM then
        continues through the EXACT existing mono / 16 kHz / AASIST pipeline.
        """
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        target_sr = 16000
        audio, sample_rate = None, None

        try:
            audio, sample_rate = sf.read(str(path), dtype="float32")
        except Exception as e:
            # FFmpeg fallback ONLY for AAC-family containers libsndfile cannot
            # decode. Arbitrary or corrupt non-AAC uploads are rejected unchanged.
            if path.suffix.lower() not in (".m4a", ".aac"):
                raise ValueError(f"Could not decode audio file: {e}") from e

            if shutil.which("ffmpeg") is None:
                raise ValueError(
                    f"Could not decode audio file: {path.name} is M4A/AAC but ffmpeg "
                    "is not available on this host."
                ) from e

            try:
                proc = subprocess.run(
                    ["ffmpeg", "-v", "error", "-i", str(path),
                     "-f", "f32le", "-ac", "1", "-ar", str(target_sr), "-"],
                    capture_output=True,
                    timeout=120,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                raise ValueError(
                    f"Could not decode audio file: ffmpeg timed out decoding {path.name}."
                ) from e
            except (FileNotFoundError, OSError) as err:
                raise ValueError(
                    f"Could not decode audio file: ffmpeg unavailable ({err})."
                ) from e

            if proc.returncode != 0 or not proc.stdout:
                detail = proc.stderr.decode(errors="replace").strip()[-200:]
                raise ValueError(
                    f"Could not decode audio file: ffmpeg failed for {path.name} "
                    f"(rc={proc.returncode})"
                    + (f": {detail}" if detail else "")
                ) from e

            audio = np.frombuffer(proc.stdout, dtype=np.float32).astype(np.float32)
            sample_rate = target_sr

        if audio is None or audio.size == 0:
            raise ValueError("Audio file is empty or contains zero samples.")

        # Convert multi-channel to mono
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        audio = audio.astype(np.float32)

        # Resample to 16kHz if necessary
        if sample_rate != target_sr:
            import librosa
            audio = librosa.resample(
                audio,
                orig_sr=sample_rate,
                target_sr=target_sr,
            ).astype(np.float32)

        # Enforce maximum audio duration limit (Phase 3C security)
        max_duration = get_max_audio_duration_s()
        duration_s = float(len(audio)) / float(target_sr)
        if duration_s > max_duration:
            raise ValueError(
                f"Audio duration ({duration_s:.1f}s) exceeds maximum allowed limit ({max_duration:.1f}s)."
            )

        # Enforce finite values (reject NaN / Inf early)
        if not np.all(np.isfinite(audio)):
            raise ValueError("Audio contains NaN or Inf values.")

        return audio, target_sr

    @staticmethod
    def calculate_spoof_risk(margin: float) -> float:
        """
        Prototype sigmoid transformation from AASIST margin to 0-100 spoof risk.
        Higher risk means stronger synthetic/spoof evidence.
        """
        return (1.0 / (1.0 + math.exp(margin))) * 100.0

    def analyze_audio(
        self,
        audio: np.ndarray,
        context_risk: float = 0.0,
        filename: Optional[str] = None,
        context_evidence: Optional[ContextEvidence] = None,
        is_internal_trusted: bool = False,
    ) -> Dict[str, Any]:
        """
        Run end-to-end multi-signal impersonation analysis directly on an in-memory
        mono float32 audio array.
        """
        raw_context_val = float(context_risk)
        if not math.isfinite(raw_context_val):
            raise ValueError("context_risk must be finite.")

        if context_evidence is not None:
            resolved_context_evidence = context_evidence
        elif is_internal_trusted:
            clamped_ctx = max(0.0, min(1.0, raw_context_val))
            resolved_context_evidence = ContextEvidence(
                value=clamped_ctx,
                source=ContextSource.INTERNAL_TEST,
                is_authoritative=True,
                provenance="Explicitly trusted internal AnalysisService caller.",
            )
        else:
            resolved_context_evidence = ContextEvidence(
                value=0.0,
                raw_client_value=raw_context_val if raw_context_val != 0.0 else None,
                source=(
                    ContextSource.UNTRUSTED_CLIENT
                    if raw_context_val != 0.0
                    else ContextSource.SYSTEM_DEFAULT
                ),
                is_authoritative=False,
                provenance="Default fail-closed AnalysisService policy: implicit context_risk rejected.",
            )

        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # 1. AASIST Anti-Spoofing
        t0 = time.perf_counter()
        aasist_result = self.aasist.analyze(audio)
        margin = float(aasist_result["margin"])
        spoof_risk = self.calculate_spoof_risk(margin)
        t1 = time.perf_counter()

        # 2. Speaker Verification (defensive isolation: failures never crash AASIST pipeline)
        try:
            speaker_result = self.speaker.analyze_audio(audio)
        except Exception as exc:
            logger.warning(
                "Speaker analysis raised unexpected exception (%s); degrading to UNVERIFIED",
                type(exc).__name__,
            )
            speaker_result = {
                "similarity": 0.0,
                "match": False,
                "available": False,
                "status": "unverified",
            }
        similarity = float(speaker_result.get("similarity", 0.0))
        match = bool(speaker_result.get("match", False))
        speaker_available = bool(speaker_result.get("available", True))
        speaker_status = str(speaker_result.get("status", "available" if speaker_available else "unverified"))
        t2 = time.perf_counter()

        # 3. Multi-signal Fusion Engine
        authoritative_ctx_val = (
            resolved_context_evidence.value
            if resolved_context_evidence.is_authoritative
            else 0.0
        )
        try:
            engine_result = self.engine.analyze(
                aasist_risk=spoof_risk,
                speaker_similarity=similarity,
                context_risk=authoritative_ctx_val,
                context_evidence=resolved_context_evidence,
            )
        except TypeError as te:
            if "context_evidence" in str(te):
                engine_result = self.engine.analyze(
                    aasist_risk=spoof_risk,
                    speaker_similarity=similarity,
                    context_risk=authoritative_ctx_val,
                )
            else:
                raise te
        t3 = time.perf_counter()

        # 4a. Phase 3D: Optional secondary detector shadow telemetry.
        #     Runs ONLY when a BaseDetector was injected at construction time.
        #     Result is ADDITIVE: never replaces AASIST output or the risk decision.
        #     Not wired into WebSocket streaming (streaming_service calls analyze_audio
        #     via the singleton which has no rawgat injected by default).
        rawgat_shadow: Optional[Dict[str, Any]] = None
        if self._rawgat is not None:
            try:
                ev: DetectorEvidence = self._rawgat.analyze(audio)
                rawgat_shadow = {
                    "detector_name": ev.detector_name,
                    "spoof_score": round(ev.spoof_score, 4),
                    "spoof_logit": round(ev.spoof_logit, 4),
                    "bona_fide_logit": round(ev.bona_fide_logit, 4),
                    "margin": round(ev.margin, 4),
                    "inference_ms": round(ev.inference_ms, 2),
                    "model_id": ev.model_id,
                    "available": True,
                }
            except Exception:
                # Never let secondary detector failure break the production path.
                # Security: never log raw exceptions, paths, tracebacks, or env details.
                logger.warning("RawGAT shadow inference failed: DETECTOR_INFERENCE_FAILED")
                rawgat_shadow = {
                    "available": False,
                    "status": "error",
                    "error_code": "DETECTOR_INFERENCE_FAILED",
                }

        # 4. Phase 2/4 arbitration telemetry (additive; NEVER replaces engine output).
        #    The existing engine remains authoritative. We append:
        #      "nes2net": {"margin": float, "available": bool}
        #      "arbitration": {"state": S1..S4, "decision": ..., "mode": "shadow"|"canary"}
        #    In canary mode BLOCK* -> *_SIMULATED and the real decision is kept
        #    under "raw_decision" (additive; used by streaming temporal telemetry).
        shadow_nes2net: Optional[Dict[str, Any]] = None
        shadow_arbitration: Optional[Dict[str, Any]] = None
        if self._shadow_enabled and self.nes2net is not None:
            mode = veylix_two_model_mode()
            is_canary = mode == "canary"
            n2 = None
            try:
                n2 = self.nes2net.infer(audio)
            except Exception as exc:  # never let shadow/canary break production path
                print(f"[VEYLIX_SHADOW] nes2net infer error: {exc}")
                n2 = None
            if n2 is None or not n2.get("available"):
                shadow_nes2net = {"available": False}
                raw_decision = arbitration_policy.DEGRADED
                shadow_arbitration = {
                    "state": "",
                    "decision": arbitration_policy.canary_decision(raw_decision) if is_canary else raw_decision,
                    "mode": mode,
                }
                if is_canary:
                    shadow_arbitration["raw_decision"] = raw_decision
            else:
                margin = float(n2["margin"])
                aa = arbitration_policy.aa_level(spoof_risk)
                nl = arbitration_policy.n2_level(margin)
                sl = arbitration_policy.speaker_level(similarity)
                st = arbitration_policy.state(
                    aa_high=(aa == "HIGH"),
                    n2_high=(nl == "HIGH"),
                )
                raw_decision = arbitration_policy.decide(aa, nl, sl)
                shadow_nes2net = {"margin": round(margin, 4), "available": True}
                shadow_arbitration = {
                    "state": st,
                    "decision": arbitration_policy.canary_decision(raw_decision) if is_canary else raw_decision,
                    "mode": mode,
                }
                if is_canary:
                    shadow_arbitration["raw_decision"] = raw_decision

        # 5. Format structured response matching API schema
        result = {
            "filename": filename,
            "aasist": {
                "spoof_logit": round(aasist_result["spoof_logit"], 4),
                "bona_fide_logit": round(aasist_result["bona_fide_logit"], 4),
                "margin": round(margin, 4),
                "spoof_risk": round(spoof_risk, 2),
            },
            "speaker": {
                "similarity": round(similarity, 4),
                "match": match,
                "available": speaker_available,
                "status": speaker_status,
            },
            "context_risk": round(engine_result.context_risk / 100.0, 4),
            "risk": {
                "score": engine_result.risk_score,
                "level": engine_result.risk_level,
                "reasons": engine_result.reasons,
                "recommended_action": engine_result.recommended_action,
            },
            "timing": {
                "aasist_ms": round((t1 - t0) * 1000.0, 2),
                "speaker_ms": round((t2 - t1) * 1000.0, 2),
                "fusion_ms": round((t3 - t2) * 1000.0, 2),
            },
        }
        if engine_result.context_evidence is not None:
            result["context_evidence"] = engine_result.context_evidence.model_dump()
        if shadow_nes2net is not None and shadow_arbitration is not None:
            result["nes2net"] = shadow_nes2net
            result["arbitration"] = shadow_arbitration
        if rawgat_shadow is not None:
            result["rawgat_shadow"] = rawgat_shadow
        return result

    def analyze_file(
        self,
        audio_path: Path | str,
        context_risk: float = 0.0,
        filename: Optional[str] = None,
        context_evidence: Optional[ContextEvidence] = None,
        is_internal_trusted: bool = False,
    ) -> Dict[str, Any]:
        """
        Run end-to-end multi-signal impersonation analysis on an audio file.

        Pipeline:
        1. Load & preprocess audio (mono, 16kHz, float32)
        2. AASIST anti-spoofing detection -> margin & prototype spoof risk
        3. Speaker verification against trusted centroid profile -> similarity & match
        4. Multi-signal fusion decision via VeylixRiskEngine
        5. Return structured dictionary ready for API response
        """
        path = Path(audio_path)
        display_name = filename or path.name

        # 1. Load and validate audio
        audio, _ = self.load_audio(path)

        # 2. Delegate to in-memory analysis
        return self.analyze_audio(
            audio=audio,
            context_risk=context_risk,
            filename=display_name,
            context_evidence=context_evidence,
            is_internal_trusted=is_internal_trusted,
        )


# Global singleton instance holder
_analysis_service_instance: Optional[AnalysisService] = None


def get_analysis_service() -> AnalysisService:
    """
    Get or create application-level singleton AnalysisService instance.
    Ensures ML models are loaded once.
    """
    global _analysis_service_instance
    if _analysis_service_instance is None:
        _analysis_service_instance = AnalysisService()
    return _analysis_service_instance
