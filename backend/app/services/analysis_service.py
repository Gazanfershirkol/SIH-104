import math
import shutil
import subprocess
from pathlib import Path
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np
import soundfile as sf

from ..config import is_two_model_policy_enabled, voxshield_two_model_mode
from . import arbitration_policy
from .aasist_detector import AASISTDetector
from .nes2net_client import Nes2NetClient
from .speaker_verifier import SpeakerVerifier
from .voxshield_engine import VoxShieldEngine


# PHASE 2+4: arbitration output is SHADOW/CANARY ONLY. There is no "active"
# mode; BLOCK* in canary is simulated. Even an invalid VOXSHIELD_TWO_MODEL_MODE
# downgrades to "shadow". No real application block is ever executed.


class AnalysisService:
    """
    Orchestration service for VoxShield audio analysis pipeline.
    Loads models once at startup and reuses them for all incoming requests.
    """

    def __init__(
        self,
        aasist_detector: Optional[AASISTDetector] = None,
        speaker_verifier: Optional[SpeakerVerifier] = None,
        voxshield_engine: Optional[VoxShieldEngine] = None,
        nes2net_client: Optional[Nes2NetClient] = None,
    ):
        print("Initializing AnalysisService...")
        self.aasist = aasist_detector or AASISTDetector()
        self.speaker = speaker_verifier or SpeakerVerifier()
        self.engine = voxshield_engine or VoxShieldEngine()

        # Evidence-arbitration feature flag (Phase 2 shadow integration).
        # Sidecar NEVER starts unless the flag is truthy.
        self._shadow_enabled = bool(is_two_model_policy_enabled())
        self.nes2net: Optional[Nes2NetClient] = None
        if self._shadow_enabled:
            print("[VOXSHIELD_SHADOW] two-model policy flag ON (phase 2 shadow)")
            self.nes2net = nes2net_client if nes2net_client is not None else Nes2NetClient()
            if self.nes2net is not None and hasattr(self.nes2net, "start"):
                try:
                    self.nes2net.start()
                    print("[VOXSHIELD_SHADOW] Nes2Net-X sidecar ready")
                except Exception as exc:  # degrade, never crash startup
                    print(f"[VOXSHIELD_SHADOW] sidecar start failed: {exc}")
        else:
            self.nes2net = None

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
    ) -> Dict[str, Any]:
        """
        Run end-to-end multi-signal impersonation analysis directly on an in-memory
        mono float32 audio array.
        """
        audio = np.asarray(audio, dtype=np.float32)
        if audio.ndim > 1:
            audio = np.mean(audio, axis=1)

        # 1. AASIST Anti-Spoofing
        t0 = time.perf_counter()
        aasist_result = self.aasist.analyze(audio)
        margin = float(aasist_result["margin"])
        spoof_risk = self.calculate_spoof_risk(margin)
        t1 = time.perf_counter()

        # 2. Speaker Verification
        speaker_result = self.speaker.analyze_audio(audio)
        similarity = float(speaker_result["similarity"])
        match = bool(speaker_result["match"])
        t2 = time.perf_counter()

        # 3. Multi-signal Fusion Engine
        engine_result = self.engine.analyze(
            aasist_risk=spoof_risk,
            speaker_similarity=similarity,
            context_risk=float(context_risk),
        )
        t3 = time.perf_counter()

        # 4. Phase 2/4 arbitration telemetry (additive; NEVER replaces engine output).
        #    The existing engine remains authoritative. We append:
        #      "nes2net": {"margin": float, "available": bool}
        #      "arbitration": {"state": S1..S4, "decision": ..., "mode": "shadow"|"canary"}
        #    In canary mode BLOCK* -> *_SIMULATED and the real decision is kept
        #    under "raw_decision" (additive; used by streaming temporal telemetry).
        shadow_nes2net: Optional[Dict[str, Any]] = None
        shadow_arbitration: Optional[Dict[str, Any]] = None
        if self._shadow_enabled and self.nes2net is not None:
            mode = voxshield_two_model_mode()
            is_canary = mode == "canary"
            n2 = None
            try:
                n2 = self.nes2net.infer(audio)
            except Exception as exc:  # never let shadow/canary break production path
                print(f"[VOXSHIELD_SHADOW] nes2net infer error: {exc}")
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
            },
            "context_risk": round(float(context_risk), 4),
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
        if shadow_nes2net is not None and shadow_arbitration is not None:
            result["nes2net"] = shadow_nes2net
            result["arbitration"] = shadow_arbitration
        return result

    def analyze_file(
        self,
        audio_path: Path | str,
        context_risk: float = 0.0,
        filename: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Run end-to-end multi-signal impersonation analysis on an audio file.

        Pipeline:
        1. Load & preprocess audio (mono, 16kHz, float32)
        2. AASIST anti-spoofing detection -> margin & prototype spoof risk
        3. Speaker verification against trusted centroid profile -> similarity & match
        4. Multi-signal fusion decision via VoxShieldEngine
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
