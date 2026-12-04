import asyncio
from collections import deque
from datetime import datetime, timezone
import math
import os
from pathlib import Path
import threading
import time
from typing import Any, Deque, Dict, Optional, Tuple
import uuid

import numpy as np

from ..config import get_max_active_ws_sessions
from ..schemas.analysis import ContextEvidence, ContextSource
from .analysis_service import AnalysisService, get_analysis_service
from .arbitration_policy import apply_persistence, BLOCK_CAND, VERIFY, S3, S4
from .temporal_engine import TemporalEngine


class SessionLimitExceededError(RuntimeError):
    """Raised when active WebSocket streaming sessions exceed configured limit."""


def _persistent_s2_count(decisions) -> int:
    """Length of the current trailing BLOCK_CAND run (pure)."""
    count = 0
    for dec in reversed(decisions):
        if dec == BLOCK_CAND:
            count += 1
        else:
            break
    return count


def _isolated_disagreement(decisions, states) -> bool:
    """
    Pure telemetry flag: the latest window is a downgraded short BLOCK_CAND
    run, or an isolated single-window S3/S4 disagreement at the tail.
    Telemetry only - never alters production action.
    """
    if not decisions:
        return False
    persisted = apply_persistence(decisions)
    latest = decisions[-1]
    downgraded = latest == BLOCK_CAND and persisted[-1] == VERIFY
    if downgraded:
        return True
    if states:
        tail = states[-1]
        run = 0
        for s in reversed(states):
            if s == tail:
                run += 1
            else:
                break
        if run == 1 and tail in (S3, S4):
            return True
    return False


class StreamSession:
    """
    Per-call streaming session state.
    Maintains an isolated rolling audio buffer and temporal history.
    """

    SAMPLE_RATE: int = 16000
    WINDOW_SAMPLES: int = 64600  # ~4.0375s at 16kHz
    STEP_SAMPLES: int = 16000    # ~1.0s at 16kHz
    MAX_BUFFER_SAMPLES: int = 160000  # ~10s safety limit

    # Speech-presence gate: minimum RMS energy to attempt ML inference.
    #
    # Calibration evidence (Phase 3G.1 diagnostic):
    #   Pure silence (all zeros):    RMS = 0.00e+00  (~-240 dBFS)
    #   Mic noise floor simulation:  RMS = 1.00e-03  (~-60  dBFS)
    #   Genuine speech window:       RMS = 1.33e-01  (~-17  dBFS)
    #   AI clone window:             RMS = 2.10e-01  (~-14  dBFS)
    #
    # Threshold of 0.01 (-40 dBFS) comfortably covers pure silence and
    # typical mic noise floor while remaining well below real speech.
    # Whispered speech is typically >= -30 dBFS (RMS ~0.032).
    # Configurable via VEYLIX_SPEECH_RMS_THRESHOLD environment variable (default: 0.01).
    SPEECH_RMS_THRESHOLD: float = float(os.getenv("VEYLIX_SPEECH_RMS_THRESHOLD", "0.01"))

    def __init__(
        self,
        session_id: str,
        context_risk: float = 0.0,
        analysis_service: Optional[AnalysisService] = None,
        context_evidence: Optional[ContextEvidence] = None,
        is_internal_trusted: bool = False,
    ):
        self.session_id: str = session_id
        raw_context_val = float(context_risk)
        if not math.isfinite(raw_context_val):
            raise ValueError("context_risk must be finite.")

        if context_evidence is not None:
            self.context_evidence: ContextEvidence = context_evidence
        elif is_internal_trusted:
            self.context_evidence = ContextEvidence(
                value=raw_context_val,
                source=ContextSource.INTERNAL_TEST,
                is_authoritative=True,
                provenance="Explicitly trusted internal test session",
            )
        else:
            self.context_evidence = ContextEvidence(
                value=0.0,
                raw_client_value=raw_context_val if raw_context_val != 0.0 else None,
                source=ContextSource.UNTRUSTED_CLIENT if raw_context_val != 0.0 else ContextSource.SYSTEM_DEFAULT,
                is_authoritative=False,
                provenance="Default fail-closed streaming session (non-authoritative context rejected for security decisions)",
            )
        self.context_risk: float = self.context_evidence.value
        self.analysis_service: AnalysisService = analysis_service or get_analysis_service()

        self.created_at: str = datetime.now(timezone.utc).isoformat()
        self.is_closed: bool = False

        # Threading lock protecting buffer and session state
        self.lock: threading.Lock = threading.Lock()

        # Rolling buffer state
        self.buffer: np.ndarray = np.empty(0, dtype=np.float32)
        self.total_samples_received: int = 0
        self.sequence: int = 0
        self.window_cursor: int = 0

        # Temporal analysis history (last 50 results)
        self.latest_result: Optional[Dict[str, Any]] = None
        self.history: Deque[Dict[str, Any]] = deque(maxlen=50)

        # Phase 3C: Pure temporal evidence engine (evidence layer only)
        self.temporal_engine: TemporalEngine = TemporalEngine(
            max_history=50,
            min_windows_for_confidence=3,
        )

        # Phase 2 shadow telemetry (per-session, bounded, NEVER affects action)
        self.arbitration_decisions: Deque[str] = deque(maxlen=256)
        self.arbitration_states: Deque[str] = deque(maxlen=256)

    def add_chunk(self, chunk: np.ndarray) -> None:
        """
        Append a validated mono float32 chunk to the rolling buffer under lock.
        Trims oldest samples if exceeding MAX_BUFFER_SAMPLES.
        """
        with self.lock:
            if self.is_closed:
                raise RuntimeError(f"Cannot add audio to closed session {self.session_id}")

            self.buffer = np.concatenate((self.buffer, chunk))
            self.total_samples_received += len(chunk)

            # Memory safety cap
            if len(self.buffer) > self.MAX_BUFFER_SAMPLES:
                self.buffer = self.buffer[-self.MAX_BUFFER_SAMPLES:]

    def _extract_window(self) -> Optional[Tuple[np.ndarray, int, int, int, float]]:
        """
        Under lock:
        Checks if buffer >= WINDOW_SAMPLES.
        If ready, copies window and advances buffer by STEP_SAMPLES.
        Returns: (window_copy, sequence, start_sample, end_sample, total_duration)
        """
        with self.lock:
            if self.is_closed or len(self.buffer) < self.WINDOW_SAMPLES:
                return None

            window = self.buffer[:self.WINDOW_SAMPLES].copy()
            # Advance rolling buffer by STEP_SAMPLES
            self.buffer = self.buffer[self.STEP_SAMPLES:]

            seq = self.sequence + 1
            start_sample = self.window_cursor
            end_sample = start_sample + self.WINDOW_SAMPLES
            self.window_cursor += self.STEP_SAMPLES

            total_duration = round(self.total_samples_received / self.SAMPLE_RATE, 2)
            return window, seq, start_sample, end_sample, total_duration

    @staticmethod
    def _compute_rms(window: np.ndarray) -> float:
        """Compute RMS energy of an audio window."""
        return float(np.sqrt(np.mean(window.astype(np.float64) ** 2)))

    def analyze_if_ready(self) -> Optional[Dict[str, Any]]:
        """
        Perform analysis on the next rolling window if enough samples exist.
        Locking pattern:
        1. Acquire lock -> check threshold & copy window & advance buffer -> release lock.
        2. Speech-presence gate: skip ML inference if RMS < SPEECH_RMS_THRESHOLD.
        3. Perform heavy ML inference outside lock.
        4. Acquire lock -> store result & history -> release lock.
        """
        extraction = self._extract_window()
        if extraction is None:
            return None

        window, seq, start_sample, end_sample, total_duration = extraction

        # ── Speech-presence gate ────────────────────────────────────────────
        # Compute RMS energy of the window before any ML inference.
        # Windows with insufficient energy (silence, mic noise floor) are
        # returned as a 'no_speech' result WITHOUT invoking AASIST or the
        # Speaker Verifier.  This prevents noise embeddings from triggering
        # speaker-mismatch rules and context-risk floor bumps.
        rms_energy = self._compute_rms(window)
        peak_amplitude = float(np.max(np.abs(window)))
        import math
        rms_db = round(20.0 * math.log10(rms_energy + 1e-12), 1)

        # DIAGNOSTIC: Log every window's RMS for browser calibration
        gate_passed = rms_energy >= self.SPEECH_RMS_THRESHOLD
        print(
            f"[VEYLIX_DIAG] seq={seq} "
            f"rms={rms_energy:.6f} ({rms_db}dBFS) "
            f"peak={peak_amplitude:.6f} "
            f"dur={total_duration}s "
            f"gate={'PASS' if gate_passed else 'BLOCK'} "
            f"threshold={self.SPEECH_RMS_THRESHOLD}",
            flush=True,
        )

        if not gate_passed:
            no_speech_result: Dict[str, Any] = {
                "session_id": self.session_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "sequence": seq,
                "window_start_sample": start_sample,
                "window_end_sample": end_sample,
                "window_duration": round(self.WINDOW_SAMPLES / self.SAMPLE_RATE, 4),
                "audio_duration": total_duration,
                "type": "no_speech",
                "rms_energy": round(rms_energy, 8),
                "speech_threshold": self.SPEECH_RMS_THRESHOLD,
                "temporal": self.temporal_engine.get_current_evidence().to_dict(),
            }
            # Advance sequence counter so history is consistent
            with self.lock:
                if not self.is_closed:
                    self.sequence = seq
            return no_speech_result
        # ── End speech-presence gate ────────────────────────────────────────

        # ── Amplitude normalisation guard ─────────────────────────────────────
        # AASIST's SincNet front-end was trained on waveforms normalised to
        # the [-1, 1] range.  Any window whose peak exceeds 1.0 (possible
        # after hardware AGC bursts or inter-system level mismatches) would
        # sit outside the model's training distribution and can cause
        # spurious spoof outputs.  Rescale to unit peak when necessary;
        # this preserves spectral shape and all formant relationships
        # exactly -- only the amplitude envelope changes.
        #
        # Diagnostic evidence (2026-10-29):
        #   - Clipping diagnostic across 7 files / 480,000 samples found
        #     zero samples at |x| >= 0.995 in live mic recordings.
        #   - Guard will not activate on current known-good data; it is a
        #     defensive layer for future hardware or browser changes.
        amplitude_normalised = False
        if peak_amplitude > 1.0:
            window = window / peak_amplitude
            amplitude_normalised = True
            print(
                f"[VEYLIX_DIAG] seq={seq} amplitude_guard=APPLIED "
                f"original_peak={peak_amplitude:.6f} rescaled_to=1.0",
                flush=True,
            )
        # ── End amplitude normalisation guard ─────────────────────────────────────

        # Heavy ML inference is executed OUTSIDE the lock
        t_start = time.perf_counter()
        try:
            try:
                analysis = self.analysis_service.analyze_audio(
                    audio=window,
                    context_risk=self.context_risk,
                    context_evidence=self.context_evidence,
                )
            except TypeError as te:
                if "context_evidence" in str(te):
                    analysis = self.analysis_service.analyze_audio(
                        audio=window,
                        context_risk=self.context_risk,
                    )
                else:
                    raise te
        except Exception as exc:
            # Model / inference error: update temporal engine to DEGRADED state
            self.temporal_engine.process_window(
                sequence=seq,
                spoof_score=0.0,
                detector_status="MODEL_ERROR",
                evidence_quality=0.0,
            )
            raise exc

        streaming_result: Dict[str, Any] = {
            "type": "analysis",
            "session_id": self.session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "sequence": seq,
            "context_risk": self.context_risk,
            "context_evidence": self.context_evidence.model_dump(),
            "window_start_sample": start_sample,
            "window_end_sample": end_sample,
            "window_duration": round(self.WINDOW_SAMPLES / self.SAMPLE_RATE, 4),
            "audio_duration": total_duration,
            "aasist": {
                "spoof_risk": analysis["aasist"]["spoof_risk"],
                "margin": analysis["aasist"]["margin"],
            },
            "speaker": {
                "similarity": analysis["speaker"]["similarity"],
                "match": analysis["speaker"]["match"],
                "available": analysis["speaker"].get("available", True),
                "status": analysis["speaker"].get("status", "available"),
            },
            "risk": {
                "score": analysis["risk"]["score"],
                "level": analysis["risk"]["level"],
                "reasons": analysis["risk"]["reasons"],
                "recommended_action": analysis["risk"]["recommended_action"],
            },
        }

        # DIAGNOSTIC: Log ML result for browser calibration
        print(
            f"[VEYLIX_DIAG] ML seq={seq} "
            f"aasist={analysis['aasist']['spoof_risk']:.1f}% "
            f"speaker_sim={analysis['speaker']['similarity']:.4f} "
            f"match={analysis['speaker']['match']} "
            f"risk={analysis['risk']['score']:.1f}/{analysis['risk']['level']}",
            flush=True,
        )

        t_end = time.perf_counter()
        backend_latency_ms = round((t_end - t_start) * 1000.0, 2)
        streaming_result["timing"] = {
            "backend_inference_ms": backend_latency_ms,
            **(analysis.get("timing") or {}),
        }

        # Phase 3C: Aggregate evidence through TemporalEngine (evidence layer only).
        # Existing decision/action is untouched; temporal metrics are appended as additive telemetry.
        margin = float(analysis["aasist"]["margin"])
        spoof_score = -margin  # raw logit difference (higher = more spoof evidence)
        spk_match = analysis["speaker"]["match"]
        spk_sim = analysis["speaker"]["similarity"]

        temporal_ev = self.temporal_engine.process_window(
            sequence=seq,
            spoof_score=spoof_score,
            detector_status="OK",
            evidence_quality=1.0,
            speaker_match=spk_match,
            speaker_similarity=spk_sim,
        )
        streaming_result["temporal"] = temporal_ev.to_dict()
        if "rawgat_shadow" in analysis:
            streaming_result["rawgat_shadow"] = analysis["rawgat_shadow"]

        # Phase 2/4: append additive nes2net/arbitration blocks with
        # per-session temporal telemetry. The existing keys / production
        # action are untouched. Temporal telemetry operates on the RAW
        # arbitration label (BLOCK_CAND runs), so canary mode (which emits
        # BLOCK_CAND_SIMULATED for display) still tracks persistence; the
        # internal "raw_decision" hint is never emitted on the wire.
        arbitration = analysis.get("arbitration")
        if arbitration is not None:
            with self.lock:
                raw_label = (
                    arbitration.get("raw_decision") or arbitration.get("decision", "")
                )
                state_s = arbitration.get("state", "")
                self.arbitration_decisions.append(raw_label)
                self.arbitration_states.append(state_s)
                decisions = list(self.arbitration_decisions)
                states = list(self.arbitration_states)

            streaming_result["nes2net"] = analysis.get("nes2net")
            arb = dict(arbitration)
            arb.pop("raw_decision", None)
            arb["persistent_s2"] = _persistent_s2_count(decisions) >= 3
            arb["isolated_disagreement"] = _isolated_disagreement(decisions, states)
            streaming_result["arbitration"] = arb

        # Re-acquire lock to store the result in session state
        with self.lock:
            if not self.is_closed:
                self.sequence = seq
                self.latest_result = streaming_result
                self.history.append(streaming_result)

        return streaming_result

    def close(self) -> None:
        """Release session resources and clear buffers."""
        with self.lock:
            self.is_closed = True
            self.buffer = np.empty(0, dtype=np.float32)
            self.history.clear()
            self.temporal_engine.reset()


class StreamingService:
    """
    Session manager orchestrating concurrent streaming sessions.
    Shares the global AnalysisService models across isolated sessions.
    """

    SAMPLE_RATE: int = 16000
    MAX_CHUNK_SAMPLES: int = 160000  # Max 10s chunk

    def __init__(
        self,
        analysis_service: Optional[AnalysisService] = None,
        max_active_sessions: Optional[int] = None,
    ):
        self.analysis_service: AnalysisService = analysis_service or get_analysis_service()
        self.max_active_sessions: Optional[int] = max_active_sessions
        self._sessions: Dict[str, StreamSession] = {}
        self._lock: threading.Lock = threading.Lock()

    def validate_audio_chunk(
        self,
        chunk: Any,
        sample_rate: Optional[int] = None,
    ) -> np.ndarray:
        """
        Validate incoming audio chunk against strict format requirements:
        - Sample rate must match 16,000 Hz if provided
        - Must be a numpy float array (float32 or float64)
        - Must be mono (1D or squeezable 2D)
        - Must not be empty
        - Must not exceed MAX_CHUNK_SAMPLES
        """
        if sample_rate is not None and sample_rate != self.SAMPLE_RATE:
            raise ValueError(
                f"Invalid sample rate: {sample_rate} Hz. Expected {self.SAMPLE_RATE} Hz."
            )

        if not isinstance(chunk, np.ndarray):
            try:
                chunk = np.asarray(chunk)
            except Exception as err:
                raise ValueError(f"Could not convert audio chunk to numpy array: {err}")

        # Check empty
        if chunk.size == 0:
            raise ValueError("Audio chunk is empty (0 samples).")

        # Check float type
        if not np.issubdtype(chunk.dtype, np.floating):
            raise ValueError(
                f"Non-float audio rejected. Expected floating-point audio, got {chunk.dtype}."
            )

        # Enforce finite sample values (reject NaN / +Inf / -Inf)
        if not np.all(np.isfinite(chunk)):
            raise ValueError("Audio chunk contains NaN or Inf values.")

        # Dimension / channel check
        if chunk.ndim == 1:
            pass
        elif chunk.ndim == 2:
            if chunk.shape[1] == 1:
                chunk = chunk.squeeze(axis=1)
            elif chunk.shape[0] == 1:
                chunk = chunk.squeeze(axis=0)
            else:
                raise ValueError(
                    f"Invalid channel shape {chunk.shape}. Expected mono 1D audio."
                )
        else:
            raise ValueError(
                f"Invalid audio dimensions: {chunk.ndim}D. Expected mono 1D audio."
            )

        if len(chunk) > self.MAX_CHUNK_SAMPLES:
            raise ValueError(
                f"Chunk too large ({len(chunk)} samples). Max allowed is {self.MAX_CHUNK_SAMPLES}."
            )

        return chunk.astype(np.float32)

    def create_session(
        self,
        session_id: Optional[str] = None,
        context_risk: float = 0.0,
        context_evidence: Optional[ContextEvidence] = None,
        is_internal_trusted: bool = False,
    ) -> StreamSession:
        """Create and register a new isolated streaming session."""
        sid = session_id or uuid.uuid4().hex
        with self._lock:
            existing = self._sessions.get(sid)
            if existing is not None:
                if existing.is_closed:
                    self._sessions.pop(sid, None)
                else:
                    raise ValueError(f"Session '{sid}' already exists.")

            # Prune closed sessions before checking capacity
            closed_ids = [key for key, sess in self._sessions.items() if sess.is_closed]
            for closed_id in closed_ids:
                self._sessions.pop(closed_id, None)

            max_sessions = (
                self.max_active_sessions
                if self.max_active_sessions is not None
                else get_max_active_ws_sessions()
            )
            if len(self._sessions) >= max_sessions:
                raise SessionLimitExceededError(
                    f"Maximum active streaming sessions ({max_sessions}) reached."
                )

            session = StreamSession(
                session_id=sid,
                context_risk=context_risk,
                analysis_service=self.analysis_service,
                context_evidence=context_evidence,
                is_internal_trusted=is_internal_trusted,
            )
            self._sessions[sid] = session
            return session

    def get_session(self, session_id: str) -> Optional[StreamSession]:
        """Get an active streaming session by ID."""
        with self._lock:
            return self._sessions.get(session_id)

    def add_audio_chunk(
        self,
        session_id: str,
        chunk: Any,
        sample_rate: Optional[int] = None,
    ) -> None:
        """Validate and append audio chunk to a session's rolling buffer."""
        session = self.get_session(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        validated_chunk = self.validate_audio_chunk(chunk, sample_rate=sample_rate)
        session.add_chunk(validated_chunk)

    def analyze_if_ready(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Trigger analysis on the next ready rolling window for a session.
        Returns at most one analysis result per invocation.
        """
        session = self.get_session(session_id)
        if session is None:
            raise KeyError(f"Session '{session_id}' not found.")

        return session.analyze_if_ready()

    async def analyze_if_ready_async(self, session_id: str) -> Optional[Dict[str, Any]]:
        """
        Async wrapper offloading heavy ML inference to a threadpool worker.
        Prevents blocking the async WebSocket event loop.
        """
        return await asyncio.to_thread(self.analyze_if_ready, session_id)

    def close_session(self, session_id: str) -> bool:
        """Close an active session and release its resources."""
        with self._lock:
            session = self._sessions.pop(session_id, None)
            if session is not None:
                session.close()
                return True
            return False


# Global singleton instance holder for StreamingService
_streaming_service_instance: Optional[StreamingService] = None


def get_streaming_service() -> StreamingService:
    """Get or initialize application-level StreamingService singleton."""
    global _streaming_service_instance
    if _streaming_service_instance is None:
        _streaming_service_instance = StreamingService()
    return _streaming_service_instance
