import asyncio
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
import secrets
import time
from typing import Any, Dict, Optional
import uuid

import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    HTTPException,
    Query,
    Security,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
    status,
)
from fastapi.encoders import jsonable_encoder
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader

from .config import (
    get_allowed_origins,
    get_api_key,
    get_max_audio_duration_s,
    get_max_concurrent_inferences,
    get_max_upload_bytes,
    get_max_ws_frame_bytes,
    get_max_ws_session_duration_s,
    get_ws_idle_timeout_s,
    is_auth_enabled,
)
from .schemas.analysis import AnalysisResponse, ContextEvidence, ContextSource
from .services.analysis_service import AnalysisService, get_analysis_service
from .services.streaming_service import StreamingService, get_streaming_service

logger = logging.getLogger("veylix.api")

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = PROJECT_ROOT / "backend" / "uploads"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """FastAPI lifespan context manager.

    Pre-initializes the ML models (AASIST, Resemblyzer, VeylixRiskEngine)
    once on server startup so requests don't incur model-loading latency.
    """
    logger.info("Initializing VEYLIX ML services on startup...")
    get_analysis_service()
    logger.info("VEYLIX ML services ready.")
    yield


app = FastAPI(
    title="VEYLIX API",
    description="Real-Time Defense Against AI Voice Impersonation",
    version="0.3.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# PHASE 3C: CORS HARDENING
# ---------------------------------------------------------------------------
allowed_origins = get_allowed_origins()
app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# PHASE 3C: AUTHENTICATION BOUNDARY
# ---------------------------------------------------------------------------
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def verify_api_key(
    x_api_key: Optional[str] = Security(api_key_header),
    api_key_query: Optional[str] = Query(None, alias="api_key"),
) -> bool:
    """Verify client authentication credentials for REST endpoints.

    Fails closed: if authentication is enabled and the expected key is missing
    or mismatched, rejects immediately with 401 Unauthorized.
    """
    if not is_auth_enabled():
        return True

    expected_key = get_api_key()
    if not expected_key:
        logger.error("Authentication is enabled but VEYLIX_API_KEY is not set.")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Server authentication configuration error.",
        )

    provided_key = x_api_key or api_key_query
    if not provided_key or not secrets.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing API key.",
        )
    return True


def verify_ws_api_key(websocket: WebSocket) -> bool:
    """Verify client authentication credentials for WebSocket streaming."""
    if not is_auth_enabled():
        return True

    expected_key = get_api_key()
    if not expected_key:
        logger.error("Authentication is enabled but VEYLIX_API_KEY is not set.")
        return False

    provided_key = (
        websocket.headers.get("x-api-key")
        or websocket.query_params.get("api_key")
    )
    if not provided_key or not secrets.compare_digest(provided_key, expected_key):
        return False
    return True


# ---------------------------------------------------------------------------
# PHASE 3C: RESOURCE EXHAUSTION PROTECTION (GPU/THREAD CONCURRENCY)
# ---------------------------------------------------------------------------
_inference_semaphore: Optional[asyncio.Semaphore] = None


def get_inference_semaphore() -> asyncio.Semaphore:
    global _inference_semaphore
    if _inference_semaphore is None:
        _inference_semaphore = asyncio.Semaphore(get_max_concurrent_inferences())
    return _inference_semaphore


def get_service() -> AnalysisService:
    """Dependency provider for AnalysisService singleton."""
    return get_analysis_service()


def get_stream_service() -> StreamingService:
    """Dependency provider for StreamingService singleton."""
    return get_streaming_service()


# ---------------------------------------------------------------------------
# WEBSOCKET STREAMING ENDPOINT
# ---------------------------------------------------------------------------
@app.websocket("/ws/stream")
async def websocket_stream(
    websocket: WebSocket,
    context_risk: Optional[float] = Query(None, description="Context threat prior (non-authoritative for public streaming)"),
    stream_service: StreamingService = Depends(get_stream_service),
):
    """WebSocket endpoint for real-time audio streaming.

    Hardened in Sprint 2:
    - Public client authority removed: client-supplied context prior is strictly non-authoritative
    - Authentication verification
    - Bounded binary frame size
    - Idle connection timeout
    - Maximum session duration limit
    - Bounded concurrent inference execution via semaphore
    - Safe error handling without raw exception leakage
    """
    # 1. Authentication check
    if not verify_ws_api_key(websocket):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unauthorized")
        return

    await websocket.accept()

    # Security Boundary Hardening (Sprint 2):
    # Public WebSocket streaming clients cannot exert authority over security decisions.
    # Any client-supplied context prior is explicitly classified as UNTRUSTED_CLIENT,
    # with an authoritative security value of 0.0.
    if context_risk is not None and float(context_risk) != 0.0:
        client_ctx = ContextEvidence(
            value=0.0,
            raw_client_value=float(context_risk),
            source=ContextSource.UNTRUSTED_CLIENT,
            is_authoritative=False,
            provenance="Public WebSocket client query parameter rejected for authoritative security decisions.",
        )
    else:
        client_ctx = ContextEvidence(
            value=0.0,
            raw_client_value=None,
            source=ContextSource.SYSTEM_DEFAULT,
            is_authoritative=False,
            provenance="Public live stream (context unavailable / non-authoritative).",
        )

    session = stream_service.create_session(context_evidence=client_ctx, is_internal_trusted=False)
    session_start_time = time.perf_counter()

    max_frame_bytes = get_max_ws_frame_bytes()
    max_session_duration = get_max_ws_session_duration_s()
    idle_timeout = get_ws_idle_timeout_s()
    semaphore = get_inference_semaphore()

    try:
        # Send initial status JSON
        await websocket.send_json({
            "type": "status",
            "session_id": session.session_id,
            "sample_rate": 16000,
            "channels": 1,
            "sample_format": "float32",
        })

        while True:
            # Check maximum session lifetime
            elapsed_session = time.perf_counter() - session_start_time
            if elapsed_session > max_session_duration:
                logger.info(
                    "WebSocket session %s reached max duration (%ds); closing",
                    session.session_id,
                    max_session_duration,
                )
                await websocket.send_json({
                    "type": "status",
                    "status_code": "SESSION_DURATION_EXCEEDED",
                    "detail": "Maximum session duration reached.",
                })
                await websocket.close(code=status.WS_1000_NORMAL_CLOSURE, reason="Session duration limit reached")
                break

            # Receive binary PCM frame with idle timeout
            try:
                raw_bytes = await asyncio.wait_for(
                    websocket.receive_bytes(),
                    timeout=idle_timeout,
                )
            except asyncio.TimeoutError:
                logger.info("WebSocket session %s idle timeout (%ds); closing", session.session_id, idle_timeout)
                await websocket.send_json({
                    "type": "status",
                    "status_code": "IDLE_TIMEOUT",
                    "detail": "Connection closed due to inactivity.",
                })
                await websocket.close(code=status.WS_1000_NORMAL_CLOSURE, reason="Idle timeout")
                break

            # Reject empty frames
            if not raw_bytes:
                continue

            # Reject oversized frames
            if len(raw_bytes) > max_frame_bytes:
                await websocket.send_json({
                    "type": "error",
                    "error_code": "FRAME_TOO_LARGE",
                    "detail": f"Frame size {len(raw_bytes)} bytes exceeds maximum {max_frame_bytes} bytes",
                })
                continue

            # Reject chunks not divisible by 4 (float32 size)
            if len(raw_bytes) % 4 != 0:
                await websocket.send_json({
                    "type": "error",
                    "error_code": "INVALID_FRAME_ALIGNMENT",
                    "detail": "Invalid byte length: not divisible by 4",
                })
                continue

            # Convert bytes to float32 numpy array
            audio_chunk = np.frombuffer(raw_bytes, dtype=np.float32).copy()

            # Add chunk to streaming session
            stream_service.add_audio_chunk(session.session_id, audio_chunk)

            # Check if ready for analysis and run with concurrency throttling
            async with semaphore:
                while True:
                    result = await stream_service.analyze_if_ready_async(session.session_id)
                    if result is None:
                        break
                    await websocket.send_json(jsonable_encoder(result))

    except WebSocketDisconnect:
        logger.info("WebSocket client disconnected: %s", session.session_id)
    except Exception as e:
        logger.warning("WebSocket processing error in session %s: %s", session.session_id, type(e).__name__)
        try:
            await websocket.send_json({
                "type": "error",
                "error_code": "STREAM_PROCESSING_ERROR",
                "detail": "An error occurred during audio stream processing.",
            })
        except Exception:
            pass
    finally:
        stream_service.close_session(session.session_id)


# ---------------------------------------------------------------------------
# GENERAL ROUTES
# ---------------------------------------------------------------------------
@app.get("/")
def root():
    return {
        "name": "VEYLIX",
        "status": "online",
        "message": "Voice impersonation detection API is running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "veylix-api",
    }


# ---------------------------------------------------------------------------
# REST AUDIO ANALYSIS ENDPOINT
# ---------------------------------------------------------------------------
@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_audio(
    file: UploadFile = File(..., description="Audio file to analyze (WAV/M4A, 16kHz recommended)"),
    context_risk: Optional[float] = Query(None, description="Context threat risk prior (0.0 to 1.0)"),
    context_risk_form: Optional[float] = Form(None, alias="context_risk", description="Context threat risk prior (0.0 to 1.0) via form"),
    service: AnalysisService = Depends(get_service),
    _auth: bool = Depends(verify_api_key),
):
    """Analyze an audio recording for voice impersonation and synthetic speech.

    Hardened in Phase 3C & Sprint 2:
    - Authentication protection
    - Strict upload file size limit (25 MB)
    - Audio duration limit (120s)
    - Guaranteed temporary file cleanup on all exit paths
    - Sanitized error handling (zero path or stack disclosure)
    - Provenance-aware ContextEvidence creation
    """
    effective_context_risk = 0.0
    has_explicit_context = False
    if context_risk_form is not None:
        effective_context_risk = float(context_risk_form)
        has_explicit_context = True
    elif context_risk is not None:
        effective_context_risk = float(context_risk)
        has_explicit_context = True

    if is_auth_enabled() and _auth and has_explicit_context:
        ctx_evidence = ContextEvidence(
            value=effective_context_risk,
            source=ContextSource.TRUSTED_INTEGRATION,
            is_authoritative=True,
            provenance="Authenticated REST API client with valid API key.",
        )
    elif not is_auth_enabled() and has_explicit_context:
        # Development / test mode with auth disabled
        ctx_evidence = ContextEvidence(
            value=effective_context_risk,
            source=ContextSource.INTERNAL_TEST,
            is_authoritative=True,
            provenance="Development mode REST caller (auth disabled).",
        )
    elif has_explicit_context:
        ctx_evidence = ContextEvidence(
            value=0.0,
            raw_client_value=effective_context_risk,
            source=ContextSource.UNTRUSTED_CLIENT,
            is_authoritative=False,
            provenance="Unauthenticated client context rejected for authoritative decisions.",
        )
    else:
        ctx_evidence = ContextEvidence(
            value=0.0,
            source=ContextSource.SYSTEM_DEFAULT,
            is_authoritative=False,
            provenance="Default REST analysis (no context prior supplied).",
        )

    # Ensure uploads directory exists
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Sanitize filename and create temporary file path
    raw_name = Path(file.filename or "audio.wav").name
    temp_filename = f"{uuid.uuid4().hex}_{raw_name}"
    temp_path = UPLOAD_DIR / temp_filename

    max_upload_bytes = get_max_upload_bytes()
    file_size = 0

    try:
        with open(temp_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                file_size += len(chunk)
                if file_size > max_upload_bytes:
                    raise HTTPException(
                        status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
                        detail=f"Upload exceeds maximum permitted size of {max_upload_bytes // (1024 * 1024)}MB.",
                    )
                buffer.write(chunk)

        # Validate that upload is not empty
        if file_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty (0 bytes).",
            )

        # Perform end-to-end analysis
        result = service.analyze_file(
            audio_path=temp_path,
            context_risk=effective_context_risk,
            filename=raw_name,
            context_evidence=ctx_evidence,
        )
        return result

    except HTTPException:
        raise
    except ValueError as err:
        # Controlled format error without leaking filesystem paths or command lines
        logger.warning("Audio analysis format rejection: %s", type(err).__name__)
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Invalid or unsupported audio file format.",
        )
    except Exception as err:
        logger.error("Audio analysis internal error: %s", type(err).__name__)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An error occurred during audio analysis.",
        )
    finally:
        # Guaranteed cleanup of temporary upload file
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception as exc:
                logger.warning("Failed to clean up temporary file %s: %s", temp_filename, type(exc).__name__)