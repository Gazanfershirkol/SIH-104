import asyncio
from contextlib import asynccontextmanager
import logging
import math
import os
from pathlib import Path
import secrets
import time
from typing import Any, Dict, Optional, Tuple
from urllib.parse import urlsplit
import uuid
import weakref

import numpy as np
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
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
    get_internal_integration_key,
    get_max_audio_duration_s,
    get_max_concurrent_inferences,
    get_max_upload_bytes,
    get_max_ws_frame_bytes,
    get_max_ws_session_duration_s,
    get_ws_idle_timeout_s,
    is_auth_enabled,
    is_ws_origin_required,
)
from .schemas.analysis import AnalysisResponse, ContextEvidence, ContextSource
from .services.analysis_service import AnalysisService, get_analysis_service
from .services.streaming_service import (
    SessionLimitExceededError,
    StreamingService,
    get_streaming_service,
)

WS_1013_TRY_AGAIN_LATER = getattr(status, "WS_1013_TRY_AGAIN_LATER", 1013)
HTTP_413_STATUS = (
    status.HTTP_413_CONTENT_TOO_LARGE
    if hasattr(status, "HTTP_413_CONTENT_TOO_LARGE")
    else 413
)
HTTP_422_STATUS = (
    status.HTTP_422_UNPROCESSABLE_CONTENT
    if hasattr(status, "HTTP_422_UNPROCESSABLE_CONTENT")
    else 422
)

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


def _normalize_origin(origin: str) -> Optional[str]:
    stripped = origin.strip()
    if not stripped or stripped.lower() == "null":
        return None
    parsed = urlsplit(stripped)
    if not parsed.scheme or not parsed.netloc:
        return None
    return f"{parsed.scheme.lower()}://{parsed.netloc.lower()}"


def verify_ws_origin(websocket: WebSocket) -> Tuple[bool, str]:
    """Validate WebSocket Origin header directly against configured allowed origins.

    Policy (independent of HTTP CORSMiddleware):
    - Invalid, empty, or literal 'null' Origin headers are always rejected.
    - When Origin is present, it must match an explicit origin from get_allowed_origins()
      (wildcard '*' is never honored for WebSocket origins).
    - Missing Origin headers (legitimate non-browser / CLI / service clients) are
      permitted by default unless VEYLIX_WS_REQUIRE_ORIGIN=true.
    """
    raw_origin = websocket.headers.get("origin")
    if raw_origin is None:
        if is_ws_origin_required():
            return False, "Missing Origin header"
        return True, "Non-browser client without Origin header"

    normalized = _normalize_origin(raw_origin)
    if normalized is None:
        return False, "Invalid Origin header"

    allowed = set()
    for entry in get_allowed_origins():
        if entry == "*":
            continue
        norm_entry = _normalize_origin(entry)
        if norm_entry is not None:
            allowed.add(norm_entry)

    if normalized not in allowed:
        return False, "Origin not allowed"
    return True, "Origin allowed"


def verify_internal_integration_key(
    provided_key: Optional[str],
    *,
    client_api_key: Optional[str] = None,
) -> bool:
    """Verify explicit internal integration authorization for authoritative context.

    - General API keys (VEYLIX_API_KEY) NEVER satisfy this check.
    - Returns False when no internal credential header was presented.
    - Raises HTTP 403 if an invalid or unconfigured internal credential is presented.
    """
    if provided_key is None:
        return False

    expected = get_internal_integration_key()
    if not expected:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Internal integration authorization is not configured.",
        )

    if not secrets.compare_digest(provided_key, expected):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Invalid internal integration credential.",
        )

    general_key = get_api_key()
    if general_key and secrets.compare_digest(expected, general_key):
        logger.error("Misconfiguration: VEYLIX_INTERNAL_CONTEXT_KEY matches VEYLIX_API_KEY.")
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Internal integration key must be distinct from general API key.",
        )

    if client_api_key and secrets.compare_digest(provided_key, client_api_key):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="General client API key cannot authorize internal context.",
        )

    return True


def _validate_context_risk(
    raw_value: Optional[float],
    field_name: str = "context_risk",
) -> Optional[float]:
    if raw_value is None:
        return None
    try:
        val = float(raw_value)
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=HTTP_422_STATUS,
            detail=f"{field_name} must be a finite number between 0.0 and 1.0.",
        ) from exc
    if not math.isfinite(val) or val < 0.0 or val > 1.0:
        raise HTTPException(
            status_code=HTTP_422_STATUS,
            detail=f"{field_name} must be a finite number between 0.0 and 1.0.",
        )
    return val


# ---------------------------------------------------------------------------
# PHASE 3C: RESOURCE EXHAUSTION PROTECTION (GPU/THREAD CONCURRENCY)
# ---------------------------------------------------------------------------
_loop_semaphores: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, Tuple[int, asyncio.Semaphore]]" = (
    weakref.WeakKeyDictionary()
)
_fallback_semaphore: Optional[Tuple[int, asyncio.Semaphore]] = None


def get_inference_semaphore() -> asyncio.Semaphore:
    """Return shared asyncio.Semaphore capping concurrent REST & WS inferences."""
    global _fallback_semaphore
    limit = max(1, get_max_concurrent_inferences())
    try:
        loop = asyncio.get_running_loop()
    except RuntimeError:
        if _fallback_semaphore is None or _fallback_semaphore[0] != limit:
            _fallback_semaphore = (limit, asyncio.Semaphore(limit))
        return _fallback_semaphore[1]

    entry = _loop_semaphores.get(loop)
    if entry is None or entry[0] != limit:
        sem = asyncio.Semaphore(limit)
        _loop_semaphores[loop] = (limit, sem)
        return sem
    return entry[1]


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
    # 1. Origin validation (dedicated WS check, independent of HTTP CORS middleware)
    origin_ok, origin_reason = verify_ws_origin(websocket)
    if not origin_ok:
        logger.warning("WebSocket origin rejected: %s", origin_reason)
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason=origin_reason)
        return

    # 2. Authentication check
    if not verify_ws_api_key(websocket):
        await websocket.close(code=status.WS_1008_POLICY_VIOLATION, reason="Unauthorized")
        return

    # 3. Validate optional context_risk query param before establishing session
    validated_client_ctx: Optional[float] = None
    if context_risk is not None:
        try:
            ctx_val = float(context_risk)
        except (TypeError, ValueError):
            await websocket.close(
                code=status.WS_1008_POLICY_VIOLATION,
                reason="Invalid context_risk parameter",
            )
            return
        if not math.isfinite(ctx_val) or ctx_val < 0.0 or ctx_val > 1.0:
            await websocket.close(
                code=status.WS_1008_POLICY_VIOLATION,
                reason="Invalid context_risk parameter",
            )
            return
        validated_client_ctx = ctx_val

    # Security Boundary Hardening (Sprint 2):
    # Public WebSocket streaming clients cannot exert authority over security decisions.
    # Any client-supplied context prior is explicitly classified as UNTRUSTED_CLIENT,
    # with an authoritative security value of 0.0.
    if validated_client_ctx is not None and validated_client_ctx != 0.0:
        client_ctx = ContextEvidence(
            value=0.0,
            raw_client_value=validated_client_ctx,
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

    # 4. Enforce maximum active WebSocket sessions cap before accepting
    try:
        session = stream_service.create_session(context_evidence=client_ctx, is_internal_trusted=False)
    except SessionLimitExceededError:
        logger.warning("WebSocket connection rejected: maximum active streaming sessions reached")
        await websocket.close(
            code=WS_1013_TRY_AGAIN_LATER,
            reason="Maximum active streaming sessions reached",
        )
        return

    session_start_time = time.perf_counter()

    max_frame_bytes = get_max_ws_frame_bytes()
    max_session_duration = get_max_ws_session_duration_s()
    idle_timeout = get_ws_idle_timeout_s()
    semaphore = get_inference_semaphore()

    try:
        await websocket.accept()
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

            # Validate and add chunk to streaming session (rejects NaN / Inf / oversized / malformed)
            try:
                stream_service.add_audio_chunk(session.session_id, audio_chunk)
            except ValueError:
                await websocket.send_json({
                    "type": "error",
                    "error_code": "INVALID_AUDIO_CHUNK",
                    "detail": "Invalid audio chunk: non-finite or malformed PCM samples rejected.",
                })
                continue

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
    x_internal_context_key: Optional[str] = Header(None, alias="X-Internal-Context-Key"),
    x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
    api_key_query: Optional[str] = Query(None, alias="api_key"),
    service: AnalysisService = Depends(get_service),
    _auth: bool = Depends(verify_api_key),
):
    """Analyze an audio recording for voice impersonation and synthetic speech.

    Hardened in Phase 3C, Sprint 2 & Remediation Sprint 1:
    - Authentication protection (general client API key vs internal integration credential)
    - Strict finite range validation on context_risk [0.0, 1.0]
    - Fail-closed context trust (disabled auth or general API keys never grant trust)
    - Strict upload file size limit (25 MB) & duration limit (120s)
    - Shared inference semaphore & non-blocking asyncio.to_thread execution
    - Guaranteed temporary file cleanup on all exit paths
    - Sanitized error handling (zero path or stack disclosure)
    """
    validated_form_ctx = _validate_context_risk(context_risk_form, "context_risk")
    validated_query_ctx = _validate_context_risk(context_risk, "context_risk")

    effective_context_risk = 0.0
    has_explicit_context = False
    if validated_form_ctx is not None:
        effective_context_risk = validated_form_ctx
        has_explicit_context = True
    elif validated_query_ctx is not None:
        effective_context_risk = validated_query_ctx
        has_explicit_context = True

    provided_client_key = x_api_key or api_key_query
    is_trusted_internal = verify_internal_integration_key(
        x_internal_context_key,
        client_api_key=provided_client_key,
    )

    if is_trusted_internal and has_explicit_context:
        ctx_evidence = ContextEvidence(
            value=effective_context_risk,
            source=ContextSource.TRUSTED_INTEGRATION,
            is_authoritative=True,
            provenance="Explicitly authorized internal integration with valid X-Internal-Context-Key.",
        )
    elif has_explicit_context:
        ctx_evidence = ContextEvidence(
            value=0.0,
            raw_client_value=effective_context_risk,
            source=ContextSource.UNTRUSTED_CLIENT,
            is_authoritative=False,
            provenance="REST client context rejected for authoritative decisions (missing internal integration authorization).",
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
    if not raw_name or raw_name in (".", ".."):
        raw_name = "audio.wav"
    temp_filename = f"{uuid.uuid4().hex}_{raw_name}"
    temp_path = UPLOAD_DIR / temp_filename

    max_upload_bytes = get_max_upload_bytes()
    file_size = 0
    semaphore = get_inference_semaphore()

    try:
        with open(temp_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                file_size += len(chunk)
                if file_size > max_upload_bytes:
                    raise HTTPException(
                        status_code=HTTP_413_STATUS,
                        detail=f"Upload exceeds maximum permitted size of {max_upload_bytes // (1024 * 1024)}MB.",
                    )
                buffer.write(chunk)

        # Validate that upload is not empty
        if file_size == 0:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded file is empty (0 bytes).",
            )

        # Execute blocking audio decode & ML inference under shared semaphore in worker thread
        async with semaphore:
            result = await asyncio.to_thread(
                service.analyze_file,
                audio_path=temp_path,
                context_risk=ctx_evidence.value,
                filename=raw_name,
                context_evidence=ctx_evidence,
                is_internal_trusted=ctx_evidence.is_authoritative,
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