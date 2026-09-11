from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional
import uuid

import numpy as np
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.encoders import jsonable_encoder

from .schemas.analysis import AnalysisResponse
from .services.analysis_service import AnalysisService, get_analysis_service
from .services.streaming_service import StreamingService, get_streaming_service

PROJECT_ROOT = Path(__file__).resolve().parents[2]
UPLOAD_DIR = PROJECT_ROOT / "backend" / "uploads"


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI lifespan context manager.
    Pre-initializes the ML models (AASIST, Resemblyzer, VoxShieldEngine)
    once on server startup so requests don't incur model-loading latency.
    """
    print("Initializing VoxShield ML services on startup...")
    get_analysis_service()
    print("VoxShield ML services ready.")
    yield


app = FastAPI(
    title="VoxShield API",
    description="Real-Time Defense Against AI Voice Impersonation",
    version="0.1.0",
    lifespan=lifespan,
)


def get_service() -> AnalysisService:
    """Dependency provider for AnalysisService singleton."""
    return get_analysis_service()


def get_stream_service() -> StreamingService:
    """Dependency provider for StreamingService singleton."""
    return get_streaming_service()


@app.websocket("/ws/stream")
async def websocket_stream(
    websocket: WebSocket,
    context_risk: Optional[float] = Query(0.0, description="Context threat risk prior (0.0 to 1.0)"),
    stream_service: StreamingService = Depends(get_stream_service),
):
    """
    WebSocket endpoint for real-time audio streaming.
    Accepts raw binary PCM audio chunks (16 kHz, mono, float32) and
    returns streaming analysis results.
    """
    await websocket.accept()
    
    session = stream_service.create_session(context_risk=context_risk)
    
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
            # Receive binary PCM frame
            raw_bytes = await websocket.receive_bytes()
            
            # Reject empty chunks
            if not raw_bytes:
                continue
                
            # Reject chunks not divisible by 4 (float32 size)
            if len(raw_bytes) % 4 != 0:
                await websocket.send_json({
                    "type": "error",
                    "detail": "Invalid byte length: not divisible by 4"
                })
                continue
                
            # Convert bytes to float32 numpy array
            audio_chunk = np.frombuffer(raw_bytes, dtype=np.float32).copy()
            
            # Add chunk to streaming session
            stream_service.add_audio_chunk(session.session_id, audio_chunk)
            
            # Check if ready for analysis and run
            result = await stream_service.analyze_if_ready_async(session.session_id)
            if result is not None:
                # Send result safely via jsonable_encoder
                await websocket.send_json(jsonable_encoder(result))

    except WebSocketDisconnect:
        print(f"WebSocket client disconnected from session {session.session_id}")
    except Exception as e:
        print(f"WebSocket error in session {session.session_id}: {e}")
        try:
            await websocket.send_json({
                "type": "error",
                "detail": str(e)
            })
        except Exception:
            pass
    finally:
        stream_service.close_session(session.session_id)


@app.get("/")
def root():
    return {
        "name": "VoxShield",
        "status": "online",
        "message": "Voice impersonation detection API is running",
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "service": "voxshield-api",
    }


@app.post("/analyze", response_model=AnalysisResponse)
async def analyze_audio(
    file: UploadFile = File(..., description="Audio file to analyze (WAV, 16kHz recommended)"),
    context_risk: Optional[float] = Query(None, description="Context threat risk prior (0.0 to 1.0)"),
    context_risk_form: Optional[float] = Form(None, alias="context_risk", description="Context threat risk prior (0.0 to 1.0) via form"),
    service: AnalysisService = Depends(get_service),
):
    """
    Analyze an audio recording for voice impersonation and synthetic speech.

    Performs:
    1. Audio validation and preprocessing (mono, 16kHz float32)
    2. AASIST anti-spoofing detection
    3. Speaker verification against trusted identity profile
    4. Multi-signal fusion risk assessment
    """
    # Accept context_risk from either form field or query parameter, default to 0.0
    effective_context_risk = 0.0
    if context_risk_form is not None:
        effective_context_risk = context_risk_form
    elif context_risk is not None:
        effective_context_risk = context_risk

    # Ensure uploads directory exists
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    # Sanitize filename and create temporary file path
    raw_name = Path(file.filename or "audio.wav").name
    temp_filename = f"{uuid.uuid4().hex}_{raw_name}"
    temp_path = UPLOAD_DIR / temp_filename

    file_size = 0
    try:
        with open(temp_path, "wb") as buffer:
            while chunk := await file.read(1024 * 1024):
                file_size += len(chunk)
                buffer.write(chunk)

        # Validate that upload is not empty
        if file_size == 0:
            raise HTTPException(
                status_code=400,
                detail="Uploaded file is empty (0 bytes).",
            )

        # Perform end-to-end analysis
        result = service.analyze_file(
            audio_path=temp_path,
            context_risk=effective_context_risk,
            filename=raw_name,
        )
        return result

    except HTTPException:
        raise
    except ValueError as err:
        # Invalid audio decoding or format
        raise HTTPException(
            status_code=400,
            detail=f"Invalid or unsupported audio file: {err}",
        )
    except Exception as err:
        # Avoid leaking internal stack trace
        raise HTTPException(
            status_code=500,
            detail="An error occurred during audio analysis.",
        )
    finally:
        # Clean up temporary upload file
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass