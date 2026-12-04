"""
VEYLIX - Configuration for evidence arbitration and runtime controls.

Production naming is VEYLIX. Backward compatibility aliases (VOXSHIELD_*)
are accepted as fallbacks.
"""

from __future__ import annotations

import os
from typing import List, Optional


def _env_get(primary: str, fallback: Optional[str] = None, default: Optional[str] = None) -> Optional[str]:
    val = os.environ.get(primary)
    if val is not None:
        return val
    if fallback is not None:
        val = os.environ.get(fallback)
        if val is not None:
            return val
    return default


def _env_bool(primary: str, fallback: Optional[str] = None, default: bool = False) -> bool:
    raw = _env_get(primary, fallback)
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in ("true", "1", "yes"):
        return True
    if raw in ("false", "0", "no"):
        return False
    return default


# ---------------------------------------------------------------------------
# Feature flag: VEYLIX_TWO_MODEL_POLICY (fallback: VOXSHIELD_TWO_MODEL_POLICY)
# Default false. Accepts boolean encodings true/false, 1/0, yes/no.
# ---------------------------------------------------------------------------

def is_two_model_policy_enabled() -> bool:
    """
    True only when VEYLIX_TWO_MODEL_POLICY (or VOXSHIELD_TWO_MODEL_POLICY) is truthy.
    Missing, invalid, or unparseable env value yields False (safe default).
    """
    return _env_bool("VEYLIX_TWO_MODEL_POLICY", "VOXSHIELD_TWO_MODEL_POLICY", default=False)


def veylix_two_model_mode(default: str = "shadow") -> str:
    """
    VEYLIX_TWO_MODEL_MODE: 'shadow' | 'canary'. Default 'shadow'.
    Invalid/missing value -> 'shadow' (fail-safe).
    """
    raw = _env_get("VEYLIX_TWO_MODEL_MODE", "VOXSHIELD_TWO_MODEL_MODE")
    if raw is not None and raw.strip().lower() in ("shadow", "canary"):
        return raw.strip().lower()
    return default


# Compatibility alias
voxshield_two_model_mode = veylix_two_model_mode


# ---------------------------------------------------------------------------
# ARBITRATION CONSTANTS
# ---------------------------------------------------------------------------

# AASIST spoof risk (0-100): higher risk = more spoof suspicion.
AA_HIGH_RISK = 70.0
AA_MEDIUM_RISK = 50.0

# Nes2Net-X margin: lower margin = more spoof suspicion.
N2_HIGH_MARGIN = -2.0
N2_MEDIUM_MARGIN = 0.0

# Speaker cosine similarity to trusted centroid.
SPEAKER_MATCH = 0.68
SPEAKER_MISMATCH = 0.60

# Temporal persistence: BLOCK_CAND runs shorter than this downgrade to VERIFY.
PERSISTENT_S2_WINDOWS = 3

# Sidecar timeouts
NES2NET_TIMEOUT_S = float(_env_get("VEYLIX_NES2NET_TIMEOUT_S", "VOXSHIELD_NES2NET_TIMEOUT_S", default="10.0"))
NES2NET_MAX_QUEUE = int(_env_get("VEYLIX_NES2NET_MAX_QUEUE", "VOXSHIELD_NES2NET_MAX_QUEUE", default="2"))


# ---------------------------------------------------------------------------
# SECURITY & RUNTIME CONTROLS
# ---------------------------------------------------------------------------

def is_auth_enabled() -> bool:
    """Return True if API authentication is required.

    Defaults to False in development/testing. In production, setting
    VEYLIX_ENV=production or VEYLIX_AUTH_ENABLED=true enables strict auth.
    """
    env = _env_get("VEYLIX_ENV", "VOXSHIELD_ENV", default="development").strip().lower()
    if env == "production":
        return True
    return _env_bool("VEYLIX_AUTH_ENABLED", "VOXSHIELD_AUTH_ENABLED", default=False)


def get_api_key() -> str:
    """Get the expected API key for authentication.

    Fails closed: if authentication is enabled in production and no API key
    is configured, returns empty string which causes authentication to fail.
    """
    return _env_get("VEYLIX_API_KEY", "VOXSHIELD_API_KEY", default="").strip()


def get_internal_integration_key() -> str:
    """Get the distinct internal integration key for authoritative REST context.

    A general client API key (VEYLIX_API_KEY) never authorizes trusted
    context priors. Authoritative REST context requires a configured
    non-empty internal integration credential matching X-Internal-Context-Key.
    Returns empty string when unset (fail closed).
    """
    return _env_get(
        "VEYLIX_INTERNAL_CONTEXT_KEY",
        "VOXSHIELD_INTERNAL_CONTEXT_KEY",
        default="",
    ).strip()


def get_max_active_ws_sessions() -> int:
    """Maximum simultaneous active WebSocket streaming sessions. Default: 64."""
    raw = _env_get(
        "VEYLIX_MAX_ACTIVE_WS_SESSIONS",
        "VOXSHIELD_MAX_ACTIVE_WS_SESSIONS",
        default="64",
    )
    try:
        parsed = int(str(raw).strip())
    except ValueError:
        return 64
    return max(1, parsed)


def is_ws_origin_required() -> bool:
    """Return True if WebSocket handshakes require an Origin header.

    Policy:
    - When an Origin header is sent (all browsers), it is always validated against
      the explicit allowed-origins list (wildcard '*' is never accepted on WS).
    - Empty or 'null' Origin headers are always rejected.
    - When Origin is absent (legitimate non-browser / CLI / service clients),
      connection is permitted unless VEYLIX_WS_REQUIRE_ORIGIN=true.
    """
    return _env_bool("VEYLIX_WS_REQUIRE_ORIGIN", "VOXSHIELD_WS_REQUIRE_ORIGIN", default=False)


def get_allowed_origins() -> List[str]:
    """Get CORS allowed origins.

    Defaults to local dev origins. Rejects wildcards in production.
    """
    raw = _env_get("VEYLIX_ALLOWED_ORIGINS", "VOXSHIELD_ALLOWED_ORIGINS")
    if raw:
        origins = [o.strip() for o in raw.split(",") if o.strip()]
        env = _env_get("VEYLIX_ENV", "VOXSHIELD_ENV", default="development").strip().lower()
        if env == "production" and "*" in origins:
            return [o for o in origins if o != "*"]
        return origins
    return [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]


def get_max_upload_bytes() -> int:
    """Maximum permitted audio upload size in bytes. Default: 25 MB."""
    return int(_env_get("VEYLIX_MAX_UPLOAD_BYTES", "VOXSHIELD_MAX_UPLOAD_BYTES", default=str(25 * 1024 * 1024)))


def get_max_audio_duration_s() -> float:
    """Maximum permitted audio duration in seconds for analysis. Default: 120s."""
    return float(_env_get("VEYLIX_MAX_AUDIO_DURATION_S", "VOXSHIELD_MAX_AUDIO_DURATION_S", default="120.0"))


def get_max_ws_frame_bytes() -> int:
    """Maximum size of a single WebSocket binary audio frame in bytes.

    Default: 640,000 bytes (10 seconds of 16kHz float32 audio = 160,000 samples * 4).
    """
    return int(_env_get("VEYLIX_MAX_WS_FRAME_BYTES", "VOXSHIELD_MAX_WS_FRAME_BYTES", default="640000"))


def get_max_ws_session_duration_s() -> float:
    """Maximum total duration of an open WebSocket streaming session.

    Default: 600 seconds (10 minutes).
    """
    return float(_env_get("VEYLIX_MAX_WS_SESSION_DURATION_S", "VOXSHIELD_MAX_WS_SESSION_DURATION_S", default="600.0"))


def get_ws_idle_timeout_s() -> float:
    """Idle timeout for a WebSocket connection without incoming frames.

    Default: 30.0 seconds.
    """
    return float(_env_get("VEYLIX_WS_IDLE_TIMEOUT_S", "VOXSHIELD_WS_IDLE_TIMEOUT_S", default="30.0"))


def get_max_concurrent_inferences() -> int:
    """Maximum number of concurrent ML inference jobs allowed across threads/sessions.

    Prevents GPU memory exhaustion and threadpool starvation. Default: 4.
    """
    return int(_env_get("VEYLIX_MAX_CONCURRENT_INFERENCES", "VOXSHIELD_MAX_CONCURRENT_INFERENCES", default="4"))