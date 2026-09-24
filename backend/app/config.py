"""
VOXSHIELD - Prototype configuration for the evidence-arbitration policy.

Phase 1: configuration only. Nothing here is a production threshold.
Production fusion/thresholds live in voxshield_engine.py and are NOT
touched by this module or by the arbitration policy.
"""

import os

# ---------------------------------------------------------------------------
# Feature flag: VOXSHIELD_TWO_MODEL_POLICY
# Default false. Accepts boolean encodings true/false, 1/0, yes/no.
# Invalid or missing value -> false. Read at call time (env-backed).
# ---------------------------------------------------------------------------


def _env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    raw = raw.strip().lower()
    if raw in ("true", "1", "yes"):
        return True
    if raw in ("false", "0", "no"):
        return False
    return default


def is_two_model_policy_enabled() -> bool:
    """
    True only when VOXSHIELD_TWO_MODEL_POLICY is an explicit truthy value.
    Missing, invalid, or unparseable env value yields False (safe default).
    """
    return _env_bool("VOXSHIELD_TWO_MODEL_POLICY", default=False)


def voxshield_two_model_mode(default: str = "shadow") -> str:
    """
    VOXSHIELD_TWO_MODEL_MODE: 'shadow' | 'canary'. Default 'shadow'.
    Invalid/missing value -> 'shadow' (fail-safe).

    PHASE 2: only 'shadow' existed; any 'active' value was downgraded to
    shadow telemetry.
    PHASE 4: 'canary' is the most-active permitted mode. It runs the real
    arbitration decision but BLOCK* is always emitted as *_SIMULATED and NO
    real application block is ever executed. There is no 'active' mode.
    """
    raw = os.environ.get("VOXSHIELD_TWO_MODEL_MODE")
    if raw is not None and raw.strip().lower() in ("shadow", "canary"):
        return raw.strip().lower()
    return default


# ---------------------------------------------------------------------------
# PROTOTYPE ARBITRATION CONSTANTS
#
# IMPORTANT: these are diagnostic/prototype bins for the evidence-arbitration
# policy only. They deliberately do NOT change existing production thresholds.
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

# Sidecar timeouts (Phase 2). Measured on this host (nes2net_benchmark_final):
#   model build 32.5 s; first-call JIT warmup 3.3 s; steady-state ~80-120 ms.
# The per-request timeout must clear warmup/compile headroom, not just
# steady-state, or the first request storms restart loops.
# Env-tunable for diagnostics/failure smoke only; defaults are the published
# contract and match the live-measured behavior.
NES2NET_TIMEOUT_S = float(os.environ.get("VOXSHIELD_NES2NET_TIMEOUT_S", "10.0"))
NES2NET_MAX_QUEUE = int(os.environ.get("VOXSHIELD_NES2NET_MAX_QUEUE", "2"))


# ---------------------------------------------------------------------------
# PHASE 3C: SECURITY & RUNTIME CONTROLS
# ---------------------------------------------------------------------------

def is_auth_enabled() -> bool:
    """Return True if API authentication is required.

    Defaults to False in development/testing. In production, setting
    VOXSHIELD_ENV=production or VOXSHIELD_AUTH_ENABLED=true enables strict auth.
    """
    env = os.environ.get("VOXSHIELD_ENV", "development").strip().lower()
    if env == "production":
        return True
    return _env_bool("VOXSHIELD_AUTH_ENABLED", default=False)


def get_api_key() -> str:
    """Get the expected API key for authentication.

    Fails closed: if authentication is enabled in production and no API key
    is configured, returns empty string which causes authentication to fail.
    """
    return os.environ.get("VOXSHIELD_API_KEY", "").strip()


def get_allowed_origins() -> list[str]:
    """Get CORS allowed origins.

    Defaults to local dev origins. Rejects wildcards in production.
    """
    raw = os.environ.get("VOXSHIELD_ALLOWED_ORIGINS")
    if raw:
        origins = [o.strip() for o in raw.split(",") if o.strip()]
        env = os.environ.get("VOXSHIELD_ENV", "development").strip().lower()
        if env == "production" and "*" in origins:
            # Disallow wildcard in production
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
    return int(os.environ.get("VOXSHIELD_MAX_UPLOAD_BYTES", 25 * 1024 * 1024))


def get_max_audio_duration_s() -> float:
    """Maximum permitted audio duration in seconds for analysis. Default: 120s."""
    return float(os.environ.get("VOXSHIELD_MAX_AUDIO_DURATION_S", 120.0))


def get_max_ws_frame_bytes() -> int:
    """Maximum size of a single WebSocket binary audio frame in bytes.

    Default: 640,000 bytes (10 seconds of 16kHz float32 audio = 160,000 samples * 4).
    """
    return int(os.environ.get("VOXSHIELD_MAX_WS_FRAME_BYTES", 640_000))


def get_max_ws_session_duration_s() -> float:
    """Maximum total duration of an open WebSocket streaming session.

    Default: 600 seconds (10 minutes).
    """
    return float(os.environ.get("VOXSHIELD_MAX_WS_SESSION_DURATION_S", 600.0))


def get_ws_idle_timeout_s() -> float:
    """Idle timeout for a WebSocket connection without incoming frames.

    Default: 30.0 seconds.
    """
    return float(os.environ.get("VOXSHIELD_WS_IDLE_TIMEOUT_S", 30.0))


def get_max_concurrent_inferences() -> int:
    """Maximum number of concurrent ML inference jobs allowed across threads/sessions.

    Prevents GPU memory exhaustion and threadpool starvation. Default: 4.
    """
    return int(os.environ.get("VOXSHIELD_MAX_CONCURRENT_INFERENCES", 4))