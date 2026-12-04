"""
Backward-compatibility forwarding shim for VoxShieldEngine -> VeylixRiskEngine.

All production fusion logic resides canonically in `veylix_risk_engine.py`.
This module preserves legacy import paths (`voxshield_engine.VoxShieldEngine`,
`voxshield_engine.VoxShieldResult`) per AGENTS.md architectural parity rules.
"""

try:
    from .veylix_risk_engine import (
        VeylixRiskEngine,
        VeylixRiskResult,
        VoxShieldEngine,
        VoxShieldResult,
    )
except ImportError:
    from veylix_risk_engine import (  # type: ignore[import-not-found,no-redef]
        VeylixRiskEngine,
        VeylixRiskResult,
        VoxShieldEngine,
        VoxShieldResult,
    )

__all__ = [
    "VeylixRiskEngine",
    "VeylixRiskResult",
    "VoxShieldEngine",
    "VoxShieldResult",
]
