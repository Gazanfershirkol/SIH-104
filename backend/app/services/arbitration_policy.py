"""
VOXSHIELD - Evidence Arbitration Policy (PURE LOGIC).

Phase 1 implementation of the evidence-arbitration decision policy.

This module is pure logic:
  * no torch / CUDA / subprocess / network / file IO / model loading
  * no audio access, no timestamps

It consumes three evidence levels (AASIST risk, Nes2Net-X margin, speaker
similarity) and produces the S1-S4 state plus a single decision:
CONTINUE | VERIFY | BLOCK_CAND | BLOCK  (plus DEGRADED reserved for a
future sidecar; not produced here).

Evidence bins and constants come from backend.app.config (prototype-only).
"""

from backend.app import config

# Evidence level labels.
_LOW = "LOW"
_MEDIUM = "MEDIUM"
_HIGH = "HIGH"
MATCH = "MATCH"
UNCERTAIN = "UNCERTAIN"
MISMATCH = "MISMATCH"

# Decision labels.
CONTINUE = "CONTINUE"
VERIFY = "VERIFY"
BLOCK_CAND = "BLOCK_CAND"
BLOCK = "BLOCK"

# State labels.
S1 = "S1"
S2 = "S2"
S3 = "S3"
S4 = "S4"

# Canary-safe labels. BLOCK / BLOCK_CAND are never emitted in canary mode;
# the *_SIMULATED labels mark the same decision without real blocking.
BLOCK_SIMULATED = "BLOCK_SIMULATED"
BLOCK_CAND_SIMULATED = "BLOCK_CAND_SIMULATED"
DEGRADED = "DEGRADED"

CANARY_SIMULATED = {
    BLOCK: BLOCK_SIMULATED,
    BLOCK_CAND: BLOCK_CAND_SIMULATED,
    VERIFY: VERIFY,
    CONTINUE: CONTINUE,
    DEGRADED: DEGRADED,
}


def canary_decision(decision: str) -> str:
    """
    Map a real arbitration decision to canary-safe output.

      BLOCK      -> BLOCK_SIMULATED
      BLOCK_CAND -> BLOCK_CAND_SIMULATED
      VERIFY     -> VERIFY
      CONTINUE   -> CONTINUE
      DEGRADED   -> DEGRADED
      (anything else passes through unchanged)

    Pure logic: never performs a real block. The raw decision remains
    available for comparison in the callers.
    """
    return CANARY_SIMULATED.get(decision, decision)


def aa_level(risk: float) -> str:
    """
    AASIST spoof-risk evidence level.
    HIGH: risk >= 70   MEDIUM: 50 <= risk < 70   LOW: risk < 50.
    Higher risk = more spoof suspicion.
    """
    if risk >= config.AA_HIGH_RISK:
        return _HIGH
    if risk >= config.AA_MEDIUM_RISK:
        return _MEDIUM
    return _LOW


def n2_level(margin: float) -> str:
    """
    Nes2Net-X margin evidence level.
    HIGH: margin <= -2   MEDIUM: -2 < margin <= 0   LOW: margin > 0.
    Lower margin = more spoof suspicion.
    """
    if margin <= config.N2_HIGH_MARGIN:
        return _HIGH
    if margin <= config.N2_MEDIUM_MARGIN:
        return _MEDIUM
    return _LOW


def speaker_level(similarity: float) -> str:
    """
    Speaker evidence level vs trusted centroid.
    MATCH: similarity >= 0.68   MISMATCH: similarity < 0.60   else UNCERTAIN.
    """
    if similarity >= config.SPEAKER_MATCH:
        return MATCH
    if similarity < config.SPEAKER_MISMATCH:
        return MISMATCH
    return UNCERTAIN


def state(aa_high: bool, n2_high: bool) -> str:
    """
    Two-model state from the raw HIGH flags (AASIST risk>=70, N2 margin<=-2).
      S1 = AA_LOW + N2_LOW
      S2 = AA_HIGH + N2_HIGH
      S3 = AA_HIGH + N2_LOW
      S4 = AA_LOW + N2_HIGH
    """
    if aa_high and n2_high:
        return S2
    if aa_high:
        return S3
    if n2_high:
        return S4
    return S1


def decide(aa: str, n2: str, spk: str) -> str:
    """
    Evidence-arbitration decision for a single evidence triple.

    Precedence (deterministic, monotone):
      1. AA_HIGH + N2_HIGH + speaker MISMATCH        -> BLOCK
      2. AA_HIGH + N2_HIGH + speaker MATCH/UNCERTAIN -> BLOCK_CAND (escalate;
         trusted match must NEVER auto-override strong spoof evidence)
      3. exactly one of {AA_HIGH, N2_HIGH}           -> VERIFY (disagreement)
      4. otherwise (no HIGH evidence):
           speaker MATCH   -> CONTINUE
           otherwise       -> VERIFY (mismatch/uncertain alone never proves
             attack, so it raises review, never a block)

    The eight required H/L cases fall out of this precedence:
      AA_H+ N2_H+ MISMATCH -> BLOCK;  AA_H+ N2_H+ MATCH/UNCERTAIN -> BLOCK_CAND
      AA_H+ N2_L           -> VERIFY; AA_L+ N2_H                 -> VERIFY
      AA_L+ N2_L+ MATCH    -> CONTINUE; AA_L+ N2_L+ MISMATCH/UNCERTAIN -> VERIFY
    MEDIUM evidence is handled by the same rules (MEDIUM is never HIGH).
    """
    if aa == _HIGH and n2 == _HIGH:
        if spk == MISMATCH:
            return BLOCK
        return BLOCK_CAND
    if (aa == _HIGH) != (n2 == _HIGH):
        return VERIFY
    if spk == MATCH:
        return CONTINUE
    return VERIFY


def apply_persistence(states, required: int = config.PERSISTENT_S2_WINDOWS):
    """
    Pure temporal helper on a sequence of decision strings.

    Rules (no smoothing beyond this):
      - BLOCK_CAND runs shorter than `required`        -> replaced with VERIFY
      - BLOCK_CAND runs of length >= `required`        -> kept BLOCK_CAND
      - BLOCK, VERIFY, CONTINUE                        -> unchanged
    `required` must be >= 1.
    """
    if required < 1:
        raise ValueError("required must be >= 1")

    out = list(states)
    n = len(out)
    i = 0
    while i < n:
        if out[i] == BLOCK_CAND:
            j = i
            while j < n and out[j] == BLOCK_CAND:
                j += 1
            if (j - i) < required:
                for k in range(i, j):
                    out[k] = VERIFY
            i = j
        else:
            i += 1
    return out