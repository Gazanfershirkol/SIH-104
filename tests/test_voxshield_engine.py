import sys
from pathlib import Path

# Add backend app services to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "backend" / "app" / "services"))
try:
    from voxshield_engine import VoxShieldEngine
except ImportError:
    from backend.app.services.voxshield_engine import VoxShieldEngine



def print_result(title, result):

    print()
    print("=" * 70)
    print(title)
    print("=" * 70)

    print(
        f"Risk score:       {result.risk_score:.2f}/100"
    )

    print(
        f"Risk level:       {result.risk_level}"
    )

    print(
        f"Speaker match:    {result.speaker_match:.4f}"
    )

    print(
        f"Speaker risk:     {result.speaker_risk:.2f}"
    )

    print(
        f"Spoof risk:       {result.spoof_risk:.2f}"
    )

    print(
        f"Context risk:     {result.context_risk:.2f}"
    )

    print(
        f"Action:           {result.recommended_action}"
    )

    print()

    print("Reasons:")

    for reason in result.reasons:
        print(f"  - {reason}")


def main():

    engine = VoxShieldEngine()

    # ========================================================
    # CASE 1 — GENUINE TRUSTED SPEAKER
    # ========================================================

    genuine = engine.analyze(
        0.54,
        0.9202,
        0.10,
    )

    print_result(
        "CASE 1 — GENUINE TRUSTED SPEAKER",
        genuine,
    )

    # ========================================================
    # CASE 2 — HUMAN IMPOSTOR
    # ========================================================

    human_impostor = engine.analyze(
        10.0,
        0.45,
        0.60,
    )

    print_result(
        "CASE 2 — HUMAN IMPOSTOR",
        human_impostor,
    )

    # ========================================================
    # CASE 3 — IDENTITY-PRESERVING AI CLONE
    # ========================================================

    ai_clone = engine.analyze(
        99.84,
        0.7582,
        0.80,
    )

    print_result(
        "CASE 3 — IDENTITY-PRESERVING AI CLONE",
        ai_clone,
    )


if __name__ == "__main__":
    main()