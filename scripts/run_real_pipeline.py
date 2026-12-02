"""Manual/standalone runner for real pipeline analysis.

Moved from tests/test_real_pipeline.py to remove it from pytest discovery scope.
Importing this module has zero side-effects.
"""
import sys
from pathlib import Path

# Add project root and tests/ directory to sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
TESTS_DIR = PROJECT_ROOT / "tests"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
if str(TESTS_DIR) not in sys.path:
    sys.path.insert(0, str(TESTS_DIR))


def main():
    from live_analyzer import VeylixAnalyzer

    analyzer = VeylixAnalyzer()

    audio = PROJECT_ROOT / "audio" / "synthetic_xtts_test.wav"

    result = analyzer.analyze(
        audio_path=str(audio),
        context_risk=0.80,
    )
    print(f"\nAnalysis Result: {result}")
    return result


if __name__ == "__main__":
    main()
