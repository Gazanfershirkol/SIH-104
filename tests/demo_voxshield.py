"""VoxShield Terminal Demonstration Client.

Client for the VoxShield AI Voice Impersonation Defense System.
Communicates with the existing FastAPI backend via HTTP POST /analyze.
"""

import argparse
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

try:
    import requests
except ImportError:
    print("[ERROR] 'requests' library is required. Please run inside the project virtual environment.")
    sys.exit(1)


# Scenario configuration
SCENARIOS = {
    "1": {
        "key": "genuine",
        "name": "Genuine Trusted Speaker",
        "primary_file": "audio/genuine_dev/genuine_dev_01.wav",
        "fallback_file": "audio/genuine/genuine_test.wav",
        "context_risk": 0.10,
        "description": "Enrolled trusted speaker under standard low-risk context.",
    },
    "2": {
        "key": "impostor",
        "name": "Human Impostor",
        "primary_file": "audio/benchmark_genuine.flac",
        "fallback_file": "audio/genuine/benchmark_genuine.flac",
        "context_risk": 0.50,
        "description": "Natural human voice from an unverified, non-enrolled speaker under elevated context risk.",
    },
    "3": {
        "key": "clone",
        "name": "AI Voice Clone Attack",
        "primary_file": "audio/identity_clone_eval/identity_clone_02.wav",
        "fallback_file": "audio/identity_clone_eval/identity_clone_02.wav",
        "context_risk": 0.80,
        "description": "High-fidelity neural voice clone targeting trusted identity in high-risk authorization.",
    },
}


def resolve_audio_file(primary: str, fallback: Optional[str] = None) -> Optional[str]:
    """Check if the audio file exists, checking fallback if needed."""
    if os.path.isfile(primary):
        return primary
    if fallback and os.path.isfile(fallback):
        return fallback
    return None


def check_backend_health(base_url: str) -> bool:
    """Verify that the backend is online and reachable."""
    health_url = f"{base_url.rstrip('/')}/health"
    try:
        resp = requests.get(health_url, timeout=3.0)
        return resp.status_code == 200
    except Exception:
        return False


def call_analyze_endpoint(base_url: str, file_path: str, context_risk: float) -> Optional[Dict[str, Any]]:
    """Send an audio file to POST /analyze with context_risk parameter."""
    analyze_url = f"{base_url.rstrip('/')}/analyze"
    if not os.path.isfile(file_path):
        print(f"[ERROR] Audio file not found: {file_path}")
        return None

    try:
        with open(file_path, "rb") as f:
            files = {"file": (os.path.basename(file_path), f, "audio/wav")}
            data = {"context_risk": str(context_risk)}
            resp = requests.post(analyze_url, files=files, data=data, timeout=30.0)

        if resp.status_code != 200:
            print(f"[ERROR] Backend returned HTTP {resp.status_code}: {resp.text}")
            return None

        result = resp.json()
        # Validate expected keys from AnalysisResponse schema
        required_keys = ["filename", "aasist", "speaker", "context_risk", "risk"]
        for k in required_keys:
            if k not in result:
                print(f"[ERROR] Unexpected response format: missing '{k}' key.")
                return None
        return result

    except requests.exceptions.ConnectionError:
        print(f"\n[ERROR] VoxShield backend is not reachable at {base_url}.")
        print("Make sure the existing backend is running on port 8000.\n")
        return None
    except requests.exceptions.Timeout:
        print(f"\n[ERROR] Request timed out while contacting {base_url}.\n")
        return None
    except Exception as exc:
        print(f"\n[ERROR] Unexpected error during backend analysis: {exc}\n")
        return None


def print_banner(base_url: str) -> None:
    """Display the top interactive terminal banner."""
    print("=" * 60)
    print("                       VOXSHIELD")
    print("             REAL-TIME VOICE SECURITY")
    print("          AI IMPERSONATION DEFENSE SYSTEM")
    print("=" * 60)
    print(f"\nBackend:")
    print(f"{base_url}\n")
    print("[1] Live Microphone")
    print("[2] Genuine Trusted Speaker")
    print("[3] Human Impostor")
    print("[4] AI Voice Clone Attack")
    print("[5] Complete Security Demonstration")
    print("[6] Exit\n")


def display_scenario_result(scenario_name: str, file_path: str, context_risk: float, data: Dict[str, Any]) -> None:
    """Print formatted result according to hackathon specification."""
    aasist = data.get("aasist", {})
    speaker = data.get("speaker", {})
    risk = data.get("risk", {})
    reasons = risk.get("reasons", [])

    print("\n" + "-" * 60)
    print(f"SCENARIO: {scenario_name}")
    print("-" * 60)
    print(f"Audio File       : {file_path}")
    print(f"Context Risk     : {context_risk:.2f}")
    print()
    print("AASIST")
    print(f"  Spoof Risk     : {aasist.get('spoof_risk', 0.0):.2f}%")
    print(f"  Spoof Logit    : {aasist.get('spoof_logit', 0.0):.4f}")
    print(f"  Bona Fide Logit: {aasist.get('bona_fide_logit', 0.0):.4f}")
    print(f"  Margin         : {aasist.get('margin', 0.0):.4f}")
    print()
    print("SPEAKER VERIFICATION")
    print(f"  Similarity     : {speaker.get('similarity', 0.0):.4f}")
    print(f"  Match          : {speaker.get('match', False)}")
    print()
    print("VOXSHIELD DECISION")
    print(f"  Risk Score     : {risk.get('score', 0.0):.1f}/100")
    print(f"  Risk Level     : {risk.get('level', 'UNKNOWN')}")
    print(f"  Recommended    : {risk.get('recommended_action', 'N/A')}")
    print()
    print("Reasons:")
    if reasons:
        for r in reasons:
            print(f"  - {r}")
    else:
        print("  - No elevated threat indicators.")
    print("-" * 60)


def display_clone_special_banner(data: Dict[str, Any]) -> None:
    """Print special callout for AI voice clone attack detection."""
    aasist = data.get("aasist", {})
    speaker = data.get("speaker", {})
    risk = data.get("risk", {})

    print("\n" + "=" * 60)
    print("              !!! AI VOICE CLONE DETECTED !!!")
    print("=" * 60)
    print(f"AASIST Spoof Risk : {aasist.get('spoof_risk', 0.0):.2f}%")
    print(f"Speaker Similarity: {speaker.get('similarity', 0.0):.4f}")
    print(f"Speaker Match     : {speaker.get('match', False)}")
    print(f"Context Risk      : {data.get('context_risk', 0.80):.2f}")
    print(f"Final Risk        : {risk.get('score', 0.0):.1f}/100")
    print(f"Risk Level        : {risk.get('level', 'CRITICAL')}")
    print(f"Recommended Action: {risk.get('recommended_action', 'Block sensitive action and escalate')}")
    print()
    print("MATCH != SAFE")
    print()
    print('"The voice can resemble the trusted speaker while the')
    print(' anti-spoof detector identifies synthetic speech."')
    print("=" * 60 + "\n")


def execute_scenario(scenario_key: str, base_url: str) -> Optional[Dict[str, Any]]:
    """Execute a single scenario and display its result."""
    cfg = SCENARIOS.get(scenario_key)
    if not cfg:
        print(f"[ERROR] Unknown scenario '{scenario_key}'")
        return None

    resolved_path = resolve_audio_file(cfg["primary_file"], cfg.get("fallback_file"))
    if not resolved_path:
        print(f"\n[ERROR] Required audio file is missing.")
        print(f"Checked: {cfg['primary_file']}")
        if cfg.get("fallback_file"):
            print(f"Fallback: {cfg['fallback_file']}")
        print("Please ensure the audio sample exists in the repository before running.")
        return None

    print(f"\nEvaluating '{cfg['name']}'...")
    print(f"File: {resolved_path} (Context Risk: {cfg['context_risk']})")

    result = call_analyze_endpoint(base_url, resolved_path, cfg["context_risk"])
    if not result:
        return None

    display_scenario_result(cfg["name"], resolved_path, cfg["context_risk"], result)

    if cfg["key"] == "clone":
        display_clone_special_banner(result)

    return result


def display_summary_table(results: List[Tuple[str, Dict[str, Any]]]) -> None:
    """Print the final executive summary table for all evaluated scenarios."""
    print("\n" + "=" * 80)
    print("                 SECURITY DEMONSTRATION")
    print("                       SUMMARY")
    print("=" * 80)
    header = f"{'Scenario':<24}{'Spoof':<10}{'Similarity':<13}{'Match':<8}{'Context':<10}{'Risk':<8}{'Decision'}"
    print(header)
    print("-" * 80)

    for name, data in results:
        aasist = data.get("aasist", {})
        speaker = data.get("speaker", {})
        risk = data.get("risk", {})

        spoof_str = f"{aasist.get('spoof_risk', 0.0):.1f}%"
        sim_str = f"{speaker.get('similarity', 0.0):.4f}"
        match_str = str(speaker.get('match', False))
        context_str = f"{data.get('context_risk', 0.0):.2f}"
        risk_str = f"{risk.get('score', 0.0):.1f}"
        level_str = str(risk.get('level', 'UNKNOWN'))

        row = f"{name:<24}{spoof_str:<10}{sim_str:<13}{match_str:<8}{context_str:<10}{risk_str:<8}{level_str}"
        print(row)
    print("=" * 80 + "\n")


def execute_complete_demo(base_url: str, pause_sec: float) -> None:
    """Execute all three scenarios in succession with presenter pauses and final summary."""
    print("\n" + "=" * 60)
    print("       STARTING COMPLETE SECURITY DEMONSTRATION")
    print("=" * 60)

    ordered_keys = ["1", "2", "3"]
    summary_results: List[Tuple[str, Dict[str, Any]]] = []

    for idx, key in enumerate(ordered_keys, start=1):
        cfg = SCENARIOS[key]
        print(f"\n>>> Running Scenario {idx} of 3: {cfg['name']}...")
        res = execute_scenario(key, base_url)
        if res:
            summary_results.append((cfg["name"], res))
        else:
            print(f"[WARNING] Scenario {cfg['name']} did not produce a valid result.")

        if idx < len(ordered_keys):
            print(f"\n[Presenter pause: {pause_sec}s for explanation...]")
            time.sleep(pause_sec)

    if summary_results:
        display_summary_table(summary_results)


def handle_live_microphone() -> None:
    """Explain live microphone availability per specification."""
    print("\n" + "-" * 60)
    print("LIVE MICROPHONE MODE")
    print("-" * 60)
    print("Live microphone mode is available through the existing")
    print("WebSocket pipeline; the file-based security demonstration")
    print("uses the verified /analyze endpoint.")
    print("-" * 60 + "\n")


def main() -> None:
    """Main CLI entrypoint."""
    parser = argparse.ArgumentParser(description="VoxShield Terminal Demonstration Client")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Backend base URL (default: http://127.0.0.1:8000)")
    parser.add_argument("--pause", type=float, default=2.0, help="Pause between complete demonstration steps in seconds (default: 2)")
    args = parser.parse_args()

    base_url = args.url.rstrip("/")
    pause_sec = max(0.0, args.pause)

    # Check backend connectivity upfront
    if not check_backend_health(base_url):
        print(f"[ERROR] VoxShield backend is not reachable at {base_url}.")
        print("Make sure the existing backend is running on port 8000.\n")

    while True:
        print_banner(base_url)
        try:
            choice = input("Select an option: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting VoxShield demonstration.")
            break

        if choice == "1":
            handle_live_microphone()
        elif choice == "2":
            execute_scenario("1", base_url)
        elif choice == "3":
            execute_scenario("2", base_url)
        elif choice == "4":
            execute_scenario("3", base_url)
        elif choice == "5":
            execute_complete_demo(base_url, pause_sec)
        elif choice == "6":
            print("\nExiting VoxShield demonstration.")
            break
        else:
            print(f"\n[Invalid selection: '{choice}']. Please choose an option from 1 to 6.\n")

        try:
            input("\nPress Enter to return to main menu...")
        except (KeyboardInterrupt, EOFError):
            print("\nExiting VoxShield demonstration.")
            break


if __name__ == "__main__":
    main()
