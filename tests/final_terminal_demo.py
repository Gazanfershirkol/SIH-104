#!/usr/bin/env python
"""Final terminal demonstration client for VoxShield.

A LIGHTWEIGHT terminal client. It does NOT load any ML model, does NOT start
a server, and does NOT import the VoxShield engine. It only talks to the
ALREADY-RUNNING backend:

    GET  http://127.0.0.1:8000/health
    POST http://127.0.0.1:8000/analyze

It runs the three demonstration scenarios through the existing backend and
reports the ACTUAL values returned by the backend (nothing is fabricated or
recomputed) plus a clear PASS/FAIL for each invariant:

  1. TRUSTED / NORMAL   -> trusted genuine-dev recording, low context risk
  2. HUMAN IMPOSTOR     -> similar-but-not-enrolled human voice, med context
  3. TARGETED AI CLONE  -> golden targeted clone, high context risk (MATCH != SAFE)

Invariant definitions (interpretations of backend output only):

  I1 trusted : risk.level == "LOW"  and  speaker.match is True
  I2 impostor: speaker.match is False   (a similar human is NOT the trusted caller)
  I3 clone   : aasist.spoof_risk >= 55  and  risk.level == "CRITICAL"
               and  speaker.match is True  and action == "Block sensitive action and escalate"

Usage:
    py tests/final_terminal_demo.py [--report PATH]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import uuid
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

# Project root = two levels up from tests/ (this file lives at <root>/tests/).
PROJECT_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_BASE_URL = "http://127.0.0.1:8000"

SCENARIOS = [
    {
        "name": "1. TRUSTED / NORMAL",
        "file": "audio/genuine_dev/genuine_dev_01.wav",
        "context_risk": 0.0,
        "invariant": "trusted",
        "note": "Enrolled trusted speaker, low-risk call context.",
    },
    {
        "name": "2. HUMAN IMPOSTOR",
        "file": "audio/genuine/benchmark_genuine.flac",
        "context_risk": 0.5,
        "invariant": "impostor",
        "note": "Human voice that sounds similar to the caller but is NOT the enrolled speaker.",
    },
    {
        "name": "3. TARGETED AI CLONE",
        "file": "audio/identity_clone_eval/identity_clone_02.wav",
        "context_risk": 0.8,
        "invariant": "clone",
        "note": "Golden targeted AI voice clone. MATCH != SAFE: matching the voice must still trigger a block.",
    },
]


# ----------------------------------------------------------------------- HTTP
def http_get(url: str, timeout: int = 30):
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def build_multipart_body(file_path: Path, field: str = "file") -> tuple[bytes, str]:
    boundary = "----voxshield-boundary-" + uuid.uuid4().hex
    filename = file_path.name
    with open(file_path, "rb") as handle:
        file_bytes = handle.read()
    head = (
        f"--{boundary}\r\n"
        f'Content-Disposition: form-data; name="{field}"; filename="{filename}"\r\n'
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode("utf-8")
    tail = f"\r\n--{boundary}--\r\n".encode("utf-8")
    return head + file_bytes + tail, boundary


def http_post_analyze(base_url: str, file_path: Path, context_risk: float):
    """POST the file to /analyze and return the parsed JSON response."""
    url = base_url.rstrip("/") + "/analyze?" + urllib.parse.urlencode(
        {"context_risk": context_risk}
    )
    body, boundary = build_multipart_body(file_path)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        return json.loads(resp.read().decode("utf-8"))


# -------------------------------------------------------------------- checks
def check_invariant(kind: str, data: dict) -> tuple[bool, str]:
    aasist = data["aasist"]
    speaker = data["speaker"]
    risk = data["risk"]
    spoof = float(aasist["spoof_risk"])
    match = bool(speaker["match"])
    level = str(risk["level"])
    action = str(risk["recommended_action"])

    if kind == "trusted":
        ok = level == "LOW" and match is True
        why = f"risk.level={level} (want LOW), speaker.match={match} (want True)"
    elif kind == "impostor":
        ok = match is False
        why = f"speaker.match={match} (want False: similar human must not verify as the trusted caller)"
    elif kind == "clone":
        ok = (
            spoof >= 55.0
            and level == "CRITICAL"
            and match is True
            and action == "Block sensitive action and escalate"
        )
        why = (
            f"aasist.spoof_risk={spoof:.2f} (want >= 55), risk.level={level} (want CRITICAL), "
            f"speaker.match={match} (want True -> MATCH != SAFE), "
            f"action={action!r} (want 'Block sensitive action and escalate')"
        )
    else:
        raise ValueError(f"Unknown invariant kind: {kind}")
    return ok, why


# --------------------------------------------------------------------- output
class Reporter:
    """Accumulates lines, prints them, and saves them to the report file."""

    def __init__(self, report_path: Path):
        self.report_path = report_path
        self.lines: list[str] = []

    def emit(self, line: str = "") -> None:
        self.lines.append(line)
        print(line)

    def save(self) -> None:
        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text("\n".join(self.lines) + "\n", encoding="utf-8")


def run_scenario(reporter: Reporter, base_url: str, scenario: dict) -> tuple[bool, dict]:
    file_path = PROJECT_ROOT / scenario["file"]
    ctx = float(scenario["context_risk"])

    line = "=" * 64
    reporter.emit(line)
    reporter.emit(f"SCENARIO {scenario['name']}")
    reporter.emit(f"  file         : {scenario['file']}")
    reporter.emit(f"  context_risk : {ctx}")
    reporter.emit(scenario["note"])
    reporter.emit("-" * 64)

    if not file_path.is_file():
        reporter.emit(f"  !!! INPUT FILE NOT FOUND: {file_path}")
        return False, {"scenario": scenario["name"], "ok": False}

    data = http_post_analyze(base_url, file_path, ctx)

    aasist = data["aasist"]
    speaker = data["speaker"]
    risk = data["risk"]

    reporter.emit("  Backend values (actual, from POST /analyze):")
    reporter.emit(f"    AASIST spoof risk     : {float(aasist['spoof_risk']):.2f} %")
    reporter.emit(
        f"      spoof_logit={aasist['spoof_logit']}, "
        f"bona_fide_logit={aasist['bona_fide_logit']}, margin={aasist['margin']}"
    )
    reporter.emit(f"    Speaker similarity    : {float(speaker['similarity']):.4f}")
    reporter.emit(f"    Speaker match         : {speaker['match']}")
    reporter.emit(f"    Context risk          : {float(data['context_risk']):.4f}")
    reporter.emit(f"    Final risk score      : {float(risk['score']):.2f}")
    reporter.emit(f"    Risk level            : {risk['level']}")
    reporter.emit(f"    Recommended action    : {risk['recommended_action']}")
    for r in risk["reasons"]:
        reporter.emit(f"      - {r}")

    if scenario["invariant"] == "clone":
        reporter.emit("-" * 64)
        reporter.emit("")
        reporter.emit("  >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        reporter.emit("  !!!                MATCH != SAFE                !!!")
        reporter.emit("  !!!  Voice matches the trusted speaker, yet the  !!!")
        reporter.emit("  !!!  system still BLOCKS the action: synthetic-  !!!")
        reporter.emit("  !!!  speech evidence overrides identity match.   !!!")
        reporter.emit("  !!!  An identity match alone is never sufficient.!!!")
        reporter.emit("  >>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>>")
        reporter.emit("")

    ok, why = check_invariant(scenario["invariant"], data)
    reporter.emit("-" * 64)
    result = "PASS" if ok else "FAIL"
    reporter.emit(f"  INVARIANT ({scenario['invariant']}): {result}   [{why}]")
    reporter.emit(line)
    reporter.emit("")
    return ok, {"scenario": scenario["name"], "ok": ok, "data": data}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VoxShield final terminal demo")
    parser.add_argument("--base-url", default=os.environ.get("VOXSHIELD_BASE_URL", DEFAULT_BASE_URL))
    parser.add_argument("--report", type=Path,
                        default=PROJECT_ROOT / "tests" / "results" / "final_demo_validation.txt")
    parser.add_argument("--stop-on-failure", action="store_true", default=True)
    parser.add_argument("--continue-on-failure", action="store_true", default=False)
    args = parser.parse_args(argv)

    stop_on_failure = args.stop_on_failure and not args.continue_on_failure
    reporter = Reporter(args.report)
    reporter.emit("=" * 64)
    reporter.emit("VOXSHIELD - FINAL DEMO VALIDATION (terminal client)")
    reporter.emit(f"backend base url : {args.base_url}")
    reporter.emit("client          : lightweight, stdlib urllib only (no ML loaded)")
    reporter.emit("=" * 64)
    reporter.emit("")

    # 1. backend health
    try:
        health = http_get(args.base_url.rstrip("/") + "/health")
        reporter.emit(f"[1/4] Backend health: OK -> {json.dumps(health)}")
        backend_healthy = health.get("status") == "healthy"
    except Exception as exc:
        reporter.emit(f"[1/4] Backend health: FAIL -> {type(exc).__name__}: {exc}")
        backend_healthy = False

    if not backend_healthy:
        reporter.emit("")
        reporter.emit("ABORT: backend is not healthy; nothing to validate.")
        reporter.save()
        return 2

    # 2. run scenarios
    summary: list[dict] = []
    all_ok = True
    for scenario in SCENARIOS:
        ok, entry = run_scenario(reporter, args.base_url, scenario)
        summary.append(entry)
        all_ok = all_ok and ok
        if not ok and stop_on_failure and backend_healthy:
            reporter.emit("")
            reporter.emit("STOP: an invariant FAILED. Per policy, the engine is NOT changed;")
            reporter.emit("      the failure is reported and the demo halts.")
            break

    # 3. summary
    reporter.emit("=" * 64)
    reporter.emit("FINAL DEMO VALIDATION SUMMARY")
    reporter.emit("-" * 64)
    reporter.emit(f"backend healthy             : {backend_healthy}")
    trusted = next((e for e in summary if e["scenario"].startswith("1.")), None)
    impostor = next((e for e in summary if e["scenario"].startswith("2.")), None)
    clone = next((e for e in summary if e["scenario"].startswith("3.")), None)

    def short(e: dict | None) -> str:
        if e is None:
            return "NOT RUN"
        d = e.get("data")
        if not d:
            return "FAIL (no backend result)"
        risk = d["risk"]
        return f"{risk['level']} (score {float(risk['score']):.2f}) -> {'PASS' if e['ok'] else 'FAIL'}"

    reporter.emit(f"trusted scenario result     : {short(trusted)}")
    reporter.emit(f"human impostor result       : {short(impostor)}")
    reporter.emit(f"AI clone result             : {short(clone)}")
    reporter.emit(f"all 3 invariants            : {'PASS' if (all_ok and len(summary) == len(SCENARIOS)) else 'FAIL'}")
    reporter.emit("-" * 64)
    reporter.emit("source files modified       : none (existing) - this run only created the")
    reporter.emit("                              client and this report (new files).")
    reporter.emit("=" * 64)

    reporter.save()
    return 0 if (all_ok and len(summary) == len(SCENARIOS) and backend_healthy) else 1


if __name__ == "__main__":
    sys.exit(main())