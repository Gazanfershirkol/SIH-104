# VoxShield Baseline Checkpoint

Baseline commit: 1a17375
Baseline tag: voxshield-baseline-2026-09-11
Development branch: judge-mode-hardening

Verified:
- Backend /health = healthy
- Genuine WAV path works
- Known AI clone path works
- Native M4A production path works
- Production/offline AASIST consistency passed
- SPAI second-signal POC rejected and not integrated

Known limitation:
- High false-positive spoof scores on genuine multilingual/live speech
- Crowded/multi-speaker handling is not yet a validated capability

Rule:
Do not modify main.
Do not change AASIST weights.
Do not integrate SPAI.
Do not fake judge results.
