# VEYLIX Phase 1D — Gated Validation Gate (GO / NO-GO)

Date: 2026-09-23 · Status: PHASE 1D COMPLETE (as scoped) · Verdict per gap below.

Scope discipline honoured: research-only; no production change; no backend/app change;
no threshold selected; no RawGAT deployment; no training; no blockchain; no Android;
no UI. FINAL_TEST (2,050, locked) was never transformed or re-scored by these probes.

## Gap-by-gap assessment

### TRACK A — ASVspoof5 probe → **PARTIAL (metadata CLOSED / audio OPEN)**
- CLOSED: provenance (Zenodo record 14498691), bundle md5 verified, license = **ODC-By**
  confirmed; dev protocol parsed and certified (140,950 rows; 31,334 genu / 109,616 spf;
  785 speakers; attacks A09–A16 × 13,702; AC1/2/3 = 47,200/36,312/26,104; no dev codec
  conditions). Seed-stable 36-row probe manifest written
  (`asvspoof5_probe.csv`, `audio_local="no"`).
- OPEN: ASVspoof5 **audio scoring impossible** without 6.6–6.8 GB tar downloads (no
  per-file endpoint; HF mirror is the same monolithic archives). Requires a manual,
  approved download decision. No cross-corpus spoof score calibration evidence from
  ASVspoof5 is therefore claimed at this gate.
- GO-for-partial: proceed to production discussion with ASVspoof5 **metadata** only.

### TRACK B — Indic NAC probe → **PARTIAL (calibration evidence DELIVERED; Indic speaker-generalization OPEN)**
- **Population hardness (verified, deliverable):** no local Indic audio is speaker-
  disjoint from FINAL_TEST — verified on kb test_known (457/458 speakers present),
  testunk noisy (all ⊆ FINAL), manifold DEV kathbath (54 speakers, all in FINAL).
  Additionally, **56 of 77 DEV speakers also occur in FINAL_TEST** (speaker-level
  DEV/test independence does not hold in this corpus; file-level does, overlap=0).
- Evidence delivered with honest labels:
  - CALIBRATION-type (Dev Kathbath, speakers shared, paths clean): Encodec replay
    pushes genuine scores spoof-ward — median Δ +3.24 (1.5 kbps), +1.55 (6), +0.97
    (12); 75–86% of pairs positive; worst at lowest bitrate; reproducible across
    bengali/kannada/odia/tamil/telugu (hindi negative-drifting exception).
  - GENERALIZATION-type **non-Indic** (LibriSeVoc speakers ∉ FINAL_TEST): same
    spoof-ward direction (+2.34/+1.73/+0.93), i.e. the artifact effect generalizes
    across never-seen speakers, but **not** demonstrated for Indic speakers.
  - NAC families: only Encodec ran; DAC/SNAC (torch 2.14 incompat), SpeechTokenizer
    (HF gated 401), FunCodec (build) — each documented with its blocker.
- OPEN: **Indic speaker-set generalization vs NAC is not supportable in this
  environment** — no threshold, no robustness claim for any artifact class.

### TRACK C — RTC channel stress → **PARTIAL (real measurable evidence; production robustness NOT established)**
- 300 rows, 10 parents (DEV only, 0 FINAL_TEST touched), **0 decode failures**.
- Channel classes (median |rawgat Δ|): codec AAC/Opus/MP3 ≤ ~1.9 (Opus 48k ≈ 0.32,
  MP3 96k ≈ 0.28 → modest); AGC ~1.4–1.6; echo ~1.8–2.4; packet loss 1.2–2.8;
  noise (SNR6) ~1.6; **jitter ≥ 6.3; reverb ≥ 24 (up to 73 for tamil)**.
- **46% (134/290) of genuine perturbed DEV rows cross the research reference τ=6.1036**
  (τ reference config only). This is direct counter-evidence to any RTC-robustness claim.
- Bounds: n=10, per-language n≤4, PLC-off and synthetic IR caveats stated. No EER/AUC
  reconstructed; no production threshold.

## Overall Phase 1D verdict

| Gap | Verdict |
|---|---|
| ASVspoof5 provenance/license/protocol | CLOSED |
| ASVspoof5 audio scoring | OPEN (download approval needed) |
| Indic NAC calibration sensitivity (Encodec) | CLOSED (evidence delivered) |
| Indic speaker-set NAC generalization | OPEN (population unavailable; non-Indic English generalizes instead) |
| RTC channel score stability | PARTIAL — measurable; jitter/reverb headroom + 46% genuine cross rate blocks production claims |

**GATE = PARTIAL.** Phase 1D deliverables are evidence-complete for what CAN be
measured in this environment; the two OPEN items are structural (ASVspoof5 archive
size; corpus speaker-sharing) and require an external data/approval decision, not more
in-house scoring. Phase 3B (production) must be preceded by: (i) a manual ASVspoof5
subset download approval, (ii) acquisition or approval of a speaker-verified Indic
subset, (iii) engineering RTC hardening (jitter concealment, reverb control) before any
threshold on RTC channel audio.

## Artifacts
- `asvspoof5_probe.csv`, `asvspoof5_probe.md`
- `indic_nac_probe.csv`, `indic_nac_probe.md`, `nac_audio/` (scored wavs, research-only)
- `rtc_stress.csv`, `rtc_stress_cohort_manifest.csv`, `rtc_stress.md`
- `tests/research/run_rtc_stress.py` (seeded, reproducible; the only code created)

Verification: harness runs logged above (results regenerable in ~75 s for RTC,
~15 min for NAC probe). Git status/diff shown below as evidence of the no-production-
change discipline.