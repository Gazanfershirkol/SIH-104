# Veylix Research-Only RTC Channel-Stress Harness — Design Spec

Status: DESIGN DELIVERABLE (Step 4, Phase 1C). No audio is transformed or materialized in this
phase; this spec is the contract for later gated execution.

Goal: measure how the locked RawGAT-ST research detector behaves when channel turbulence is
applied to REAL Veylix audio, WITHOUT (a) modifying RawGAT-ST/rawgat_model.py, (b) touching the
frozen FINAL_TEST (2,050) pool, (c) adding a second production detector, or (d) claiming RTC
robustness yet.

## 1. Cohort rules (contamination safety first)
- Transformation INPUTS come ONLY from DEV_CALIBRATION rows that are path-excluded from
  FINAL_TEST (Kathbath_clean_* / Kathbath_noisy_* Indic rows + LibriSeVoc_gt subset + Realhuman
  rows that are NOT already in FINAL_TEST by sha256 collision).
- Every output sample must carry parent_sample_id for exact provenance.
- No new genuine or English synthetic audio is ingested (FINAL_TEST stays intact).

## 2. Transformation taxonomy (single-perturbation and paired)
Reference taxonomy: ASVspoof5 eval codec-condition set (AAC/Opus/MP3-class) + RTCFake dims.

| Transformation | Parameters (default grid) | Examples | Notes |
|---|---|---|---|
| codec_aac_m4a | bitrate (kbps) | 32, 64, 96, 128 | m4a / AAC-LC; mirrors FINAL_TEST native codec population |
| codec_opus | bitrate (kbps), complexity | 16, 24, 32, 48 | WebRTC default |
| codec_mp3 | bitrate (kbps) | 24, 48, 96 | legacy gateways |
| packet_loss | loss % (uniform, burst) | 2, 5, 10, 20 (burst 10%,50ms) | PLC off/on variants |
| jitter | delay ms (uniform/burst) | 30, 60, 120, 250 | playout + reorder |
| noise | SNR dB (additive, colored) | 20, 12, 6 | babble/white/pink |
| reverb | RT60 s, dry/wet | 0.3, 0.6, 1.0 | room impulse |
| agc | preamp gain dB, compression | +6, +12, 2:1 | AGC-like normalization |
| echo_lite | single-tap echo, delay ms | 40, 80 | AEC-stress shorthand |

## 3. Manifest contract (TSCV-style, mirrors ASVspoof5 TSV schema + Veylix provenance)
Columns: rtc_sample_id | parent_sample_id | parent_sha256 | label | language | split |
transformation | codec | bitrate | packet_loss | jitter | noise_snr | reverb_rt60 |
agc_gain | agc_ratio | echo_ms | seed | rawgat_score | rawgat_label_hint

- `transformation` = canonical token: e.g. `opus_gfp` (genuine fair-price?), single-token naming:
  `codec_opus_32kbps`, `packet_loss_10`, `jitter_60ms`, `noise_snr_12`, `reverb_0.6`,
  `agc_12db`, `echo_40ms`, or `none` (control).
- `seed` mandatory for reproducibility of noise/loss/jitter.
- Always score a `none` (control) copy of each parent to bound perturbation-induced drift.
- Record rawgat_score from RawGAT window fusion (same τ policy as Phase 2B baseline eval —
  research-config only; τ NOT re-tuned here).

## 4. Execution policy (gated, manual, no auto-download)
- Requires ffmpeg or sox present in research env for codec/transforms; if absent, defer.
- Runs as a new script under tests/research (e.g., run_rtc_stress.py) implementing this spec —
  NOT created in Phase 1C; executed only after sign-off.
- Output: `research/data/calibration/rtc_stress/{cohort}.csv` + per-perturbation score tables.
- Compare perturbed vs control per (language, transformation) → report AUC/EER shift and
  per-language tail (mirroring tamil-style edge cases already seen for real m4a).

## 5. Deliverables of the harness
1. `rtc_stress_cohort_manifest.csv` (provenance-complete).
2. `rtc_stress_analysis.md` (EER/AUC per transformation × language; outlier rows; FN hotspots
   vs FINAL_TEST baseline distributions).
3. Bounds for Phase 3B (production) — explicit "do not claim production robustness yet" marker.

## 6. Non-actions
- No modification to rawgat_model.py / adapter / RawGAT-ST weights.
- No new thresholds; τ remains research-config 6.1036 (locked config value from Phase 2B —
  reference only, not a production threshold).
- No RTC audio enters FINAL_TEST or DEV_CALIBRATION evaluation; RTC cohort is stored separately.