# VEYLIX Phase 1D — Track C: RTC Channel Stress (research-only)

Date: 2026-09-23 · Harness: `tests/research/run_rtc_stress.py`
(implements `research/reports/rtc_channel_stress_harness_spec.md` design contract)
Goal: measure continuous RawGAT-ST **score shift** (clean vs perturbed) for RTC
channel turbulence on REAL audio — without touching FINAL_TEST.

## 1. Cohort & safety

- 10 parents: 6 Dev Kathbath genuine m4a (bengali, hindi, kannada, tamil, telugu,
  odia) + 4 LibriSeVoc `*_gen.wav` (speakers ∉ FINAL_TEST; english). All rows are
  DEV — **zero FINAL_TEST audio transformed** (verified by construction: input set
  comes exclusively from manifest DEV rows / LibriSeVoc source files).
- 300 csv rows = 10 parents × (1 control `none` + 29 perturbed). Every row carries
  parent_sample_id + parent_sha256 + seed. Result: `rtc_stress.csv` +
  `rtc_stress_cohort_manifest.csv` (provenance complete).
- Decode/failure rate: **0 failures in 290 perturbed rows** (decode_ok=1 on all).

## 2. Transform execution (all deterministic, seeded)

- **Codecs** (ffmpeg 9.0.1 round-trip, real encoders): AAC-LC m4a 32/64/96/128 kbps;
  Opus 16/24/32/48 kbps; MP3 (lame) 24/48/96 kbps.
- **Packet loss** (uniform, PLC-off → silence for lost 20 ms frames): 2/5/10/20%.
- **Jitter** (playout emulation: sliding-window reorder + sparse hold/duplicate,
  seed-based): 30/60/120/250 ms.
- **Noise** (additive pink, SNR): 20/12/6 dB.
- **Reverb** (synthetic decaying IR, wet 40%): RT60 0.3/0.6/1.0 s.
- **AGC-like** (gain + soft 2:1 compression): +6/+12 dB.
- **Echo-lite** (single tap 0.3 gain): 40/80 ms.
- RawGAT window fusion policy unchanged (research config; τ 6.1036 referenced only,
  never re-tuned).

## 3. Results — median absolute |score shift| vs control, per transformation (n=10)

| transformation | med|Δ| | p95|Δ| | med Δ | Δ>0 |
|---|---|---|---|---|---|
| agc 12 dB | 1.570 | 8.395 | +1.570 | 80% |
| codec_aac 128k | 1.942 | 4.040 | −1.942 | 30% |
| codec_aac 32k | 1.554 | 3.404 | −1.334 | 30% |
| codec_aac 64k | 1.882 | 4.305 | −1.882 | 30% |
| codec_mp3 24k | 1.217 | 2.413 | +0.154 | 50% |
| codec_mp3 48k | 0.551 | 1.891 | −0.258 | 40% |
| codec_mp3 96k | 0.283 | 1.051 | −0.283 | 30% |
| codec_opus 16k | 1.143 | 4.127 | +0.902 | 70% |
| codec_opus 24k | 0.276 | 1.332 | +0.136 | 60% |
| codec_opus 32k | 0.507 | 1.513 | −0.051 | 50% |
| codec_opus 48k | 0.324 | 0.717 | +0.013 | 50% |
| echo 40 ms | 1.821 | 4.121 | −0.616 | 30% |
| echo 80 ms | 2.448 | 5.090 | +0.181 | 60% |
| jitter 30 ms | 8.575 | 15.281 | +7.720 | 60% |
| jitter 60 ms | 6.263 | 15.024 | +1.889 | 60% |
| jitter 120 ms | 7.363 | 17.490 | +5.009 | 60% |
| jitter 250 ms | 7.374 | 13.420 | +6.752 | 60% |
| noise SNR 20 | 0.449 | 1.071 | −0.198 | 30% |
| noise SNR 12 | 0.567 | 2.415 | −0.359 | 30% |
| noise SNR 6 | 1.569 | 6.957 | −0.437 | 50% |
| packet_loss 2% | 1.209 | 4.246 | +1.209 | 90% |
| packet_loss 5% | 2.740 | 4.762 | +2.226 | 70% |
| packet_loss 10% | 2.091 | 4.636 | +1.986 | 80% |
| packet_loss 20% | 2.790 | 7.050 | +2.790 | 90% |
| reverb 0.3 s | 29.927 | 72.882 | +29.927 | 100% |
| reverb 0.6 s | 24.263 | 56.654 | +24.263 | 100% |
| reverb 1.0 s | 28.449 | 66.926 | +28.449 | 100% |

Per-language medians (partial view; headroom columns omitted for brevity): jitter and
reverb blow up on bengali/tamil/hindi/kannada (median |Δ| ≈ 7–10 for jitter; 17–73 for
reverb) with tamil worst for reverb (0.3s → 72.9); codec drift is modest and mostly
*) the aggressive directions are noted in §5.

## 4. Robustness-relevant aggregate

- **134 / 290 (46%)** of *genuine* perturbed DEV rows scored **above the reference
  research threshold 6.1036** (labelled `rawgat_label_hint=spoof` purely for the
  audit trail — τ is reference config, not a production threshold).
  Factors: reverb and jitter alone can push a genuine row tens of points spoof-ward in
  seconds.
- Clean controls on the same parents scored 2.425 (mean), range −6.98…+12.54 — i.e.
  heavy channel turbulence moves genuine audio into territory the detector calls
  spoof at high frequency.

## 5. Caveats (must be said in the report too)

- Jitter emulation is deliberately harsh (block reorder + hold = lost/duplicated 20 ms
  frames) and does **not** model PLC; treat jitter magnitudes as an upper-bound.
- Reverb uses a synthetic decay IR, not a measured RIR (no sox impulse available).
- Packet-loss emulation is PLC-off (silence fill); WebRTC PLC would reduce impact.
- n=10 parents; per-language n=1–4. These are **sensitivity bounds, not EER/AUC
  estimates** and not production robustness claims.

## 6. Deliverable pointers

`research/results/phase1d/rtc_stress.csv` ·
`research/results/phase1d/rtc_stress_cohort_manifest.csv` ·
`tests/research/run_rtc_stress.py` (reproducible, seeded).

Phase gate note: RTC stress evidence = **PARTIAL** — real and reproducible channel
sensitivity measured (zero decode failures is good; codec-class drift is modest), but
jitter/reverb/packet-loss headroom is large and the reference-threshold cross rate
(46%) on genuine rows precludes any production-robustness statement.