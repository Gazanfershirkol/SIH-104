# VEYLIX Phase 1D — Track A: ASVspoof5 Probe (research-only)

Date: 2026-09-23 · Run by: Phase 1D gated empirical validation (research env)
Scope: probe of ASVspoof5 dev/LA protocol against the locked RawGAT-ST research
adapter. No threshold is proposed. No production change.

## 1. Provenance & license (minimal approval respected)

- Source: Zenodo record **14498691**, release **LJSpeech+ASVspoof2025**, corpus v1.
- Bundle downloaded (this session, via curl; Zenodo API endpoint refused direct HTTPS
  from the shell with 403): `ASVspoof5_protocols.tar.gz` (20,669,392 B,
  **md5 865D0E894EA9F686F0F37E5AE3AE3616** — matches Zenodo metadata record),
  `LICENSE.txt` (19,940 B), `README.txt` (12,131 B).
- License (LICENSE.txt): **ODC-By 1.0 (Open Data Commons Attribution)** — attribution
  required, reuse permitted. Recorded for downstream use; not ingested into any
  production system.
- Audio: **no minimal approved audio sample was obtainable.** ASVspoof5 ships audio
  only as monolithic FLAC archives (`flac_D_aa.tar` … ≈ 6.6–6.8 GB each; the HF mirror
  `jungjee/asvspoof5`, 142 GB, mirrors the same tars). There is no per-file endpoint.
  Consistent with the "manual gated download" rule, **no 6.6–6.8 GB archive was pulled**
  and therefore **no ASVspoof5 audio was scored**. This is the single open gate on
  Track A.

## 2. Protocol statistics (parsed from the verified TSVs, not assumed)

Fixed-field TSV: space-delimited, no header, 10 columns
`SPEAKER_ID FLAC_FILE_NAME SPEAKER_GENDER CODEC CODEC_Q CODEC_SEED ATTACK_TAG
ATTACK_LABEL KEY TMP`.

Dev track-1 (`ASVspoof5.dev.track_1.tsv`, 6.39 MB):

| Quantity | Value |
|---|---|
| Rows | 140,950 |
| bonafide | 31,334 |
| spoof | 109,616 |
| Speakers | 785 (gender F 392 / M 393 at speaker level) |
| Attack labels A09–A16 | 13,702 each |
| Attack tags (family) | AC1 47,200 / AC2 36,312 / AC3 26,104 |
| Codec conditions in dev | none present ("-" for all rows) |

Codec conditions exist only in the eval sets (`ASVspoof5.codec.config.csv`,
`ASVspoof5.eval.track_*.tsv`), not in dev — confirming the spec note that eval is
codec-conditioned.

## 3. Probe selection (metadata-level, seed-stable)

File: `research/results/phase1d/asvspoof5_probe.csv` (36 planned rows).

- **20 genuine** (10 speakers × 2) and **16 spoof** (8 attacks × 2, speakers distinct
  per attack); 12 speakers total (e.g. D_0004, D_0059, D_0239, D_1447, D_1821,
  D_1830, D_2203, D_2601, D_2751, D_3145, D_3606, D_4627); all 8 attack families A09–A16
  covered. Seed 20260923.
- Column `audio_local = "no"` records that scoring was NOT executed; `block_reason`
  states the flac_D.tar gating (47,400 files per tar).

## 4. Findings & gate

- **CLOSED:** provenance + ODC-By license verified; protocol metadata parsed and
  certified (row/speaker/attack counts reproduced above).
- **OPEN (blocked):** ASVspoof5 audio scoring — no minimal audio endpoint exists;
  archive download exceeds the minimal-approval policy. Consequences: no external
  cross-corpus spoof-score calibration evidence from ASVspoof5 in this gate. The
  existing synthetic-eval + Identity-Clone corpora remain the only EXTERNAL spoof
  population scored in-house (Phase 2C context); no claim derived from ASVspoof5.
- Recommendation: if cross-corpus evidence is later required, a **manual, approved
  download** of `flac_D_aa.tar` (or a subset) is the decision, not an automated pull.