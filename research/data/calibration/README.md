# Veylix Calibration Dataset & Partitioning Governance (Phase 1B)

## Overview
This directory contains the canonical dataset manifest and integrity artifacts for the Veylix
audio anti-spoofing research pipeline.

- **Manifest File**: `manifest.csv` (20-column schema, Phase 1B)
- **Audit File**: `dataset_audit.json`
- **Checksums**: `checksums.sha256`

## Schema Change Notice (Phase 1 → Phase 1B)
Phase 1B replaces the single `codec` column with two columns:
- `original_codec`: The format/container of the source audio file on disk.
- `analysis_codec`: The normalized format used for RawGAT-ST inference (always `wav_pcm_16k`).

## Canonical Manifest Schema (20 Columns)
| Column Name | Type | Description |
| :--- | :--- | :--- |
| `sample_id` | string | Unique immutable record identifier. |
| `audio_path` | string | Canonical absolute filesystem path to the audio file. |
| `sha256` | string | Full 64-character lowercase SHA-256 of the audio payload. |
| `label` | string | Ground truth: `genuine` or `spoof`. |
| `speaker_id` | string | Source speaker identifier; `unannotated` if missing. |
| `speaker_group` | string | Demographic or corpus cohort identifier. |
| `language` | string | Normalized lowercase language name (e.g. `english`, `hindi`). |
| `generator` | string | Synthesis engine/vocoder (e.g. `melgan`, `diffwave`, `none`). |
| `attack_family` | string | Threat category (`neural_vocoder`, `genuine`, etc.). |
| `original_codec` | string | Source format on disk (e.g. `wav_ieee_float_24k`, `aac_m4a_16k`). |
| `analysis_codec` | string | Normalized format for inference (e.g. `wav_pcm_16k`). |
| `sample_rate` | int | Source audio sampling rate in Hz. |
| `channel_count` | int | Number of audio channels (1 = mono). |
| `source_dataset` | string | Originating corpus. |
| `split` | string | Partition: `TRAIN`, `DEV_CALIBRATION`, or `FINAL_TEST`. |
| `recording_condition` | string | Acoustic environment. |
| `rtc_condition` | string | RTC degradation profile (`none`, `opus_32k`, etc.). |
| `noise_condition` | string | Environmental noise annotation. |
| `notes` | string | Provenance and traceability flags. |

## Split Partition Roles
1. **`FINAL_TEST`** (2,050 samples): **LOCKED**. Identical to Phase 2B frozen benchmark pool.
   - 1,610 genuine / 440 spoof. Must NEVER be used for threshold selection.
2. **`DEV_CALIBRATION`** (2411 samples): Held-out candidate pool.
   - 0 SHA-256 collisions, 0 path collisions with FINAL_TEST.
   - Known limitations: speaker identity overlap, 24kHz LibriSeVoc requires resampling.
   - See `dataset_audit.json` for complete disjointness audit.
3. **`TRAIN`** (0 samples): No local retraining performed.

## Critical Codec Notes
- **LibriSeVoc spoof WAVs**: IEEE Float32 24 kHz (RIFF audio_format=3). NOT standard PCM.
  Requires soundfile/librosa for decoding. stdlib `wave` module cannot read these files.
- **LibriSeVoc GT WAVs**: PCM 24 kHz. Require 24→16 kHz resampling for RawGAT-ST inference.
- **Kathbath M4A**: AAC 16 kHz. Require AAC decode before inference.

## Language Normalization (Phase 1B)
All `language` field values are lowercase (e.g. `english`, `hindi`, `kannada`).
Phase 1 used mixed case; Phase 1B normalizes to lowercase throughout.

## Leakage Prevention Protocol
- SHA-256 Collision Count: 0
- Audio Path Collision Count: 0
- Excluded Transcoded Twins: 200 raw MP3 files whose WAV counterparts exist in FINAL_TEST.
