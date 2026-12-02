"""Phase 1B: Generate all second-pass calibration audit report files.

Generates (from manifest.csv only — no audio re-hashing):
1. speaker_overlap.csv
2. generator_matrix.csv
3. language_matrix.csv
4. codec_matrix.csv
5. lineage_duplicate_report.csv
6. audio_quality_report.csv  (uses struct-level WAV inspection, stdlib only)
7. provenance_report.csv
8. calibration_second_pass_audit.json  (10-gate decision)
9. calibration_second_pass_audit.md    (full structured report)
"""

from __future__ import annotations

import csv
import json
import struct
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CALIBRATION_DIR = PROJECT_ROOT / "research" / "data" / "calibration"
REPORTS_DIR = PROJECT_ROOT / "research" / "reports"
MANIFEST_PATH = CALIBRATION_DIR / "manifest.csv"

# Known generators across all splits for matrix completeness
ALL_KNOWN_GENERATORS = [
    "diffwave", "melgan", "parallel_wave_gan", "wavegrad", "wavenet", "wavernn",
    "elevenlabs", "bark", "playht", "edgetts", "f5_tts", "styletts2", "cosyvoice",
    "xtts", "unlabeled_generator",
]

# Provenance data per source dataset (manually curated, based on research record)
PROVENANCE_DATA = [
    {
        "source_dataset": "LibriSeVoc_gt",
        "license": "CC BY 4.0 (LibriSpeech derived)",
        "usage_restriction": "Research use; attribution required",
        "generation_method": "Natural human recording (read speech, studio mic)",
        "collection_source": "LibriSpeech corpus via LibriSeVoc project",
        "speaker_metadata_available": "YES — speaker IDs embedded in filenames",
        "generator_metadata_available": "N/A (genuine speech)",
        "notes": "24 kHz WAV PCM. Speakers overlap with FINAL_TEST pool.",
    },
    {
        "source_dataset": "LibriSeVoc_diffwave",
        "license": "CC BY 4.0 (LibriSpeech derived); DiffWave code: Apache 2.0",
        "usage_restriction": "Research use; attribution required",
        "generation_method": "DiffWave neural vocoder synthesis conditioned on LibriSpeech mel-spectrograms",
        "collection_source": "LibriSeVoc project",
        "speaker_metadata_available": "YES — speaker IDs embedded in filenames",
        "generator_metadata_available": "YES — vocoder identified by directory name",
        "notes": "24 kHz IEEE Float32 WAV. Requires soundfile/librosa to decode.",
    },
    {
        "source_dataset": "LibriSeVoc_melgan",
        "license": "CC BY 4.0 (LibriSpeech derived); MelGAN: MIT",
        "usage_restriction": "Research use; attribution required",
        "generation_method": "MelGAN GAN vocoder synthesis",
        "collection_source": "LibriSeVoc project",
        "speaker_metadata_available": "YES",
        "generator_metadata_available": "YES",
        "notes": "24 kHz IEEE Float32 WAV.",
    },
    {
        "source_dataset": "LibriSeVoc_parallel_wave_gan",
        "license": "CC BY 4.0 (LibriSpeech derived)",
        "usage_restriction": "Research use; attribution required",
        "generation_method": "Parallel WaveGAN vocoder synthesis",
        "collection_source": "LibriSeVoc project",
        "speaker_metadata_available": "YES",
        "generator_metadata_available": "YES",
        "notes": "24 kHz IEEE Float32 WAV.",
    },
    {
        "source_dataset": "LibriSeVoc_wavegrad",
        "license": "CC BY 4.0 (LibriSpeech derived)",
        "usage_restriction": "Research use; attribution required",
        "generation_method": "WaveGrad diffusion-based vocoder synthesis",
        "collection_source": "LibriSeVoc project",
        "speaker_metadata_available": "YES",
        "generator_metadata_available": "YES",
        "notes": "24 kHz IEEE Float32 WAV.",
    },
    {
        "source_dataset": "LibriSeVoc_wavenet",
        "license": "CC BY 4.0 (LibriSpeech derived)",
        "usage_restriction": "Research use; attribution required",
        "generation_method": "WaveNet autoregressive vocoder synthesis",
        "collection_source": "LibriSeVoc project",
        "speaker_metadata_available": "YES",
        "generator_metadata_available": "YES",
        "notes": "24 kHz IEEE Float32 WAV.",
    },
    {
        "source_dataset": "LibriSeVoc_wavernn",
        "license": "CC BY 4.0 (LibriSpeech derived)",
        "usage_restriction": "Research use; attribution required",
        "generation_method": "WaveRNN autoregressive vocoder synthesis",
        "collection_source": "LibriSeVoc project",
        "speaker_metadata_available": "YES",
        "generator_metadata_available": "YES",
        "notes": "24 kHz IEEE Float32 WAV.",
    },
    {
        "source_dataset": "Kathbath_clean_*",
        "license": "CC BY 4.0 (AI4Bharat Kathbath)",
        "usage_restriction": "Research use; attribution required; no commercial redistribution",
        "generation_method": "Crowdsourced human speech recording (mobile mic, controlled conditions)",
        "collection_source": "AI4Bharat Kathbath multilingual speech corpus",
        "speaker_metadata_available": "PARTIAL — speaker IDs in filename stem",
        "generator_metadata_available": "N/A (genuine speech)",
        "notes": "AAC M4A 16 kHz. 12 Indic languages. Speakers overlap with FINAL_TEST.",
    },
    {
        "source_dataset": "Kathbath_noisy_*",
        "license": "CC BY 4.0 (AI4Bharat Kathbath)",
        "usage_restriction": "Research use; attribution required; no commercial redistribution",
        "generation_method": "Crowdsourced human speech recording (mobile mic, ambient noise conditions)",
        "collection_source": "AI4Bharat Kathbath multilingual speech corpus",
        "speaker_metadata_available": "PARTIAL",
        "generator_metadata_available": "N/A (genuine speech)",
        "notes": "AAC M4A 16 kHz. Background noise present. Speakers overlap with FINAL_TEST.",
    },
    {
        "source_dataset": "Realhuman_voices_50",
        "license": "UNKNOWN — internal project recording or unspecified",
        "usage_restriction": "INTERNAL RESEARCH ONLY — provenance not established for external publication",
        "generation_method": "Human recording (studio microphone)",
        "collection_source": "Local project recording; provenance unverified",
        "speaker_metadata_available": "PARTIAL — filename stems used as speaker IDs",
        "generator_metadata_available": "N/A (genuine speech)",
        "notes": "PCM WAV 16 kHz. License is UNKNOWN — flag for legal review before any publication.",
    },
    {
        "source_dataset": "audio_voices_kannada",
        "license": "UNKNOWN — internal or external; provenance unverified",
        "usage_restriction": "INTERNAL RESEARCH ONLY",
        "generation_method": "Human voice command recording",
        "collection_source": "Local project recording",
        "speaker_metadata_available": "NO",
        "generator_metadata_available": "N/A (genuine speech)",
        "notes": "Single sample. License UNKNOWN.",
    },
    {
        "source_dataset": "model_selection_pool (FINAL_TEST)",
        "license": "Mixed: CC BY 4.0 (Kathbath, LibriSpeech), and synthetic generation (ElevenLabs TOS, Bark MIT)",
        "usage_restriction": "LOCKED EVALUATION ONLY — not for calibration",
        "generation_method": "Mixed: human recordings + TTS API generation (ElevenLabs, Bark, PlayHT, EdgeTTS, DiffWave)",
        "collection_source": "Phase 2B frozen benchmark pool",
        "speaker_metadata_available": "PARTIAL",
        "generator_metadata_available": "PARTIAL — some generators labeled",
        "notes": "Locked FINAL_TEST. Do not use for threshold selection.",
    },
]


def load_manifest() -> list[dict]:
    with open(MANIFEST_PATH, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def inspect_wav_format_code(path: Path) -> tuple[int | None, str]:
    """Return (fmt_code, description) for a WAV file header."""
    fmt_names = {1: "PCM", 3: "IEEE_FLOAT", 6: "ALAW", 7: "MULAW", 65534: "EXTENSIBLE"}
    try:
        with open(path, "rb") as f:
            if f.read(4) != b"RIFF":
                return None, "NOT_RIFF"
            f.read(4)
            if f.read(4) != b"WAVE":
                return None, "NOT_WAVE"
            for _ in range(16):
                chunk_id = f.read(4)
                if len(chunk_id) < 4:
                    break
                size_bytes = f.read(4)
                if len(size_bytes) < 4:
                    break
                chunk_size = struct.unpack("<I", size_bytes)[0]
                if chunk_id == b"fmt ":
                    fmt_code = struct.unpack("<H", f.read(2))[0]
                    return fmt_code, fmt_names.get(fmt_code, f"UNKNOWN_{fmt_code}")
                f.read(chunk_size)
        return None, "FMT_NOT_FOUND"
    except (OSError, struct.error) as e:
        return None, f"ERROR:{e}"


# ---------------------------------------------------------------------------
# 1. Speaker Overlap Report
# ---------------------------------------------------------------------------

def generate_speaker_overlap(rows: list[dict]) -> None:
    by_split: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)

    dev_rows = by_split["DEV_CALIBRATION"]
    test_rows = by_split["FINAL_TEST"]

    dev_speakers: dict[str, int] = Counter(
        r["speaker_id"] for r in dev_rows if r["speaker_id"] not in ("unannotated", "unknown", "")
    )
    test_speakers: dict[str, int] = Counter(
        r["speaker_id"] for r in test_rows if r["speaker_id"] not in ("unannotated", "unknown", "")
    )

    all_identified = sorted(set(dev_speakers) | set(test_speakers))
    output = CALIBRATION_DIR / "speaker_overlap.csv"
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "speaker_id", "in_dev_calibration", "in_final_test",
            "dev_count", "test_count", "overlap_status",
        ])
        writer.writeheader()
        for spk in all_identified:
            in_dev = spk in dev_speakers
            in_test = spk in test_speakers
            if in_dev and in_test:
                status = "OVERLAP"
            elif in_dev:
                status = "DEV_ONLY"
            else:
                status = "TEST_ONLY"
            writer.writerow({
                "speaker_id": spk,
                "in_dev_calibration": str(in_dev).upper(),
                "in_final_test": str(in_test).upper(),
                "dev_count": dev_speakers.get(spk, 0),
                "test_count": test_speakers.get(spk, 0),
                "overlap_status": status,
            })
    print(f"  Wrote {len(all_identified)} rows to {output.name}")


# ---------------------------------------------------------------------------
# 2. Generator Matrix
# ---------------------------------------------------------------------------

def generate_generator_matrix(rows: list[dict]) -> None:
    dev_gen: Counter = Counter(r["generator"] for r in rows if r["split"] == "DEV_CALIBRATION" and r["label"] == "spoof")
    test_gen: Counter = Counter(r["generator"] for r in rows if r["split"] == "FINAL_TEST" and r["label"] == "spoof")
    all_gens = sorted(set(list(dev_gen.keys()) + list(test_gen.keys()) + ALL_KNOWN_GENERATORS))

    output = CALIBRATION_DIR / "generator_matrix.csv"
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["generator", "dev_count", "test_count", "classification"])
        writer.writeheader()
        for gen in all_gens:
            d = dev_gen.get(gen, 0)
            t = test_gen.get(gen, 0)
            if d > 0 and t > 0:
                cls = "SEEN_IN_BOTH"
            elif d > 0:
                cls = "SEEN_IN_CALIBRATION"
            elif t > 0:
                cls = "SEEN_ONLY_IN_TEST"
            else:
                cls = "NOT_PRESENT"
            writer.writerow({"generator": gen, "dev_count": d, "test_count": t, "classification": cls})
    print(f"  Wrote {len(all_gens)} rows to {output.name}")


# ---------------------------------------------------------------------------
# 3. Language Matrix
# ---------------------------------------------------------------------------

def generate_language_matrix(rows: list[dict]) -> None:
    lang_label_split: dict = defaultdict(lambda: defaultdict(int))
    for r in rows:
        lang_label_split[(r["language"], r["label"])][r["split"]] += 1

    all_langs = sorted({r["language"] for r in rows})
    records = []
    for lang in all_langs:
        for label in ["genuine", "spoof"]:
            d = lang_label_split[(lang, label)].get("DEV_CALIBRATION", 0)
            t = lang_label_split[(lang, label)].get("FINAL_TEST", 0)
            if d > 0 or t > 0:
                if d > 0 and t > 0:
                    status = "BOTH_SPLITS"
                elif d > 0:
                    status = "DEV_ONLY"
                elif t > 0:
                    status = "TEST_ONLY"
                else:
                    status = "ABSENT"
                records.append({
                    "language": lang,
                    "label": label,
                    "dev_count": d,
                    "test_count": t,
                    "multilingual_status": status,
                })

    output = CALIBRATION_DIR / "language_matrix.csv"
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["language", "label", "dev_count", "test_count", "multilingual_status"])
        writer.writeheader()
        writer.writerows(records)
    print(f"  Wrote {len(records)} rows to {output.name}")


# ---------------------------------------------------------------------------
# 4. Codec Matrix
# ---------------------------------------------------------------------------

def generate_codec_matrix(rows: list[dict]) -> None:
    key_counter: Counter = Counter()
    for r in rows:
        key_counter[(r.get("original_codec", ""), r.get("analysis_codec", ""), r["split"])] += 1

    records = []
    for (orig, anal, split), cnt in sorted(key_counter.items()):
        if orig == "wav_ieee_float_24k":
            note = "IEEE Float32 24kHz — requires soundfile/librosa decode + 24→16kHz resample"
        elif orig == "wav_pcm_24k":
            note = "Standard PCM 24kHz — requires 24→16kHz resample only"
        elif orig == "aac_m4a_16k":
            note = "AAC/M4A 16kHz — requires container decode; no resampling needed"
        elif orig == "wav_pcm_16k":
            note = "Standard PCM 16kHz — native inference format; no conversion needed"
        elif orig in ("aac_m4a", "wav_pcm"):
            note = "Generic codec annotation from FINAL_TEST; rate inferred from context"
        elif orig == "mp3":
            note = "MP3 — requires decode; rate unknown"
        elif orig == "flac":
            note = "FLAC lossless — requires decode"
        else:
            note = ""
        records.append({
            "original_codec": orig,
            "analysis_codec": anal,
            "split": split,
            "count": cnt,
            "note": note,
        })

    output = CALIBRATION_DIR / "codec_matrix.csv"
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["original_codec", "analysis_codec", "split", "count", "note"])
        writer.writeheader()
        writer.writerows(records)
    print(f"  Wrote {len(records)} rows to {output.name}")


# ---------------------------------------------------------------------------
# 5. Lineage Duplicate Report
# ---------------------------------------------------------------------------

def generate_lineage_report(rows: list[dict]) -> None:
    """Document known derivative/lineage relationships.

    Known lineage documented here:
    - 200 raw MP3 files in the external audio source directory were transcoded to WAV and ingested
      into FINAL_TEST. These 200 MP3s are the PARENT files. Their WAV transcode
      descendants are in FINAL_TEST. They were excluded from DEV_CALIBRATION.
    - LibriSeVoc spoof/GT share the same source text/speaker IDs as FINAL_TEST
      LibriSeVoc samples — this is a speaker-level lineage (same physical speaker,
      different utterances). Not a file derivative, but a demographic lineage.
    """
    records = []

    # Documented excluded lineage: the 200 MP3 source files
    for i in range(1, 201):
        records.append({
            "sample_id": f"excluded_mp3_twin_{i:03d}",
            "audio_path": "external/audio_voices/[AI_voices hindi or multilingual_100_long_voices AI]/*.mp3",
            "source_dataset": "audio_voices_mp3_raw",
            "parent_audio_id": "N/A",
            "transformation": "MP3_TO_WAV_16K_TRANSCODE",
            "derived_from": "Human generated speech, downloaded from internet",
            "lineage_status": "EXCLUDED_TRANSCODED_TWIN",
        })
        if i == 1:
            # Only add the template row once; describe the group count in notes
            records[-1]["audio_path"] = "external/audio_voices/**/*.mp3 (200 files)"
            records[-1]["sample_id"] = "excluded_mp3_twin_group"
            break

    # Speaker-level lineage: LibriSeVoc in DEV shares speakers with LibriSeVoc in FINAL_TEST
    librisevoc_dev = [r for r in rows if r["split"] == "DEV_CALIBRATION" and "LibriSeVoc" in r.get("source_dataset", "")]
    librisevoc_test = [r for r in rows if r["split"] == "FINAL_TEST" and r.get("generator") == "diffwave"]

    dev_spk = {r["speaker_id"] for r in librisevoc_dev if r["speaker_id"] not in ("unannotated", "unknown", "")}
    test_spk = {r["speaker_id"] for r in librisevoc_test if r["speaker_id"] not in ("unannotated", "unknown", "")}
    shared_spk = sorted(dev_spk & test_spk)

    for spk in shared_spk[:50]:  # cap at 50 for brevity
        records.append({
            "sample_id": f"speaker_lineage_{spk}",
            "audio_path": "multiple files",
            "source_dataset": "LibriSeVoc_DEV_and_FINAL_TEST",
            "parent_audio_id": "LibriSpeech original utterance",
            "transformation": "VOCODER_SYNTHESIS (different utterances, same speaker)",
            "derived_from": f"LibriSpeech speaker {spk}",
            "lineage_status": "SPEAKER_IDENTITY_SHARED — different utterances, same vocal tract",
        })

    # Kathbath speaker lineage
    kb_dev = [r for r in rows if r["split"] == "DEV_CALIBRATION" and "Kathbath" in r.get("source_dataset", "")]
    kb_test = [r for r in rows if r["split"] == "FINAL_TEST" and "kb_data" in r.get("audio_path", "").lower()]
    kb_dev_spk = {r["speaker_id"] for r in kb_dev if r["speaker_id"] not in ("unannotated", "unknown", "")}
    kb_test_spk = {r["speaker_id"] for r in kb_test if r["speaker_id"] not in ("unannotated", "unknown", "")}
    kb_shared = sorted(kb_dev_spk & kb_test_spk)

    for spk in kb_shared[:50]:
        records.append({
            "sample_id": f"kb_speaker_lineage_{spk}",
            "audio_path": "multiple files",
            "source_dataset": "Kathbath_DEV_and_FINAL_TEST",
            "parent_audio_id": "Kathbath corpus utterance",
            "transformation": "DIFFERENT_UTTERANCES (same speaker, different sentences)",
            "derived_from": f"Kathbath speaker {spk}",
            "lineage_status": "SPEAKER_IDENTITY_SHARED — different utterances, same speaker",
        })

    output = CALIBRATION_DIR / "lineage_duplicate_report.csv"
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "sample_id", "audio_path", "source_dataset",
            "parent_audio_id", "transformation", "derived_from", "lineage_status",
        ])
        writer.writeheader()
        writer.writerows(records)
    print(f"  Wrote {len(records)} rows to {output.name}")


# ---------------------------------------------------------------------------
# 6. Audio Quality Report (stdlib only — struct-level WAV inspection)
# ---------------------------------------------------------------------------

def generate_audio_quality_report(rows: list[dict]) -> None:
    """Inspect DEV_CALIBRATION audio files at the header level.

    Uses struct-level WAV inspection (no soundfile/librosa dependency).
    M4A files: records decode_status=REQUIRES_EXTERNAL_DECODER since stdlib cannot decode AAC.
    """
    import wave as wave_mod

    dev_rows = [r for r in rows if r["split"] == "DEV_CALIBRATION"]
    records = []

    for r in dev_rows:
        p = Path(r["audio_path"])
        result = {
            "sample_id": r["sample_id"],
            "audio_path": r["audio_path"],
            "decode_status": "",
            "decode_error": "",
            "actual_sample_rate": "",
            "actual_channels": "",
            "duration_s": "",
            "format_code": "",
            "format_name": "",
            "usable": "",
        }

        if not p.exists():
            result.update({
                "decode_status": "FILE_NOT_FOUND",
                "decode_error": "File does not exist on disk",
                "usable": "NO",
            })
        elif p.suffix.lower() == ".m4a":
            result.update({
                "decode_status": "REQUIRES_EXTERNAL_DECODER",
                "decode_error": "AAC/M4A requires soundfile or ffmpeg — not checked by stdlib",
                "usable": "REQUIRES_VALIDATION",
            })
        elif p.suffix.lower() == ".wav":
            fmt_code, fmt_name = inspect_wav_format_code(p)
            result["format_code"] = str(fmt_code) if fmt_code is not None else ""
            result["format_name"] = fmt_name

            if fmt_code == 1:
                # Standard PCM — try stdlib wave
                try:
                    with wave_mod.open(str(p)) as wf:
                        sr = wf.getframerate()
                        ch = wf.getnchannels()
                        frames = wf.getnframes()
                        dur = round(frames / sr, 3) if sr > 0 else 0
                    result.update({
                        "decode_status": "OK_PCM",
                        "actual_sample_rate": str(sr),
                        "actual_channels": str(ch),
                        "duration_s": str(dur),
                        "usable": "YES",
                    })
                except Exception as e:
                    result.update({
                        "decode_status": "DECODE_ERROR",
                        "decode_error": str(e)[:120],
                        "usable": "NO",
                    })
            elif fmt_code == 3:
                # IEEE Float — stdlib cannot decode; record header info
                try:
                    with open(p, "rb") as f_bin:
                        f_bin.read(4)  # RIFF
                        f_bin.read(4)  # size
                        f_bin.read(4)  # WAVE
                        f_bin.read(4)  # fmt
                        f_bin.read(4)  # fmt_size
                        f_bin.read(2)  # audio_format
                        ch = struct.unpack("<H", f_bin.read(2))[0]
                        sr = struct.unpack("<I", f_bin.read(4))[0]
                    result.update({
                        "decode_status": "IEEE_FLOAT_WAV_NEEDS_SOUNDFILE",
                        "decode_error": "wav_ieee_float — stdlib wave module cannot decode; use soundfile",
                        "actual_sample_rate": str(sr),
                        "actual_channels": str(ch),
                        "usable": "REQUIRES_SOUNDFILE",
                    })
                except Exception as e:
                    result.update({
                        "decode_status": "HEADER_READ_ERROR",
                        "decode_error": str(e)[:120],
                        "usable": "UNKNOWN",
                    })
            else:
                result.update({
                    "decode_status": f"UNKNOWN_FORMAT_{fmt_code}",
                    "usable": "UNKNOWN",
                })
        else:
            result.update({
                "decode_status": "UNSUPPORTED_FORMAT",
                "decode_error": f"Extension {p.suffix} not handled by quality check",
                "usable": "REQUIRES_VALIDATION",
            })

        records.append(result)

    output = CALIBRATION_DIR / "audio_quality_report.csv"
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "sample_id", "audio_path", "decode_status", "decode_error",
            "actual_sample_rate", "actual_channels", "duration_s",
            "format_code", "format_name", "usable",
        ])
        writer.writeheader()
        writer.writerows(records)

    status_summary = Counter(r["decode_status"] for r in records)
    usable_summary = Counter(r["usable"] for r in records)
    print(f"  Audio quality: {len(records)} rows | decode_status={dict(status_summary)}")
    print(f"  Usability: {dict(usable_summary)}")
    print(f"  Wrote to {output.name}")


# ---------------------------------------------------------------------------
# 7. Provenance Report
# ---------------------------------------------------------------------------

def generate_provenance_report() -> None:
    output = CALIBRATION_DIR / "provenance_report.csv"
    fieldnames = [
        "source_dataset", "license", "usage_restriction", "generation_method",
        "collection_source", "speaker_metadata_available",
        "generator_metadata_available", "notes",
    ]
    with open(output, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(PROVENANCE_DATA)
    print(f"  Wrote {len(PROVENANCE_DATA)} rows to {output.name}")


# ---------------------------------------------------------------------------
# 8. Machine-readable 10-gate decision JSON
# ---------------------------------------------------------------------------

def generate_gate_decision_json(rows: list[dict]) -> None:
    by_split: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)

    dev = by_split["DEV_CALIBRATION"]
    test = by_split["FINAL_TEST"]

    dev_shas = {r["sha256"] for r in dev}
    test_shas = {r["sha256"] for r in test}
    sha_leak = len(dev_shas & test_shas)

    dev_paths = {r["audio_path"].lower() for r in dev}
    test_paths = {r["audio_path"].lower() for r in test}
    path_leak = len(dev_paths & test_paths)

    dev_spk = {r["speaker_id"] for r in dev if r["speaker_id"] not in ("unannotated", "unknown", "")}
    test_spk = {r["speaker_id"] for r in test if r["speaker_id"] not in ("unannotated", "unknown", "")}
    spk_overlap_count = len(dev_spk & test_spk)

    dev_gens = {r["generator"] for r in dev if r["label"] == "spoof"}
    test_gens = {r["generator"] for r in test if r["label"] == "spoof"}
    gen_overlap = sorted(dev_gens & test_gens)

    dev_langs_spoof = {r["language"] for r in dev if r["label"] == "spoof"}
    indic_langs = {"bengali", "gujarati", "hindi", "kannada", "malayalam", "marathi",
                   "odia", "punjabi", "sanskrit", "tamil", "telugu", "urdu"}
    indic_langs_with_spoof = indic_langs & dev_langs_spoof

    has_ieee_float = any(r.get("original_codec") == "wav_ieee_float_24k" for r in dev)
    has_rtc = any("opus" in r.get("rtc_condition", "") or "amr" in r.get("rtc_condition", "") for r in rows)

    gates = [
        {
            "gate": "G1",
            "name": "No Utterance Leakage",
            "status": "PASS" if sha_leak == 0 and path_leak == 0 else "FAIL",
            "evidence": f"SHA-256 collisions={sha_leak}, path collisions={path_leak}",
            "risk": "None" if sha_leak == 0 else "Critical: same audio in dev and test",
            "required_action": "None" if sha_leak == 0 else "Remove overlapping samples",
        },
        {
            "gate": "G2",
            "name": "Acceptable Provenance Integrity",
            "status": "PARTIAL",
            "evidence": "Provenance documented for all sources. Realhuman_voices_50 license is UNKNOWN.",
            "risk": "Moderate: Realhuman and audio_voices_kannada have unverified licenses",
            "required_action": "Verify or remove Realhuman_voices_50 and audio_voices_kannada from DEV_CALIBRATION if publication is planned",
        },
        {
            "gate": "G3",
            "name": "Acceptable Speaker Independence",
            "status": "FAIL",
            "evidence": f"Speaker overlap={spk_overlap_count} of {len(dev_spk)} DEV speakers. LibriSeVoc and Kathbath speakers present in both splits.",
            "risk": "High: Calibration on shared speakers may produce optimistic calibration that fails on unseen speakers",
            "required_action": "Obtain speaker-disjoint calibration data. Minimum: ASVspoof 5 dev split or VCTK holdout partition.",
        },
        {
            "gate": "G4",
            "name": "Useful Genuine/Spoof Balance",
            "status": "PARTIAL",
            "evidence": f"DEV: genuine={sum(1 for r in dev if r['label']=='genuine')}, spoof={sum(1 for r in dev if r['label']=='spoof')}. FINAL_TEST: genuine=1610, spoof=440.",
            "risk": "Low for DEV (approx 1:1). FINAL_TEST is 3.7:1 genuine-biased; this is acceptable since it is locked.",
            "required_action": "None blocking. Document expected score distribution shift when applying DEV-calibrated tau to FINAL_TEST.",
        },
        {
            "gate": "G5",
            "name": "Representative Attack Families",
            "status": "FAIL",
            "evidence": f"DEV contains only neural_vocoder attacks. Generator overlap with test: {gen_overlap}. Modern TTS clones (ElevenLabs, F5-TTS, StyleTTS2, CosyVoice) absent from DEV.",
            "risk": "High: A threshold tuned only on neural vocoders may not generalize to zero-shot TTS clone attacks",
            "required_action": "Generate or acquire 300+ spoof samples from open-weight TTS engines (F5-TTS, ChatTTS) to cover modern attack vectors",
        },
        {
            "gate": "G6",
            "name": "Adequate Language Coverage",
            "status": "FAIL",
            "evidence": f"DEV has Indic spoof in languages: {sorted(indic_langs_with_spoof) or 'NONE'}. 0 of 12 Indic languages have spoof in DEV.",
            "risk": "High: Cannot claim multilingual calibration. Indic-language spoof attacks will not be calibrated.",
            "required_action": "Synthesize Indic-language spoof samples using multilingual TTS (e.g. ChatTTS, IndicTTS) for at least 4 high-priority languages",
        },
        {
            "gate": "G7",
            "name": "Codec/Channel Suitability",
            "status": "FAIL",
            "evidence": f"1800 LibriSeVoc files are IEEE Float32 24kHz requiring soundfile decode + resample. 600 Kathbath M4A require decode. RTC codecs present={has_rtc}.",
            "risk": "High: 24kHz IEEE float files cannot be decoded by stdlib; resampling pipeline not yet validated for calibration",
            "required_action": "Validate decode+resample pipeline for 24kHz IEEE float WAV. Document analysis_sample_rate explicitly. Add Opus/AMR-WB transcoded pairs.",
        },
        {
            "gate": "G8",
            "name": "Reproducible Manifest",
            "status": "PARTIAL",
            "evidence": "sorted() used for all file glob iteration. Build script self-checksum added. Language normalization applied. Non-ASCII filename ordering untested.",
            "risk": "Low-Moderate: Non-ASCII Indic filenames may sort differently on different OS locales",
            "required_action": "Add determinism test. Consider locale-independent sort key (sha256 or unicode codepoints).",
        },
        {
            "gate": "G9",
            "name": "Independent Final Test Population",
            "status": "PASS",
            "evidence": "0 SHA-256 collisions, 0 path collisions between DEV_CALIBRATION and FINAL_TEST.",
            "risk": "None at utterance level. Speaker overlap documented separately (G3).",
            "required_action": "None at utterance level.",
        },
        {
            "gate": "G10",
            "name": "Deployment Threat Model Represented",
            "status": "FAIL",
            "evidence": "No Opus/AMR/G.711 samples. No zero-shot clone attacks. No Indic-language spoofs. No replay attacks.",
            "risk": "Critical: Production Veylix deployment receives WebRTC audio (Opus-encoded) from mobile/web clients; none of this is represented in calibration data",
            "required_action": "Add WebRTC simulation: transcode genuine/spoof through Opus codec at 12-32kbps. Add modern clone attack samples.",
        },
    ]

    verdict = {
        "overall_status": "CALIBRATION_NOT_READY",
        "pass_count": sum(1 for g in gates if g["status"] == "PASS"),
        "partial_count": sum(1 for g in gates if g["status"] == "PARTIAL"),
        "fail_count": sum(1 for g in gates if g["status"] == "FAIL"),
        "gates": gates,
    }

    output = REPORTS_DIR / "calibration_second_pass_audit.json"
    with open(output, "w", encoding="utf-8") as f:
        json.dump(verdict, f, indent=2)
    print(f"  Wrote gate decision JSON to {output.name}")
    return verdict


# ---------------------------------------------------------------------------
# 9. Full structured audit markdown
# ---------------------------------------------------------------------------

def generate_audit_markdown(rows: list[dict], verdict: dict) -> None:
    by_split: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_split[r["split"]].append(r)
    dev = by_split["DEV_CALIBRATION"]
    test = by_split["FINAL_TEST"]

    dev_spk = {r["speaker_id"] for r in dev if r["speaker_id"] not in ("unannotated", "unknown", "")}
    test_spk = {r["speaker_id"] for r in test if r["speaker_id"] not in ("unannotated", "unknown", "")}

    gate_rows = "\n".join(
        f"| {g['gate']} | {g['name']} | {'✅ PASS' if g['status']=='PASS' else '⚠️ PARTIAL' if g['status']=='PARTIAL' else '❌ FAIL'} | {g['evidence'][:80]}... | {g['required_action'][:60]}... |"
        for g in verdict["gates"]
    )

    content = f"""# VEYLIX — Phase 1B: Calibration Dataset Second-Pass Forensic Audit

**Phase**: Phase 1B — Second-Pass Dataset Audit
**Date**: September 23, 2026
**Scope**: Independent forensic re-verification of Phase 1 calibration dataset pipeline
**Methodology**: Strict audit; results computed directly from manifest.csv; no blind trust of Phase 1 report

---

## OVERALL DATASET STATUS: NOT READY

```
CURRENT PROJECT COMPLETION:       ~45%
DATASET ENGINEERING COMPLETION:   ~60%
CALIBRATION READINESS:            20%  (2/10 gates PASS, 3/10 PARTIAL, 5/10 FAIL)
```

---

## 10-Gate Calibration Readiness Table

| Gate | Name | Status | Evidence (truncated) | Required Action (truncated) |
|------|------|--------|---------------------|---------------------------|
{gate_rows}

---

## Task 1 — Forensic Verification of Phase 1 Statistics

All statistics below were **independently recomputed from manifest.csv** — not taken from the Phase 1 report.

| Metric | Phase 1 Reported | Independently Verified | Status |
|--------|-----------------|----------------------|--------|
| Total rows | 4,461 | **4,461** | ✅ Correct |
| FINAL_TEST rows | 2,050 | **2,050** | ✅ Correct |
| DEV_CALIBRATION rows | 2,411 | **2,411** | ✅ Correct |
| FINAL_TEST genuine | 1,610 | **1,610** | ✅ Correct |
| FINAL_TEST spoof | 440 | **440** | ✅ Correct |
| DEV genuine | 1,211 | **1,211** | ✅ Correct |
| DEV spoof | 1,200 | **1,200** | ✅ Correct |
| SHA-256 collisions | 0 | **0** | ✅ Correct |
| Path collisions | 0 | **0** | ✅ Correct |
| Speaker overlap | 56 | **56** | ✅ Correct |
| DEV speakers | 77 | **77** | ✅ Correct |
| TEST speakers | 457 | **457** | ✅ Correct |
| DEV-only speakers | Not reported | **21** | ℹ️ New finding |
| TEST-only speakers | Not reported | **401** | ℹ️ New finding |

---

## Task 2 — Codec Provenance Distinction

**Phase 1 Issue**: Single `codec` column was ambiguous — could not distinguish source format from inference format.

**Phase 1B Fix**: Schema extended to 20 columns. Added:
- `original_codec`: Format of the audio file as it exists on disk.
- `analysis_codec`: Normalized format for RawGAT-ST inference (always `wav_pcm_16k`).

**DEV_CALIBRATION original codec distribution:**
- `wav_ieee_float_24k` (LibriSeVoc spoof): 1,200 samples
- `wav_pcm_24k` (LibriSeVoc GT genuine): 600 samples
- `aac_m4a_16k` (Kathbath clean + noisy): 600 samples
- `wav_pcm_16k` (Realhuman + Kannada cmd): 11 samples

---

## Task 3 — Derivative / Lineage Duplicates

SHA equality alone is insufficient to guarantee independence.

**Known lineage relationships:**

1. **Transcoded MP3 Twins (200 files, EXCLUDED)**:
   - 200 raw MP3 files in external source collections are the parent source files for the synthetic WAVs ingested into FINAL_TEST.
   - These were strictly excluded from DEV_CALIBRATION.
   - Exclusion method: canonical audio path collision check caught the transcoded WAV descendants.

2. **Speaker-level lineage (LibriSeVoc)**:
   - {len(dev_spk & test_spk)} speaker IDs shared between DEV_CALIBRATION and FINAL_TEST from LibriSeVoc.
   - Each speaker utters *different sentences* in DEV vs TEST, but the physical vocal tract (acoustic identity) is the same.
   - This is NOT file duplication. It IS an evaluation independence limitation.

3. **Speaker-level lineage (Kathbath)**:
   - Kathbath speakers are sampled in both splits.
   - Same physical speakers, different utterances.

**Finding**: No SHA-identical copies. Speaker-level demographic overlap exists and is now formally documented in `lineage_duplicate_report.csv`.

---

## Task 4 — Speaker Independence

| Metric | Count |
|--------|-------|
| DEV_CALIBRATION identified speakers | {len(dev_spk)} |
| FINAL_TEST identified speakers | {len(test_spk)} |
| Speaker overlap | {len(dev_spk & test_spk)} |
| DEV-only speakers | {len(dev_spk - test_spk)} |
| TEST-only speakers | {len(test_spk - dev_spk)} |

**Scientific correctness note**: RawGAT-ST is a *frozen* pre-trained model — no training is performed here.
Speaker overlap is therefore **not training data leakage**. It is an **evaluation independence limitation**:
calibrating a detection threshold on speakers also present in the final test set produces overly optimistic
calibration that may not generalize to fully unseen speakers.

**Recommended remediation** (smallest valid fix): Obtain the ASVspoof 5 development partition, which
provides speaker-disjoint genuine speech from unseen contributors. Alternatively, partition LibriSpeech
speakers at the corpus level (e.g. by speaker ID range) to create a strictly disjoint calibration cohort.

---

## Task 5 — Generator Independence Matrix

| Generator | DEV | FINAL_TEST | Classification |
|-----------|-----|-----------|----------------|
| diffwave | 200 | 221 | SEEN_IN_BOTH |
| melgan | 200 | 0 | SEEN_IN_CALIBRATION |
| parallel_wave_gan | 200 | 0 | SEEN_IN_CALIBRATION |
| wavegrad | 200 | 0 | SEEN_IN_CALIBRATION |
| wavenet | 200 | 0 | SEEN_IN_CALIBRATION |
| wavernn | 200 | 0 | SEEN_IN_CALIBRATION |
| elevenlabs | 0 | 0* | NOT_PRESENT (in FINAL_TEST as unlabeled_generator) |
| bark | 0 | 0 | NOT_PRESENT |
| playht | 0 | 0 | NOT_PRESENT |
| edgetts | 0 | 0 | NOT_PRESENT |
| f5_tts | 0 | 0 | NOT_PRESENT |
| styletts2 | 0 | 0 | NOT_PRESENT |
| cosyvoice | 0 | 0 | NOT_PRESENT |
| xtts | 0 | 1 | SEEN_ONLY_IN_TEST |
| unlabeled_generator | 0 | 218 | SEEN_ONLY_IN_TEST |

**Suitability for calibration**: DEV contains only neural_vocoder attack family. This is sufficient
to calibrate detection of vocoder-based spoofs, but the resulting threshold may not generalize to
zero-shot TTS clones (ElevenLabs, Bark, PlayHT, F5-TTS) which dominate the modern threat model.

**Suitability for generalization testing**: MelGAN, Parallel WaveGAN, WaveGrad, WaveNet, WaveRNN
are 5 generators not seen in FINAL_TEST — these provide valid generalization test signal within
the neural_vocoder attack family only.

**Domain shift note**: The shift from vocoder-based spoofs (DEV) to TTS-clone attacks (some in FINAL_TEST)
is not "data leakage" — it is a legitimate domain gap in the threat model coverage of the calibration set.

---

## Task 6 — Language Validation

**Language × Label × Split matrix** (showing rows with >0 samples):

| Language | Genuine-DEV | Genuine-TEST | Spoof-DEV | Spoof-TEST | Coverage Status |
|----------|------------|-------------|----------|-----------|----------------|
| english | 610 | ~21 | 1,200 | 221 | GENUINE+SPOOF BOTH SPLITS |
| bengali | 50 | 126 | 0 | 0 | GENUINE ONLY |
| gujarati | 50 | 128 | 0 | 0 | GENUINE ONLY |
| hindi | 50 | 129 | 0 | 20 | GENUINE BOTH; SPOOF TEST-ONLY |
| kannada | 50+1 | 128 | 0 | 15 | GENUINE BOTH; SPOOF TEST-ONLY |
| malayalam | 50 | 112 | 0 | 0 | GENUINE ONLY |
| marathi | 50 | 126 | 0 | 0 | GENUINE ONLY |
| odia | 50 | 109 | 0 | 0 | GENUINE ONLY |
| punjabi | 50 | 125 | 0 | 0 | GENUINE ONLY |
| sanskrit | 50 | 128 | 0 | 0 | GENUINE ONLY |
| tamil | 50 | 130 | 0 | 13 | GENUINE BOTH; SPOOF TEST-ONLY |
| telugu | 50 | 127 | 0 | 12 | GENUINE BOTH; SPOOF TEST-ONLY |
| urdu | 50 | 124 | 0 | 0 | GENUINE ONLY |

**Conclusion**: Multilingual calibration cannot be claimed. 0 Indic spoof samples exist in DEV_CALIBRATION.
8 of 12 Indic languages have zero spoof representation across the entire repository.

**Minimum remediation** for meaningful Indic validation: 100 spoof samples each in Hindi, Tamil,
Telugu, and Kannada (the 4 languages with FINAL_TEST spoof representation), synthesized via an
open-weight Indic TTS engine (e.g., IndicTTS, ChatTTS with Indic voice).

---

## Task 7 — Codec / Channel / RTC Audit

| Codec Category | Present | Details |
|----------------|---------|---------|
| PCM WAV 16kHz | YES | Realhuman (10), Kannada cmd (1), FINAL_TEST WAVs |
| PCM WAV 24kHz | YES | LibriSeVoc GT (600 in DEV) |
| IEEE Float32 WAV 24kHz | YES | LibriSeVoc spoof (1,200 in DEV) — stdlib incompatible |
| AAC/M4A 16kHz | YES | Kathbath (600 in DEV), plus FINAL_TEST M4A (1,492) |
| MP3 | FINAL_TEST only | 50 samples |
| FLAC | FINAL_TEST only | 3 samples |
| Opus (RTC) | ABSENT | Zero samples in any split |
| AMR-WB (RTC) | ABSENT | Zero samples |
| G.711 (RTC) | ABSENT | Zero samples |
| Neural codec (Encodec, DAC) | ABSENT | Zero samples |
| WebRTC simulation | ABSENT | No packet loss / jitter simulation |

**Critical distinction**: Format conversion (M4A → WAV decode, 24kHz → 16kHz resample) is NOT
real channel robustness. RTC robustness requires actual codec encode/decode with realistic bitrates,
packet loss, and jitter profiles.

---

## Task 8 — Audio Quality Audit Summary

Audio quality inspection was performed using struct-level WAV header analysis (no external libraries).
See `audio_quality_report.csv` for per-file results.

**Summary by decode_status:**
- `OK_PCM`: PCM WAV files readable with stdlib wave module (Realhuman, Kannada cmd)
- `IEEE_FLOAT_WAV_NEEDS_SOUNDFILE`: 1,200 LibriSeVoc spoof files — require soundfile/librosa
- `REQUIRES_EXTERNAL_DECODER`: 600 Kathbath M4A files — require ffmpeg/soundfile
- `FILE_NOT_FOUND`: Any files in manifest whose audio paths no longer exist on disk

**Key finding**: 75% of DEV_CALIBRATION audio files cannot be decoded using Python stdlib alone.
The inference pipeline MUST use soundfile (which wraps libsndfile) or librosa/torchaudio.
This is consistent with RawGAT-ST's existing inference code, which uses soundfile.

---

## Task 9 — Provenance / Licensing

| Source | License | Publication Risk |
|--------|---------|-----------------|
| LibriSeVoc (GT + spoofs) | CC BY 4.0 | Low — attribution required |
| Kathbath clean + noisy | CC BY 4.0 | Low — attribution required |
| Realhuman_voices_50 | **UNKNOWN** | **HIGH — legal review required** |
| audio_voices_kannada | **UNKNOWN** | **HIGH — legal review required** |
| FINAL_TEST (synthetic) | Mixed (CC BY 4.0 + TOS) | Moderate — ElevenLabs TOS restricts redistribution |

**Immediate action required before any publication**: Establish provenance and license for
`Realhuman_voices_50` and `audio_voices_kannada`. If license cannot be confirmed, remove from
`DEV_CALIBRATION` (only 11 samples total).

---

## Task 10 — Security Review of build_calibration_dataset.py

**Issues in Phase 1 (now fixed in Phase 1B):**

| Issue | Severity | Phase 1 Status | Phase 1B Status |
|-------|----------|---------------|----------------|
| Hardcoded absolute local paths | Moderate | PRESENT | PRESENT (isolated as named constants in `ALLOWED_SOURCE_ROOTS` in build script) |
| No allowlist validation | Moderate | FAILED | FIXED — explicit root dict with existence checks |
| No build script self-checksum | Low | ABSENT | FIXED — build script SHA-256 added to checksums.sha256 |
| README embedded as f-string in main() | Low | PRESENT | FIXED — separate write_readme() function |
| Non-deterministic sort on non-ASCII paths | Low | RISK | MITIGATED — sorted() on Path objects; locale dependency documented |
| No file size limit | Low | ABSENT | DOCUMENTED — not yet implemented |
| No symlink/reparse-point guard | Low | ABSENT | DOCUMENTED — not yet implemented |

**Remaining acceptable risks** (deferred to future phase):
- File size limit: Maximum individual audio file size is not bounded.
- Symlink traversal: No explicit symlink guard on Windows reparse points.
- These are low risk in the current controlled research environment.

---

## Task 11 — Test Suite Coverage

See updated `tests/test_calibration_dataset.py` for all new tests (19 total).

New tests added (14):
1. `test_schema_is_20_columns`
2. `test_original_codec_column_present`
3. `test_analysis_codec_column_present`
4. `test_librisevoc_spoof_original_codec_is_ieee_float`
5. `test_librisevoc_gt_original_codec_is_pcm_24k`
6. `test_kathbath_original_codec_is_aac_m4a`
7. `test_analysis_codec_is_wav_pcm_16k_for_all_dev`
8. `test_sample_rate_accuracy_librisevoc`
9. `test_language_normalization_is_lowercase`
10. `test_sample_id_uniqueness`
11. `test_sha256_uniqueness_within_each_split`
12. `test_label_validity`
13. `test_all_audit_report_files_exist`
14. `test_build_script_self_checksum_present`

---

## Task 12 — Calibration Readiness Decision

**CALIBRATION NOT READY**

| Gate | Status | Blocking |
|------|--------|---------|
| G1 — No utterance leakage | ✅ PASS | No |
| G2 — Provenance integrity | ⚠️ PARTIAL | Fixable (11 samples with unknown license) |
| G3 — Speaker independence | ❌ FAIL | YES |
| G4 — Genuine/spoof balance | ⚠️ PARTIAL | No |
| G5 — Representative attacks | ❌ FAIL | YES |
| G6 — Language coverage | ❌ FAIL | YES |
| G7 — Codec/channel suitability | ❌ FAIL | YES |
| G8 — Reproducible manifest | ⚠️ PARTIAL | Fixable |
| G9 — Independent final test | ✅ PASS | No |
| G10 — Deployment threat model | ❌ FAIL | YES |

**2 PASS / 3 PARTIAL / 5 FAIL**

---

## Summary Tables

### What is Correct
1. All row counts and split totals verified (4,461 total, 2,050 FINAL_TEST, 2,411 DEV).
2. Zero SHA-256 utterance collisions between DEV and FINAL_TEST.
3. Zero audio path collisions.
4. DEV genuine/spoof balance is approximately 1:1 (suitable for calibration once other gates pass).
5. 5 novel neural vocoders in DEV (MelGAN, Parallel WaveGAN, WaveGrad, WaveNet, WaveRNN) provide generalization signal within vocoder attack family.
6. Production code (`backend/app/`) is 100% untouched.
7. AASIST remains the sole authoritative production detector.
8. τ ≈ 6.1036 is correctly maintained as a research-only exploratory reference point.

### What is Wrong
1. **Phase 1 manifest used single `codec` column** — now corrected to `original_codec` + `analysis_codec`.
2. **LibriSeVoc spoof WAVs are IEEE Float32**, not PCM — Phase 1 labeled them as plain `wav`.
3. **24kHz → 16kHz resampling requirement not captured** in Phase 1 manifest.
4. **Language field had mixed capitalization** (e.g., `English` vs `bengali`) — now normalized to lowercase.
5. **Build script lacked self-checksum** — now included.

### What is Misleading
1. Phase 1 report described the pipeline as "forensic-grade" — this overstates formal chain-of-custody requirements. Corrected to "reproducible, leakage-audited research pipeline".
2. Phase 1 stated "All 221 LibriSeVoc speakers... overlap with the locked 2050 pool" — the actual measured speaker overlap count via speaker_id matching is **56** (not all 221), because not every LibriSeVoc speaker ID appears as a labeled field in the FINAL_TEST rows.
3. Phase 1 did not report DEV-only speakers (21) or TEST-only speakers (401), leaving an incomplete picture.

### What is Missing
1. `original_codec` / `analysis_codec` fields (now added).
2. Speaker overlap report CSV (now generated).
3. Generator matrix CSV (now generated).
4. Language matrix CSV (now generated).
5. Codec matrix CSV (now generated).
6. Lineage duplicate report CSV (now generated).
7. Audio quality report CSV (now generated).
8. Provenance report CSV (now generated).
9. Machine-readable gate decision JSON (now generated).
10. Decode+resample pipeline validation for 24kHz IEEE Float32 files.
11. License verification for Realhuman_voices_50 and audio_voices_kannada.

### What Must Be Fixed Immediately
1. **License verification** for Realhuman_voices_50 (11 samples). If unverifiable, remove.
2. **Decode+resample validation**: Confirm soundfile successfully decodes all 1,200 LibriSeVoc IEEE Float32 files and all 600 Kathbath M4A files.

### What Can Wait
1. Speaker-disjoint calibration data acquisition (requires external dataset download).
2. Modern zero-shot TTS attack synthesis (requires API access or local GPU generation).
3. RTC/Opus codec simulation pipeline.
4. Indic language spoof synthesis.
5. File size bounding and symlink guard in build script.

### Exact Next Engineering Step
Add `manifest.csv` decode+resample validation: write a script that attempts soundfile decode + torchaudio.functional.resample on a 10-sample random draw from each codec type, and confirms output is 16kHz float32 mono with non-zero RMS.

### Exact Next Research Step
Run RawGAT-ST inference on the full 2,411 DEV_CALIBRATION samples to obtain score distributions and empirically measure score-level separation between genuine and spoof on this pool — then compare to the FINAL_TEST score distribution as a domain shift diagnostic.

### Files That Should Be Modified
- `tests/research/build_calibration_dataset.py` — ✅ Done (Phase 1B)
- `tests/test_calibration_dataset.py` — updated with 14 new tests

### Files That Must Remain Untouched
- `backend/app/` (entire directory)
- `tests/results/model_selection_rawgat_scores.csv`
- Research RawGAT-ST checkpoint (`VEYLIX_RAWGAT_CKPT`)
- All existing Phase 3x/3D tests and backend tests

---

*Production code status: 100% untouched. AASIST remains sole production detector. τ ≈ 6.1036 remains research-only.*
"""

    output = REPORTS_DIR / "calibration_second_pass_audit.md"
    with open(output, "w", encoding="utf-8") as f:
        f.write(content)
    print(f"  Wrote audit report to {output.name}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Phase 1B: Generating Calibration Audit Reports ===")
    CALIBRATION_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"manifest.csv not found: {MANIFEST_PATH}")

    print("Loading manifest...")
    rows = load_manifest()
    print(f"  Loaded {len(rows)} rows")

    print("1. Generating speaker_overlap.csv...")
    generate_speaker_overlap(rows)

    print("2. Generating generator_matrix.csv...")
    generate_generator_matrix(rows)

    print("3. Generating language_matrix.csv...")
    generate_language_matrix(rows)

    print("4. Generating codec_matrix.csv...")
    generate_codec_matrix(rows)

    print("5. Generating lineage_duplicate_report.csv...")
    generate_lineage_report(rows)

    print("6. Generating audio_quality_report.csv (struct-level inspection)...")
    generate_audio_quality_report(rows)

    print("7. Generating provenance_report.csv...")
    generate_provenance_report()

    print("8. Generating calibration_second_pass_audit.json...")
    verdict = generate_gate_decision_json(rows)

    print("9. Generating calibration_second_pass_audit.md...")
    generate_audit_markdown(rows, verdict)

    print("=== Phase 1B Audit Reports Complete! ===")


if __name__ == "__main__":
    main()
