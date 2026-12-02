"""Research-only manifest builder + split/leakage validation.

Phase 1B: expanded normalized schema (spec-only; never inferred). It reads the
repo's existing evidence manifests and emits one normalized research manifest
with a stable schema, mapping only values that are already authoritative on disk
or in the source manifests. It NEVER invents metadata: missing values are
``null``.

Phase 1A normalized columns:
  path, label, speaker_id, language, attack_type, generator_type, codec,
  channel, noise_type, split, sex, duration_s, sha256, source_set,
  dataset_condition

Phase 1B expanded columns (added to satisfy TASK B spec):
  source_dataset   : canonical dataset id the row came from (factual).
  source_domain    : ``real`` for genuine rows; ``null`` for spoof (the spoof
                     generator domain is NEVER inferred from attack_type).
  generator_family : generator_type when the source manifest records it
                     (diffwave/xtts); otherwise null.
  generator_id     : null (no generator instance ids exist locally).
  rtc_platform     : null (no RTC metadata anywhere).
  replay           : null (no replay spoof class).
  partial_spoof    : null (no partial-spoof annotations).
  seen_unseen      : null (no training protocol locally to judge it against).
  provenance       : source manifest file name (chain of custody, factual).

Normalized columns (full width):
  manifest_id, source, source_dataset, source_domain, path, label, speaker_id,
  language, attack_type, generator_type, generator_family, generator_id, codec,
  channel, rtc_platform, noise_type, replay, partial_spoof, split, sex,
  duration_s, sha256, seen_unseen, source_set, dataset_condition, provenance,
  on_disk

``label`` is ``genuine`` or ``spoof`` (1 = spoof is used by metrics). For
genuine rows ``attack_type``/``generator_type``/``generator_family`` are null.
``on_disk`` is a live existence check of the absolute path (paths already exist
by construction; the flag is recomputed at build time for integrity).

Leakage validation (TASK 6): computes duplicate sha256 across the whole pool
and within each source, duplicate absolute paths, and speaker-id overlap
between the genuine and spoof sides where speaker metadata is known.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RESULTS = PROJECT_ROOT / "tests" / "results"
OUT_MANIFEST = RESULTS / "model_selection_aasist_manifest.csv"

MANIFESTS = {
    "multilingual_real_600": RESULTS / "multilingual_real_subset_manifest.csv",
    "nes2net_large_real_908": RESULTS / "nes2net_large_real_manifest.csv",
    "nes2net_large_attack_677": RESULTS / "nes2net_large_attack_manifest.csv",
}
# source file -> id column name
REAL600_ID = "recording_id"
REAL600_FILE = "relative_path"
REAL908_FILE = "file"
ATTACK_FILE = "file"

GENUINE_CLASSES = {
    "genuine", "genuine_dev", "genuine_eval", "genuine_mic", "baseline_genuine",
    "REAL", "real",
}
SPOOF_ATTACK_TYPES = {
    "identity_clone": "identity_clone",
    "diffwave": "tts_diffwave",
    "xtts": "vc_xtts",
    "synthetic": "synthetic",
    "spoof": "spoof",
    "spoof_dev": "spoof",
}
GENERATOR_TYPES = {"diffwave": "diffwave", "xtts": "xtts"}
# provenance = the manifest file the row was read from (chain of custody)
PROVENANCE = {
    "multilingual_real_600": "multilingual_real_subset_manifest.csv",
    "nes2net_large_real_908": "nes2net_large_real_manifest.csv",
    "nes2net_large_attack_677": "nes2net_large_attack_manifest.csv",
}
# unknown-valued literal used in the expansion (also normalised by _null)
_UNKNOWN = None


def _new_field_base(source_id, label):
    return {
        "source_dataset": source_id,           # factual dataset id
        "source_domain": "real" if label == "genuine" else None,  # never for spoof
        "generator_family": None,
        "generator_id": None,
        "rtc_platform": None,
        "replay": None,
        "partial_spoof": None,
        "seen_unseen": None,
        "provenance": PROVENANCE[source_id],
    }


def _null(v):
    if v is None:
        return None
    s = str(v).strip()
    if s in ("", "UNKNOWN", "null", "None", "na", "N/A"):
        return None
    return s


def codec_of(path: Path) -> str:
    ext = path.suffix.lower().lstrip(".")
    return ext if ext else None


def load_real_600() -> list[dict]:
    rows = []
    with open(MANIFESTS["multilingual_real_600"], encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            p = Path(r["source_path"])
            base = _new_field_base("multilingual_real_600", "genuine")
            rows.append({
                "manifest_id": r.get(REAL600_ID) or r.get("file"),
                "source": "multilingual_real_600",
                "path": str(p),
                "label": "genuine",
                "speaker_id": _null(r.get("speaker_id")),
                "language": _null(r.get("language")),
                "attack_type": None,
                "generator_type": None,
                "codec": codec_of(p),
                "channel": _null(r.get("original_channels")),
                "noise_type": str(r.get("dataset_condition", "")).lower()
                             if _null(r.get("dataset_condition")) else None,
                "split": _null(r.get("speaker_split")),
                "sex": _null(r.get("sex")),
                "duration_s": _null(r.get("duration")),
                "sha256": _null(r.get("sha256")),
                "source_set": "multilingual_real",
                "dataset_condition": _null(r.get("dataset_condition")),
                **base,
            })
    return rows


def load_real_908() -> list[dict]:
    rows = []
    with open(MANIFESTS["nes2net_large_real_908"], encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            p = Path(r["source_path"])
            base = _new_field_base("nes2net_large_real_908", "genuine")
            rows.append({
                "manifest_id": r.get(REAL908_FILE) or r.get("recording_id"),
                "source": "nes2net_large_real_908",
                "path": str(p),
                "label": "genuine",
                "speaker_id": _null(r.get("speaker_id")),
                "language": _null(r.get("language")),
                "attack_type": None,
                "generator_type": None,
                "codec": codec_of(p),
                "channel": None,  # not recorded in the 908-real manifest
                "noise_type": _null(r.get("condition")),
                "split": None,
                "sex": _null(r.get("sex")),
                "duration_s": _null(r.get("duration_s")),
                "sha256": _null(r.get("sha256")),
                "source_set": r.get("condition", ""),
                "dataset_condition": _null(r.get("condition")),
                **base,
            })
    return rows


def load_attack_677() -> list[dict]:
    rows = []
    with open(MANIFESTS["nes2net_large_attack_677"], encoding="utf-8-sig") as fh:
        for r in csv.DictReader(fh):
            p = Path(r["path"])
            cls = str(r.get("class", "")).strip()
            is_genuine = cls.lower() in GENUINE_CLASSES
            attack = None if is_genuine else SPOOF_ATTACK_TYPES.get(cls.lower())
            gen = None if is_genuine else GENERATOR_TYPES.get(cls.lower())
            base = _new_field_base("nes2net_large_attack_677",
                                   "genuine" if is_genuine else "spoof")
            base["generator_family"] = gen  # only when the manifest records it
            rows.append({
                "manifest_id": r.get(ATTACK_FILE) or Path(p).name,
                "source": "nes2net_large_attack_677",
                "path": str(p),
                "label": "genuine" if is_genuine else "spoof",
                "speaker_id": _null(r.get("speaker_id")),
                "language": _null(r.get("language")),
                "attack_type": attack,
                "generator_type": gen,
                "codec": codec_of(p),
                "channel": None,
                "noise_type": None,
                "split": None,
                "sex": None,
                "duration_s": _null(r.get("duration_s")),
                "sha256": _null(r.get("sha256")),
                "source_set": r.get("source_set", ""),
                "dataset_condition": None,
                **base,
            })
    return rows


def build_rows() -> list[dict]:
    return load_real_600() + load_real_908() + load_attack_677()


def _abs_norm(p):
    return str(Path(p).resolve()).replace("\\", "/")


def leakage_report(rows: list[dict]) -> dict:
    """Duplicate hashes/paths and genuine<->spoof speaker overlap (report only)."""
    by_sha = defaultdict(list)
    by_path = defaultdict(list)
    # source-specific dup counts
    source_sha = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["sha256"]:
            by_sha[r["sha256"]].append(r)
            source_sha[r["source"]][r["sha256"]].append(r)
        by_path[_abs_norm(r["path"])].append(r)

    dup_sha = {k: v for k, v in by_sha.items() if len(v) > 1}
    dup_path = {k: v for k, v in by_path.items() if len(v) > 1}
    source_dup = {
        src: {k: v for k, v in hashes.items() if len(v) > 1}
        for src, hashes in source_sha.items()
    }

    # genuine vs spoof speaker overlap (only where speaker_id is a real id)
    gen_spk = set()
    spoof_spk = set()
    for r in rows:
        sid = r["speaker_id"]
        if sid is None or str(sid).lower() in ("unknown", "null", ""):
            continue
        if r["label"] == "genuine":
            gen_spk.add(str(sid))
        else:
            spoof_spk.add(str(sid))
    spk_overlap = gen_spk & spoof_spk

    return {
        "n_rows": len(rows),
        "n_unique_sha": len(by_sha),
        "n_dup_sha_groups": len(dup_sha),
        "n_dup_sha_samples": sum(len(v) for v in dup_sha.values()),
        "n_unique_paths": len(by_path),
        "n_dup_path_groups": len(dup_path),
        "n_dup_path_samples": sum(len(v) for v in dup_path.values()),
        "source_dup_groups": {s: len(d) for s, d in source_dup.items()},
        "genuine_speakers_with_meta": len(gen_spk),
        "spoof_speakers_with_meta": len(spoof_spk),
        "speaker_overlap_genuine_spoof": len(spk_overlap),
        "speaker_overlap_samples": sorted(spk_overlap)[:50],
        "dup_sha_examples": {k: [r["path"] for r in v][:3] for k, v in
                             list(dup_sha.items())[:5]},
    }


def write_manifest(rows, out=None) -> Path:
    out = out or OUT_MANIFEST
    out = Path(out)
    cols = ["manifest_id", "source", "source_dataset", "source_domain", "path",
            "label", "speaker_id", "language", "attack_type", "generator_type",
            "generator_family", "generator_id", "codec", "channel", "rtc_platform",
            "noise_type", "replay", "partial_spoof", "split", "sex",
            "duration_s", "sha256", "seen_unseen", "source_set",
            "dataset_condition", "provenance", "on_disk"]
    for r in rows:
        r["on_disk"] = 1 if Path(r["path"]).exists() else 0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return out