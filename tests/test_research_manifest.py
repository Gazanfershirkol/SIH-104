"""Unit tests for research.manifest — schema, null handling, leakage checks."""

import csv
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "research"))

from research.manifest import (
    _null, codec_of, build_rows, leakage_report, load_real_600, load_real_908,
    load_attack_677,
)

SCHEMA = {
    "manifest_id", "source", "source_dataset", "source_domain", "path", "label",
    "speaker_id", "language", "attack_type", "generator_type", "generator_family",
    "generator_id", "codec", "channel", "rtc_platform", "noise_type", "replay",
    "partial_spoof", "split", "sex", "duration_s", "sha256", "seen_unseen",
    "source_set", "dataset_condition", "provenance",
}
# on_disk is added by write_manifest, not by the loaders
SCHEMA_EXPORTED = SCHEMA | {"on_disk"}


class TestHelpers(unittest.TestCase):
    def test_null_normalisation(self):
        self.assertIsNone(_null("UNKNOWN"))
        self.assertIsNone(_null(""))
        self.assertIsNone(_null(None))
        self.assertIsNone(_null("N/A"))
        self.assertEqual(_null("hindi"), "hindi")
        self.assertEqual(_null(123), "123")

    def test_codec_of(self):
        self.assertEqual(codec_of(Path("a/b.wav")), "wav")
        self.assertEqual(codec_of(Path("a/b.MP3")), "mp3")
        self.assertEqual(codec_of(Path("noext")), None)


class TestManifestLoaders(unittest.TestCase):
    def test_real_600_schema_and_values(self):
        rows = load_real_600()
        self.assertGreater(len(rows), 0)
        for r in rows[:10]:
            self.assertEqual(set(r.keys()), SCHEMA)
            self.assertEqual(r["label"], "genuine")
            self.assertEqual(r["source_domain"], "real")
            self.assertIsNone(r["generator_family"])
            self.assertIn(r["codec"], ("m4a", "wav"))
            self.assertIn(r["noise_type"], ("clean", "noisy"))
            self.assertIn(r["language"],
                          ["bengali", "gujarati", "hindi", "kannada", "malayalam",
                           "marathi", "odia", "punjabi", "sanskrit", "tamil",
                           "telugu", "urdu"])
        # no attack metadata on genuine rows
        self.assertTrue(all(r["attack_type"] is None for r in rows))

    def test_real_908_language_present(self):
        rows = load_real_908()
        self.assertEqual(len(rows), 908)
        langs = {r["language"] for r in rows}
        self.assertIn("hindi", langs)
        self.assertTrue({r["noise_type"] for r in rows}.intersection(
            {"clean", "noisy"}))

    def test_attack_677_labels(self):
        rows = load_attack_677()
        self.assertEqual(len(rows), 677)
        labels = {r["label"] for r in rows}
        self.assertTrue(labels.issubset({"genuine", "spoof"}))
        spoof_rows = [r for r in rows if r["label"] == "spoof"]
        self.assertGreater(len(spoof_rows), 500)
        # diffwave / identity clone rows carry attack/generator metadata
        types = {r["attack_type"] for r in spoof_rows}
        self.assertIn("tts_diffwave", types)
        self.assertIn("identity_clone", types)

    def test_attack_677_expanded_schema(self):
        rows = load_attack_677()
        self.assertTrue(all(r["source_dataset"] == "nes2net_large_attack_677"
                            for r in rows))
        self.assertTrue(all(r["source_domain"] is None for r in rows
                            if r["label"] == "spoof"))
        self.assertTrue(all(r["source_domain"] == "real" for r in rows
                            if r["label"] == "genuine"))
        # generator_family only where the manifest records a generator
        diff = [r for r in rows if r["attack_type"] == "tts_diffwave"]
        self.assertTrue(all(r["generator_family"] == "diffwave" for r in diff))
        self.assertTrue(all(r["generator_id"] is None for r in rows))
        self.assertTrue(all(r["rtc_platform"] is None for r in rows))
        self.assertTrue(all(r["replay"] is None for r in rows))
        self.assertTrue(all(r["partial_spoof"] is None for r in rows))
        self.assertTrue(all(r["seen_unseen"] is None for r in rows))
        self.assertTrue(all(r["provenance"] == "nes2net_large_attack_manifest.csv"
                            for r in rows))
        self.assertTrue(all(set(r.keys()) == SCHEMA for r in rows))

    def test_build_rows_counts(self):
        rows = build_rows()
        self.assertEqual(len(rows), 600 + 908 + 677)


class TestLeakageReport(unittest.TestCase):
    def test_duplicate_hash_detection(self):
        rows = build_rows()
        leak = leakage_report(rows)
        self.assertEqual(leak["n_rows"], 600 + 908 + 677)
        # known: 16 files shared between 600 and 908 sets by hash
        self.assertGreaterEqual(leak["n_dup_sha_groups"], 16)
        self.assertLessEqual(leak["n_dup_sha_groups"], leak["n_rows"])
        # attack manifest has internal duplicates -> source dup groups present
        self.assertGreater(leak["source_dup_groups"].get("nes2net_large_attack_677", 0), 0)

    def test_speaker_overlap_field_present(self):
        rows = build_rows()
        leak = leakage_report(rows)
        self.assertIn("speaker_overlap_genuine_spoof", leak)
        self.assertGreaterEqual(leak["speaker_overlap_genuine_spoof"], 0)

    def test_empty_input(self):
        leak = leakage_report([])
        self.assertEqual(leak["n_rows"], 0)
        self.assertEqual(leak["n_unique_sha"], 0)
        self.assertEqual(leak["speaker_overlap_genuine_spoof"], 0)


class TestManifestWrite(unittest.TestCase):
    def test_write_roundtrip(self):
        from research.manifest import write_manifest
        rows = [{
            "manifest_id": "x1", "source": "t", "path": r"E:\Voice detection SIH\audio\genuine\a.wav",
            "label": "genuine", "speaker_id": None, "language": None,
            "attack_type": None, "generator_type": None, "codec": "wav",
            "channel": None, "noise_type": None, "split": None, "sex": None,
            "duration_s": "3.0", "sha256": "abc", "source_set": "x",
            "dataset_condition": None,
        }]
        with tempfile.TemporaryDirectory() as td:
            out = write_manifest(rows, Path(td) / "m.csv")
            self.assertTrue(out.exists())
            txt = out.read_text(encoding="utf-8")
            self.assertIn("on_disk", txt)
            self.assertIn("path,label,speaker_id", txt)
            # write-time columns == full exported schema
            with open(out, encoding="utf-8-sig") as fh:
                header = set(next(csv.reader(fh)))
            self.assertEqual(header, SCHEMA_EXPORTED)


if __name__ == "__main__":
    unittest.main()