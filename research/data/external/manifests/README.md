# External Data Manifests

This directory stores formal manifest files adhering to the 22-column specification defined in `research/data/external/metadata/manifest_schema.json`.

## Population Manifest Files (Planned)
- `calibration_manifest.csv`: Curated, speaker-disjoint, generator-disjoint candidate calibration cohort.
- `external_validation_manifest.csv`: Independent domain-shift validation cohort (In-The-Wild, ASVspoof5 dev A09-A16, LRLspoof).
- `stress_test_manifest.csv`: Channel & RTC degradation cohort (RTCFake, packet loss, codec transcodes).

## Strict Governance
- `FINAL_TEST` manifests are permanently locked and located in `research/data/calibration/manifest.csv`.
- No sample from `FINAL_TEST` may ever be listed in `calibration_manifest.csv`.
- Any sample with unresolved provenance or speaker overlap must be marked `CONTAMINATION_STATUS=UNKNOWN`.
