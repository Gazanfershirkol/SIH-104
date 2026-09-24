# VEYLIX Phase 1C — Research-Coverage Gap Matrix

Status: RESEARCH DELIVERABLE (research-only; no production integration decisions here)
Associated locked evaluation set: FINAL_TEST (2,050) — see `research/data/calibration/manifest.csv`.
Inputs: `research/REPOSITORY_AUDIT.md` (verified during Phase 2C), Phase 1B calibration audit
(`research/reports/calibration_second_pass_audit.md`), Phase 2B evaluation evidence
(`tests/results/*`), Phase 1C web verification notes for ASVspoof5 / Indic-CodecFake / SafeEar /
In-the-Wild.

Classification legend:
- ALREADY IMPLEMENTED — a Veylix research component already consumes this resource or
  reproduces its core capability.
- PARTIALLY IMPLEMENTED — capability exists but a specific dimension (language, codec,
  attack family, protocol) is missing.
- REFERENCE ONLY — usable as taxonomy/metadata/knowledge source; no direct audio import.
- REJECTED — excluded for license/access/overlap/constraint reasons.
- NEXT VALIDATION SOURCE — candidate for a future gated, manual download (not auto-downloaded).

---

## Matrix

| # | Research resource | Relevant Veylix capability | Already implemented? | Evidence | Reusable component? | License / access | Gap addressed | Remaining gap | Recommended Veylix use |
|---|---|---|---|---|---|---|---|---|---|
| 1 | RawGAT-ST (SRAB-PIT complex-valued GAT) | Genuine-vs-spoof deep scoring on short windows | ALREADY IMPLEMENTED (research-only) | `tests/results/rawgat_*`: frozen 2050 eval EER 20.45%, AUC 0.8926, τ=6.1036; 1.01ms/56-128 frame, 440K params; GPU validation gate | Yes — `tests/research/rawgat_st_adapter.py` + rawgat_model.py (scipy runtime dep, boundary caveat) | MIT (verified Phase 2C) | Detector backend for live/synchronous scoring | Not production-integrated; no second-stage fusion; no calibration threshold | Keep research checkpoint; Phase 3A design review only; NO backend migration |
| 2 | AASIST (ASVspoof5 baseline) | Window-level GAT speech-pseudo-probability baseline | ALREADY IMPLEMENTED (baseline) | `tests/results/rawgat_*` baseline runs; Phase 2A candidate longlist | Yes — rawgat_model.py family; ASVspoof5 AASIST best.pth 1,275,639 B present in repo | MIT-style ASVspoof5 baseline | Reference ceiling for spoof score distributions | Not selected (no discriminative gain vs RawGAT window fusion) | Benchmark reference only |
| 3 | ASVspoof5 (track 1/2 dev+eval) | Cross-domain generalization probe; codec-condition taxonomy; TSCV metadata schema | PARTIALLY IMPLEMENTED | `research/data/external/asvspoof5_plan.md` (Phase 1C); Zenodo 14498691: dev 142,134 (140,950 track-1 + 1,184 enroll; 785 spk; A09–A16 zero-shot TTS/VC); train 182,357; eval 681,872 (A17–A32, SWB/STD/SBD, codec conditions) | No (protocol TSV ~20.7 MB usable; audio deferred) | ODC-By (Zenodo) | External English population with modern zero-shot attacks + codec conditions | English only — NOT a speaker/domain match for Indic FINAL_TEST; ~142 GB total | REFERENCE/metadata ONLY for now; suggest gated dev-TSV + small sampled audio probe in a later phase |
| 4 | SASV 2022 baselines | Detection vs single-attack VC (identity-clone) joint dimension | PARTIALLY IMPLEMENTED | SASV baselines 5.5–19% EER vs VC; RawGAT-ST repo includes auto_VPR; id_clone only 5 samples in FINAL_TEST | No (JSUT-source; no Indic) | SASV2022_Baseline: web 404/null license | Identity-clone attack concept | FINAL_TEST has only 5 identity-clone samples (under-cover) | REFERENCE ONLY; minor dimension |
| 5 | IndicSUPERB / Kathbath | 12-language Indic genuine speech (m4a-native) | ALREADY IMPLEMENTED | manifest: multilingual_real_600 + Kathbath_clean_* 12×25 + Kathbath_noisy_* 12×25; FINAL_TEST genuine 1,610 (12 Indic + 118 unlabeled); 1,492 m4a | Yes — `E:\kb_data_clean_m4a`, `E:\testunk_audio`, `research/data/calibration/*` | Apache-2.0 root LICENSE (README claims MIT — upstream inconsistency, errata Phase 2C) | Indic multilingual genuine coverage incl. real m4a codec | Real m4a genuinely skewed to specific languages (tamil/gujarati/punjabi edge cases); no Indic spoof | Core genuine corpus (locked). No more ingestion |
| 6 | Indic-CodecFake (ICF) | Indic genuine vs neural-audio-codec (NAC) spoof evidence per language | NOT IMPLEMENTED (planned) | ACL Findings 2026 (2026.findings-acl.2159); ICF built from IndicSUPERB real corpus; 8 NAC families / 14 configs (DAC, Encodec, SoundStream, SpeechTokenizer, FunCodec, AudioDec, SNAC, MIMI); seen (test-known) vs unseen (test-unknown) | No — raw ICF import rejected (source-overlap risk) | dataset access/license to verify; do NOT auto-download | Tests decoder robustness to codec-synthesized speech in Indic languages (matches G5/G6 defect pair) | ICF real-side derived from Kathbath — same source as Veylix genuine → needs disjointness proof | `research/data/external/indic_codecfake_plan.md`: generate OWN NAC spoofs from DEV_CALIBRATION Kathbath rows (path-excluded from FINAL_TEST); NO SATYAM |
| 7 | RTCFake / RTC-SDD | Real-time communication channel robustness (Opus, loss, jitter) | PARTIALLY IMPLEMENTED (taxonomy) | REPOSITORY_AUDIT.md RTCFake/TTA entry; channel-codec stress dims captured | XLS-R detection stack NOT reusable (excluded: no second detector) | dataset conditional/gated | Channel turbulence taxonomy (codec, packet loss, jitter, noise) | No Veylix RTC-perturbed audio exists yet | Phase 1C Step 4 RTC stress-harness plan (transform-only, research-only, no RawGAT change) |
| 8 | Codecfake (vision/audio 1M) | NAC-vocoder taxonomy | PARTIALLY IMPLEMENTED | REPOSITORY_AUDIT.md entry | No direct import | dataset specifics unverified at ingest | Broad codec-spoof taxonomy | Not Indic; not auto-downloadable on request | REFERENCE ONLY taxonomy |
| 9 | SpoofCeleb | Massive TTS/VC spoof diversity (23 TTS, 2.5M+) | NOT IMPLEMENTED | HF gated; no small legal sample path | No | gated / research approval | Long-tail modern TTS attack breadth | Not download-ready; not Indic; Veylix does no training | REJECTED for auto-download; REFERENCE ONLY threat taxonomy (Step 5) |
| 10 | Fake Speech Wild (In-the-Wild, Fraunhofer) | Real-world spontaneous deepfake generalization (codecs, speakers) | NOT IMPLEMENTED | HF mueller91/In-The-Wild: ~37.9 h, 58 speakers, ~31.8K clips (bona-fide ~19.9K / spoof ~11.8K); arXiv 2203.16263; RawGAT-ST-class reported ITW EER ≈39% (out-of-domain) | No (no auto-download; ~4 GB+; license/research-only drill-down) | research/non-commercial drill | Cross-domain, real-world spontaneous speech robustness dimension | Out-of-domain English; no Indic; no m4a-native | REFERENCE ONLY until a gated manual sample is approved; extract dims into threat matrix |
| 11 | SafeEar | Detection without lexical content (privacy-preserving) | NOT IMPLEMENTED | arXiv 2409.09272: codec-decoupled semantic vs acoustic tokens; detection uses acoustic only; EER to 2.02%; content-recovery WER >93.93% across 5 languages | Concept ONLY (no model import) | repo/github letterligo/safeear | Proves spoof detection can run acoustic-only → informs Veylix privacy architecture | Puts constraints on RawGAT (acoustic features) rather than changing it | Source for `research/reports/privacy_requirements.md` (Step 6): transient raw audio, metadata-only audit, no content on chain |
| 12 | RAT (Raw Audio Transformer) | Reference state-of-the-art EER on ASVspoof5 | PARTIALLY IMPLEMENTED (benchmark reference) | Phase 2C: Apache-2.0; GDrive checkpoint; ASVspoof5 EER 2.57%, minDCF 0.074 (p_spf=0.05) | No (too heavy for real-time Veylix window) | Apache-2.0 | Ceiling for task-level Spoofing Detection | Production/SIH needs real-time (≤ ~1 ms window) — RAT is full-utterance | REFERENCE ONLY ceiling; supports Phase 3A arguments |
| 13 | WaveSP-Net | Real-time-ish streaming spoof (mobile-grade) alternate | PARTIALLY IMPLEMENTED | Phase 2C: HF xxuan-speech/WaveSP-Net exists, license mit, WaveSP-Net.pt (~1.28 GB), gated manual | No | mit; manual download gate | Streaming-class spoof cue; near-real-time dtype | Not in repo; heavy ~1.28 GB download (deferred) | REFERENCE ONLY; revisit only if RawGAT streaming gap confirmed by Phase 3A |
| 14 | Fake-Mamba | Test stretch alternate architecture | NOT IMPLEMENTED | Phase 2C: license null, releases = [] leaky/404 | No | none verified | Alternate Mamba-family signal (academic curiosity) | No artifact usable | REJECTED (no clean artifact) |
| 15 | LibriSeVoc (in-pool attacks) | Vocoder-attack subspace (wavenet, wavegrad, melgan, parellel_wave_gan, wavernn, diffwave) | ALREADY IMPLEMENTED | manifest: LibriSeVoc_* 6×200 in FINAL_TEST spoof (1,200 total rows in pool); tts_diffwave weakest attack family (Phase 2B: 84/221 FalseNegative) | Yes — in `research/data/calibration` | dataset-derived English attack deck | Full vocoder-family coverage for English spoof subspace | No Indic spoof; only legacy vocoders (no modern TTS/VC/zero-shot) | Locked into FINAL_TEST; do not expand (G5/G6 root cause = lack of modern/Indic spoofs → see ICF + ASVspoof5) |

---

## Derived robustness dimensions (threat matrix, Step 5 / 7)

1. Modern zero-shot/few-shot TTS & VC clones (ASVspoof5 dev A09–A16, eval A17–A32) — NOT in FINAL_TEST.
2. Neural audio codec (NAC) resynthesis (ICF: DAC/Encodec/SpeechTokenizer/SoundStream/FunCodec/AudioDec/SNAC/MIMI) — NOT in FINAL_TEST.
3. English legacy vocoders (LibriSeVoc in-pool: wavenet/wavegrad/melgan/parallel_wave_gan/wavernn/diffwave) — Present; weak tail = tts_diffwave (Phase 2B FN 84/221).
4. Identity-clone few-shot VC baseline (SASV 2022 style) — Present but under-covered (n=5).
5. Real-world spontaneous speech with short clips and unknown codecs (In-the-Wild / FSW) — NOT in FINAL_TEST.
6. Channel-coder turbulence: lossy codecs (AAC/m4a, Opus, MP3), bitrate, packet loss, jitter, noise, reverb, AGC, echo (ASVspoof5 eval codec-condition matrix + RTCFake dims) — partially covered natively (1,492 m4a genuine/synthetic-equivalent) but NOT stress-tested.
7. Language/codec shift for low-resource Indic (12 languages vs English-centric training) — FINAL_TEST genuine covered; spoof side missing (G6).
8. Recording conditions: clean vs noisy Kathbath; m4a-native vs re-encoded PCM — covered natively; m4a edge languages overstated claim corrected in Phase 2C errata.

## Classification summary
- ALREADY IMPLEMENTED: RawGAT-ST, AASIST, IndicSUPERB/Kathbath, LibriSeVoc (in-pool), (implicit) Resemblyzer pending validation.
- PARTIALLY IMPLEMENTED: ASVspoof5, SASV 2022, RTCFake/RTC-SDD (taxonomy), Codecfake (taxonomy), RAT (benchmark), WaveSP-Net (reference).
- NOT IMPLEMENTED → NEXT VALIDATION SOURCE: Indic-CodecFake (own-NAC generation route).
- REJECTED: Fake-Mamba (no artifact). Referenced-not-imported: SpoofCeleb, In-the-Wild, SafeEar-model, RAT, WaveSP-Net (all REFERENCE ONLY).

## Decisions that keep FINAL_TEST (2,050) locked and uncontaminated
- No new genuine/synthetic English audio import; no source overlap with MLS (ASVspoof5) — FINAL_TEST genuine is 100% Indic.
- ICF/own-NAC spoof generation restricted to DEV_CALIBRATION rows excluded from FINAL_TEST by path collision.
- No ASVspoof5 audio auto-download; only protocol TSV + literature facts (this phase).