# VEYLIX Phase 1D — Track B: Indic NAC Probe (research-only)

Date: 2026-09-23 · Run by: Phase 1D gated validation (research env)
Question: how does Encodec-family neural-audio-codec (NAC) reconstruction move
RawGAT-ST spoof scores on genuine Indic speech — measured as *score separation*,
never as a threshold decision.

## 1. Population block result (deliverable in itself)

Demand: Indic population **speaker-disjoint** from FINAL_TEST, not merely path-
disjoint. Triple verification against the locked manifest (split=FINAL_TEST,
2,050 rows, 458 speakers):

| Pool probed | Result |
|---|---|
| `kb_data_clean_m4a\<lang>\test_known\audio` (all 12 langs) | 457/458 FINAL_TEST speakers found on disk; 0 speakers outside FINAL_TEST |
| `testunk_audio\kb_data_noisy_m4a\<lang>\test\audio` (11,730 m4a) | every extracted speaker token ∈ FINAL_TEST set; 0 disjoint |
| manifest DEV kathbath rows (600) | 54 distinct speakers, **all present in FINAL_TEST**; 0 disjoint-speaker DEV rows |

Additional corpus-design finding: **56 of 77 DEV speakers also occur in FINAL_TEST**
(711, 253, …). Dev/Final file-level (path) overlap is 0, but speaker-level
independence between DEV and FINAL_TEST **does not hold** in this corpus.

Same-corpus partitions share the Kathbath speaker base by construction, so **no
locally available Indic audio is speaker-disjoint from FINAL_TEST.** Accordingly:

- An **Indic speaker-set GENERALIZATION claim is not supportable** in this environment → gate OPEN for that specific claim.
- Evidence that IS delivered (with honest independence labelling):
  - **A. dev_kathbath_pathdisjoint** — genuine Dev rows (path-excluded, real m4a),
    speakers shared with FINAL_TEST → **CALIBRATION-type** evidence.
  - **B. english_librisevoc_speakerdisjoint** — LibriSeVoc real wavs, source
    speakers verified ∉ FINAL_TEST speaker set → only available **speaker-set
    GENERALIZATION-type** evidence, explicitly **non-Indic** (English).

## 2. NAC family executability log

| Family | Status | Evidence / blocker |
|---|---|---|
| Encodec-24k (facebook/encodec_24khz), bw 1.5 / 6.0 / 12.0 kbps | **RAN** | encode→decode round-trip; scored |
| DAC-44k (descript-audio-codec 1.0.0) | BLOCKED | torch 2.14: TorchScript interpreter / `conv1d` ("invalid combination of arguments") at 44.1/88.2/176.4k, 2D & 3D |
| SNAC-24k (hubertsiuzdak/snac_24khz) | BLOCKED | torch 2.14: `RuntimeError: size of tensor a (48) must match size of tensor b (49152)` (encoder channels vs time) |
| SpeechTokenizer (facebook/speechtokenizer_hubert_avg) | BLOCKED | Hugging Face repo **gated** (HTTP 401) — no credentials in research env |
| FunCodec | BLOCKED | wheel build requires C toolchain (`editdistance`) |

Interpretation: only the Encodec family was executable in this environment; the
blocker log is the honest record of why "several families" could not be exercised.
Consequence: NAC artifact evidence is **Encodec-specific**, not family-grand.

## 3. Method

- Particles: 24 Dev Kathbath genuine m4a (6 langs × 4) + 12 LibriSeVoc wavs
  (6 speakers ∉ FINAL_TEST × 2). Seed 20260923.
- Each parent scored clean (control) and through 3 Encodec reconstructions
  (16k↔24k resample). Scoring: research RawGAT adapter, `spoof_score` (high=spoof).
- 108 scored rows → `indic_nac_probe.csv` (parent_sample_id, parent_speaker_id,
  language, nac_family, config, seed, clean & NAC scores, success/error).

## 4. Results (score separation; NO threshold)

Median rawgat `spoof_score` shift (NAC − clean), by Encodec config:

| Config | n | median Δ | mean Δ | Δ>0 share | min | max |
|---|---|---|---|---|---|---|
| encodec 1.5 kbps | 36 | **+3.244** | +3.857 | 86% | −1.33 | +8.84 |
| encodec 6.0 kbps | 36 | **+1.545** | +1.458 | 75% | −3.53 | +5.97 |
| encodec 12 kbps | 36 | **+0.965** | +1.135 | 81% | −1.08 | +5.23 |

Per-language separation (median Δ, dev_kathbath cohort; n=4 per cell):

| lang | bw1.5 | bw6 | bw12 |
|---|---|---|---|
| bengali | +4.57 | +1.18 | +0.59 |
| hindi | −1.18 | −2.50 | −0.77 |
| kannada | +1.78 | +0.84 | +0.94 |
| odia | +4.02 | +1.66 | +1.48 |
| tamil | +5.18 | +0.44 | +0.70 |
| telugu | +7.33 | +3.28 | +2.29 |
| (english LSV) | +2.34 | +1.73 | +0.93 |

Reading: Encodec reconstruction at 1.5–12 kbps pushes genuine speech **toward the
spoof side** (75–86% of pairs positive), monotonically stronger at lower bitrate;
Hindi is the lone language with negative median drift (speakers already scored
high-genuine). The direction and magnitude reproduce on never-seen English
speakers (speaker-set generalization, non-Indic).

## 5. Labelling per actual independence

| Evidence class | Actual independence | Label |
|---|---|---|
| dev_kathbath cohort | path-disjoint only; speakers shared with FINAL_TEST | CALIBRATION (Encodec-specific) |
| english_librisevoc cohort | speaker-disjoint (verified vs FINAL_TEST set) | GENERALIZATION — **non-Indic**, Encodec-specific |
| Indic speaker-disjoint NAC evidence | **unobtainable locally** | **OPEN** |

No threshold selected; no production robustness claimed for any artifact class.