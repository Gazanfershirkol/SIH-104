# Phase 4B: Comprehensive Anti-Spoofing Failure Analysis

## 1. Objective & Scope

This report provides a forensic analysis of the algorithmic failure modes, vulnerabilities, and acoustic edge cases identified during the Phase 4B external evaluation of **AASIST** and **RawGAT-ST**.

The empirical data demonstrates that neither architecture is universally robust, and each exhibits distinct, critical vulnerabilities against specific modern attack families and real-world acoustic channels.

---

## 2. Attack-Specific Blind Spots (ASVspoof5 Dev Track 1)

Modern attack families evaluated in ASVspoof5 reveal significant divergence in detector error profiles:

```
Detection Recall @ Corpus EER Threshold (%):
Attack Family | AASIST  | RawGAT-ST | Complementary Gap
-------------------------------------------------------
A09 (TTS)     |  80.0%  |   88.0%   | +8.0% (RawGAT)
A10 (TTS)     |  76.0%  |  100.0%   | +24.0% (RawGAT)
A11 (Diff/FM) |  32.0%  |   52.0%   | +20.0% (RawGAT) [CRITICAL]
A12 (LLM/AR)  | 100.0%  |   88.0%   | +12.0% (AASIST)
A13 (VC)      |  84.0%  |   60.0%   | +24.0% (AASIST)
A14 (Cross-VC)| 100.0%  |   44.0%   | +56.0% (AASIST) [CRITICAL]
A15 (Low-Art) |  20.0%  |   52.0%   | +32.0% (RawGAT) [CRITICAL]
A16 (Codec)   |  40.0%  |   44.0%   | +4.0% (RawGAT)
```

### 2.1 AASIST Catastrophic Failures: A11 (Diffusion) & A15 (Low-Artifact TTS)
- **A11 Failure Mechanism**: Modern score-based diffusion models and flow-matching vocoders do not produce the rigid harmonic phase mismatches typical of traditional Griffin-Lim or older HiFi-GAN vocoders. AASIST's spectro-temporal graph attention module, which relies heavily on inter-harmonic phase artifacts across spectral bands, fails to detect diffusion outputs, scoring them with a negative average logit ($-1.1089$), resulting in **68% false negatives**.
- **A15 Failure Mechanism**: Attack `A15` incorporates post-processing artifact minimization. AASIST assigned `A15` an average score of $-1.7276$, triggering an **80% miss rate** (recall 20.0%). The detector confidently classified 4 out of 5 spoof samples as genuine human speech.

### 2.2 RawGAT-ST Failures: A14 (Cross-Lingual VC) & A16 (Codec Compression)
- **A14 Failure Mechanism**: In voice conversion, the original linguistic timing and prosody remain natural, but speaker timbre is mapped via a neural conversion bottleneck. RawGAT-ST's raw waveform graph attention over 64,600 samples struggled with cross-lingual conversion (`A14`), yielding only **44% recall** (mean score $+8.5298$, below its $\tau_{\text{EER}} = 8.7841$).
- **A16 Failure Mechanism**: Attack `A16` applies low-bitrate neural audio codecs to synthetic speech. Codec quantization noise smears high-frequency spectral cues, masking both RawGAT and AASIST spectral representations (detection rates 44% and 40% respectively).

---

## 3. Real-World Acoustic Channel Breakdown (In-The-Wild)

The In-The-Wild evaluation demonstrated an alarming drop in real-world performance for both architectures (AASIST EER: 43.00%; RawGAT-ST EER: 48.50%).

### 3.1 Genuine Speech False Alarms (False Positives)
Both models exhibited severe false alarms on historical, broadcast, and reverberant genuine speech:

| Speaker Identity | Recording Context | Genuine Sample Count | AASIST Mean Score | RawGAT Mean Score | Error Mechanism |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Bill Clinton** | Public rallies, vintage PA systems | 8 | $+3.4200$ | $+9.7735$ | Strong false positive on both models. Microphonic saturation and audience reverberation mirror vocoder phase distortion. |
| **Nelson Mandela** | Historical archive broadcasts | 8 | $+2.4826$ | $+9.2990$ | Narrowband frequency cutoff and background tape hiss trigger high spoof logits. |
| **Martin Luther King** | Historic speech (1960s acoustics) | 8 | $+2.0286$ | $+7.2782$ | Dynamic range compression and vintage pre-amp coloration falsely flagged as synthetic artifacts. |
| **Ayn Rand** | Television interview (1950s) | 8 | $+2.8596$ | $+8.1470$ | Vintage broadcast equalization heavily distorts high-frequency phase coherence. |
| **Adam Driver** | Clean modern interview | 8 | $+4.9900$ | $+8.0621$ | Heavy vocal fry and low fundamental frequency trigger false synthetic harmonic alarms. |

### 3.2 Spoof Speech Misses (False Negatives)
Conversely, several advanced clones completely evaded detection:
- **Alan Watts Clones**: AASIST scored $-3.7274$ (genuine average was $-3.2315$); RawGAT scored $-3.1229$. Both models failed to separate synthetic Alan Watts audio from genuine lectures.
- **George W. Bush Clones**: AASIST scored $-3.8608$ (classified as deeply genuine); RawGAT scored $-0.5085$.
- **Orson Welles Clones**: AASIST scored $-3.8045$; RawGAT scored $-3.0550$. Deep resonant voices cloned with modern neural vocoders consistently fool both detectors.

---

## 4. Synthesis Architecture Sensitivity (LRLspoof)

In LRLspoof, both models maintained high separation ($100\%$ of samples scored above their respective global spoof thresholds).
- **Acoustic Determinant**: LRLspoof samples in this evaluation utilized concatenative and early neural synthesis (eSpeak/Festvox engines).
- These engines generate stark, unnatural spectral transitions between phonemes and lack continuous micro-prosodic $F_0$ fluctuations.
- Both AASIST and RawGAT-ST easily detect these fundamental synthesis artifacts, generating logit margins exceeding $+8$ to $+14$.

---

## 5. Defense Engineering Recommendations

1. **Reject Single-Detector Cutover**: Replacing AASIST with RawGAT-ST would degrade real-world generalization (In-The-Wild EER jumps from 43% to 48.5%).
2. **Implement Complementary Ensemble Fusion**: AASIST and RawGAT-ST exhibit orthogonal failure modes on ASVspoof5 (AASIST wins on A13/A14; RawGAT wins on A10/A11/A15). An ensemble or cascade combining both would close the critical A11/A15 diffusion vulnerability.
3. **Frontend Acoustic Normalization**: The severe failure on vintage/public In-The-Wild speech highlights the urgent necessity of acoustic channel normalization (e.g., bandpass filtering, dereverberation, and noise-adaptive scoring) prior to detector ingestion.
