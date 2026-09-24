# VOXSHIELD / VEYLIX — PHASE 2C: RESEARCH REPOSITORY RECONNAISSANCE AUDIT

**Project:** VEYLIX (SIH26104 — Theme: Blockchain & Cybersecurity)  
**Phase:** Phase 2C (Research Repository Reconnaissance & Audit)  
**Status:** COMPLETE (Strict Research & Software Engineering Mode)  
**Baseline & Primary Detector:** RawGAT-ST (Selected & Validated in Phase 2B)  

---

## 1. Executive Recommendation

Following the Phase 2B validation gate where **RawGAT-ST-mul** demonstrated decisive superiority over the legacy AASIST baseline (cutting Equal Error Rate from 46.65% down to 20.45%, boosting ROC-AUC from 0.557 to 0.893, achieving zero evaluation failures across 2,050 files, and running at ~83 ms GPU latency on an RTX 2050 4GB GPU), this audit performed an exhaustive reconnaissance across 11 key research repositories referenced in the state-of-the-art literature.

### Key Conclusions:
1. **Zero External Repository Cloning into Production:** Under no circumstances should any public repository be cloned directly into the Veylix production tree or pulled as a git submodule. External repositories in speech anti-spoofing frequently introduce pinned legacy Python/PyTorch versions, undocumented dependencies (e.g., Fairseq snapshots, S3PRL, PyG), hardcoded local file paths, and unvetted licenses.
2. **RawGAT-ST Is Self-Sufficient:** RawGAT-ST requires only pure PyTorch (no torch-geometric, no Mamba kernels). Its official 1.8 MB MIT-licensed checkpoint (`Best_epoch.pth`) is already verified. The existing validated adapter (`tests/research/rawgat_st_adapter.py`) with cached non-learnable sinc filters satisfies all runtime contract requirements. Preserve the single-primary-detector policy: **RawGAT-ST remains the only production anti-spoof detector.**
3. **Keep Existing Speaker Verification Implementation Unchanged Pending Validation Gate:** Veylix currently includes an existing/available speaker-verification component ([speaker_verifier.py](file:///e:/Voice%20detection%20SIH/backend/app/services/speaker_verifier.py), based on Resemblyzer) pending independent Veylix validation. **DO NOT add ECAPA yet.** Keep the speaker-verification implementation unchanged until its own validation gate. While `TaoRuijie/ECAPA-TDNN` is a compact, MIT-licensed candidate (60 MB checkpoint) that exhibits stronger benchmark discrimination on VoxCeleb, swapping speaker backbones now introduces multi-component churn while the primary deepfake detector interface is being formalized.
4. **Isolate SASV, ASVspoof5, RTC-SDD, and SpoofCeleb to Evaluation & Methodology:** The metrics (`minDCF`, `a-DCF`, `SASV-EER`) from ASVspoof5 / SASV and the real-world transmission factors (packet loss, AGC, jitter, Opus codec) from RTCFake / CodecFake should be leveraged purely for metric calibration and synthetic stress testing. No challenge code should enter the runtime path.
5. **Exclude Heavy Foundation Backbones from Real-Time Runtime:** Emerging models like Fake-Mamba, RAT, CodecFake, and WaveSP-Net rely on 300M+ parameter self-supervised speech foundation models (`wav2vec2-xls-r-300m`). Downloading >1.2 GB models that demand several gigabytes of VRAM and hundreds of milliseconds of compute is incompatible with Veylix's real-time, low-latency, edge-friendly RTX 2050 architecture.
6. **Operating Threshold Policy:** Research EER operating point: $\tau \approx 6.10$ (derived from the frozen 2050-sample exploratory evaluation). Production threshold calibration is pending on a held-out development set. **Do NOT hard-code $\tau = 6.10$ into production.**

---

## 2. Repository Comparison Table

| Repository | Role / Domain | Code License | Dataset License / Access | Verified Checkpoint | Runtime Fit | Veylix Decision |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. RawGAT-ST** | Primary Anti-Spoof Detector | MIT | ODC-BY / Academic (ASVspoof 2019 LA) | **YES** (`Best_epoch.pth`, ~1.8 MB in git) | **EXCELLENT** (440K params, ~83 ms GPU, pure torch) | **USE NOW** (Core Primary Detector) |
| **2. SASV 2022 Baseline** | Joint ASV + CM Fusion Benchmark | None / Unlicensed | Academic Challenge Terms (ASVspoof / VoxCeleb) | NO (Embeddings via git-lfs only) | **POOR** (Depends on submodules & legacy scripts) | **REFERENCE ONLY** (Methodology & Metrics only) |
| **3. ECAPA-TDNN** | Speaker Verification Backbone | MIT | CC BY 4.0 (VoxCeleb 1 & 2) | **YES** (`pretrain.model`, ~60 MB in git) | **GOOD** (Compact TDNN, standalone torch) | **USE FOR RESEARCH** (Candidate for future SV gate; do not add yet) |
| **4. ASVspoof5** | Challenge Metrics & Baselines | Apache-2.0 (AASIST) / Unlicensed (eval pkg) | ASVspoof 5 Challenge License (ODC-BY) | **YES** (AASIST weights ~1.2 MB) | **MODERATE** (Evaluation package is clean numpy/scipy) | **USE FOR RESEARCH** (Benchmarking & `a-DCF` tool) |
| **5. IndicSUPERB** | Multilingual Indic Speech Benchmark | MIT | CC0 (Kathbath dataset packaging) | NO (S3PRL configs only) | **POOR** (Tied to massive S3PRL toolkit) | **REFERENCE ONLY** (Dataset source for local genuine Indic audio) |
| **6. RTC-SDD / RTCFake** | Real-Time Comm (WebRTC) Robustness | None / Unlicensed | Gated Challenge License (RTCFake on HF) | **NO** (Only code; no weights provided) | **POOR** (Tied to fairseq & XLS-R 300M training) | **REFERENCE ONLY** (RTC channel simulation concepts) |
| **7. Codecfake** | Neural/Classic Codec Robustness | None / Unlicensed | CC BY-NC-ND 4.0 (Zenodo) | **YES** (Small heads, but requires 300M XLS-R) | **POOR** (Requires 300M SSL model, server paths) | **DO NOT USE** (Research-only fit, restrictive data license, XLS-R dependency, runtime complexity) |
| **8. SpoofCeleb** | In-the-Wild Speech Deepfake / SASV | MIT (`wildspoof/SASV_baselines`) | Gated Academic Research Access (HF `jungjee/spoofceleb`) | **NO** (Gated dataset >100GB; no weights in git) | **POOR** (Huge scale, complex multi-component stack) | **REFERENCE ONLY** (Real-world corruption taxonomy & `a-DCF` metrics) |
| **9. Fake-Mamba** | State-Space Model Deepfake Detection | None / Unlicensed | ODC-BY / Academic (ASVspoof 2019 LA) | **NO** (Releases=0; no trained detector weights) | **UNUSABLE** (Unreproducible without training from scratch) | **DO NOT USE** (Missing weights, legacy env) |
| **10. RAT** | Ref-Augmented Training (SOTA ASVspoof5) | Apache-2.0 | Challenge / Academic Research Terms | **YES** (External Google Drive link) | **MODERATE** (Requires external GDrive fetch + SSL backend) | **USE FOR RESEARCH** (Future academic benchmark comparison) |
| **11. WaveSP-Net** | Wavelet Sparse Prompt Tuning | MIT | HF Research Access (Deepfake-Eval / SpoofCeleb) | **YES** (Available on Hugging Face) | **POOR** (Requires HuggingFace 300M XLSR + PyWavelets) | **USE FOR RESEARCH** (Offline benchmark candidate only) |

---

## 3. Comprehensive Repository Audits (A through R)

### 1. RawGAT-ST
* **A. URL:** `https://github.com/eurecom-asp/RawGAT-ST-antispoofing`
* **B. Official Authors/Organization:** Audio Security and Privacy Group @ EURECOM (Hemlata Tak, Jee-weon Jung, Jose Patino, Massimiliano Todisco, Nicholas Evans). ASVspoof 2021 Workshop.
* **C. Purpose:** End-to-end raw audio spectro-temporal graph attention networks for speaker verification anti-spoofing and deepfake detection.
* **D. License:**
  * **Code License:** **MIT License** (verified in repository).
  * **Dataset License:** Open Data Commons Attribution (ODC-BY) / Academic use (ASVspoof 2019 LA via Edinburgh DataShare).
* **E. Current Repository Status:** Public, stable, archived reference implementation.
* **F. Python Version:** Python 3.8.8 documented.
* **G. PyTorch/CUDA Requirements:** PyTorch with CUDA 11.1 in README; pure PyTorch `nn.Module` without custom CUDA kernels or torch-geometric. Fully verified to execute under PyTorch 2.x on Windows (tested on torch 2.14.0+cu130).
* **H. Required Dependencies:** `numpy`, `librosa`, `soundfile`, `pyyaml`, `scipy`, `torch`.
* **I. Pretrained Checkpoint Availability:** **YES.** Committed directly in git tree: `Pre_trained_models/RawGAT_ST_mul/Best_epoch.pth` (1,858,500 bytes, ~1.8 MB, SHA16: `8a91ce8201d42119`). Also provides `add` and `cat` variants.
* **J. Dataset Availability:** Trained on ASVspoof 2019 LA partition (publicly available via Edinburgh DataShare).
* **K. Inference Entry Point:** `main.py --is_eval --eval --model_path=...` or programmatic call to `RawGAT_ST(cfg, device).forward(x)`.
* **L. Input Audio Requirements:** Raw 16 kHz mono waveform, fixed length of 64,600 samples (~4.04 seconds). Audio shorter is padded/tiled; audio longer is truncated.
* **M. Output/Score Format:** 2-class logits `[batch, 2]` where index 0 = spoof, index 1 = bona_fide. Veylix polarity convention: `spoof_score = spoof_logit - bona_logit` (higher = more synthetic evidence).
* **N. Evaluation Scripts:** Included in `main.py` (calculates EER and min t-DCF).
* **O. Submodule Dependency:** Independent; no git submodules.
* **P. Suitability:** **Veylix Production (Primary Detector)** and Research Validation.
* **Q. Integration Difficulty:** **LOW.**
* **R. Risk:** **LOW.**

---

### 2. SASV 2022 Baseline
* **A. URL:** `https://github.com/sasv-challenge/SASVC2022_Baseline`
* **B. Official Authors/Organization:** SASV Challenge Committee (J. Jung, H. Tak, H. Shim, H. Heo, B. Lee, J. S. Chung, H. Yu, N. Evans, T. Kinnunen). Interspeech 2022.
* **C. Purpose:** Benchmark baselines and scoring tools for joint Spoofing-Aware Speaker Verification.
* **D. License:**
  * **Code License:** **None / Unlicensed** (No LICENSE file in repository).
  * **Dataset License:** Challenge participation and academic research terms (ASVspoof 2019 LA / VoxCeleb).
* **E. Current Repository Status:** Public, archived.
* **F. Python Version:** Python 3.8+.
* **G. PyTorch/CUDA Requirements:** PyTorch 1.9+.
* **H. Required Dependencies:** `torch`, `torchaudio`, `scipy`, `soundfile`, `pyyaml`, `tqdm`.
* **I. Pretrained Checkpoint Availability:** Pre-extracted embeddings stored via `git-lfs`. Checkpoints depend on external AASIST and ECAPA submodules.
* **J. Dataset Availability:** ASVspoof 2019 LA and VoxCeleb1/2.
* **K. Inference Entry Point:** `save_embeddings.py` and `train_baseline2.py`.
* **L. Input Audio Requirements:** 16 kHz audio.
* **M. Output/Score Format:** Combined SASV score from speaker similarity score ($S_{ASV}$) and spoof countermeasure score ($S_{CM}$).
* **N. Evaluation Scripts:** `calculate_metrics.py` (SASV-EER, SV-EER, SPF-EER).
* **O. Submodule Dependency:** **YES.** Depends on submodules `aasist` and `ECAPA-TDNN`.
* **P. Suitability:** **Reference Only** (for joint arbitration methodology and SASV metrics).
* **Q. Integration Difficulty:** **MEDIUM.**
* **R. Risk:** **MEDIUM** (submodule complexity, unlicensed, legacy script environment).

---

### 3. ECAPA-TDNN (TaoRuijie)
* **A. URL:** `https://github.com/TaoRuijie/ECAPA-TDNN`
* **B. Official Authors/Organization:** Ruijie Tao (National University of Singapore / HLT-NUS).
* **C. Purpose:** Open-source reimplementation of Emphasized Channel Attention, Propagation, and Aggregation TDNN for speaker verification.
* **D. License:**
  * **Code License:** **MIT License** (verified).
  * **Dataset License:** Creative Commons Attribution 4.0 International (VoxCeleb 1 & 2).
* **E. Current Repository Status:** Public, frozen/stable ("will not update this code recently").
* **F. Python Version:** Python 3.7.9 documented.
* **G. PyTorch/CUDA Requirements:** Standard PyTorch and torchaudio; compatible with PyTorch 2.x.
* **H. Required Dependencies:** `torch`, `torchaudio`, `soundfile`, `scipy`, `scikit-learn`.
* **I. Pretrained Checkpoint Availability:** **YES.** `exps/pretrain.model` (~60 MB) committed directly into the git tree. EER: 0.96% on VoxCeleb1-O.
* **J. Dataset Availability:** VoxCeleb1 and VoxCeleb2 (academic download).
* **K. Inference Entry Point:** `trainECAPAModel.py --eval --initial_model exps/pretrain.model` or direct `ECAPAModel` class call.
* **L. Input Audio Requirements:** 16 kHz audio; extracts 80-dimensional MFCC/Mel filterbanks internally.
* **M. Output/Score Format:** 192-dimensional speaker embedding vector. Scoring via cosine similarity against enrolled centroid.
* **N. Evaluation Scripts:** `trainECAPAModel.py` (calculates VoxCeleb EER and minDCF).
* **O. Submodule Dependency:** Independent; no submodules.
* **P. Suitability:** **Research Validation** (Candidate for future SV validation gate; do not add to production yet).
* **Q. Integration Difficulty:** **LOW.**
* **R. Risk:** **LOW.**

---

### 4. ASVspoof5
* **A. URL:** `https://github.com/asvspoof-challenge/asvspoof5`
* **B. Official Authors/Organization:** ASVspoof 5 Challenge Organizers (X. Wang, H. Delgado, H. Tak, J. Jung, H. Shim, M. Todisco, N. Evans, T. Kinnunen, et al.).
* **C. Purpose:** Official baselines (AASIST, RawNet2), fusion tools, and metric calculation package for ASVspoof 5.
* **D. License:**
  * **Code License:** Baseline-AASIST is **Apache-2.0**; top-level evaluation package has no formal LICENSE file (free challenge research use).
  * **Dataset License:** ASVspoof 5 Challenge Data License (open research evaluation via Zenodo / Hugging Face).
* **E. Current Repository Status:** Active / official challenge reference.
* **F. Python Version:** Python 3.8.0 documented.
* **G. PyTorch/CUDA Requirements:** PyTorch 1.10+ / 2.x. Evaluation package requires no PyTorch at all.
* **H. Required Dependencies:** Evaluation package requires only `numpy`, `scipy`, `pandas`.
* **I. Pretrained Checkpoint Availability:** **YES.** Baseline AASIST weights included in repo (`Baseline-AASIST/models/weights/AASIST/best.pth`).
* **J. Dataset Availability:** ASVspoof 5 dataset (Zenodo / Hugging Face).
* **K. Inference Entry Point:** `Baseline-AASIST/main.py`, `evaluation-package/evaluation.py`.
* **L. Input Audio Requirements:** 16 kHz FLAC / WAV.
* **M. Output/Score Format:** Tab-delimited scores: `filename \t cm-score` (Track 1) and `spk \t filename \t cm-score \t asv-score \t sasv-score` (Track 2).
* **N. Evaluation Scripts:** `evaluation-package/evaluation.py` (computes `minDCF`, `actDCF`, `CLLR`, `EER`, and `a-DCF`).
* **O. Submodule Dependency:** Independent.
* **P. Suitability:** **Research Validation** (Specifically the standalone `evaluation-package` for benchmarking).
* **Q. Integration Difficulty:** **LOW** (Evaluation tools) / **MEDIUM** (Baselines).
* **R. Risk:** **LOW.**

---

### 5. IndicSUPERB
* **A. URL:** `https://github.com/AI4Bharat/indicSUPERB`
* **B. Official Authors/Organization:** AI4Bharat (Tahbheeb, Janki, et al., Interspeech 2022).
* **C. Purpose:** Benchmark and Kathbath dataset for Speech Language Understanding across 12 Indian languages.
* **D. License:**
  * **Code/Models License:** **MIT License** (verified).
  * **Dataset Packaging License:** **CC0 (Creative Commons Zero 1.0 Universal)** for Kathbath dataset packaging and transcripts.
* **E. Current Repository Status:** Public benchmark repository.
* **F. Python Version:** Python 3.8+.
* **G. PyTorch/CUDA Requirements:** PyTorch with S3PRL framework.
* **H. Required Dependencies:** `s3prl`, `fairseq`, `torchaudio`, `librosa`, `soundfile`.
* **I. Pretrained Checkpoint Availability:** Pretrained downstream configs; models depend on external IndicWav2Vec backbones.
* **J. Dataset Availability:** Kathbath dataset (1,684 hours across 12 languages) available via public E2E object store links.
* **K. Inference Entry Point:** S3PRL runner (`s3prl/downstream/indic_asv`).
* **L. Input Audio Requirements:** m4a / wav audio at 16 kHz.
* **M. Output/Score Format:** ASV EER and verification logits per language.
* **N. Evaluation Scripts:** S3PRL task scripts (`test_expdir.sh`, `report.sh`).
* **O. Submodule Dependency:** No git submodules, but deeply entangled with S3PRL library architecture.
* **P. Suitability:** **Reference Only** (Dataset source for local genuine Indic speech).
* **Q. Integration Difficulty:** **HIGH.**
* **R. Risk:** **MEDIUM.**

---

### 6. RTC-SDD / RTCFake
* **A. URL:** `https://github.com/JunXue-tech/RTC-SDD`
* **B. Official Authors/Organization:** Jun Xue, Tianchi Liu, Hemlata Tak, et al. (RTC-SDD Challenge 2024).
* **C. Purpose:** Baseline systems and training recipes for deepfake detection under real-time communication (RTC) network and platform degradations.
* **D. License:**
  * **Code License:** **None / Unlicensed** (No LICENSE file in repository).
  * **Dataset License:** Gated Challenge Academic Evaluation license (hosted on Hugging Face).
* **E. Current Repository Status:** Active challenge repo.
* **F. Python Version:** Python 3.10 documented.
* **G. PyTorch/CUDA Requirements:** PyTorch 2.x with CUDA.
* **H. Required Dependencies:** `fairseq`, `torchaudio`, `soundfile`, `numpy`, `scipy`.
* **I. Pretrained Checkpoint Availability:** **NO.** No weights in repo; instructions require downloading Fairseq XLS-R 300M and training from scratch.
* **J. Dataset Availability:** RTCFake dataset hosted on Hugging Face (`JunXueTech/RTCFake`).
* **K. Inference Entry Point:** `main_eval.py` in `xlsr_aasist` / `xlsr_nes2net`.
* **L. Input Audio Requirements:** 16 kHz audio.
* **M. Output/Score Format:** 2-class CM score.
* **N. Evaluation Scripts:** `main_eval.py` calculating EER.
* **O. Submodule Dependency:** Independent.
* **P. Suitability:** **Reference Only** (for RTC degradation channel modeling).
* **Q. Integration Difficulty:** **HIGH** (missing checkpoints, Fairseq dependency).
* **R. Risk:** **HIGH.**

---

### 7. Codecfake
* **A. URL:** `https://github.com/xieyuankun/Codecfake`
* **B. Official Authors/Organization:** Yuankun Xie, Yi Lu, Ruibo Fu, Zhengqi Wen, et al. (arXiv:2405.04880).
* **C. Purpose:** Deepfake audio dataset and countermeasure models addressing neural codecs and Audio Language Models (ALMs).
* **D. License:**
  * **Code License:** **None / Unlicensed** (No LICENSE file in repository).
  * **Dataset License:** **CC BY-NC-ND 4.0** (Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International).
* **E. Current Repository Status:** Public research code.
* **F. Python Version:** Python 3.8+.
* **G. PyTorch/CUDA Requirements:** PyTorch with HuggingFace transformers.
* **H. Required Dependencies:** `transformers`, `torch`, `torchaudio`, `librosa`, `scipy`, `tqdm`.
* **I. Pretrained Checkpoint Availability:** Small classification heads (~1.9 MB to 16 MB) stored in `pretrained_model/` (e.g. `codec_w2v2aasist`), but they **require an external 300M parameter XLS-R backbone** (`wav2vec2-xls-r-300m`).
* **J. Dataset Availability:** Large multi-part Zenodo archives (>100 GB).
* **K. Inference Entry Point:** `generate_score.py` (contains hardcoded absolute author paths: `/data3/xyk/...`).
* **L. Input Audio Requirements:** 16 kHz audio, cut/padded to 64,600 samples, forwarded through XLS-R.
* **M. Output/Score Format:** Text score files evaluated via `evaluate_score.py`.
* **N. Evaluation Scripts:** `evaluate_score.py` (calculates EER across codec conditions C1–C7).
* **O. Submodule Dependency:** Independent.
* **P. Suitability:** **DO NOT USE as a Veylix runtime dependency** due to research-only deployment fit, restrictive dataset licensing, XLS-R dependency and unnecessary runtime complexity.
* **Q. Integration Difficulty:** **HIGH.**
* **R. Risk:** **HIGH.**

---

### 8. SpoofCeleb
* **A. URL:** Project: `https://jungjee.github.io/spoofceleb/` | Dataset: `https://huggingface.co/datasets/jungjee/spoofceleb` | Baseline Code: `https://github.com/wildspoof/SASV_baselines`
* **B. Official Authors/Organization:** Jee-weon Jung, Yihan Wu, Xin Wang, Ji-Hoon Kim, Soumi Maiti, Yuta Matsunaga, Hye-jin Shim, Jinchuan Tian, Nicholas Evans, Joon Son Chung (IEEE OJ-SP 2025).
* **C. Purpose:** Large-scale in-the-wild deepfake detection and SASV benchmark derived from VoxCeleb1 using 23 contemporary TTS attack generators (>2.5 million utterances).
* **D. License & Access:**
  * **Baseline Repository License:** **MIT License** (verified in `wildspoof/SASV_baselines`).
  * **Dataset Access/License:** Gated academic research access via Hugging Face (`jungjee/spoofceleb`).
* **E. Current Repository Status:** Public, active SOTA benchmark.
* **F. Python Version:** Python 3.9.19 documented.
* **G. PyTorch/CUDA Requirements:** PyTorch 2.2.2 with CUDA 12.1.
* **H. Required Dependencies:** `torch`, `torchaudio`, `wenet`, `scipy`, `numpy`.
* **I. Pretrained Checkpoint Availability:** **NO.** Checkpoints are not bundled in git; users train SKA-TDNN / ECAPA-TDNN from scratch.
* **J. Dataset Availability:** Hosted on Hugging Face (`jungjee/spoofceleb`), massive dataset (>100 GB).
* **K. Inference Entry Point:** `trainSASVNet.py --eval --initial_model=...`.
* **L. Input Audio Requirements:** 16 kHz FLAC.
* **M. Output/Score Format:** Cosine similarity for ASV + bona-fide logit for CM; evaluated with `a-DCF`.
* **N. Evaluation Scripts:** `metrics.py` (contains official `a-DCF` implementation).
* **O. Submodule Dependency:** Independent.
* **P. Suitability:** **Reference Only** (for real-world corruption taxonomy and `a-DCF` metric logic).
* **Q. Integration Difficulty:** **HIGH** (immense dataset scale, gated access).
* **R. Risk:** **MEDIUM.**

---

### 9. Fake-Mamba
* **A. URL:** `https://github.com/xuanxixi/Fake-Mamba`
* **B. Official Authors/Organization:** Xixi Xuan, Ge Zhu, You Zhang, Zhiyao Duan, Tomi Kinnunen (IEEE ASRU 2025, arXiv:2508.09294).
* **C. Purpose:** Speech deepfake detection using bidirectional Mamba (State Space Model) as an alternative to self-attention.
* **D. License:**
  * **Code License:** **None / Unlicensed** (No LICENSE file in repository).
  * **Dataset License:** ODC-BY / Academic (ASVspoof 2019 LA).
* **E. Current Repository Status:** Public, unmaintained.
* **F. Python Version:** Python 3.7 pinned.
* **G. PyTorch/CUDA Requirements:** PyTorch 1.12.1 pinned (legacy).
* **H. Required Dependencies:** Bundled Fairseq snapshot zip, `librosa==0.9.1`, `numba==0.56.4`, `tensorboardX==2.5`, `conformer`.
* **I. Pretrained Checkpoint Availability:** **NO.** (Confirmed in Phase 2A audit: 0 releases, 0 tags, 0 weights files in git tree. Only links Fairseq `xlsr2_300m.pt` speech backbone; author detector weights were never released).
* **J. Dataset Availability:** ASVspoof 2019 LA.
* **K. Inference Entry Point:** `main_fixed_len.py` (training entry point).
* **L. Input Audio Requirements:** 16 kHz mono, 4.175 seconds (66,800 samples).
* **M. Output/Score Format:** 2-class logits.
* **N. Evaluation Scripts:** Embedded in training script.
* **O. Submodule Dependency:** Independent (bundles Fairseq zip).
* **P. Suitability:** **DO NOT USE.**
* **Q. Integration Difficulty:** **HIGH.**
* **R. Risk:** **HIGH** (Unreproducible, missing weights, obsolete environment, unlicensed).

---

### 10. RAT (Reference-Augmented Training)
* **A. URL:** `https://github.com/Security-FIT/RAT`
* **B. Official Authors/Organization:** Vojtěch Staněk, Anton Firc, Jakub Reš, Kamil Malinka (Brno University of Technology, Security-FIT). Interspeech 2026 (arXiv:2606.10908).
* **C. Purpose:** SOTA single-detector deepfake countermeasure achieving 2.57% EER and 0.074 minDCF on ASVspoof 5 by conditioning on speaker-reference recordings during training and gracefully disconnecting at inference.
* **D. License:**
  * **Code License:** **Apache-2.0 License** (verified).
  * **Dataset License:** Challenge / Academic Research Terms (ASVspoof 2019, 2021, 5).
* **E. Current Repository Status:** Active / Recent (2026).
* **F. Python Version:** Python 3.10 documented.
* **G. PyTorch/CUDA Requirements:** PyTorch > 2.2.0, torchaudio, torchvision.
* **H. Required Dependencies:** `torch`, `torchaudio`, `soundfile`, `numpy`, `pandas`, `scipy`, `pyyaml`.
* **I. Pretrained Checkpoint Availability:** **YES.** Checkpoint linked via Google Drive in README (`1C85iclcmch9Mvxcg_myGiy5EAgo73Dyl`).
* **J. Dataset Availability:** ASVspoof 2019, 2021, ASVspoof 5, In-the-Wild.
* **K. Inference Entry Point:** `load_model_for_interactive.py` and `eval.py`.
* **L. Input Audio Requirements:** 16 kHz audio (operates with or without reference utterance; zero-vector fallback at test time).
* **M. Output/Score Format:** CM score CSV (`file_name, score, label`).
* **N. Evaluation Scripts:** `eval.py` and `scores_utils.py`.
* **O. Submodule Dependency:** Independent.
* **P. Suitability:** **USE FOR RESEARCH** (Top academic candidate for future post-baseline benchmark comparison).
* **Q. Integration Difficulty:** **MEDIUM.**
* **R. Risk:** **LOW to MEDIUM** (clean modern code and Apache-2.0 license, but requires GDrive checkpoint download and heavier inference footprint than RawGAT).

---

### 11. WaveSP-Net
* **A. URL:** `https://github.com/xxuan-acoustics/WaveSP-Net`
* **B. Official Authors/Organization:** Xi Xuan, Xuechen Liu, Wenxin Zhang, Yi-Cheng Lin, Xiaojian Lin, Tomi Kinnunen. IEEE ICASSP 2026 (arXiv:2510.05305).
* **C. Purpose:** Learnable Wavelet-Domain Sparse Prompt Tuning for speech deepfake detection on frozen XLS-R backbone + Bi-Mamba backend.
* **D. License:**
  * **Code License:** **MIT License** (verified).
  * **Dataset License:** Hugging Face research access / terms (Deepfake-Eval-2024, SpoofCeleb).
* **E. Current Repository Status:** Public, recent (2026).
* **F. Python Version:** Python 3.8 documented.
* **G. PyTorch/CUDA Requirements:** PyTorch, CUDA, HuggingFace transformers.
* **H. Required Dependencies:** `transformers`, `torch`, `torchaudio`, `PyWavelets`, `scipy`, `numpy`.
* **I. Pretrained Checkpoint Availability:** **YES.** Hosted on Hugging Face: `https://huggingface.co/xxuan-speech/WaveSP-Net`.
* **J. Dataset Availability:** Deepfake-Eval-2024 and SpoofCeleb.
* **K. Inference Entry Point:** `Deepfake-Eval-24_train.py` / `SpoofCeleb_train.py`.
* **L. Input Audio Requirements:** 16 kHz audio processed through `facebook/wav2vec2-xls-r-300m`.
* **M. Output/Score Format:** 2-class logits / EER.
* **N. Evaluation Scripts:** Included in training/eval scripts.
* **O. Submodule Dependency:** Independent.
* **P. Suitability:** **USE FOR RESEARCH** (Offline benchmark comparison candidate only; unsuited for real-time production).
* **Q. Integration Difficulty:** **HIGH** (Requires downloading 300M XLS-R foundation model >1.2 GB, PyWavelets, and Mamba backend).
* **R. Risk:** **MEDIUM.**

---

## 4. Special Deep-Dive Analyses

### RawGAT-ST: Production Readiness Confirmation
* **Official Implementation:** Verified at `github.com/eurecom-asp/RawGAT-ST-antispoofing`.
* **Checkpoint Location:** `Pre_trained_models/RawGAT_ST_mul/Best_epoch.pth` (1.8 MB), verified and stored locally in research storage.
* **License:** Permissive MIT License.
* **Expected Input:** 16 kHz mono waveform, exactly 64,600 samples (~4.04 s).
* **Score Polarity:** `spoof_logit - bona_fide_logit` yields higher score for synthetic speech (consistent with Veylix AASIST convention).
* **Model Dependencies:** Pure PyTorch (`torch`, `torch.nn`, `torch.nn.functional`) + `scipy`. No PyG (`torch_geometric`) or custom CUDA builds required.
* **Runtime Adapter Coverage:** The validated adapter (`tests/research/rawgat_st_adapter.py`) **already fully implements all critical runtime requirements**:
  1. Caches the non-learnable sinc filterbank to avoid recomputation per forward call.
  2. Enforces float32 mono 16 kHz resampling with FFmpeg fallback.
  3. Executes symmetric padding/truncation to 64,600 samples.
  4. Delivers an apples-to-apples GPU latency of ~83 ms (median) on RTX 2050.
* **Operating Point Note:** Research EER operating point: $\tau \approx 6.10$. Production threshold calibration is pending on a held-out development set. Do NOT hard-code $\tau = 6.10$ into production.

### SASV: Minimum Reusable Components
* **Do NOT reuse SASV code directly:** The repository depends on git submodules and contains unmaintained, unlicensed scripts.
* **Reusable Concepts:**
  1. **Triad Evaluation Protocol:** Separating test audio into (a) genuine target speaker, (b) genuine non-target speaker (impostor), and (c) spoofed attack.
  2. **Score Fusion Formula:** Combining speaker similarity $S_{ASV}$ and anti-spoofing score $S_{CM}$ into an integrated verification decision $S_{SASV} = f(S_{ASV}, S_{CM})$ where an attack must pass *both* tests to be accepted.
  3. **SASV-EER:** Computing error rates across both zero-effort impostor attacks and spoof attacks simultaneously.

### ECAPA-TDNN & Speaker Verification Status
* `TaoRuijie/ECAPA-TDNN` is a high-performing, MIT-licensed, pure-PyTorch architecture with a 60 MB pre-trained checkpoint achieving ~0.86% EER on VoxCeleb1.
* **Status:** Veylix currently includes an existing/available speaker-verification component ([speaker_verifier.py](file:///e:/Voice%20detection%20SIH/backend/app/services/speaker_verifier.py), using Resemblyzer) pending independent Veylix validation. **DO NOT add ECAPA yet.** Keep the speaker-verification implementation unchanged until its own validation gate.

### ASVspoof5: Evaluation Tools & Metrics
* **Evaluation Package:** `evaluation-package/` in `asvspoof-challenge/asvspoof5` is cleanly decoupled, requiring only `numpy`, `scipy`, and `pandas`.
* **Reusable Capabilities:**
  1. **Primary Metric (Track 1):** `minDCF` (Minimum Detection Cost Function) with default parameters ($P_{target}=0.05, C_{miss}=1, C_{fa}=10$).
  2. **Architecture-Agnostic Metric (Track 2):** `a-DCF` (`a_dcf.py`), allowing fair evaluation of combined SASV systems without architectural bias.
  3. **Log-Likelihood Ratio Metric:** `CLLR`, which evaluates calibration quality independent of decision thresholds.

### IndicSUPERB: Multilingual & In-Domain Provenance
* **Languages Covered:** 12 Indian languages (Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Punjabi, Sanskrit, Tamil, Telugu, Urdu).
* **Licensing Separation:** Code/models are under **MIT License**, while Kathbath dataset packaging and transcripts are dedicated to the public domain under **CC0**.
* **Crucial Provenance Finding:** The Kathbath dataset from IndicSUPERB is the exact origin of Veylix's genuine Indic corpus (`E:\kb_data_clean_m4a` / `E:\testunk_audio`).
* **Root-Cause Insight:** Kathbath speech is natively recorded in **AAC/M4A** format. This explained why AASIST suffered massive false-positive spikes on genuine Indian speech (it had never seen M4A compression during training), whereas RawGAT-ST demonstrated natural invariance to M4A compression (scoring < 0 across Hindi, Kannada, Urdu, Sanskrit).

### RTCFake: Real-Time Communication Robustness
* **RTC Transmission Conditions:** The `JunXueTech/RTCFake` dataset models real RTC conditions: network packet loss, jitter buffers, automatic gain control (AGC), acoustic echo cancellation (AEC), and audio codecs (Opus, G.711, G.722).
* **Application to Veylix:** While the repository code lacks checkpoints and is not imported, its transmission degradation model provides the blueprint for building an offline WebRTC stress-test suite to validate RawGAT-ST against degraded live audio packets.

### CodecFake: Neural Codec Threat Landscape
* **Codec Families:** Neural codecs (EnCodec, HiFi-Codec, DAC, Lyra) vs. Traditional codecs (Opus, AAC, MP3).
* **Why It Must Not Enter Production:**
  * Do not use as a Veylix runtime dependency due to research-only deployment fit, restrictive dataset licensing (CC BY-NC-ND 4.0), XLS-R dependency and unnecessary runtime complexity.
  * Countermeasure models operate on top of `wav2vec2-xls-r-300m`, adding >1.2 GB of model weight and high latency.
  * Code contains hardcoded cluster paths (`/data3/xyk/...`).

### SpoofCeleb: In-the-Wild Feasibility
* **Scale:** 2.5 million utterances across 23 modern TTS generators.
* **Separation of Concerns:** Baseline repository code is under **MIT License** (`wildspoof/SASV_baselines`), while dataset access is gated on Hugging Face (`jungjee/spoofceleb`).
* **Portion Useful Without Full Download:** The metadata protocols and the `a-DCF` threshold-tuning script (`tuneThreshold.py`) from `wildspoof/SASV_baselines`. Downloading the full multi-hundred-gigabyte dataset to local workstations is unnecessary and infeasible.

### Fake-Mamba / RAT / WaveSP-Net: Future Benchmark Horizon
* **Fake-Mamba:** Rejected. Lacks trained weights and is completely unreproducible.
* **WaveSP-Net:** Promising research architecture (wavelet prompt-tuning + Mamba), but bound to heavy HuggingFace XLS-R 300M front-end; impractical for real-time edge streaming.
* **RAT (Interspeech 2026):** Legitimate state-of-the-art candidate (2.57% EER on ASVspoof 5) with an Apache-2.0 license and downloadable weights. Earmarked as an academic benchmark comparison for post-baseline research, but NOT for immediate production.

---

## 5. Categorized Action Lists

### USE NOW (Direct Implementation Support)
1. **RawGAT-ST Model & Checkpoint (`eurecom-asp/RawGAT-ST-antispoofing`):**
   * Pretrained checkpoint `Best_epoch.pth` (1.8 MB, MIT).
   * Validated runtime adapter pattern from `tests/research/rawgat_st_adapter.py`.
   * Non-learnable sinc filter caching for zero-overhead inference.
   * Single-primary-detector policy: **RawGAT-ST remains the only production anti-spoof detector.**

### USE FOR RESEARCH (Validation, Stress-Testing, Future Upgrades)
1. **ASVspoof5 Evaluation Package (`asvspoof-challenge/asvspoof5`):** Use `a_dcf.py` and `calculate_metrics.py` for standard offline benchmarking (`minDCF`, `actDCF`, `a-DCF`).
2. **ECAPA-TDNN (`TaoRuijie/ECAPA-TDNN`):** Retain `exps/pretrain.model` (MIT, 60 MB) for scheduled future evaluation; do not add to production yet.
3. **RAT (`Security-FIT/RAT`):** Retain paper reference and checkpoint download link for future comparative benchmarking against ASVspoof 5 SOTA.
4. **IndicSUPERB Metadata & Kathbath Splits (`AI4Bharat/indicSUPERB`):** Code/models (MIT), dataset packaging (CC0); use language tags and noise splits to evaluate multilingual per-language EER.

### REFERENCE ONLY (Design Inspiration & Modeling Concepts)
1. **SASV 2022 Baseline (`sasv-challenge/SASVC2022_Baseline`):** Mathematical formulation of joint speaker identity + authenticity arbitration.
2. **RTC-SDD / RTCFake (`JunXue-tech/RTC-SDD`):** Real-time transmission degradation pipeline (packet loss, AGC, AEC, Opus).
3. **SpoofCeleb (`wildspoof/SASV_baselines`):** 23-generator attack taxonomy and in-the-wild evaluation protocol design.

### DO NOT USE (Unsuitable / Blocked)
1. **Fake-Mamba (`xuanxixi/Fake-Mamba`):** Blocked due to missing detector weights, unverified reproducibility, and legacy Python 3.7 environment.
2. **Codecfake Code & Models (`xieyuankun/Codecfake`):** Do not use as a Veylix runtime dependency due to research-only deployment fit, restrictive dataset licensing (CC BY-NC-ND 4.0), XLS-R dependency and unnecessary runtime complexity.
3. **Full SpoofCeleb Dataset Download:** Blocked due to prohibitive storage footprint (>100 GB) and gated access.

---

## 6. Veylix Technical Recommendations (Explicit Answers)

#### 1. Should speaker verification use ECAPA-TDNN?
**NO, not in this phase.** Veylix currently includes an existing/available speaker-verification component ([speaker_verifier.py](file:///e:/Voice%20detection%20SIH/backend/app/services/speaker_verifier.py), using Resemblyzer) pending independent Veylix validation. **DO NOT add ECAPA yet.** Keep the speaker-verification implementation unchanged until its own validation gate. Swapping speaker verification backbones now introduces unvalidated variables while the primary anti-spoof detector interface is being formalized.

#### 2. Should SASV code be reused directly or only its evaluation methodology?
**Only its evaluation methodology.** The repository depends on git submodules, contains outdated dependencies, and lacks an explicit open-source license. Its conceptual framework—joint scoring and target vs impostor vs spoof evaluation—should be implemented natively in Veylix's arbitration policy.

#### 3. Should RTCFake code be imported into Veylix?
**NO.** The repository contains no trained weights, lacks a license, and is coupled to Fairseq. Only its real-world RTC transmission characteristics (jitter, packet loss, AGC, Opus transcoding) should inform Veylix's synthetic channel validation tests.

#### 4. Should CodecFake models become production detectors?
**NO.** Do not use as a Veylix runtime dependency due to research-only deployment fit, restrictive dataset licensing (CC BY-NC-ND 4.0), XLS-R dependency and unnecessary runtime complexity.

#### 5. Should another deepfake detector be added beside RawGAT-ST?
**NO.** Phase 2B confirmed RawGAT-ST as a high-performing single primary detector (cutting EER by **56% relative EER reduction on our frozen 2050-sample exploratory evaluation** and processing at ~83 ms GPU latency). Preserve the current single-primary-detector policy: **RawGAT-ST remains the only production anti-spoof detector.**

#### 6. Should any repository become a runtime dependency?
**NO.** No external repository should be cloned into the production codebase or declared as a package submodule. All required components (RawGAT-ST sinc filterbanks, Resemblyzer embeddings) must remain self-contained, pure PyTorch modules within Veylix.

---

## 7. Recommended Dependency Boundary

```
+-------------------------------------------------------------------------------+
|                       VEYLIX RUNTIME BOUNDARY (Production)                   |
|                                                                               |
|  - Python standard library & asyncio                                          |
|  - FastAPI, Uvicorn, WebSockets (API & streaming server)                     |
|  - PyTorch (CUDA enabled) & NumPy                                             |
|  - SoundFile & Librosa/FFmpeg (decoding & 16 kHz resample)                    |
|  - PyYAML (model config parsing)                                              |
|  - Self-contained RawGAT-ST implementation (sinc-conv, GATs, pooling)         |
|  - Existing/available Resemblyzer voice encoder component                    |
|    (pending independent Veylix validation)                                    |
|  - Deterministic Temporal & Arbitration Policies                              |
+-------------------------------------------------------------------------------+
                                      |
                                      v (Isolated by Interface)
+-------------------------------------------------------------------------------+
|                       RESEARCH-ONLY DEPENDENCIES                              |
|                                                                               |
|  - scipy, scikit-learn, pandas (EER, minDCF, ROC-AUC calculation)            |
|  - ASVspoof 5 evaluation-package (a_dcf.py, actDCF, CLLR)                     |
|  - Model benchmarking test harness (tests/research/)                          |
+-------------------------------------------------------------------------------+
                                      |
                                      v (No Code Contamination)
+-------------------------------------------------------------------------------+
|                       EXTERNAL BENCHMARK RESOURCES                            |
|                                                                               |
|  - Kathbath Indic speech corpus (clean/noisy Indic genuine data, CC0)         |
|  - ASVspoof 2019 LA evaluation protocols                                      |
|  - Synthetic RTC / WebRTC packet-loss simulation scripts                      |
|  - RAT checkpoint (offline academic comparison only)                         |
+-------------------------------------------------------------------------------+
```

---

## 8. Exact Next Implementation Step

### **Step:**
**Formalize the Veylix detector service interface and perform a read-only integration design review. Threshold remains configuration-driven and calibration-pending. Do not migrate RawGAT into backend yet.**

#### Justification:
Research EER operating point: $\tau \approx 6.10$. Production threshold calibration is pending on a held-out development set. Do NOT hard-code $\tau = 6.10$ into production. A read-only integration design review of the detector interface ensures architectural alignment before any backend migrations or calibrations occur.

---
*Report generated strictly under research reconnaissance protocol. No production code modified, no repositories cloned, no dependencies installed, no downloads executed.*
