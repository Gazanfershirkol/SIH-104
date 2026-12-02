# VEYLIX — Model Provenance & Candidate Admission Registry

- **Document Identifier:** `docs/MODEL_PROVENANCE.md`
- **Workstream:** ML Supply-Chain Integrity, Model Provenance & Cryptographic Lineage
- **Date of Record:** 2026-09-30
- **Document Authority:** Authoritative Model Provenance Source of Truth

---

## 1. Supply-Chain & Licensing Decoupling Principles

To prevent dangerous legal and technical conflations, VEYLIX strictly enforces that **licensing, access conditions, code requirements, and governance policies are decoupled into distinct, non-overlapping fields**:

$$\text{Code License} \quad \ne \quad \text{Model Artifact License} \quad \ne \quad \text{Dataset License}$$
$$\text{Upstream Access Conditions} \quad \ne \quad \text{Gated Status} \quad \ne \quad \text{Ethical Use Policy}$$
$$\text{Remote Code Requirements} \quad \ne \quad \text{Dependency License} \quad \ne \quad \text{VEYLIX Internal Policy}$$

### Decoupled Precision Taxonomy:
For every model candidate or dependency, the following discrete dimensions must be separately recorded:
1. `declared_repository_license` — License declared at the repository root level (e.g. `LICENSE` file).
2. `declared_model_license_metadata` — License declared in Hugging Face YAML metadata or model card header.
3. `artifact_specific_license_scope` — Legal grant explicitly covering delivered binary weights (`NOT_SEPARATELY_ESTABLISHED` if unproven).
4. `code_license` — Legal grant covering custom execution and loader code (`UNKNOWN` if unverified by primary source).
5. `dataset_license` — License covering underlying speech training corpora.
6. `access_condition` — Technical and organizational gating requirements (e.g. `PUBLIC`, `GATED`).
7. `ethical_use_policy` — Upstream behavioral constraints distinct from standard copyright terms (`NOT_SEPARATELY_ESTABLISHED` unless proven).
8. `license_obligations` — Statutory copyright obligations (e.g. attribution, copyleft).
9. `VEYLIX_internal_policy` — Internal admission status (`CAL_FIT`, `CAL_VERIFY`, `ROBUSTNESS_ONLY`, `BLOCKED`).

---

## 2. Tripartite Dependency Provenance Model

To prevent technical conflations, VEYLIX does not require 40-character Git SHAs indiscriminately for every software package. Dependencies are categorized into three distinct provenance models:

### A. GIT_DEPENDENCY
For direct source-tree dependencies pinned to specific Git commits (e.g. IndicF5, BigVGAN-v2):
```yaml
git_dependency:
  repository: string             # e.g. "ai4bharat/IndicF5", "NVIDIA/BigVGAN"
  full_commit_sha: string        # Exactly 40 lowercase hexadecimal characters
  revision_file: string          # Verifiable source file at revision
  license: string                # Declared source code license
  source: string                 # Pinned URL or requirements entry
```

### B. PACKAGE_DEPENDENCY
For third-party ecosystem dependencies distributed via package registries (e.g. PyPI):
```yaml
package_dependency:
  package_name: string           # e.g. "transformers", "accelerate", "vocos"
  registry: string               # e.g. "PyPI"
  exact_version: string          # e.g. "4.46.3", "0.34.2", "0.1.0"
  artifact_hash: string          # SHA-256 of wheel binary in container lockfile
  license: string                # Package license
  lockfile_source: string        # Upstream requirements.txt or uv.lock
```
*(Package dependencies are not marked as "missing SHA" merely because they are managed via PyPI package registries rather than Git submodules).*

### C. MODEL_ARTIFACT
For delivered binary weights, checkpoints, and serialization files:
```yaml
model_artifact:
  repository: string             # Hugging Face or provider namespace
  revision: string               # Exactly 40-char commit SHA of artifact repository
  artifact_filename: string      # e.g. "pytorch_model.bin", "model.safetensors"
  artifact_sha256: string        # Published upstream hash or "NOT_ACQUIRED"
  declared_license: string       # Declared weights license metadata
  artifact_scope: string         # Legal scope of artifact distribution
  access_condition: string       # "PUBLIC", "GATED"
```

---

## 3. Audited Candidate Generator Records (Primary-Source Decoupled Analysis)

### 3.1 Primary-Source Decoupled Evaluation Matrix

| Candidate ID | Full Revision SHA | Declared Model License Metadata | Artifact-Specific Scope | Code License | Dataset License | Upstream Access Condition | Gated Status | Ethical Use Policy | Remote Code (`trust_remote_code`) | Dependency License | VEYLIX Internal Policy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`ai4bharat/IndicF5`** | `ba85abedf18dc479a447eaa0eccbd76ab78a47d5` | **MIT** | **MIT** | **MIT** | IndicSpeech / Kathbath / BharatBhasha | Hugging Face Hub | **GATED** (Contact-info agreement) | Explicit permission required for voice cloning | **`required`** (`modeling_indicf5.py`) | F5-TTS / PyTorch | **`CAL_FIT`** conditional on Gate 2A & ethical contract. |
| **`ai4bharat/vits_rasa_13`** | `6b32149b109dc0bfca3c6e949ffb675d0458fae8` | **CC-BY-4.0** | **NOT_SEPARATELY_ESTABLISHED** | **UNKNOWN** | Rasa Studio / IndicTTS | Hugging Face Hub | **GATED** (`gated = TRUE`) | **`NOT_SEPARATELY_ESTABLISHED`** (Attribution is license obligation) | **`required`** (`models.py`, `commons.py`) | PyTorch | **`CAL-FIT: BLOCKED`**, **`CAL-VERIFY: BLOCKED`** until code license proven. |
| **`ai4bharat/vits-hi-itts-base`**| `6b95b8d2b7811efea62bdfdc51e33c7d6c66cf17` | **NOT_DECLARED** | **NOT_SEPARATELY_ESTABLISHED** | **UNKNOWN** | Unverified Hindi ITTS | Hugging Face Hub | **PUBLIC** (Empty README) | None declared | **`unknown`** (No loader config) | Unknown | **`BLOCKED`** from `CAL-FIT` & `CAL-VERIFY`. Sub-finding SC-1. |
| **`prathoshap/vagdhenu`** | `0b8b7474c1899471b3d2b6a3ee919ab6c9373ebc` | **Apache-2.0** | **Apache-2.0** | **Apache-2.0** | single-speaker Sanskrit chant / pārāyaṇa corpus | GitHub / Hugging Face | **PUBLIC** | Moral recitation disclaimer | **`not_applicable`** (External wrapper) | IndicF5 (`13f7c4d`), BigVGAN-v2 (`161d9a2`), Vocos, Transformers | **`SPECIALIZED_DERIVATIVE`**. `STATIC_SERIALIZATION_POLICY_REVIEW = PASS`; `CHECKPOINT_RUNTIME_LOAD_SAFETY = NOT_YET_VERIFIED` (Sub-finding `SC-3`). |
| **`NVIDIA/BigVGAN`** | `161d9a24440ef4dd0d15e4f9b8c6a0ff2efc674e` | **MIT** | **MIT** | **MIT** | LibriTTS / AudioSet | GitHub | **PUBLIC** | Standard MIT terms | **`not_applicable`** (Vocoder package) | PyTorch (BSD-3-Clause) | **`PERMITTED_DEPENDENCY`** for Vāgdhenu execution. |
| **`bodhan-ai/indic-speak`** | `d4821a8a25c14cf226677f2d43a6d70a31ebfe49` | **Indic Open v1.0** | **Indic Open v1.0** | Custom wrapper | Public & Synthetic Indic data | Hugging Face Hub | **GATED** (Contact-information agreement required) | Impersonation prohibited; voice cloning disabled | **`not_required`** (AutoModel + Vocos) | Llama-3.2, SNAC (MIT), Vocos (MIT) | **`CAL_VERIFY`** conditional on Gate 2A. Never identity clone. |
| **`facebook/encodec_24khz`** | `f167384931a7428f747805125301824efaa2f10b` | **NOT_DECLARED** | **NOT_SEPARATELY_ESTABLISHED** | **MIT** | Common Voice, AudioSet | Hugging Face Hub | **PUBLIC** (Non-gated) | Meta AI Research terms | **`not_required`** (Transformers native) | PyTorch (BSD-3-Clause) | **`ROBUSTNESS ONLY`**. Standard calibration strictly prohibited. |
| **`descriptinc/descript-audio-codec`** | `77548f07f2ef8c13f649dbb1e4e6b5db3ebf7a5a` | **MIT** | **MIT** | **MIT** | DAPS / DNS Challenge / Common Voice | GitHub | **PUBLIC** | Standard MIT terms | **`not_applicable`** (Local pinned code) | PyTorch (BSD-3-Clause) | **`CAL_FIT`** conditional on Gate 2A (`nac_resynthesis`). |
| **`mahwizzzz/kani-tts-400m-ur`** | `b30b65672d424b9bbdcf5f606ca198d0aa406323` | **Apache-2.0** | **NOT_SEPARATELY_ESTABLISHED** | **UNKNOWN** | Unverified Urdu community data | Hugging Face Hub | **PUBLIC** | None declared | **`unknown`** | PyTorch | **`BLOCKED`** from calibration. Threat gap probe only. |
| **`facebook/mms-tts-urd`** | `74b29bb869bb9a51241103c80ffb74b830d1ca88` | **CC-BY-NC-4.0** | **CC-BY-NC-4.0** | **MIT** | Meta non-commercial Bible corpus | Hugging Face Hub | **PUBLIC** | Meta MMS non-commercial terms | **`not_required`** (Native transformers) | PyTorch | **`ROBUSTNESS ONLY`**. Calibration strictly prohibited (NC). |
| **`facebook/mms-tts-san`** | `3a7d3c907b30ef22cf2521f787e9c99ec7608226` | **CC-BY-NC-4.0** | **CC-BY-NC-4.0** | **MIT** | Meta non-commercial Bible corpus | Hugging Face Hub | **PUBLIC** | Meta MMS non-commercial terms | **`not_required`** (Native transformers) | PyTorch | **`ROBUSTNESS ONLY`**. Calibration strictly prohibited (NC). |
| **`ai4bharat/Kathbath`** | `UNPINNED` | **CC-BY-4.0** (HF) | **CONFLICTING_METADATA** | **N/A** (Dataset) | IndicSUPERB multi-speaker audio | Hugging Face Hub | **PUBLIC** | Academic attribution | **`not_applicable`** | N/A | **`D1-LIC: BLOCKED; D1-SPK: NOT_YET_VERIFIED`** |
| **`prathoshap/sushrota-sanskrit-asr-data`** | `UNPINNED` | **CC-BY-4.0** | **NOT_SEPARATELY_ESTABLISHED** | **N/A** (Dataset) | Spoken Sanskrit audio recordings | Hugging Face Hub | **PUBLIC** | Research usage | **`not_applicable`** | N/A | **`BLOCKED_D6`** (`speaker_metadata_status: UNVERIFIED_NO_SPEAKER_IDS`). |
| **`prathoshap/sushrota-sanskrit-asr`** | `UNPINNED` | **NOT_DECLARED** | **NOT_SEPARATELY_ESTABLISHED** | **MIT** | Trained on sushrota ASR data | Hugging Face Hub | **PUBLIC** | Research usage | **`not_required`** | PyTorch | **`OUT_OF_SCOPE_NON_GENERATOR`** (Speech-to-text ASR). |
| **`IIT-Bombay/vaksancayah`** | `UNPINNED` | **CC BY-NC 4.0** | **CC BY-NC 4.0** | **N/A** (Dataset) | >78h Sanskrit speech (IIT Bombay; `2021.findings-acl.447`) | Academic Repository | **PUBLIC** | Research / Non-commercial | **`not_applicable`** | N/A | **`CANDIDATE_NOT_CLEARED`** (Blocker D6 Path B1). |

---

## 4. In-Depth Candidate Audits

### 4.1 ai4bharat/IndicF5
- **repository:** `ai4bharat/IndicF5`
- **revision:** `ba85abedf18dc479a447eaa0eccbd76ab78a47d5`
- **full_commit_sha:** `ba85abedf18dc479a447eaa0eccbd76ab78a47d5`
- **revision_resolution_status:** `RESOLVED`
- **revision_file:** `modeling_indicf5.py`
- **revision_verified:** `TRUE`
- **declared_repository_license:** `MIT` (Repository `LICENSE` declares MIT)
- **declared_model_license_metadata:** `MIT`
- **artifact_specific_license_scope:** `MIT`
- **code_license:** `MIT`
- **dataset_license:** IndicSpeech / Kathbath / BharatBhasha multi-speaker pools
- **access_condition:** `GATED` (Contact-information agreement is **REQUIRED** upstream on Hugging Face)
- **Language Coverage:** Supports **11 Indian languages**: Assamese (`as`), Bengali (`bn`), Gujarati (`gu`), Hindi (`hi`), Kannada (`kn`), Malayalam (`ml`), Marathi (`mr`), Odia (`or`), Punjabi (`pa`), Tamil (`ta`), Telugu (`te`).
- **Remote Code Execution:** **`required`**. Documented upstream loading mandates `trust_remote_code=True` because the model implements a custom, non-upstreamed Diffusion Transformer (`modeling_indicf5.py`).
- **ethical_use_policy:** Upstream model card explicitly mandates an **explicit-permission requirement for voice cloning** (cloning without speaker consent is prohibited).
- **Dependency License:** Upstream F5-TTS base dependencies and PyTorch.
- **VEYLIX_internal_policy:** Decoupled internal ethical usage review and Project Owner approval required. Admitted to **`CALIBRATION_PLANNING`** (`CAL_FIT`), strictly conditional upon formal Gate 2A authorization.

---

### 4.2 ai4bharat/vits_rasa_13
- **repository:** `ai4bharat/vits_rasa_13`
- **revision:** `6b32149b109dc0bfca3c6e949ffb675d0458fae8`
- **full_commit_sha:** `6b32149b109dc0bfca3c6e949ffb675d0458fae8`
- **revision_resolution_status:** `RESOLVED`
- **revision_file:** `models.py`
- **revision_verified:** `TRUE`
- **declared_repository_license:** `NOT_DECLARED` (No root `LICENSE` file)
- **declared_model_license_metadata:** `CC-BY-4.0` (HF model card metadata declares CC-BY-4.0)
- **artifact_specific_license_scope:** `NOT_SEPARATELY_ESTABLISHED` (Delivery rights scope not separately proven by upstream primary documentation)
- **code_license:** **`UNKNOWN`**. The upstream custom code license is **not sufficiently proven** by primary-source evidence. External ONNX exporters, downstream forks, or third-party wrappers cannot be accepted as evidence for upstream custom code licensing.
- **dataset_license:** Rasa Studio / IndicTTS consortium recordings.
- **access_condition:** **`gated = TRUE`** (Strict access boundary; model access requires controlled gating).
- **Languages Declared by Repository:** Declares **13 languages**: Assamese, Bengali, Bodo, Dogri, Kannada, Maithili, Malayalam, Marathi, Nepali, Punjabi, Sanskrit, Tamil, Telugu. Covers **8 of 12** canonical P0-CAL target languages (`as`, `bn`, `kn`, `ml`, `mr`, `pa`, `ta`, `te`). Missing Hindi (`hi`), Gujarati (`gu`), Odia (`or`), and Urdu (`ur`). (Note: Sanskrit `sa` is supported upstream as an exploratory research probe / D6, but is not counted in the canonical 12-language P0-CAL target).
- **Remote Code Execution:** **`required`** (`remote_code = REQUIRED`). Upstream loading requires `trust_remote_code=True` to deserialize custom PyTorch VITS architecture modules (`models.py`, `commons.py`, `utils.py`).
- **Exact Revision & Artifact Hash Availability:** Pinned revision `6b32149b109dc0bfca3c6e949ffb675d0458fae8`. Upstream artifact hash is **`NOT_PUBLISHED`**; local measured hash is strictly **`NOT_ACQUIRED`**.
- **license_obligations:** `CC-BY attribution requirement`
- **ethical_use_policy:** `NOT_SEPARATELY_ESTABLISHED` (Attribution is a statutory copyright requirement under CC-BY, not a distinct ethical-use policy).
- **VEYLIX_internal_policy:**
  - **`CAL-FIT = BLOCKED until resolved`**
  - **`CAL-VERIFY = BLOCKED until resolved`**
  - *Invariant:* Do not call it acquisition-ready merely because its metadata looks clean. Both calibration lanes remain blocked until an authoritative primary source proves upstream code licensing.

---

### 4.3 ai4bharat/vits-hi-itts-base (HARD REVIEW ITEM)
- **repository:** `ai4bharat/vits-hi-itts-base`
- **revision:** `6b95b8d2b7811efea62bdfdc51e33c7d6c66cf17`
- **full_commit_sha:** `6b95b8d2b7811efea62bdfdc51e33c7d6c66cf17`
- **revision_resolution_status:** `RESOLVED`
- **revision_file:** `README.md`
- **revision_verified:** `TRUE`
- **Hard Review Finding:** The current Hugging Face model page has an **entirely empty README (0 bytes)**. The repository contains zero license files, no model card text, no usage terms, no training dataset documentation, and no architecture configuration files. The only YAML metadata present is `cardData: {"language": ["hi"]}`.
- **declared_repository_license:** `NOT_DECLARED`
- **declared_model_license_metadata:** `NOT_DECLARED`
- **artifact_specific_license_scope:** `NOT_SEPARATELY_ESTABLISHED`
- **code_license:** `UNKNOWN`
- **dataset_license:** `UNKNOWN`
- **access_condition:** `PUBLIC` (Empty metadata)
- **ethical_use_policy:** `NONE_DECLARED`
- **VEYLIX_internal_policy:** **STRICTLY BLOCKED**.
  - `CAL-FIT = BLOCKED`
  - `CAL-VERIFY = BLOCKED`
- **Operational Invariant:** **Do NOT count this model as a legally cleared second Hindi generator.**
- **Documented Missing Evidence:** Sub-finding `SC-1`: (1) Missing LICENSE file, (2) missing model card documentation, (3) missing training corpus provenance, (4) missing architecture definition and loader specification.

---

### 4.4 prathoshap/vagdhenu
- **repository:** `prathoshap/vagdhenu`
- **revision:** `0b8b7474c1899471b3d2b6a3ee919ab6c9373ebc` (Hugging Face weights repository commit)
- **full_commit_sha:** `0b8b7474c1899471b3d2b6a3ee919ab6c9373ebc`
- **revision_resolution_status:** `RESOLVED`
- **revision_file:** `README.md` (Hugging Face) / `requirements.txt` (GitHub `main`)
- **revision_verified:** `TRUE`
- **declared_repository_license:** `Apache-2.0` (HF repository card declares Apache-2.0)
- **declared_model_license_metadata:** `Apache-2.0`
- **artifact_specific_license_scope:** `Apache-2.0`
- **code_license:** `Apache-2.0`
- **dataset_license:** `single-speaker Sanskrit chant / pārāyaṇa corpus`
- **access_condition:** `PUBLIC`
- **ethical_use_policy:** Moral recitation disclaimer
- **Domain Wording & Corpus Classification:** Trained on a **single-speaker Sanskrit chant / pārāyaṇa corpus**. Upstream project and repository titles historically contain the word "Vedic", but primary source evidence confirms the operational corpus classification is classical Sanskrit chant / pārāyaṇa without verified Vedic svaras. It must not be classified as Vedic speech without dataset-level primary evidence.
- **Serialization Policy Bifurcation:**
  - **`STATIC_SERIALIZATION_POLICY_REVIEW = PASS`** — Architecture satisfies all 9 exception criteria for unsafe pickle serialization (offline container isolation, AST inspection, single unprivileged user, read-only volume, no network).
  - **`CHECKPOINT_RUNTIME_LOAD_SAFETY = NOT_YET_VERIFIED`** — Actual runtime loading of the selected checkpoint with PyTorch `weights_only=True` cannot be claimed verified until physical acquisition is authorized and the checkpoint is verified in memory.
  - *Invariant: Never mark runtime verification PASS from static inspection alone.*
- **UPSTREAM_ACQUISITION_BEHAVIOR:** Vāgdhenu setup script downloads dependencies/weights.
- **VEYLIX_RUNTIME_POLICY:** Automated runtime downloads are PROHIBITED.
- **VEYLIX_internal_policy:** Classified as **`SPECIALIZED_DERIVATIVE`**. Admitted conditionally for `CAL_VERIFY` specialized probe only; cannot serve as an independent general Hindi/Indic generator.

#### Vāgdhenu Upstream Dependency Chain Lineage:
- **VAGDHENU_DEPENDENCY_CHAIN:** **`PARTIAL`**
  *(Retained as PARTIAL because package lockfile hashes, transitive dependencies, and container dependencies remain pending Gate 2B closure).*
- **VAGDHENU_CURRENT_UPSTREAM_INDICF5_PIN:** `13f7c4d627cc10111aea8fe9c0039462cacacdc7` (proven from current GitHub Vāgdhenu `requirements.txt`)
- **VAGDHENU_HF_SNAPSHOT_INDICF5_BUILD_PIN:** `UNRESOLVED` (the HF model snapshot `0b8b7474c1899471b3d2b6a3ee919ab6c9373ebc` is a separate repository revision; exact snapshot-to-source build linkage cannot be asserted without direct build evidence)

##### A. GIT_DEPENDENCY Records:
- **IndicF5:**
  - `repository`: `ai4bharat/IndicF5`
  - `full_commit_sha`: `13f7c4d627cc10111aea8fe9c0039462cacacdc7` (pinned in Vāgdhenu upstream `requirements.txt`)
  - `revision_file`: `requirements.txt` (`git+https://github.com/ai4bharat/IndicF5.git@13f7c4d627cc10111aea8fe9c0039462cacacdc7`)
  - `license`: `MIT` (Consent terms)
  - `source`: Upstream Vāgdhenu GitHub repository `requirements.txt`
  - `role`: IndicF5 fork of F5-TTS (custom variant with specific infer_process; distinct from PyPI f5-tts)
  - *Disambiguation Note:* Standalone VEYLIX candidate IndicF5 pin is `ba85abedf18dc479a447eaa0eccbd76ab78a47d5` (Hugging Face standalone release commit). The exact git dependency specified in Vāgdhenu's upstream `requirements.txt` is `13f7c4d627cc10111aea8fe9c0039462cacacdc7`.
- **BigVGAN-v2:**
  - `repository`: `NVIDIA/BigVGAN`
  - `full_commit_sha`: `161d9a24440ef4dd0d15e4f9b8c6a0ff2efc674e`
  - `revision_file`: `LICENSE`
  - `license`: `MIT`
  - `source`: Upstream NVIDIA GitHub repository
  - `role`: Mandatory production vocoder (mel-spectrogram to audio waveform)

##### B. PACKAGE_DEPENDENCY Records (PyPI Ecosystem):
- **transformers:**
  - `package_name`: `transformers`
  - `registry`: `PyPI`
  - `exact_version`: `4.46.3`
  - `artifact_hash`: `PENDING_GATE_2B_WHEELHOUSE`
  - `license`: `Apache-2.0`
  - `lockfile_source`: Upstream Vāgdhenu `requirements.txt` (`transformers==4.46.3`)
- **accelerate:**
  - `package_name`: `accelerate`
  - `registry`: `PyPI`
  - `exact_version`: `0.34.2`
  - `artifact_hash`: `PENDING_GATE_2B_WHEELHOUSE`
  - `license`: `Apache-2.0`
  - `lockfile_source`: Upstream Vāgdhenu `requirements.txt` (`accelerate==0.34.2`)
- **vocos:**
  - `package_name`: `vocos`
  - `registry`: `PyPI`
  - `exact_version`: `0.1.0`
  - `artifact_hash`: `PENDING_GATE_2B_WHEELHOUSE`
  - `license`: `MIT`
  - `lockfile_source`: Upstream Vāgdhenu `requirements.txt` (`vocos==0.1.0`)
  - `ROLE`: `SUPPORTING DEPENDENCY`
  - `RUNTIME_ROLE`: `REQUIRES CODE-LEVEL CONFIRMATION` (supports vocos-mel feature extraction in IndicF5; BigVGAN-v2 remains mandatory production vocoder; do not imply it replaces BigVGAN-v2)
- **x-transformers:**
  - `package_name`: `x-transformers`
  - `registry`: `PyPI`
  - `exact_version`: `2.19.7`
  - `artifact_hash`: `PENDING_GATE_2B_WHEELHOUSE`
  - `license`: `MIT`
  - `lockfile_source`: Upstream Vāgdhenu `requirements.txt` (`x-transformers==2.19.7`)
- **numpy:**
  - `package_name`: `numpy`
  - `registry`: `PyPI`
  - `exact_version`: `1.26.4`
  - `artifact_hash`: `PENDING_GATE_2B_WHEELHOUSE`
  - `license`: `BSD-3-Clause`
  - `lockfile_source`: Upstream Vāgdhenu `requirements.txt` (`numpy==1.26.4`)
- **librosa:**
  - `package_name`: `librosa`
  - `registry`: `PyPI`
  - `exact_version`: `0.11.0`
  - `artifact_hash`: `PENDING_GATE_2B_WHEELHOUSE`
  - `license`: `ISC`
  - `lockfile_source`: Upstream Vāgdhenu `requirements.txt` (`librosa==0.11.0` / pinned)
- **soundfile:**
  - `package_name`: `soundfile`
  - `registry`: `PyPI`
  - `exact_version`: `UNPINNED`
  - `artifact_hash`: `PENDING_GATE_2B_WHEELHOUSE`
  - `license`: `BSD-3-Clause`
  - `lockfile_source`: Upstream Vāgdhenu supporting runtime dependency
- **huggingface_hub:**
  - `package_name`: `huggingface_hub`
  - `registry`: `PyPI`
  - `exact_version`: `UNPINNED`
  - `artifact_hash`: `PENDING_GATE_2B_WHEELHOUSE`
  - `license`: `Apache-2.0`
  - `lockfile_source`: Upstream Vāgdhenu supporting runtime dependency
- **indic-transliteration:**
  - `package_name`: `indic-transliteration`
  - `registry`: `PyPI`
  - `exact_version`: `UNPINNED`
  - `artifact_hash`: `PENDING_GATE_2B_WHEELHOUSE`
  - `license`: `MIT`
  - `lockfile_source`: Upstream Vāgdhenu supporting runtime dependency

##### C. MODEL_ARTIFACT Records:
- **Vāgdhenu Weights Checkpoint:**
  - `repository`: `prathoshap/vagdhenu`
  - `revision`: `0b8b7474c1899471b3d2b6a3ee919ab6c9373ebc` (Hugging Face weights repository commit)
  - `artifact_filename`: `pytorch_model.bin` / checkpoint `.pt`
  - `artifact_sha256`: `NOT_PUBLISHED` (upstream) / `NOT_ACQUIRED` (measured)
  - `declared_license`: `Apache-2.0`
  - `artifact_scope`: `Apache-2.0`
  - `access_condition`: `PUBLIC`

##### D. Architectural Lineage Distinction:
- **SWivid/F5-TTS:**
  - `classification`: `ARCHITECTURAL / HISTORICAL LINEAGE`
  - `role`: Foundational research architecture and mathematical DiT paradigm. It is **not** an installed runtime dependency. Vāgdhenu explicitly installs the IndicF5 fork of F5-TTS from `ai4bharat/IndicF5` (`git+https://github.com/ai4bharat/IndicF5.git@13f7c4d627cc10111aea8fe9c0039462cacacdc7`), explicitly noting in requirements that PyPI `f5-tts` crashes and is not used.

---

### 4.5 NVIDIA/BigVGAN (BigVGAN-v2)
- **repository:** `NVIDIA/BigVGAN`
- **revision:** `161d9a24440ef4dd0d15e4f9b8c6a0ff2efc674e`
- **full_commit_sha:** `161d9a24440ef4dd0d15e4f9b8c6a0ff2efc674e`
- **revision_resolution_status:** `RESOLVED`
- **revision_file:** `LICENSE`
- **revision_verified:** `TRUE`
- **declared_repository_license:** `MIT` (Repository `LICENSE` declares MIT)
- **declared_model_license_metadata:** `MIT`
- **artifact_specific_license_scope:** `MIT`
- **code_license:** `MIT`
- **dataset_license:** LibriTTS / AudioSet / universal speech training pools
- **access_condition:** `PUBLIC`
- **ethical_use_policy:** Standard MIT permissive terms
- **VEYLIX_internal_policy:** Permitted mandatory neural vocoder dependency for Vāgdhenu container execution.

---

### 4.6 bodhan-ai/indic-speak
- **repository:** `bodhan-ai/indic-speak`
- **revision:** `d4821a8a25c14cf226677f2d43a6d70a31ebfe49`
- **full_commit_sha:** `d4821a8a25c14cf226677f2d43a6d70a31ebfe49`
- **revision_resolution_status:** `RESOLVED`
- **revision_file:** `config.json`
- **revision_verified:** `TRUE`
- **declared_repository_license:** `Indic_Open_Model_License_v1.0`
- **declared_model_license_metadata:** `Indic_Open_Model_License_v1.0`
- **artifact_specific_license_scope:** `Indic_Open_Model_License_v1.0`
  - Permitted: Non-commercial research, commercial use, and self-hosting.
  - Mandatory: Attribution required ("Built with Indic-Speak from Bodhan AI / AI4Bharat").
  - Restricted: Multi-tenant SaaS hosting requires separate authorization.
- **code_license:** Custom wrapper / transformers execution script.
- **dataset_license:** Public and synthetic Indic speech datasets.
- **access_condition:** `GATED` (Contact-information agreement required).
- **ethical_use_policy & Modality Invariant:** Upstream model card explicitly states: *"No voice cloning capability in this release."* Attack family is strictly **`neural_tts`**. **It must NEVER be classified as `identity_clone`.**
- **Remote Code Execution:** **`not_required`**. Loads through native `AutoTokenizer` and `AutoModelForCausalLM` with external Vocos audio decoding.
- **Dependencies & Licenses:**
  - Llama-3.2-3B backbone: Llama 3.2 Community License.
  - SNAC neural quantizer: MIT.
  - Vocos decoder: MIT.
- **VEYLIX_internal_policy:** Admitted conditionally for **`CAL_VERIFY`** under Option B research scope.

---

### 4.7 facebook/encodec_24khz
- **repository:** `facebook/encodec_24khz` & `facebookresearch/encodec`
- **revision:** `f167384931a7428f747805125301824efaa2f10b`
- **full_commit_sha:** `f167384931a7428f747805125301824efaa2f10b`
- **revision_resolution_status:** `RESOLVED`
- **revision_file:** `config.json`
- **revision_verified:** `TRUE`
- **code_license:** **MIT** (Upstream `facebookresearch/encodec` GitHub repository)
- **declared_repository_license:** `MIT (GitHub repo facebookresearch/encodec)`
- **declared_model_license_metadata:** `NOT_DECLARED` (Hugging Face model card exposes no license declaration)
- **artifact_specific_license_scope:** `NOT_SEPARATELY_ESTABLISHED` (Secondary claims assert `CC-BY-NC-4.0`; uncertainty preserved as `UNRESOLVED` under ADR-006)
- **dataset_license:** Common Voice, AudioSet multi-source audio.
- **access_condition:** `PUBLIC` (Non-gated).
- **Remote Code Execution:** **`not_required`**. Supported via native Hugging Face class `transformers.EncodecModel`.
- **Dependency License:** PyTorch (BSD-3-Clause).
- **ethical_use_policy:** Meta AI Research terms.
- **VEYLIX_internal_policy:** Standard calibration fitting (`CAL-FIT`) or verification (`CAL-VERIFY`) is **STRICTLY PROHIBITED** due to unresolved artifact licensing. Restricted strictly to out-of-distribution acoustic robustness research (`ROBUSTNESS` / `STRESS_TEST`).

---

### 4.8 descriptinc/descript-audio-codec (DAC)
- **repository:** `descriptinc/descript-audio-codec`
- **revision:** `77548f07f2ef8c13f649dbb1e4e6b5db3ebf7a5a`
- **full_commit_sha:** `77548f07f2ef8c13f649dbb1e4e6b5db3ebf7a5a`
- **revision_resolution_status:** `RESOLVED`
- **revision_file:** `dac/model/dac.py`
- **revision_verified:** `TRUE`
- **declared_repository_license:** `MIT`
- **declared_model_license_metadata:** `MIT`
- **artifact_specific_license_scope:** `MIT`
- **code_license:** `MIT`
- **dataset_license:** DAPS / DNS Challenge / Common Voice
- **access_condition:** `PUBLIC`
- **ethical_use_policy:** Standard MIT permissive terms
- **Remote Code Execution:** **`not_applicable`** (Local pinned code execution).
- **Native Sample Rate:** 44,100 Hz.
- **VEYLIX_internal_policy:** Admitted to standard calibration (`CAL_FIT`) for `nac_resynthesis` attack family under Option B research scope.

---

### 4.9 mahwizzzz/kani-tts-400m-ur (Kani-TTS-Urdu)
- **repository:** `mahwizzzz/kani-tts-400m-ur`
- **revision:** `b30b65672d424b9bbdcf5f606ca198d0aa406323`
- **full_commit_sha:** `b30b65672d424b9bbdcf5f606ca198d0aa406323`
- **revision_resolution_status:** `RESOLVED`
- **revision_file:** `config.json`
- **revision_verified:** `TRUE`
- **declared_repository_license:** `Apache-2.0`
- **declared_model_license_metadata:** `Apache-2.0`
- **artifact_specific_license_scope:** `NOT_SEPARATELY_ESTABLISHED`
- **code_license:** `UNKNOWN`
- **dataset_license:** `UNVERIFIED`
- **access_condition:** `PUBLIC`
- **ethical_use_policy:** `NONE_DECLARED`
- **Finding:** Community model lacking verifiable training provenance and institutional maintenance (Sub-finding SC-2).
- **VEYLIX_internal_policy:** `CALIBRATION_BLOCKED` (Threat gap research probe only pending training provenance verification).

---

### 4.10 facebook/mms-tts-urd (MMS-TTS-Urdu)
- **repository:** `facebook/mms-tts-urd`
- **revision:** `74b29bb869bb9a51241103c80ffb74b830d1ca88`
- **full_commit_sha:** `74b29bb869bb9a51241103c80ffb74b830d1ca88`
- **revision_resolution_status:** `RESOLVED`
- **revision_file:** `config.json`
- **revision_verified:** `TRUE`
- **declared_repository_license:** `CC-BY-NC-4.0`
- **declared_model_license_metadata:** `CC-BY-NC-4.0`
- **artifact_specific_license_scope:** `CC-BY-NC-4.0`
- **code_license:** `MIT (Transformers codebase)`
- **dataset_license:** Non-commercial religious/literary corpus
- **access_condition:** `PUBLIC`
- **ethical_use_policy:** Meta MMS non-commercial terms
- **VEYLIX_internal_policy:** `ROBUSTNESS_PROBE_ONLY`; calibration fitting strictly barred due to non-commercial license restriction.

---

### 4.11 facebook/mms-tts-san (MMS-TTS-Sanskrit)
- **repository:** `facebook/mms-tts-san`
- **revision:** `3a7d3c907b30ef22cf2521f787e9c99ec7608226`
- **full_commit_sha:** `3a7d3c907b30ef22cf2521f787e9c99ec7608226`
- **revision_resolution_status:** `RESOLVED`
- **revision_file:** `config.json`
- **revision_verified:** `TRUE`
- **declared_repository_license:** `CC-BY-NC-4.0`
- **declared_model_license_metadata:** `CC-BY-NC-4.0`
- **artifact_specific_license_scope:** `CC-BY-NC-4.0`
- **code_license:** `MIT (Transformers codebase)`
- **dataset_license:** Non-commercial religious/literary corpus
- **access_condition:** `PUBLIC`
- **ethical_use_policy:** Meta MMS non-commercial terms
- **VEYLIX_internal_policy:** `ROBUSTNESS_PROBE_ONLY`; calibration fitting strictly barred due to non-commercial license restriction.

---

### 4.12 ai4bharat/Kathbath
- **repository:** `ai4bharat/Kathbath`
- **revision:** `UNPINNED` (Unpinned candidate entity 1 of 3)
- **full_commit_sha:** `UNRESOLVED`
- **revision_resolution_status:** `UNRESOLVED`
- **revision_file:** `README.md`, `LICENSE`
- **revision_verified:** `FALSE`
- **licensing_layers:**
  - `layer_1_repository_root_license`: `Apache-2.0` (canonical GitHub `LICENSE` file)
  - `layer_2_repository_readme_code_model_claim`: `MIT` (README claims codebase and models are released under MIT)
  - `layer_3_dataset_packaging_claim`: `CC0 1.0 Universal` (README explicitly states: "AI4Bharat licenses the actual packaging of the data under the CC0 license, waiving all copyright and related rights to the extent possible under law")
  - `layer_4_huggingface_metadata`: `CC-BY-4.0` (Hugging Face dataset card metadata tag)
  - `layer_5_secondary_portal_metadata`: `CC BY-SA 4.0` (Classified as `SECONDARY / NON-AUTHORITATIVE` evidence only; secondary portal listings, e.g. AIKosh / IndiaAI)
  - `layer_6_underlying_raw_text_rights`: Public web crawl via IndicCorp; authors note raw text rights are retained by original web authors
- **repository_licensing_scope_ambiguity:** The repository root `LICENSE` (`Apache-2.0`) vs the repository `README.md` statement claiming `MIT` for code/models represents a **`REPOSITORY-LEVEL LICENSING SCOPE AMBIGUITY`** (not an unconditional legal contradiction unless the applicable scope has been independently established). This software licensing ambiguity exists separately from dataset packaging licensing.
- **conceptual_split_and_adjudication:**
  - **`D1-LIC` (Kathbath Licensing / Rights Ambiguity):**
    - `status`: **`CONDITIONALLY_RESOLVED`**
    - `rights_scope_status`: `SCOPE_QUALIFIED (Web evidence confirms official dataset packaging and labels are CC0. AI4Bharat disclaims ownership of the underlying raw IndicCorp text. VEYLIX intended CAL use is audio-only/label-only, which does not require the underlying text rights.)`
    - `consequence`: Kathbath audio-only CAL-FIT admission is legally cleared.
  - **`D1-SPK` (Kathbath Speaker-Disjointness Requirement):**
    - `status`: **`NOT_YET_VERIFIED`**
    - `FINAL_TEST_KATHBATH_UNIQUE_SPEAKER_COUNT`: `457`
    - `manifest_breakdown`:
      - `primary_metadata_extraction`: Canonical evaluation manifest [`research/data/calibration/manifest.csv`](../research/data/calibration/manifest.csv) metadata column `speaker_group == 'kathbath_eval'` yields exactly 1,492 samples.
      - `clean_partition`: Column `noise_condition == 'clean'` within `kathbath_eval` yields 759 clean samples spanning 230 unique speakers.
      - `noisy_partition`: Column `noise_condition == 'noisy'` within `kathbath_eval` yields 733 noisy samples spanning 229 unique speakers.
      - `internal_clean_noisy_speaker_overlap`: exactly 2 speakers (`{'346', '532'}`).
      - `kathbath_union`: 457 unique Kathbath speakers across 1,492 samples ($230 + 229 - 2 = 457$).
      - `non_kathbath_population`: Metadata column `speaker_group == 'eval_mixed'` yields 558 samples spanning 1 unique speaker record (`'unannotated'`).
      - `total_FINAL_TEST_unique_speaker_ids`: 458 total speaker count field ($457 + 1 = 458$). The unannotated record cannot participate in ID-based proof until its identity is resolved.
    - `secondary_consistency_check`: Secondary path filter `audio_path.str.contains('kb_data|kathbath', case=False)` yields the exact same 1,492 samples (100% concordance with canonical metadata).
    - `exact_speaker_id_set_hash`: SHA-256 `1709ae6e302ede9c1a0ecba486a28c6832c4a541f7f4e921e62fde70aff9c85f` (457 sorted Kathbath IDs) / `ee9d1771d45a76be23badcdfb3010adc00edeb7f58716e270479de1ef6b45811` (458 total `FINAL_TEST` IDs).
    - `source_population_identifier`: `Kathbath (IndicSUPERB ASR & Speech Benchmark)`.
    - `FINAL_TEST_population_identifier`: `research/data/calibration/manifest.csv` (`split == 'FINAL_TEST'`, 2,050 samples).
    - `reproducible_command_reference`: `.venv\Scripts\python.exe -c "import pandas as pd; df=pd.read_csv('research/data/calibration/manifest.csv'); ft=df[df['split']=='FINAL_TEST']; print('Metadata extraction:', ft[ft['speaker_group']=='kathbath_eval']['speaker_id'].nunique()); print('Path match equal:', (ft['speaker_group']=='kathbath_eval').equals(ft['audio_path'].str.contains('kb_data|kathbath', case=False)))"`.
    - `D1_SPK_CANDIDATE_CALIBRATION_OVERLAP`: **`NOT_YET_VERIFIED`**
    - `required_invariant`:
      `candidate speaker IDs INTERSECT 457 known FINAL_TEST Kathbath speaker IDs = EMPTY`
    - `anti_conflation_principle`: Do not confuse the `FINAL_TEST` population count (457 Kathbath speakers + 1 unknown = 458) with candidate calibration overlap. Deterministic zero-intersection verification against the 457 known IDs is an independent partition constraint.
    - `historical_discrepancy_preservation`: Historical audit records cited 230 (clean subset in FT) or 229 (noisy subset in FT); canonical manifest reconciliation confirms total Kathbath unique speaker footprint in `FINAL_TEST` is 457.
- **consequence_narrowing:** The consequence of Blocker D1 is strictly narrowed to Kathbath CAL-FIT admission; it does not claim that all Indic genuine speech is blocked.
- **declared_repository_license:** `Apache-2.0 (GitHub AI4Bharat/IndicSUPERB root LICENSE)`
- **declared_packaging_license:** `CC0 1.0 Universal (Packaging, transcripts, labels)`
- **declared_model_license_metadata:** `CC-BY-4.0 (Hugging Face dataset card metadata)`
- **artifact_specific_license_scope:** `CONFLICTING_METADATA (Apache-2.0 vs CC0 1.0 vs CC-BY-4.0)`
- **code_license:** `UNRESOLVED (Apache-2.0 root vs MIT README claim)`
- **dataset_license:** `CONFLICTING_CC_BY_4_0_VS_CC0`
- **access_condition:** `PUBLIC (Direct object store) / 401 GATED (Hugging Face endpoint)`
- **adjudication_outcome:** `BLOCKED` (D1-LIC is BLOCKED; D1-SPK is NOT_YET_VERIFIED).
- **VEYLIX_internal_policy:** `BLOCKED` (Blocker D1; Kathbath CAL-FIT admission blocked; physical acquisition prohibited under Gate 2A).

---

### 4.13 Sushrota Candidate Entities (Separated Identities)

#### A. Sushrota Dataset (`prathoshap/sushrota-sanskrit-asr-data`)
- **entity_type:** `dataset`
- **canonical_id:** `prathoshap/sushrota-sanskrit-asr-data`
- **canonical_url:** `https://huggingface.co/datasets/prathoshap/sushrota-sanskrit-asr-data`
- **repository:** `prathoshap/sushrota-sanskrit-asr-data`
- **revision:** `UNPINNED` (Unpinned candidate entity 2 of 3)
- **full_commit_sha:** `UNRESOLVED`
- **revision_resolution_status:** `UNRESOLVED`
- **revision_file:** `README.md`
- **revision_verified:** `FALSE`
- **features_schema:** `audio, text, duration, source` (4 fields; categorical source: `scholar`, `recitation_corpus`, `tts_aug`, `flywheel`)
- **dataset_declared_license:** `CC-BY-4.0`
- **dataset_license_status:** `DECLARED_CC-BY-4.0`
- **artifact_specific_scope:** `NOT_SEPARATELY_ESTABLISHED`
- **speaker_metadata_status:** `UNVERIFIED_NO_SPEAKER_IDS (Schema contains no speaker_id column; speaker-disjointness cannot be established from currently published metadata alone)`
- **data_purity_status:** `MIXED_SOURCE (The dataset is mixed-source and cannot be treated wholesale as bona-fide human speech for CAL-FIT because the published dataset contains a documented synthetic tts_aug subset)`
- **consent_scope_finding:** Published documentation does not establish that the consent scope specifically includes anti-spoofing / voice-biometric / fraud-risk evaluation.
- **CALIBRATION_ADMISSION:** `BLOCKED` (Not admissible as a whole for CAL-FIT under current VEYLIX governance)
- **adjudication_outcome:** `BLOCKED` (The dataset is mixed-source and cannot be treated wholesale as bona-fide human speech for CAL-FIT because the published dataset contains a documented synthetic `tts_aug` subset, and speaker-disjointness cannot be established from currently published metadata alone).
- **sanskrit_sourcing_paths:**
  - *Path A:* Kathbath Sanskrit partition (contingent on D1 resolution and deterministic zero-intersection speaker verification).
  - *Path B1:* Vāksañcayaḥ (IIT Bombay candidate; explicit internal vs cross-dataset disjointness required).
  - *Path C:* Formal Sanskrit exclusion from CAL-FIT (fallback calibration scope: 11-language fallback calibration scope).
- **VEYLIX_internal_policy:** `BLOCKED` (Blocker D6; path selection among Path A, Path B1, and Path C pending Project Owner authorization).

#### B. Sushrota Associated ASR Model (`prathoshap/sushrota-sanskrit-asr`)
- **entity_type:** `asr_model`
- **canonical_id:** `prathoshap/sushrota-sanskrit-asr`
- **canonical_url:** `https://huggingface.co/prathoshap/sushrota-sanskrit-asr`
- **repository:** `prathoshap/sushrota-sanskrit-asr`
- **revision:** `UNPINNED` (Unpinned candidate entity 3 of 3)
- **full_commit_sha:** `UNRESOLVED`
- **revision_resolution_status:** `UNRESOLVED`
- **revision_file:** `config.json`
- **revision_verified:** `FALSE`
- **license:** `UNRESOLVED`
- **scope:** `SPEECH_RECOGNITION_EVALUATION`
- **speaker_metadata_status:** `NOT_APPLICABLE_MODEL_ENTITY`
- **Finding:** Speech-to-text recognition model trained on sushrota ASR data; zero audio synthesis or spoof generation capability.
- **VEYLIX_internal_policy:** `OUT_OF_SCOPE_NON_GENERATOR` (Excluded from calibration and evaluation pools).

---

### 4.14 Vāksañcayaḥ — IIT Bombay (`IIT-Bombay/vaksancayah`)
- **entity_type:** `dataset`
- **canonical_id:** `IIT-Bombay/vaksancayah`
- **repository:** `IIT-Bombay/vaksancayah`
- **claim:** Comprehensive Sanskrit speech corpus candidate for bona-fide human Sanskrit genuine speech evaluation.
- **source_type:** Official academic repository / publication, IIT Bombay
- **authoritative_publication:** `2021.findings-acl.447`
- **publication_title:** "Automatic Speech Recognition in Sanskrit: A New Speech Corpus and Modelling Insights"
- **doi:** `10.18653/v1/2021.findings-acl.447`
- **scale:** >78 hours Sanskrit speech; 45,953 sentences; 27 unique speakers
- **partition_structure:** Formally structured into speaker-disjoint train, dev (validation), test, and out-of-distribution (OOD) partitions
- **INTERNAL_CORPUS_SPEAKER_DISJOINTNESS:** `VERIFIED` (Proven by the 2021 ACL publication across internal train/dev/test/OOD partitions)
- **CROSS_DATASET_FINAL_TEST_DISJOINTNESS:** `NOT_PROVEN` (Internal split disjointness does not prove zero speaker collision with FINAL_TEST; cross-dataset collision assessment required where authoritative speaker identity mappings exist)
- **speaker_disjointness_distinction:** The publication/corpus documentation establishes **`INTERNAL_CORPUS_SPEAKER_DISJOINTNESS`** across its internal train/dev/test/OOD splits. This does **not** automatically establish **`CROSS_DATASET_FINAL_TEST_SPEAKER_DISJOINTNESS`**. Acoustic embedding similarity (e.g. x-vectors or d-vectors) is biometric context only and must never be treated as ground-truth identity.
- **declared_license:** `CC BY-NC 4.0` (Creative Commons Attribution-NonCommercial 4.0 International)
- **LICENSE_EVIDENCE_SOURCE:** `official IIT Bombay corpus page` (primary evidence; not relying solely on secondary portals)
- **RESEARCH_USE_SCOPE:** `candidate / requires rights audit`
- **COMMERCIAL_USE_SCOPE:** `NOT CLEARED UNDER CC BY-NC 4.0 unless separately licensed`
- **status:** `CANDIDATE / NOT CLEARED`
- **adjudication_finding:** High acoustic quality with internal speaker partitioning, but governed by non-commercial restrictions (`CC BY-NC 4.0`).
- **required_audit_prerequisites:**
  1. *Rights / Use Scope:* Formal verification of whether non-commercial license permits standard VEYLIX calibration or restricts it to academic robustness benchmarking (`RESEARCH_USE_SCOPE` vs `COMMERCIAL_USE_SCOPE`).
  2. *Commercial Compatibility:* Legal impact on downstream VEYLIX commercial production models; commercial use not cleared under CC BY-NC 4.0 unless separately licensed.
  3. *Exact Artifact Identity & Version:* Resolution of canonical repository URL, exact commit SHA, and manifest verification.
  4. *Cross-Dataset Speaker Collision Assessment:* Cross-dataset speaker collision assessment; deterministic zero-intersection is required only where authoritative speaker identity mappings are available (do not substitute acoustic embeddings as ground truth).
  5. *Recording / Bona-Fide Provenance:* Verify the selected release/partition contains no synthetic or re-synthesized speech and document the recording provenance (do NOT state 100% human methodology proven without partition-level audit).
  6. *Reproducibility / Artifact Hash:* Pre-acquisition packaging, cryptographic checksum verification, and artifact hash tracking.
- **negative_corpus_finding:** No currently identified OpenSLR/Common Voice Sanskrit source has yet been admitted into the VEYLIX candidate pool with sufficient evidence for the required speaker-disjoint, bona-fide, rights-cleared calibration role.
- **sanskrit_sourcing_paths:**
  - *Path A:* Kathbath Sanskrit partition (contingent on D1 resolution and deterministic zero-intersection speaker verification).
  - *Path B1:* Vāksañcayaḥ (IIT Bombay candidate; explicit internal vs cross-dataset disjointness required).
  - *Path C:* Formal Sanskrit exclusion from CAL-FIT (fallback calibration scope: 11-language fallback calibration scope).
- **VEYLIX_internal_policy:** `CANDIDATE_NOT_CLEARED` (Evaluated under Blocker D6 Path B1; Gate 2A remains CLOSED).
- **scope:** `CALIBRATION_CANDIDATE` (Sanskrit genuine speech evaluation candidate)
- **checked_at:** `2026-09-30T19:30:00+05:30`
- **status:** `CANDIDATE_NOT_CLEARED`

---

## 5. Generator Independence Multi-Dimensional Matrix

Claims of "100% independence", "100% independent", or "fully independent generator" are **scientifically invalid** when based solely on neural network architecture differences. 

To prevent false claims of statistical independence in calibration and evaluation pools, VEYLIX evaluates generator pairings across an **8-dimensional independence matrix**, where every dimension must be explicitly evaluated as **`PASS`**, **`FAIL`**, or **`UNKNOWN`**:

$$\text{Generator Independence} = \begin{bmatrix}
\text{architecture\_disjoint} \\
\text{implementation\_disjoint} \\
\text{training\_corpus\_disjoint} \\
\text{speaker\_disjoint} \\
\text{vocoder\_disjoint} \\
\text{dataset\_disjoint} \\
\text{organization\_disjoint} \\
\text{pipeline\_disjoint}
\end{bmatrix}$$

### 5.1 Candidate Generator Pairwise Independence Adjudication

| Generator Pair | Arch Disjoint | Impl Disjoint | Corpus Disjoint | Speaker Disjoint | Vocoder Disjoint | Dataset Disjoint | Org Disjoint | Pipeline Disjoint | Independence Adjudication |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`IndicF5` vs. `VITS-Rasa-13`** | **PASS** | **PASS** | **FAIL** | **UNKNOWN** | **FAIL** | **FAIL** | **FAIL** | **PASS** | **PARTIALLY DEPENDENT** (Architecture differs, but both share AI4Bharat IndicTTS consortium speech pools and organizational lineage). |
| **`IndicF5` vs. `Vagdhenu`** | **FAIL** | **FAIL** | **PASS** | **PASS** | **PASS** | **FAIL** | **PASS** | **FAIL** | **DEPENDENT DERIVATIVE** (Vagdhenu is directly fine-tuned from IndicF5 base weights; shares base DiT architecture and pipeline). |
| **`IndicF5` vs. `Indic-Speak`** | **PASS** | **PASS** | **UNKNOWN** | **UNKNOWN** | **PASS** | **UNKNOWN** | **PASS** | **PASS** | **PROVISIONAL INDEPENDENCE** (DiT vs Llama-3.2+SNAC; distinct organizations; training speaker disjointness unverified). |
| **`VITS-Rasa-13` vs. `Indic-Speak`** | **PASS** | **PASS** | **UNKNOWN** | **UNKNOWN** | **PASS** | **UNKNOWN** | **PASS** | **PASS** | **PROVISIONAL INDEPENDENCE** (CVAE vs Autoregressive LLM; vocoder disjoint; speaker overlap unverified). |
| **`Indic-Speak` vs. `SNAC`** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **FAIL** | **ZERO INDEPENDENCE** (SNAC is the internal neural quantizer of Indic-Speak; cannot serve as an independent generator). |
| **`IndicF5` vs. `DAC`** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **PASS** | **FULLY DISJOINT** (Attack families differ: `identity_clone` vs `nac_resynthesis`; different providers and corpora). |

### 5.2 Axiomatic Independence Invariant
$$\text{Architecture Disjointness} \quad \not\implies \quad \text{Total Generator Independence}$$
Two models with completely different neural architectures (e.g. DiT vs. VITS) that are trained on the same underlying speaker recordings share acoustic channel artifacts and phonetic distribution quirks. Therefore, true calibration independence requires multi-dimensional disjointness across all 8 fields.

---

## 6. D3-A Neural Audio Codec (NAC) 8-Codec Research Portfolio

The 8-codec portfolio maintains strict operational segregation between genuine human speech transformations and synthetic attack resynthesis:

| Codec Engine | Upstream Provider | Operative License | Native Sample Rate | Research Role | Governance Lane | Calibration Eligibility |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **`DAC`** | Descript Inc. | MIT (`77548f07f2ef8c13f649dbb1e4e6b5db3ebf7a5a`) | 44,100 Hz | Current Candidate | `STANDARD_CAL` | **ELIGIBLE (`CAL_FIT`)** |
| **`EnCodec`** | Meta AI Research | **UNRESOLVED** (Code: MIT, Artifact: undeclared) | 24,000 Hz | Robustness Only | `ROBUSTNESS` | **STRICTLY PROHIBITED** |
| **`SoundStream`** | Google Research | Proprietary / Paper | 24,000 Hz | Threat Reference | `ROBUSTNESS` | Non-calibration |
| **`SpeechTokenizer`**| Fudan / Microsoft | Apache-2.0 | 16,000 Hz | External Validation | `ROBUSTNESS` | Non-calibration |
| **`FunCodec`** | Alibaba Group | MIT | 16,000 Hz | External Validation | `ROBUSTNESS` | Non-calibration |
| **`AudioDec`** | Meta AI Research | CC-BY-NC | 24,000 Hz | Robustness Only | `ROBUSTNESS` | **STRICTLY PROHIBITED** (NC license) |
| **`SNAC`** | Hubert Siuzdak | MIT | 24,000 Hz | Component in Indic-Speak | `STANDARD_CAL` | Not independent without generation pipeline |
| **`Mimi`** | Kyutai / Moshi | Non-Commercial | 24,000 Hz | External Validation | `ROBUSTNESS` | Non-calibration |

### NAC Ground-Truth Governance Rules:
- **`codec_transformation`:** Genuine human speech $\rightarrow$ neural compression $\rightarrow$ reconstructed audio. Ground Truth = **`GENUINE`**. Governance Lane = **`ROBUSTNESS`**. (Bare codec round-trip preserves genuine identity and must **never** be labeled as spoof or identity cloning).
- **`nac_resynthesis`:** Controlled neural-codec resynthesis or generative token substitution producing synthetic speech. Ground Truth = **`SPOOF`**. Governance Lane = **`STANDARD_CAL`** or **`OOD_EVAL`**.

---

## 7. Historical vs Current Reconciliation Records

To preserve historical audit evidence while establishing unambiguous current truth:

### Record PROV-H01: EnCodec-24k License
- **Historical artifact:**
  `EnCodec license is CC-BY-NC-4.0.`
- **Current authoritative value:**
  `code_license = MIT`, `declared_model_license_metadata = NOT_DECLARED`, `artifact_specific_license_scope = NOT_SEPARATELY_ESTABLISHED`, `model_artifact_license = UNRESOLVED`.
- **Reason:**
  Empirical audit of Hugging Face repository revealed no license tag in the model card (`NOT_DECLARED`), while upstream GitHub repository is MIT. Secondary sources assert CC-BY-NC. VEYLIX strictly preserves the uncertainty as `UNRESOLVED` and bars the model from standard calibration.

### Record PROV-H02: Hindi ITTS VITS Clearance
- **Historical artifact:**
  `vits-hi-itts-base license = CC-BY-4.0; cleared as second Hindi generator.`
- **Current authoritative value:**
  `vits-hi-itts-base status = UNRESOLVED / BLOCKED; CAL-FIT = BLOCKED, CAL-VERIFY = BLOCKED.`
- **Reason:**
  Upstream Hugging Face model page has an empty README (0 bytes) and zero license declaration. In the absence of primary evidence, CC-BY-4.0 cannot be assumed. The model cannot be counted as a legally cleared second Hindi generator.

### Record PROV-H03: Vagdhenu Serialization Compliance & Upstream Behavior
- **Historical artifact:**
  `Vagdhenu serialization is verified weights_only compliant; runtime download prohibited.`
- **Current authoritative value:**
  `STATIC_SERIALIZATION_POLICY_REVIEW = PASS`; `CHECKPOINT_RUNTIME_LOAD_SAFETY = NOT_YET_VERIFIED`.
  `UPSTREAM_ACQUISITION_BEHAVIOR:` Vāgdhenu setup script downloads dependencies/weights.
  `VEYLIX_RUNTIME_POLICY:` Automated runtime downloads are PROHIBITED.
- **Reason:**
  Static inspection verifies that the architecture satisfies the 9 exception criteria for unsafe pickle. However, actual runtime execution of `torch.load(weights_only=True)` cannot be verified until Gate 2A opens and checkpoint bytes are loaded into memory. Upstream download scripts must be segregated from VEYLIX container execution policy.

### Record PROV-H04: vits_rasa_13 Upstream Code License & Ethical Policy
- **Historical artifact:**
  `vits_rasa_13 code_license = MIT; ethical_use_policy = Standard CC-BY attribution terms.`
- **Current authoritative value:**
  `code_license = UNKNOWN`, `declared_model_license_metadata = CC-BY-4.0`, `artifact_specific_license_scope = NOT_SEPARATELY_ESTABLISHED`, `gated = TRUE`, `license_obligations = CC-BY attribution requirement`, `ethical_use_policy = NOT_SEPARATELY_ESTABLISHED`, `CAL-FIT = BLOCKED until resolved`, `CAL-VERIFY = BLOCKED until resolved`.
- **Reason:**
  Primary upstream repository evidence does not specifically prove custom code licensing. Third-party forks, ONNX exporters, or wrappers cannot be accepted as evidence for upstream licensing. Model artifact license scope is not separately established. Attribution is a statutory copyright obligation under CC-BY, not a distinct ethical-use policy.

### Record PROV-H05: Sushrota Identity & Licensing Separation
- **Historical artifact:**
  Unsupported single entity representation under unverified GitHub handle.
- **Current authoritative value:**
  Separated into two distinct canonical entities:
  1. Dataset: `prathoshap/sushrota-sanskrit-asr-data` (`dataset_declared_license = CC-BY-4.0`, `dataset_license_status = DECLARED_CC-BY-4.0`, `speaker_metadata_status = UNVERIFIED_NO_SPEAKER_IDS`, `CALIBRATION_ADMISSION = BLOCKED_D6`).
  2. Model: `prathoshap/sushrota-sanskrit-asr` (`entity_type = asr_model`, `scope = SPEECH_RECOGNITION_EVALUATION`, `status = OUT_OF_SCOPE_NON_GENERATOR`).
- **Reason:**
  Primary source verification reveals that Sushrota consists of an ASR speech dataset on Hugging Face and an associated speech-to-text recognition model. The dataset page explicitly declares CC-BY-4.0; the blocker is lack of verified speaker metadata schema (`speaker_metadata_status = UNVERIFIED_NO_SPEAKER_IDS`), not licensing declaration.

### Record PROV-H06: Vāgdhenu Dependency Lineage & IndicF5 Pin
- **Historical artifact:**
  `VAGDHENU_DEPENDENCY_CHAIN = COMPLETE; pins IndicF5 ba85abedf18dc479a447eaa0eccbd76ab78a47d5.`
- **Current authoritative value:**
  `VAGDHENU_DEPENDENCY_CHAIN = PARTIAL`; `VAGDHENU_CURRENT_UPSTREAM_INDICF5_PIN = 13f7c4d627cc10111aea8fe9c0039462cacacdc7` (in upstream GitHub requirements.txt); `VAGDHENU_HF_SNAPSHOT_INDICF5_BUILD_PIN = UNRESOLVED`.
- **Reason:**
  The `13f7c4d627cc10111aea8fe9c0039462cacacdc7` pin is proven from current GitHub Vāgdhenu `requirements.txt`. The Hugging Face model snapshot `0b8b7474c1899471b3d2b6a3ee919ab6c9373ebc` is a separate repository revision; exact snapshot-to-source build linkage cannot be claimed without evidence. Standalone VEYLIX candidate IndicF5 pin remains `ba85abedf18dc479a447eaa0eccbd76ab78a47d5`. Supporting packages: `librosa = 0.11.0`, while `soundfile = UNPINNED`, `huggingface_hub = UNPINNED`, and `indic-transliteration = UNPINNED`.

### Record PROV-H07: Revision Coverage Accounting
- **Historical artifact:**
  `FULL_REVISION_SHA_COVERAGE = COMPLETE.`
- **Current authoritative value:**
  `REVISION_SHA_COVERAGE_FOR_PINNABLE_ENTITIES = COMPLETE`, `UNPINNED_ENTITIES_REMAIN = 3`, `OVERALL_REVISION_COVERAGE = PARTIAL`.
- **Reason:**
  All pinnable candidates have verified 40-character SHAs. However, three entities (`ai4bharat/Kathbath`, `prathoshap/sushrota-sanskrit-asr-data`, and `prathoshap/sushrota-sanskrit-asr`) remain unpinned pending canonical rights resolution and dataset lock.

### Record PROV-H08: Acquisition Terminology Precision
- **Historical artifact:**
  `Physical Downloads = ZERO.`
- **Current authoritative value:**
  `MODEL_ARTIFACT_ACQUISITION = ZERO`, `DATASET_ARTIFACT_ACQUISITION = ZERO`, `CHECKPOINT_ACQUISITION = ZERO`, `SYNTHETIC_AUDIO_GENERATION = ZERO`, `REMOTE_DOCUMENTATION_LOOKUPS = YES`.
- **Reason:**
  Precise accounting separates byte acquisition of model weights, audio datasets, and checkpoints from network-based public documentation and repository inspection.

---

## 8. Governance Verification Scope Disclaimer

> [!IMPORTANT]
> **42/42 research governance tests passing validates the governance/specification test suite only. It does not constitute runtime, legal, artifact-integrity, or scientific-model validation.**
