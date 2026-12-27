# Project Progress

Concise handoff log to avoid rediscovering repository state between phases.

## Phase 8 — Final Engineering Audit, Documentation & Deployment Readiness

**Status**: Complete locally (target remote: `https://github.com/Shreyansh-Dev369/CodeAlpha_EmotionRecognitionFromSpeech`, branch `main`). **Public Streamlit deployment remains pending manual account authorization and model-artifact redistribution choice** (see `docs/DEPLOYMENT.md`).

### Completed work

- Audited complete repository (code quality, ML integrity, app flows, security, dependencies, git history, and PII/path hygiene); documented in `docs/FINAL_AUDIT.md`.
- Fixed real audit defects without speculative refactoring:
  - `app/streamlit_app.py`: added `_ensure_src_on_path()` so `streamlit run app/streamlit_app.py` works without `PYTHONPATH=src` on hosting platforms; called `st.cache_resource` on module-level `load_predictor_uncached`; added pre-read upload `size` check; migrated `use_container_width=True` → `width="stretch"`.
  - `app/components.py`: migrated `use_container_width=True` → `width="stretch"`; fixed caption grammar (`"Scores sum to 100%"`); distinguished `Mono`, `Stereo`, and `Multi-channel (>2 ch)`.
  - `app/visualizations.py`, `src/speechsense/utils/logging.py`, `src/speechsense/evaluation/{plots,deep_plots}.py`, `scripts/run_final_evaluation.py`: removed duplicate `mkdir`, removed dead `_apply_style` alias, fixed tuple `extent`/`rect` args and shadowed loop variable (`mypy` passes cleanly on all 5 edited files).
  - `requirements.txt` & `pyproject.toml`: pinned `scikit-learn>=1.5,<1.11` and `streamlit>=1.50`.
  - Added `packages.txt` (`libsndfile1`) for Debian/Ubuntu deployments.
  - Redacted local Windows username from Phase 1 note in `docs/PROJECT_PROGRESS.md`.
- Finalized portfolio documentation: rewrote `README.md` (all 16 sections, Mermaid diagram, validation vs test metrics cleanly separated, honest screenshot/deploy status), refreshed `docs/ARCHITECTURE.md`, `data/README.md`, `docs/DEVELOPMENT.md`, `docs/MODEL_CARD.md`, and added `docs/DEPLOYMENT.md` + `docs/FINAL_AUDIT.md`.
- Verified deployment footprint: `model.joblib` (`1,332,009` B, SHA-256 `57e874f3ad37c71746acdab2cda2473cf93a52b4046b3a44312431f5d2933f3b`), `model_manifest.json` (`7,112` B), peak app RSS **`297.5 MB`**, cold CPU infer `761.6–810.0 ms`, warm CPU infer `23.5–30.4 ms`. Noted `librosa 1.1.0` requires Python `>=3.13` (`3.12` resolves `0.11.x`).

### Final validation results

- `ruff check .` → `All checks passed!` (exit `0`)
- `ruff format --check .` → `62 files already formatted` (exit `0`)
- `pytest --basetemp=".tmp_audit\pytest_final"` → `77 passed, 86 warnings in 7.72s` (exit `0`)
- Clean-env `AppTest` & headless HTTP check (`PYTHONPATH=""`, port `8507`) → `FINAL_CLEAN_APPTEST_OK`, `/_stcore/health` `200 ok`, `/` `200`, zero `use_container_width` warnings.
- CPU inference smoke test (`Actor_14/03-01-01-01-01-01-14.wav`) → `neutral [01]` (`0.346337`), deterministic repeat match, load `72.3 ms`, cold `761.59 ms`, warm `23.53 ms`.
- Security/CVE scanners (`pip-audit`/`safety`/`bandit`) were **not installed** locally; not executed.

### Post-release fix — Track final inference bundle for Streamlit Cloud

- Live Streamlit deployment reported `MODEL MISSING` because `artifacts/final_model/model.joblib` and `artifacts/final_model/model_manifest.json` were excluded by `.gitignore`.
- Added narrow `.gitignore` exceptions allowing **only** those two verified files (`1.34 MB` total; SHA-256 `57e874f3ad37c71746acdab2cda2473cf93a52b4046b3a44312431f5d2933f3b` and `dd0a7c985a5363e42be647a4f60f7ff08af27930af3789bd9c2df6e2e53561af`; CC BY-NC-SA 4.0 non-commercial educational attribution). All other artifacts, datasets, and checkpoints remain ignored.

### Remaining manual steps

1. Reboot / redeploy the Streamlit Community Cloud app from `main` (Python `3.13` recommended; `3.12` supported).
2. Run the post-deploy verification checklist in `docs/DEPLOYMENT.md` (valid upload, invalid upload, logs, no disk persistence) and add the verified live URL to `README.md`.
3. Optional: run `pip-audit -r requirements.txt` and migrate `SVC(probability=True)` to `CalibratedClassifierCV(SVC(), ensemble=False)` before `scikit-learn 1.11`.

---

## Phase 1 — Foundation, Architecture & Design Direction

**Status**: Complete (local). Remote push pending GitHub remote configuration.

### Completed work

- Initialized Git locally on branch `main` (workspace directory was empty with no existing `.git`).
- Created modular `src/speechsense/` layout separating `config`, `utils`, `exceptions`, and planned domain packages (`data`, `audio`, `features`, `models`, `evaluation`, `inference`).
- Added stdlib-only environment-driven settings (`Settings`, `get_settings`, `resolve_project_root`), RAVDESS 8-class constants, logging configuration, and opportunistic `set_global_seed()` helper.
- Added minimal lazy-import Streamlit stub (`app/streamlit_app.py`) with no fake UI or unimplemented pipelines.
- Separated dependencies: `requirements-dev.txt` (pytest, ruff), `requirements.txt` (core audio, ML, plotting, Streamlit), and `pyproject.toml` `[project.optional-dependencies].train` (PyTorch).
- Added `.gitignore` excluding datasets, audio files, model binaries, caches, `.env`, and generated artifacts.
- Added `.github/workflows/tests.yml` running `ruff check .`, `ruff format --check .`, and `pytest` on Python `3.12`.
- Wrote `tests/test_project_structure.py` (20 test cases covering imports, structure, CWD-independent paths, env overrides, config validation, taxonomy, logging, and seed reproducibility).
- Added `README.md`, `data/README.md`, `docs/ARCHITECTURE.md`, `docs/DEVELOPMENT.md`, `docs/DESIGN_SYSTEM.md`, and this progress log.

### Environment snapshot

- OS: Windows
- Local Python: `3.14.6` (64-bit)
- Repo target: `requires-python = ">=3.11,<3.15"`, `.python-version = 3.12` (CI/hosting portability)
- Already installed locally (no packages installed during Phase 1): `numpy 2.5.2`, `pandas 3.0.5`, `scipy`, `scikit-learn 1.9.0`, `torch 2.14.0+cpu`, `PyYAML 6.0.3`, `pytest 9.1.1`, `ruff 0.16.3`
- Not installed locally yet: `librosa`, `soundfile`, `matplotlib`, `streamlit`

### Validation results

Commands executed after formatting:

- `python -m ruff check .` → `All checks passed!` (exit 0)
- `python -m ruff format --check .` → `16 files already formatted` (exit 0)
- `python -m pytest -v --basetemp="<scratch>/pytest_tmp"` → `20 passed in 1.51s` (exit 0)

Local environment note: default `pytest` `tmp_path` failed with `PermissionError` on the system temporary directory (`%LOCALAPPDATA%\Temp\pytest-of-<user>`); passing `--basetemp` to a writable directory resolved it without modifying test code or host permissions.

### Git status & commits

- Branch: `main`
- Remote: **none configured** (workspace had no `.git` and no `origin`; no remote invented, no push attempted).
- Commit 1: `8e67077117bd73df15b8a00e9f669677d65c0d83` (`chore: establish SpeechSense project foundation`)
- Commit 2: `0b2c8fdbc83e9828f77737f9d6f6abccf33f7397` (`docs: define project architecture and design direction`)

### Key architecture decisions

- Zero third-party runtime dependencies in the foundation layer (`dataclasses` + stdlib instead of Pydantic).
- PyTorch separated behind `[train]` extra; CPU (`"cpu"`) is the default device.
- No TensorFlow, databases, external tracking servers, or placeholder future modules.
- Speaker-independent splitting (by RAVDESS `actor_id`) planned from the start.
- Dark editorial audio-laboratory UI direction (`#0F1214` / `#161A1D` / `#ECE7DC` / `#C6E05E`) with verified WCAG 2.2 AA contrast ratios and a companion light report palette (`#F6F3EC`).

### Outstanding items

- Connect the real GitHub `origin` remote (`CodeAlpha_EmotionRecognitionFromSpeech`) and push `main` once provided/configured.
- Verify exact Zenodo Creative Commons / redistribution wording on record `1188976` prior to downloading RAVDESS.
- Install `librosa`, `soundfile`, `matplotlib` (with `numba>=0.63` on Python 3.14) when Phase 2/4 requires them.

### Exact next phase

**Prompt 08/08 — Final QA, packaging, deployment readiness, and presentation polish**.

---

## Phase 7 — Interactive Streamlit Audio Laboratory Application

**Status**: Complete locally (live visual QA verified on desktop `1280×800` and mobile `390×844`; server stopped after QA; not deployed). Remote push still pending GitHub `origin` remote.

### Completed work

- Added editorial dark-laboratory Streamlit theme (`.streamlit/config.toml`, `app/theme.py`) strictly following `docs/DESIGN_SYSTEM.md` (`#0F1214` / `#161A1D` / `#ECE7DC` / `#C6E05E`, `IBM Plex Sans` + `IBM Plex Mono`, hairline rules, `<= 4px` radii, responsive `< 900px` collapse, `prefers-reduced-motion`).
- Separated app modules cleanly:
  - `app/validation.py`: in-memory `.wav` (primary), `.flac`, `.ogg` validation (`<= 10 MB`, `<= 5.5 s`, silence `< 1e-5` peak, decode/NaN safety, zero disk persistence, SHA-256 fingerprint).
  - `app/service.py`: cached `SpeechSensePredictor` loader, single-pass `analyze_uploaded_audio()` (`analyze_waveform()` added to `src/speechsense/inference/pipeline.py`), low-margin ambiguity note builder.
  - `app/visualizations.py`: real dark-laboratory Matplotlib plots (waveform envelope, fixed-reference `magma` Log-Mel spectrogram, ranked 8-class uncalibrated score distribution).
  - `app/components.py`: reusable UI blocks (`_render_html()` single-line sanitizer avoiding CommonMark code-block parsing, header, empty state, metadata grid, prediction readout, score table, signal plots, technical details expander, `Model & Limitations` page, always-visible responsible-use disclaimer).
  - `app/streamlit_app.py`: lazy-import entrypoint (keeps CI zero-dependency), session state keyed by SHA-256 (no duplicate inference; preserved across tab switches), explicit `Replace or remove audio` reset.
- Installed `streamlit 1.69.0` into repository `.venv` on `D:` (temp/cache redirected to `D:`).

### Visual QA issues found & fixed

1. Multi-line indented HTML in `st.markdown` triggered CommonMark `<pre>` code-block parsing on the header (causing mobile overflow) → fixed with single-line `_render_html()`.
2. Broad `footer { visibility: hidden; }` hid `.ss-disclaimer` → scoped to `footer:not(.ss-disclaimer)` and switched notice to `<div class="ss-disclaimer" role="contentinfo">`.
3. Switching `Model & Limitations` → `Analyze Audio` wiped uploader state → preserved active upload/bundle in `st.session_state` until explicitly cleared.
4. Fixed Streamlit `2.75rem` toolbar overlapped mobile `h1` → raised `.block-container` top padding (`3.25rem` desktop, `3.6rem` mobile) and hid Streamlit's `Deploy` button.

### Live QA smoke observation

- Tested with real held-out clip `Actor_14/03-01-05-01-01-01-14.wav` (`3.60 s`, `48 kHz`, mono, `397.4 KB`, `PCM_16`): predicted `Surprised [08]` (`87.4%`, warm CPU `36.7 ms` / cold `1,484.8 ms`, `311` active STFT frames), demonstrating the real Phase 6 `angry → surprised` confusion and uncalibrated confidence pattern. Verified header clearance, zero mobile horizontal overflow, and visible responsible-use notice.

### Docs, tests & commits (Phase 7)

- Added `docs/USER_GUIDE.md`, `tests/test_streamlit_app.py`, updated `README.md`.
- `ruff format --check .` → `61 files already formatted` (exit 0)
- `ruff check .` → `All checks passed!` (exit 0)
- `pytest tests/test_streamlit_app.py tests/test_final_inference.py tests/test_project_structure.py -v` → `27 passed, 52 warnings in 6.62s` (exit 0; warnings are sklearn 1.9 `SVC(probability=True)` and joblib/NumPy 2.5 `array.shape`)
- Commit 1: `14696532c10ea0f41c63cae6b2c592beb8bdf38b` (`feat: build SpeechSense audio analysis interface`)
- Commit 2: `397488ff16099831d9c972a20eafdc66bfa6a15f` (`feat: integrate interactive audio prediction workflow`)
- Commit 3: `docs: add SpeechSense application user guide` (contains this update; hash reported in completion summary)
- Remote / push status: **no `origin` remote configured**; not pushed.

---

## Phase 6 — Final Evaluation, Model Comparison & Inference Packaging

**Status**: Complete locally (`svm_rbf_c1_scale_bal` locked strictly from validation Macro F1 and evaluated **exactly once** on the held-out speaker-independent test set). Remote push still pending GitHub `origin` remote.

### Validation comparison & locked winner (`split_id = c9cccf86a5bb`)

- Compared all completed models: `dummy_most_frequent` (`0.0294`), `dummy_stratified` (`0.1056`), `rf_200_dnone_s2_l1_bal` (`0.3992`), `LogMelCNN` (`0.3508`, `91,768` params), `MFCCLSTM` (`0.4008`, `170,568` params), and **`svm_rbf_c1_scale_bal` (`0.4749`, `1.33 MB`)**.
- Selected & locked **`svm_rbf_c1_scale_bal`** prior to touching test data (led every validation metric: Macro F1 `0.4749`, Bal Acc `0.4883`, Acc `0.5125`, Weighted F1 `0.4977`, OvR Macro ROC-AUC `0.8471`).

### Single-pass held-out test results (`n = 240`, `4` unseen actors: `14, 15, 17, 20`)

- **Test Macro F1**: **`0.4182`** (Val: `0.4749`, `Δ = -0.0567`)
- **Balanced Accuracy**: **`0.4375`** (`3.5×` chance `0.1250`) | **Accuracy**: `0.4292` | **Weighted F1**: `0.4238`
- **OvR Macro ROC-AUC**: `0.8226` | **ECE (10 bins)**: `0.1006` | **Brier**: `0.7153`
- Per-class test F1: `calm=0.6667`, `angry=0.5085`, `fearful=0.4857`, `surprised=0.4651`, `happy=0.4000`, `neutral=0.3333`, `disgust=0.3158`, `sad=0.1702` (weakest across both val & test).
- Per-actor test Macro F1: `14: 0.3767`, `15: 0.4109`, `17: 0.3399`, `20: 0.4136`.
- Mid-high confidence bins (`0.60–0.90`) overstate empirical accuracy (`40%–67%`); scores remain uncalibrated.

### Inference package & safety checks

- Implemented `SpeechSensePredictor` (`src/speechsense/inference/pipeline.py`): validates fingerprint, extension, corruption, silence (`peak < 1e-5`), and max duration (`5.5 s`), returning uncalibrated class scores and responsible-use disclaimer.
- Warm single-clip CPU latency: `94.95 ms` (`2.62 s` cold start). Amplitude `0.25×–2.0×` preserved `neutral` on `03-01-01-01-01-01-14.wav`; truncating to `1.5 s` flipped to `fearful`.

### Artifacts & docs

- Tracked: `docs/FINAL_EVALUATION.md`, `docs/MODEL_CARD.md`, `data/metadata/final_evaluation_summary.json`, updated `README.md`.
- Local gitignored (`artifacts/final_model/`): `model.joblib` (`1,332,009` bytes), `model_manifest.json`, `final_test_report.json`, and 3 PNG plots under `plots/`.

### Tests, lint & commits (Phase 6)

- `ruff format --check .` → `54 files already formatted` (exit 0)
- `ruff check .` → `All checks passed!` (exit 0)
- `pytest tests/test_final_inference.py tests/test_classical_baselines.py tests/test_project_structure.py -v` → `30 passed, 69 warnings in 14.22s` (exit 0; warnings are sklearn 1.9 `SVC(probability=True)` and joblib/NumPy 2.5 `array.shape`)
- Commit 1: `db181cb981c9f6cc829c2f1fe440da50f4931389` (`feat: add final model evaluation and comparison`)
- Commit 2: `23315d78416178bccdba5cabb58bf5656a8b021c` (`feat: package selected speech emotion model for inference`)
- Commit 3: `docs: document final evaluation and model limitations` (contains this update; hash reported in completion summary)
- Remote / push status: **no `origin` remote configured**; not pushed.

---

## Phase 5 — Deep Learning Implementation (CNN & LSTM)

**Status**: Complete locally (both compact PyTorch models trained on CPU against `split_id=c9cccf86a5bb`; test partition untouched; strict `weights_only=True` checkpoint reloads verified). Remote push still pending GitHub `origin` remote.

### Architectures & training pipeline

- `LogMelCNN` (`src/speechsense/models/deep.py`): 4-block 2D CNN (`1→16→32→64→96`) over `(1, 64, 474)` Log-Mel spectrograms with padding-aware masked temporal mean+max pooling (`91,768` trainable params).
- `MFCCLSTM` (`src/speechsense/models/deep.py`): 2-layer bidirectional LSTM (`hidden_size=64`) over `(474, 40)` MFCC sequences with exact padding-invariant `temporal_downsample=2` stride (`T=237`, `~23.2 ms` step), `pack_padded_sequence`, final valid hidden states + masked mean pooling (`170,568` trainable params).
- Dataset & trainer (`src/speechsense/data/deep_datasets.py`, `src/speechsense/models/trainer.py`, `scripts/train_deep_models.py`): train-only masked per-channel normalization, train-only inverse-frequency class weights (`neutral=1.776`), mild training-only augmentation, `AdamW(lr=1e-3, wd=1e-2)`, `ReduceLROnPlateau`, early stopping (`patience=10`) on validation Macro F1, pure-primitive `.pt` metadata (`weights_only=True`).

### Actual validation results (test set `n=240` untouched)

| Model | Params | Best / Done ep | Train time (CPU) | Val Macro F1 | Balanced Acc | Accuracy | OvR Macro ROC-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_stratified` (Ph 4) | — | — | — | 0.1056 | 0.1094 | 0.1083 | 0.4908 |
| `rf_200_dnone_s2_l1_bal` (Ph 4) | — | — | — | 0.3992 | 0.4258 | 0.4500 | 0.8393 |
| **`svm_rbf_c1_scale_bal` (Ph 4)** | — | — | — | **0.4749** | **0.4883** | **0.5125** | **0.8471** |
| `LogMelCNN` | 91,768 | 16 / 26 | 415.31 s | 0.3508 | 0.4414 | 0.4208 | 0.8327 |
| `MFCCLSTM` | 170,568 | 12 / 22 | 1,255.76 s | 0.4008 | 0.3984 | 0.4250 | 0.8079 |

- Key finding: `svm_rbf_c1_scale_bal` still leads validation Macro F1 (`0.4749`). `LogMelCNN` underfitted (`tr_loss > val_loss`, `happy` & `fearful` collapsed to `0.0` F1) yet excelled on `calm` (`0.7692`) and `neutral` (`0.4444`); `MFCCLSTM` beat RF slightly on Macro F1 (`0.4008`), overfitted after ep 12 (`tr_loss 0.96→0.45`, `val_loss 1.65→2.38`), and collapsed on `neutral` (`0.0`).
- Host note: `0.15 GB` free on `C:` / `1.4 GB` free virtual commit required releasing raw buffers and running CNN (`bs=16`) and LSTM (`bs=32`, `stride=2`) in separate CPU processes.

### Artifacts & docs

- Tracked: `docs/DEEP_LEARNING_EXPERIMENTS.md`, `data/metadata/deep_learning_experiment_summary.json`.
- Local gitignored (`artifacts/deep_learning/`): `cnn/{best_model.pt,config.json,history.json,metrics.json}`, `lstm/{best_model.pt,config.json,history.json,metrics.json}`, and 4 PNG plots under `plots/`.

### Tests, lint & commits (Phase 5)

- `ruff format --check .` → `49 files already formatted` (exit 0)
- `ruff check .` → `All checks passed!` (exit 0)
- `pytest tests/test_deep_learning.py tests/test_classical_baselines.py tests/test_project_structure.py -v` → `34 passed, 34 warnings in 19.80s` (exit 0; zero warnings from `test_deep_learning.py`)
- Commit 1: `a2bdd5588fc172167cdd49e9faa03cae83c75fbf` (`feat: implement CNN and LSTM speech classifiers`)
- Commit 2: `870e2eca62e5489b1fd31468abfc362ef490404b` (`feat: add reproducible deep learning training pipeline`)
- Commit 3: `docs: record deep learning experiments and validation results` (contains this update; hash reported in completion summary)
- Remote / push status: **no `origin` remote configured**; not pushed.

---

## Phase 4 — Classical Machine Learning Baselines & Speaker-Independent Evaluation

**Status**: Complete locally (validation experiments run once across 14 candidates; test partition untouched). Remote push still pending GitHub `origin` remote.

### Feature source & validation

- Manifest: `data/metadata/ravdess_speech_manifest.csv` (`1,439` valid unique clips; `1` duplicate excluded).
- Features: `data/processed/classical_features/*.npz` (`mfcc_summary`, `160` dims: masked `mean`, `std`, `delta_mean`, `delta_std` over `40` MFCCs; `config_fingerprint=652f7f8bc59f363e`, `schema_version=1.0`).
- Checks passed: `1,439 / 1,439` matched source hashes/labels/actors, `24` actors, `0` NaN/Inf, `0` duplicates, `0` corrupted files, `1,439` temporal MFCC `(40, 474)` files verified present. Identity/metadata fields excluded from `X`.

### Speaker-independent split (`split_id = c9cccf86a5bb`, `seed = 42`)

- Saved manifest: `data/metadata/speaker_independent_split.csv` (`data/metadata/speaker_independent_split_summary.json`).
- Actor overlap: **`0`**. All `8` classes present in every partition.
  - `train`: `16` actors (`01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 13, 18, 19, 21, 23`), `n=959` (`66.64%`).
  - `val`: `4` actors (`12, 16, 22, 24`), `n=240` (`16.68%`).
  - `test` (**untouched**): `4` actors (`14, 15, 17, 20`), `n=240` (`16.68%`).
- Noted limitation: under `seed=42`, all `4` validation actors are even-numbered (female in RAVDESS coding), while `train` is `9` odd / `7` even and reserved `test` is `2` odd / `2` even. Split retained unchanged to avoid post-hoc bias.

### Experiments & validation results (test set untouched)

Controlled 14-candidate suite using leakage-safe Scikit-learn Pipelines (`StandardScaler` fitted strictly on `train` for SVM; no scaler for Random Forest / Dummy):

| Model family | Best candidate | Val Macro F1 | Balanced Acc | Accuracy | OvR ROC-AUC | Fit (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Dummy | `dummy_most_frequent` | 0.0294 | 0.1250 | 0.1333 | 0.5000 | 0.017 |
| Dummy | `dummy_stratified` | 0.1056 | 0.1094 | 0.1083 | 0.4908 | 0.001 |
| SVM (RBF, scaled) | **`svm_rbf_c1_scale_bal`** | **0.4749** | **0.4883** | **0.5125** | **0.8471** | **0.756** |
| Random Forest | `rf_200_dnone_s2_l1_bal` | 0.3992 | 0.4258 | 0.4500 | 0.8393 | 1.308 |

- **Selected classical baseline**: `svm_rbf_c1_scale_bal` (`C=1.0`, `gamma="scale"`, `class_weight="balanced"`, `probability=True`).
- Key error finding: `neutral` (`F1=0.1333`), `sad` (`0.2500`), and `calm` (`0.3333`) drove most confusion (`calm→sad`: `10/32`), whereas `surprised` (`0.8116`) and `angry` (`0.6857`) performed strongly. Per-actor validation Macro F1 ranged `0.3434` (`Actor_16`) to `0.5307` (`Actor_24`).

### Artifacts & docs

- Tracked: `docs/BASELINE_EXPERIMENTS.md`, `data/metadata/speaker_independent_split.csv`, `data/metadata/speaker_independent_split_summary.json`, `data/metadata/baseline_experiment_summary.json`.
- Local gitignored (`artifacts/baselines/`): `selected_baseline_model.joblib` (`1.33 MB`), `selected_baseline_metadata.json`, `experiment_results.json`, `error_analysis.json`, and 4 PNG plots under `plots/`.
- Inference wrapper: `src/speechsense/inference/classical.py` (`ClassicalEmotionPredictor`), smoke-verified round-trip on validation sample 0.

### Remaining issues

- Configure GitHub `origin` remote and push `main`.
- `scikit-learn 1.9.0` warns that `SVC(probability=True)` is deprecated in favor of `CalibratedClassifierCV(SVC(), ensemble=False)` (removal in 1.11); `joblib 1.5.3` / `NumPy 2.5.2` emits an `array.shape` `DeprecationWarning`.
- Free space on `C:` before running `librosa`/`numba` + `torch` in one process.
- Deep learning comparisons (CNN/LSTM) and final held-out test evaluation remain pending.

### Git commits & tests (Phase 4)

- `ruff format --check .` → `42 files already formatted` (exit 0)
- `ruff check .` → `All checks passed!` (exit 0)
- `pytest tests/test_classical_baselines.py tests/test_project_structure.py -v` → `27 passed, 34 warnings in 3.21s` (exit 0; warnings are sklearn 1.9 `SVC(probability=True)` FutureWarning and joblib/NumPy 2.5 `array.shape` DeprecationWarning)
- Commit 1: `71605a32d24a214e8ace18f60e8363bd81551cca` (`feat: add speaker-independent ML evaluation pipeline`)
- Commit 2: `feat: benchmark classical speech emotion classifiers` (contains this update; hash reported in completion summary)
- Remote / push status: **no `origin` remote configured**; not pushed.

---

## Phase 3 — Audio Preprocessing, MFCC Extraction & Feature Engineering

**Status**: Complete locally (full extraction executed once across all `1,439` valid RAVDESS recordings; `0` failures). Remote push still pending GitHub `origin` remote.

### Environment note

- Drive `C:` reached `0.04 GB` free space during pip installation; created `.venv` inside the repository on `D:` with `--system-site-packages` (gitignored) and installed missing packages there with cache/temp redirected to `D:`.
- Installed versions verified: `librosa 1.1.0`, `numba 0.68.1`, `soundfile 0.14.0`, `matplotlib 3.11.2`, `soxr 1.2.0`, `numpy 2.5.2`, `scipy 1.18.1`.
- Note: `%LOCALAPPDATA%\pip\cache` holds ~`308.6 MB` (left untouched); clearing it manually would free space on `C:` and resolve Windows pagefile tightness when importing both `numba`/`llvmlite` and `torch` in a single Python process.

### Completed work

- Audio preprocessing (`src/speechsense/audio/preprocessing.py`): `AudioPreprocessConfig` (`22,050 Hz`, `soxr_hq`, mono mean downmix, optional disabled peak norm, `5.5 s` right zero-pad with `overflow_policy="error"`), `ProcessedAudio`, `load_audio()`, `preprocess_audio()`, `preprocess_waveform()`, `compute_valid_frame_count()`.
- Feature configs & extractors (`src/speechsense/features/config.py`, `extractors.py`):
  - Log-Mel: `64` Mel bands, `n_fft=1024`, `hop_length=256`, `window="hann"`, `ref=1.0`, `amin=1e-10`, `top_db=None` → `(64, 474)` `float32`.
  - MFCC: `40` coeffs derived from `log_mel` (`dct_type=2`, `norm="ortho"`) → `(40, 474)` `float32`; masked summary (`mean`, `std`, 1st-order `delta mean`, `delta std` over `valid_frames`) → `(160,)` `float32`.
  - Optional acoustic summary (separately toggleable, computed over unpadded audio): RMS, ZCR, spectral centroid, spectral bandwidth, spectral rolloff (`mean` + `std`) → `(10,)` `float32`.
- Atomic pickle-free caching (`src/speechsense/features/cache.py`): `.npz` bundles (`mfcc/`, `log_mel/`, `classical_features/`), `allow_pickle=False`, staleness checks (source hash, config fingerprint, schema version, shapes, finiteness), metadata index at `data/processed/feature_metadata.json`.
- CLI (`scripts/extract_features.py`): supports `--limit`, `--force`, `--normalize-amplitude`, `--no-optional-features`, `--plot-diagnostics`.
- Documentation: `docs/FEATURE_ENGINEERING.md` and `data/metadata/feature_extraction_report.json`.

### Actual extraction results (`config_fingerprint = 652f7f8bc59f363e`)

- Subset check (`--limit 10`): `10` processed in `5.51s`; rerun hit `10/10` cache in `0.01s`.
- Full run (`--plot-diagnostics`): `1,429` processed + `10` cached = **`1,439 / 1,439` ok**, `0` failed, `52.92s` elapsed.
- Provenance verified: `24` actors preserved, `5` stereo→mono downmixed, `1,439` resampled, `1,439` padded, `0` truncated.
- Diagnostics written (gitignored): `artifacts/diagnostics/03-01-05-01-01-01-01_{01_waveform_original,02_waveform_processed,03_mfcc,04_log_mel}.png`.

### Tests & Ruff

- `ruff format --check .` → `33 files already formatted` (exit 0)
- `ruff check .` → `All checks passed!` (exit 0)
- `pytest` (audio + features + ravdess, 36 tests) → `36 passed in 1.81s` (exit 0)
- `pytest` (`test_project_structure.py`, 20 tests) → `20 passed in 1.67s` (exit 0)
  (Ran separately because loading `llvmlite`/`numba` and `torch` in one process hit Windows `MemoryError` with `0.04 GB` free on `C:`.)

### Git commits (Phase 3)

- Commit 1: `8763ac0914341778b457086b8b3d1f3e754dcd55` (`feat: implement reusable audio preprocessing pipeline`)
- Commit 2: `feat: add MFCC and log-mel feature extraction` (contains this update; hash reported in completion summary)
- Remote / push status: **no `origin` remote configured**; not pushed.

### Outstanding items

- Connect GitHub `origin` remote (`CodeAlpha_EmotionRecognitionFromSpeech`) and push `main`.
- Free space on `C:` (e.g., user pip cache cleanup) before running PyTorch + Librosa together in one process.
- Fit any scalers strictly on training speakers only in the modelling phase; keep `actor_id` out of feature inputs.

---

## Phase 2 — RAVDESS Dataset Acquisition, Validation & Metadata Engineering

**Status**: Complete locally (raw archive verified and extracted; canonical manifest and factual validation report generated). Remote push still pending GitHub `origin` remote.

### Dataset acquisition & licence

- Official source: `https://zenodo.org/records/1188976` (`10.5281/zenodo.1188976`), info page `https://smartlaboratory.org/resources/speech-song-database-ravdess/`, paper `https://doi.org/10.1371/journal.pone.0196391`.
- Verified licence (via Zenodo API): **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**. Non-commercial and share-alike terms apply; model-weight/public-deployment implications require review before release.
- Archive: `Audio_Speech_Actors_01-24.zip` downloaded once to `data/raw/RAVDESS/` (gitignored), verified `208,468,073` bytes, MD5 `bc696df654c87fed845eb13823edef8a`, ZIP CRC readable, `1,440` WAV members, `0` unexpected members. Extracted once into `data/raw/RAVDESS/Audio_Speech_Actors_01-24/`.

### Actual validation findings

- Strict `validation_status`: **`failed`** (specifically due to 1 exact duplicate file inside the official archive; zero download, corruption, or readability errors).
- Discovered / valid unique / invalid: **`1,440` / `1,439` / `1`**.
- Duplicate pair (SHA-256 `ad066a1993793b79c21a8c77e6d4b7dc67dd7d9053efa77e1844491e3681071c`): `Actor_07/03-01-03-01-02-01-07.wav` (`valid`) and `Actor_07/03-01-03-01-02-02-07.wav` (`invalid`, `duplicate_file`). Raw files left untouched.
- Actor coverage: `24` actors (`01`–`24`); `23` actors have `60` valid unique clips, `Actor_07` has `59`.
- Emotion distribution (valid unique — **not balanced**): `neutral=96`, `calm=192`, `happy=191`, `sad=192`, `angry=192`, `fearful=192`, `disgust=192`, `surprised=192`.
- Audio format (valid unique): `48,000 Hz`, `16-bit` PCM WAV (`WAV_NONE`), `1,434` mono + **`5` stereo** (`Actor_01` x2, `Actor_05` x1, `Actor_20` x2), `0` silent, `0` hard-clipped, duration `2.94 s`–`5.27 s` (mean `3.70 s`, total `5,325.55 s`).
- Peak amplitude range: `0.006134`–`0.999146` (mean `0.17843`).
- Canonical outputs:
  - Manifest: `data/metadata/ravdess_speech_manifest.csv` (18 columns, relative POSIX paths, zero-padded `actor_id`)
  - Report: `data/metadata/ravdess_validation_report.json`
  - Dataset card: `docs/DATASET_CARD.md`

### Validation & tests

- `python -m ruff format --check .` → `25 files already formatted` (exit 0)
- `python -m ruff check .` → `All checks passed!` (exit 0)
- `python -m pytest -v --basetemp="<scratch>/pytest_tmp"` → `42 passed in 1.61s` (exit 0)
- `PYTHONPATH=src python scripts/validate_ravdess.py --download --extract` → exit `1` strictly due to the 1 `duplicate_file` in `Actor_07`.

### Git commits (Phase 2)

- Commit 1: `9b7f0f21f980655c65fd2f336330680654e19518` (`feat: add RAVDESS dataset validation pipeline`)
- Commit 2: `6e7c72773798f4a3a5162ee9e3025706a58a30c2` (`docs: document RAVDESS dataset and validation results`)
- Remote / push status: **no `origin` remote configured**; not pushed.

### Outstanding items

- Configure the real GitHub `origin` remote (`CodeAlpha_EmotionRecognitionFromSpeech`) and push `main`.
- Filter `validation_status == "valid"` and downmix the 5 stereo clips to mono during Phase 3 preprocessing.
- Install `librosa`, `soundfile`, and `matplotlib` (with `numba>=0.63` on Python 3.14) when Phase 3 begins.
- Secondary corpora (`TESS`, `EMO-DB`) remain deferred until licence/language/domain analysis is done.
