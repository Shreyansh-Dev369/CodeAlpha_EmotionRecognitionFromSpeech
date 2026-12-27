# SpeechSense

SpeechSense is a reproducible, CPU-friendly speech emotion recognition (SER) pipeline and interactive Streamlit audio laboratory built for the CodeAlpha Machine Learning Internship. It validates speech recordings, extracts acoustic representations, compares classical and neural classifiers on speaker-independent splits, and serves single-clip predictions paired with uncalibrated confidence scores.

> This is an educational machine learning project, not a psychological, medical, or clinical diagnostic tool.

## Interface preview

No application screenshots are currently committed to this repository. The Streamlit interface (`app/streamlit_app.py`) was visually verified locally in Phase 7 at desktop (`1280×800`) and mobile (`390×844`) viewports and is exercised programmatically in `tests/test_streamlit_app.py`. To preview it locally, see [Running the application](#running-the-application).

## Problem statement and intended use

Speech emotion classifiers are prone to inflated accuracy when utterances from the same speaker appear in both training and test splits. SpeechSense addresses that risk by enforcing strict `actor_id`-grouped evaluation across classical ML and PyTorch neural models on the RAVDESS speech-only corpus, then packaging the validation-selected model into a transparent local inspection tool.

**Intended use**: educational study, portfolio review, and interactive exploration of how acoustic features map to acted emotion categories. See [Limitations and responsible use](#limitations-and-responsible-use) for prohibited uses.

## Key capabilities

- **Dataset integrity indexing**: archive size/MD5/CRC verification, filename schema parsing, WAV PCM inspection, SHA-256 duplicate detection, and canonical CSV/JSON reporting (`scripts/validate_ravdess.py`).
- **Deterministic CPU audio preprocessing**: explicit stereo-to-mono downmix, `soxr_hq` resampling to `22,050 Hz`, right zero-padding to `5.5 s`, and overflow rejection (`src/speechsense/audio/preprocessing.py`).
- **Fingerprinted feature extraction**: aligned Log-Mel spectrograms `(64, 474)`, MFCC sequences `(40, 474)`, masked classical `mfcc_summary` `(160,)`, and pickle-free `.npz` caching (`allow_pickle=False`).
- **Speaker-independent evaluation**: deterministic `actor_id` partitioning (`split_id=c9cccf86a5bb`, zero actor overlap) shared identically across Dummy, Random Forest, RBF SVM, CNN, and LSTM experiments.
- **Single-pass final evaluation**: model locked strictly on validation Macro F1 and evaluated once on four unseen test actors, alongside ECE/Brier calibration diagnostics and safety probes.
- **In-memory Streamlit web app**: dark-laboratory UI with `.wav`/`.flac`/`.ogg` validation (`≤ 10 MB`, `≤ 5.5 s`), audio playback, real waveform and Log-Mel spectrogram plots, 8-class score chart/table, ambiguity caution, and `Model & Limitations` overview. Zero permanent audio storage.

## Architecture overview

```mermaid
flowchart LR
    Raw["RAVDESS WAVs (data/raw)"] --> Val["Integrity Validation (ravdess.py)"]
    Val --> Meta["Manifest & Split (data/metadata)"]
    Meta --> Prep["CPU Preprocessing (22.05 kHz, mono, 5.5 s)"]
    Prep --> MFCC["MFCC (40, 474) & Summary (160,)"]
    Prep --> Mel["Log-Mel Spectrogram (64, 474)"]
    MFCC --> Classical["Dummy / RF / RBF SVM (Scikit-learn)"]
    MFCC --> LSTM["MFCCLSTM (PyTorch, stride 2)"]
    Mel --> CNN["LogMelCNN (PyTorch, 4-block 2D)"]
    Classical --> Eval["Val Selection -> Single-Pass Test"]
    LSTM --> Eval
    CNN --> Eval
    Eval --> Bundle["Final Package (artifacts/final_model)"]
    Bundle --> Infer["SpeechSensePredictor (pipeline.py)"]
    Infer --> App["Streamlit App (app/streamlit_app.py)"]
```

See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for module boundaries, dependency tiers, and reproducibility metadata.

## Technology stack

| Layer | Libraries | Tier |
| --- | --- | --- |
| Runtime | Python `>=3.11,<3.15` (local audit: `3.14.6`; `.python-version`: `3.12`) | Base |
| Audio & signal processing | NumPy, SciPy, Pandas, Librosa, Numba (`>=0.63` on 3.14), SoundFile (`libsndfile1`) | `requirements.txt`, `packages.txt` |
| Classical ML & visualization | Scikit-learn (`>=1.5,<1.11`), Joblib, Matplotlib, PyYAML | `requirements.txt` |
| Deep learning (optional) | PyTorch (CPU-first; not required at inference/app runtime) | `pip install -e ".[train]"` |
| Web interface | Streamlit (`>=1.50`) | `requirements.txt` |
| Quality & CI | Pytest, Ruff, GitHub Actions | `requirements-dev.txt` |

## Dataset source and licence attribution

- **Corpus**: **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song), speech-only subset (`Audio_Speech_Actors_01-24.zip`).
- **Authors**: Steven R. Livingstone and Frank A. Russo (2018), *PLoS ONE*, 13(5), e0196391 — https://doi.org/10.1371/journal.pone.0196391
- **Official source**: https://zenodo.org/records/1188976 (`10.5281/zenodo.1188976`) | https://smartlaboratory.org/resources/speech-song-database-ravdess/
- **Licence**: **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)** (verified via Zenodo API). Attribution required; non-commercial use only; share-alike applies to distributed adaptations.
- **Validation summary**: `1,440` discovered WAV files (`48 kHz`, `16-bit` PCM, `1,434` mono / `5` stereo, `2.94 s`–`5.27 s`) yielded **`1,439` valid unique clips** across `24` actors after flagging `1` byte-identical duplicate in `Actor_07` (`03-01-03-01-02-02-07.wav`). Class counts are imbalanced: `neutral=96`, `happy=191`, all other six classes `192`. Raw audio is gitignored and never redistributed in this repository. See [docs/DATASET_CARD.md](docs/DATASET_CARD.md).

## Feature engineering methodology

All transformations share `FeaturePipelineConfig` (`config_fingerprint=652f7f8bc59f363e`, `schema_version="1.0"`), enforced identically offline and at inference time:

1. **Preprocessing**: mono arithmetic channel mean, `soxr_hq` resampling `48 kHz → 22,050 Hz`, `normalize_amplitude=false` (preserves expressive loudness cues), right zero-padding to `5.5 s` (`121,275` samples; `overflow_policy="error"` so clips are never silently truncated).
2. **Log-Mel spectrogram**: `64` Mel bands, `n_fft=1024`, `hop_length=256`, Hann window, fixed `ref=1.0`, `amin=1e-10`, `top_db=None` → `(64, 474)` `float32` (prevents per-sample dynamic-range drift).
3. **MFCC sequence**: `40` coefficients derived directly from `log_mel` (`dct_type=2`, `norm="ortho"`, `lifter=0.0`) → `(40, 474)` `float32`.
4. **Classical MFCC summary**: masked strictly over unpadded `valid_frames` — `mean`, `std`, 1st-order `delta_mean`, and `delta_std` across `40` MFCCs → `(160,)` `float32`. Supplemental 10-dim energy/spectral summaries are cached separately and excluded from the selected baseline.

See [docs/FEATURE_ENGINEERING.md](docs/FEATURE_ENGINEERING.md).

## Speaker-independent evaluation methodology

All models were trained and compared on the same locked actor-grouped split (`data/metadata/speaker_independent_split.csv`, `split_id=c9cccf86a5bb`, `seed=42`, **`0` actor overlap**):

| Partition | Actors | Samples | Actor IDs |
| --- | ---: | ---: | --- |
| `train` | 16 | 959 (66.6%) | `01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 13, 18, 19, 21, 23` |
| `val` *(selection)* | 4 | 240 (16.7%) | `12, 16, 22, 24` |
| `test` *(single pass)* | 4 | 240 (16.7%) | `14, 15, 17, 20` |

- `actor_id`, filename, path, hash, and label fields are explicitly blocked from `X` via `assert_no_metadata_features()`.
- `StandardScaler` (SVM), inverse-frequency class weights, and per-channel normalization stats (CNN/LSTM) are fitted strictly on training speakers.
- Primary selection metric: **Validation Macro F1** (treats all 8 classes equally despite `neutral` having half the support).
- **Test-set integrity**: `svm_rbf_c1_scale_bal` was locked prior to touching the test split, and the held-out test set was evaluated **exactly once** (`test_evaluation_pass_count=1`).

## Model architectures and experimental results

### Validation comparison (model selection — `n=240`, actors `12, 16, 22, 24`)

Test metrics are intentionally blank for non-selected models; only the locked winner was evaluated on held-out test data.

| Model | Family | Input | Params / Size | Val Macro F1 | Val Bal Acc | Val Acc | Val Weighted F1 | Val OvR AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |
| `dummy_most_frequent` | Dummy | MFCC summary (`160`) | — | 0.0294 | 0.1250 | 0.1333 | 0.0314 | 0.5000 |
| `dummy_stratified` | Dummy | MFCC summary (`160`) | — | 0.1056 | 0.1094 | 0.1083 | 0.1054 | 0.4908 |
| `LogMelCNN` | 4-block 2D CNN | Log-Mel `(1, 64, 474)` | `91,768` / `382 KB` | 0.3508 | 0.4414 | 0.4208 | 0.3446 | 0.8327 |
| `rf_200_dnone_s2_l1_bal` | Random Forest | MFCC summary (`160`) | — | 0.3992 | 0.4258 | 0.4500 | 0.4180 | 0.8393 |
| `MFCCLSTM` | 2-layer BiLSTM | MFCC seq `(474, 40)` stride 2 | `170,568` / `693 KB` | 0.4008 | 0.3984 | 0.4250 | 0.4275 | 0.8079 |
| **`svm_rbf_c1_scale_bal`** *(selected)* | **RBF SVM (scaled)** | **MFCC summary (`160`)** | **Kernel / `1.33 MB`** | **0.4749** | **0.4883** | **0.5125** | **0.4977** | **0.8471** |

See [docs/BASELINE_EXPERIMENTS.md](docs/BASELINE_EXPERIMENTS.md) (14 classical candidates) and [docs/DEEP_LEARNING_EXPERIMENTS.md](docs/DEEP_LEARNING_EXPERIMENTS.md) (CNN/LSTM curves and failure analysis).

### Final validation vs held-out test metrics (`svm_rbf_c1_scale_bal`)

| Metric | Validation (`12, 16, 22, 24`) | Held-out test (`14, 15, 17, 20`, single pass) | Δ (Test − Val) |
| --- | ---: | ---: | ---: |
| **Macro F1** *(primary)* | **0.4749** | **0.4182** | `-0.0567` |
| Balanced Accuracy | 0.4883 | 0.4375 | `-0.0508` |
| Accuracy | 0.5125 | 0.4292 | `-0.0833` |
| Macro Precision | 0.4827 | 0.4440 | `-0.0387` |
| Macro Recall | 0.4883 | 0.4375 | `-0.0508` |
| Weighted F1 | 0.4977 | 0.4238 | `-0.0738` |
| OvR Macro ROC-AUC | 0.8471 | 0.8226 | `-0.0245` |

- **Per-class test F1**: `calm=0.6667`, `angry=0.5085`, `fearful=0.4857`, `surprised=0.4651`, `happy=0.4000`, `neutral=0.3333`, `disgust=0.3158`, `sad=0.1702`.
- **Per-actor test Macro F1**: `14: 0.3767`, `15: 0.4109`, `17: 0.3399`, `20: 0.4136`.
- **Calibration diagnostic (uncalibrated pairwise Platt scaling)**: `ECE = 0.1006`, multiclass `Brier = 0.7153`. Mid-high confidence bins (`0.60–0.90`) overstate empirical test accuracy (`40%–67%`).

Full breakdown and safety probes: [docs/FINAL_EVALUATION.md](docs/FINAL_EVALUATION.md) and [docs/MODEL_CARD.md](docs/MODEL_CARD.md).

## Project structure

```text
.
├── .github/workflows/tests.yml   # CI: ruff check, ruff format --check, pytest
├── .streamlit/config.toml        # Dark theme, 10 MB upload cap, telemetry off
├── .python-version               # 3.12 baseline
├── app/                          # Streamlit UI, validation, service, plots, theme
├── artifacts/final_model/        # Tracked inference bundle (model.joblib + model_manifest.json; rest ignored)
├── data/
│   ├── README.md
│   ├── raw/                      # Gitignored RAVDESS archive & WAVs
│   ├── processed/                # Gitignored cached NPZ features
│   └── metadata/                 # Tracked manifest, split & JSON summaries
├── docs/                         # Architecture, dataset/model cards, audit & deploy guides
├── packages.txt                  # Linux apt dependency (libsndfile1)
├── pyproject.toml                # Package metadata, optional extras, Ruff/Pytest config
├── requirements.txt              # Runtime + Streamlit dependencies (no PyTorch)
├── requirements-dev.txt          # Lightweight CI/dev tools (pytest, ruff)
├── scripts/                      # Validation, extraction, training & final eval CLIs
├── src/speechsense/              # Config, data, audio, features, models, evaluation, inference
└── tests/                        # 77 unit & integration tests across 8 test modules
```

## Local setup

Create and activate a virtual environment:

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
python -m venv .venv
source .venv/bin/activate
```

Install the dependency tier you need:

```bash
# Core runtime + Streamlit web app (no PyTorch required)
pip install -r requirements.txt
pip install --no-deps -e .

# Development, lint, and foundation tests (matches CI)
pip install -r requirements-dev.txt

# Optional PyTorch extra (needed only to retrain CNN/LSTM models)
pip install -e ".[train]"
```

On Debian/Ubuntu Linux, ensure `libsndfile1` is installed (`sudo apt-get install -y libsndfile1`). See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for environment variables and Python 3.14 notes.

### Reproducing the data and packaged model locally

`artifacts/final_model/model.joblib` (`1.33 MB`) and `artifacts/final_model/model_manifest.json` (`7.1 KB`) are already included in this repository under a narrow `.gitignore` exception (CC BY-NC-SA 4.0 non-commercial educational use) so the app runs immediately after cloning. To reproduce them from scratch (raw audio stays gitignored):

```bash
python scripts/validate_ravdess.py --download --extract
python scripts/extract_features.py --plot-diagnostics
python scripts/run_classical_baselines.py
python scripts/train_deep_models.py --model cnn --batch-size 16 --num-threads 4 --epochs 30 --patience 10
python scripts/train_deep_models.py --model lstm --batch-size 32 --num-threads 4 --epochs 35 --patience 10
python scripts/run_final_evaluation.py
```

## Running the application

Once `artifacts/final_model/model.joblib` and `artifacts/final_model/model_manifest.json` exist locally:

```bash
streamlit run app/streamlit_app.py
```

`app/streamlit_app.py` automatically resolves `src/` when `speechsense` is not installed as an editable package, so `PYTHONPATH=src` is not required. See [docs/USER_GUIDE.md](docs/USER_GUIDE.md) for supported formats, limits, and troubleshooting.

## Quality checks

```bash
ruff check .
ruff format --check .
pytest
```

On Windows machines with restricted temp-directory permissions, pass `--basetemp="<writable-dir>"` to `pytest`. CI (`.github/workflows/tests.yml`) runs Ruff and Pytest on Python `3.12` using only `requirements-dev.txt`. See [docs/FINAL_AUDIT.md](docs/FINAL_AUDIT.md) for the complete Phase 8 audit record.

## Deployment status

**Not yet publicly deployed.** Streamlit Community Cloud is the recommended target (measured peak RSS `~297.5 MB` vs `~1 GB` limit; `1.33 MB` model artifact; CPU-only `~24–30 ms` warm inference). Hugging Face Spaces (Docker) is documented as the fallback.

No public URL is listed in this README until the deployed Streamlit Community Cloud app is rebooted and verified end-to-end. The required `1.34 MB` inference bundle is now committed under `artifacts/final_model/`; see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md) for deployment settings and the verification checklist.

## Limitations and responsible use

- **Experimental acoustic classification only**: predictions reflect patterns in acted RAVDESS studio speech and **do not** determine a speaker's actual emotional or mental state.
- **Modest accuracy and weak classes**: held-out test Macro F1 is `0.4182` (`sad=0.1702`, `disgust=0.3158`), with wide variance across only `4` unseen test actors.
- **Uncalibrated confidence scores**: outputs derive from pairwise Platt scaling (`ECE=0.1006`, `Brier=0.7153`) and must not be read as true probabilities.
- **Narrow domain & truncation sensitivity**: trained exclusively on 24 North American English adults reading two fixed sentences in quiet studios. Generalization to noisy rooms, consumer microphones, spontaneous speech, other accents/languages, or clipped audio is unproven.
- **Validation actor-ID parity imbalance**: under `seed=42`, all four validation actors (`12, 16, 22, 24`) were even-numbered (female in RAVDESS coding); test (`14, 15, 17, 20`) was balanced (`2` odd / `2` even). The split was retained unchanged to prevent post-hoc bias.
- **Prohibited uses**: never use SpeechSense for hiring, surveillance, law enforcement, clinical/psychological assessment, or any decision affecting a person's rights, safety, or wellbeing.

## Credits and references

- Livingstone, S. R., & Russo, F. A. (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS).* PLoS ONE, 13(5), e0196391. https://doi.org/10.1371/journal.pone.0196391
- RAVDESS Zenodo record: https://zenodo.org/records/1188976 (`CC BY-NC-SA 4.0`)
- Librosa, SoundFile, Scikit-learn, PyTorch, Matplotlib, Streamlit, Ruff, and Pytest communities.
