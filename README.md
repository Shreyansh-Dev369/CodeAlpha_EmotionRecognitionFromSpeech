# SpeechSense

SpeechSense is a speech emotion recognition (SER) and acoustic pattern analysis project built for the CodeAlpha Machine Learning Internship. It takes speech audio as input and predicts an emotion category alongside model confidence based on acoustic patterns learned from labeled speech recordings.

This is an educational machine learning project, not a psychological or clinical diagnostic tool.

## Objective

Build a reproducible, CPU-friendly Python pipeline and interactive Streamlit application that progresses from raw speech validation through acoustic feature extraction, classical ML baselines, neural classifiers (CNN and LSTM), speaker-independent evaluation, and single-file inference.

## Current status

Phases 1–7 are complete locally on branch `main` (deployment and final release validation remain for Phase 8).

- **Data & features**: `1,439` valid unique RAVDESS speech clips (`24` actors; `1` duplicate excluded), cached as Log-Mel `(64, 474)`, sequential MFCC `(40, 474)`, and masked classical `mfcc_summary` `(160,)` (`config_fingerprint=652f7f8bc59f363e`).
- **Speaker-independent split**: `data/metadata/speaker_independent_split.csv` (`split_id=c9cccf86a5bb`, `0` actor overlap: `16` train / `4` val / `4` test actors).
- **Selected model**: `svm_rbf_c1_scale_bal` (`StandardScaler` + RBF `SVC`, `1.33 MB` gitignored local artifact), selected strictly on validation Macro F1 before single-pass test evaluation.
- **Interactive web app**: editorial dark-laboratory Streamlit workspace (`app/streamlit_app.py`) with in-memory WAV/FLAC/OGG validation (`≤ 10 MB`, `≤ 5.5 s`), playback, real waveform and Log-Mel spectrogram plots, 8-class uncalibrated score chart & table, responsible-use framing, and `Model & Limitations` overview. See `docs/USER_GUIDE.md`.
- **Verified results** (experimental studio-acted speech only — see `docs/FINAL_EVALUATION.md` and `docs/MODEL_CARD.md`):

| Model | Val Macro F1 | Val Bal Acc | Val OvR AUC | Test Macro F1 | Test Bal Acc |
| --- | ---: | ---: | ---: | ---: | ---: |
| `dummy_stratified` | 0.1056 | 0.1094 | 0.4908 | — | — |
| `LogMelCNN` (`91,768` params) | 0.3508 | 0.4414 | 0.8327 | — | — |
| `rf_200_dnone_s2_l1_bal` | 0.3992 | 0.4258 | 0.8393 | — | — |
| `MFCCLSTM` (`170,568` params) | 0.4008 | 0.3984 | 0.8079 | — | — |
| **`svm_rbf_c1_scale_bal`** *(selected)* | **0.4749** | **0.4883** | **0.8471** | **0.4182** | **0.4375** |

Held-out test (`n=240`, `4` unseen actors `14, 15, 17, 20`): Accuracy `0.4292`, Weighted F1 `0.4238`, OvR Macro ROC-AUC `0.8226`, ECE `0.1006` (confidence scores are uncalibrated).

## Target emotion categories

Initial labels follow the eight RAVDESS speech emotion classes (`src/speechsense/config/settings.py`):

| RAVDESS code | Label |
| --- | --- |
| `01` | Neutral |
| `02` | Calm |
| `03` | Happy |
| `04` | Sad |
| `05` | Angry |
| `06` | Fearful |
| `07` | Disgust |
| `08` | Surprised |

## Planned technical approach

1. **Data validation and metadata indexing**: verify RAVDESS speech-only `.wav` files, extract emotion and actor identifiers from filenames, and build speaker-independent train/validation/test splits so the same speaker does not leak across splits.
2. **Audio preprocessing**: load waveforms with Librosa/SoundFile, validate duration/sample rate/integrity, normalize amplitude, and handle silence or resampling consistently on CPU.
3. **Feature extraction**: compute summary MFCC statistics for classical ML baselines and 2D time-frequency representations (MFCC sequences and log-mel spectrograms) for neural models.
4. **Modeling progression**: start with Scikit-learn baselines, then train PyTorch CNN (spectrogram input) and LSTM (sequence input) classifiers, recording hyperparameters, feature settings, split definitions, and training curves.
5. **Evaluation**: compare models on held-out speakers using macro F1, per-class precision/recall, balanced accuracy, and confusion matrices.
6. **Application**: wrap the selected model in an inference module and build the Streamlit interface following `docs/DESIGN_SYSTEM.md`.

## Technology stack

| Layer | Libraries | Dependency tier |
| --- | --- | --- |
| Runtime | Python `>=3.11,<3.15` (`.python-version`: `3.12`) | Base |
| Audio & data | NumPy, Pandas, SciPy, Librosa, Numba (`>=0.63` on 3.14), SoundFile | Core (`requirements.txt`, `.[core]`) |
| Classical ML & plots | Scikit-learn, Joblib, Matplotlib, PyYAML | Core (`requirements.txt`, `.[core]`) |
| Deep learning | PyTorch (CPU-first) | Training extra (`pip install -e ".[train]"`) |
| Interactive app | Streamlit | App (`requirements.txt`, `.[app]`) |
| Quality & CI | Pytest, Ruff, GitHub Actions | Dev (`requirements-dev.txt`, `.[dev]`) |

PyTorch is intentionally kept outside `requirements.txt` so environment checks and non-training workflows stay lightweight.

## Project structure

```text
.
├── .github/workflows/tests.yml
├── .gitignore
├── .python-version
├── app/
│   ├── __init__.py
│   └── streamlit_app.py        # Minimal status stub only (Phase 1)
├── artifacts/                  # Ignored model weights, plots, run outputs
├── configs/                    # Reserved for experiment YAML specs
├── data/
│   ├── README.md
│   ├── raw/                    # Ignored archive and extracted WAV recordings
│   ├── interim/                # Ignored temporary validated outputs
│   ├── processed/              # Ignored future processed features/splits
│   └── metadata/
│       ├── ravdess_speech_manifest.csv
│       └── ravdess_validation_report.json
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DATASET_CARD.md
│   ├── DESIGN_SYSTEM.md
│   ├── DEVELOPMENT.md
│   └── PROJECT_PROGRESS.md
├── notebooks/                  # Reserved for exploratory notebooks
├── scripts/
│   └── validate_ravdess.py     # Download (once), extract (once), and validate RAVDESS
├── src/speechsense/
│   ├── __init__.py
│   ├── exceptions.py
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py
│   ├── utils/
│   │   ├── __init__.py
│   │   ├── logging.py
│   │   └── reproducibility.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── ravdess.py          # Parser, WAV inspector, archive verifier, manifest builder
│   ├── audio/__init__.py       # Planned: validation, preprocessing
│   ├── features/__init__.py    # Planned: MFCC & mel spectrograms
│   ├── models/__init__.py      # Planned: classical ML, CNN, LSTM
│   ├── evaluation/__init__.py  # Planned: metrics & error analysis
│   └── inference/__init__.py   # Planned: prediction interface
├── tests/
│   ├── test_project_structure.py
│   └── test_ravdess_validation.py
├── pyproject.toml
├── requirements.txt
└── requirements-dev.txt
```

## Installation

Create and activate a virtual environment first.

Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install only what you need:

```bash
# Development, lint, and foundation tests only (used by CI)
pip install -r requirements-dev.txt
pip install --no-deps -e .

# Core audio, classical ML, plotting, and Streamlit dependencies
pip install -r requirements.txt

# Add PyTorch when ready for CNN/LSTM training
pip install -e ".[train]"
```

See `docs/DEVELOPMENT.md` for optional extras, Python 3.14 compatibility notes, and environment variables.

## Local development

Runtime configuration is read from environment variables by `speechsense.config.get_settings()`:

- `SPEECHSENSE_ROOT`: override repository root (must be an existing directory)
- `SPEECHSENSE_DATA_DIR`, `SPEECHSENSE_RAW_DATA_DIR`, `SPEECHSENSE_PROCESSED_DATA_DIR`
- `SPEECHSENSE_ARTIFACTS_DIR`
- `SPEECHSENSE_RANDOM_SEED` (default `42`)
- `SPEECHSENSE_LOG_LEVEL` (default `INFO`)
- `SPEECHSENSE_DEVICE` (default `cpu`)

Relative path overrides resolve against `project_root`, not the shell's current working directory.

Once Streamlit and the packaged final model (`artifacts/final_model/`) are present locally, launch the SpeechSense web application with:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

See `docs/USER_GUIDE.md` for supported formats (`WAV` primary, `FLAC`, `OGG`; max `10 MB`, max `5.5 s`), troubleshooting, and responsible-use guidance.

## Dataset preparation

Raw recordings and ZIP archives are gitignored and never committed to GitHub. To acquire and validate the official speech-only subset locally:

```bash
python scripts/validate_ravdess.py --download --extract
```

The script downloads `Audio_Speech_Actors_01-24.zip` from Zenodo only if missing, verifies size and MD5 before extracting into `data/raw/RAVDESS/Audio_Speech_Actors_01-24/`, skips extraction if `.wav` files already exist, and writes the canonical manifest (`data/metadata/ravdess_speech_manifest.csv`) and validation summary (`data/metadata/ravdess_validation_report.json`). See `data/README.md` and `docs/DATASET_CARD.md` for full details and findings (including the 1 exact duplicate inside `Actor_07` and the 5 stereo files).

## Testing and linting

Run foundation checks without installing audio or deep learning packages:

```bash
ruff check .
ruff format --check .
pytest
```

CI runs these exact checks on pushes and pull requests to `main` using Python `3.12` (`.python-version`) without downloading datasets or training models.

## Roadmap

- [x] Phase 1: Project foundation, package structure, CI, architecture, and design system
- [x] Phase 2: Dataset acquisition, licence verification, integrity checks, and metadata indexing
- [x] Phase 3: Audio preprocessing and feature extraction (MFCC and log-Mel spectrograms)
- [x] Phase 4: Speaker-independent splitting and classical ML baselines (`docs/BASELINE_EXPERIMENTS.md`)
- [x] Phase 5: PyTorch CNN and LSTM models (`docs/DEEP_LEARNING_EXPERIMENTS.md`)
- [x] Phase 6: Final comparison, single-pass held-out test evaluation, model card & inference package (`docs/FINAL_EVALUATION.md`, `docs/MODEL_CARD.md`)
- [x] Phase 7: Interactive Streamlit audio laboratory application (`app/`, `docs/USER_GUIDE.md`)
- [ ] Phase 8: Deployment, final QA, packaging, and release validation

## Dataset attribution and licence

Primary dataset: **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song), speech-only subset (`Audio_Speech_Actors_01-24.zip`).

- Creators: Steven R. Livingstone and Frank A. Russo
- Citation: Livingstone, S. R., & Russo, F. A. (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English.* PLoS ONE, 13(5), e0196391. https://doi.org/10.1371/journal.pone.0196391
- Official Zenodo record: https://zenodo.org/records/1188976 (`10.5281/zenodo.1188976`)
- Official dataset page: https://smartlaboratory.org/resources/speech-song-database-ravdess/
- Licence (verified via Zenodo API metadata): **Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)**. Attribution is required, commercial use is prohibited without a separate licence, and distributed adaptations must use the same licence. Do not redistribute dataset files via GitHub, and review licence implications before any public deployment or model-weight redistribution.

Secondary datasets (`TESS`, `EMO-DB`) are not downloaded and remain optional future external evaluation corpora pending label-mapping, language, and domain-compatibility analysis.

## Limitations and responsible use

- Outputs represent predicted emotion categories derived from acoustic patterns, paired with model confidence scores. They do not determine a speaker's actual internal emotional state.
- RAVDESS consists of acted North American English speech recorded in controlled studio conditions by a small set of actors. Performance on spontaneous speech, noisy microphones, other accents, or other languages is not guaranteed.
- Do not use SpeechSense for hiring, surveillance, law enforcement, medical/psychological assessment, or any decision affecting a person's rights or wellbeing.
