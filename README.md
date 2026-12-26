# SpeechSense

SpeechSense is a speech emotion recognition (SER) and acoustic pattern analysis project built for the CodeAlpha Machine Learning Internship. It takes speech audio as input and predicts an emotion category alongside model confidence based on acoustic patterns learned from labeled speech recordings.

This is an educational machine learning project, not a psychological or clinical diagnostic tool.

## Objective

Build a reproducible, CPU-friendly Python pipeline and interactive Streamlit application that progresses from raw speech validation through acoustic feature extraction, classical ML baselines, neural classifiers (CNN and LSTM), speaker-independent evaluation, and single-file inference.

## Current status

Phase 2 (RAVDESS dataset acquisition, validation, and metadata engineering) is complete.

- Implemented: package foundation (`src/speechsense`), environment-driven config, logging, seed helper, minimal Streamlit status stub, `.gitignore`, CI workflow, RAVDESS parser/validator (`src/speechsense/data/ravdess.py`), CLI script (`scripts/validate_ravdess.py`), unit tests (42 passing), canonical manifest (`data/metadata/ravdess_speech_manifest.csv`), validation report (`data/metadata/ravdess_validation_report.json`), and `docs/DATASET_CARD.md`.
- Acquired and verified locally (gitignored): official `Audio_Speech_Actors_01-24.zip` (`208,468,073` bytes, MD5 match) extracted to `data/raw/RAVDESS/Audio_Speech_Actors_01-24/`. Strict validator discovered `1,440` WAVs, confirmed `1,439` valid unique recordings across all `24` actors (`0` corrupted, `0` silent, `0` hard-clipped), and flagged `1` exact SHA-256 duplicate inside the official archive (`Actor_07`, `happy`).
- Not implemented yet: audio preprocessing, MFCC or mel spectrogram extraction, model training (classical ML, CNN, or LSTM), speaker-independent split files, evaluation reports, inference API, and the interactive Streamlit UI.

No models have been trained, and no benchmark metrics exist yet.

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

Once Streamlit is installed, the Phase 1 status shell can be launched with:

```bash
streamlit run app/streamlit_app.py
```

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
- [ ] Phase 3: Audio preprocessing and feature extraction (MFCC and mel spectrograms)
- [ ] Phase 4: Exploratory data analysis and speaker-independent split generation
- [ ] Phase 5: Classical ML baselines and evaluation harness
- [ ] Phase 6: PyTorch CNN and LSTM models, training tracking, and model comparison
- [ ] Phase 7: Inference layer and interactive Streamlit application
- [ ] Phase 8: Final QA, packaging, documentation polish, and presentation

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
