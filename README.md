# SpeechSense

SpeechSense is a speech emotion recognition (SER) and acoustic pattern analysis project built for the CodeAlpha Machine Learning Internship. It takes speech audio as input and predicts an emotion category alongside model confidence based on acoustic patterns learned from labeled speech recordings.

This is an educational machine learning project, not a psychological or clinical diagnostic tool.

## Objective

Build a reproducible, CPU-friendly Python pipeline and interactive Streamlit application that progresses from raw speech validation through acoustic feature extraction, classical ML baselines, neural classifiers (CNN and LSTM), speaker-independent evaluation, and single-file inference.

## Current status

Phase 1 (project foundation, architecture, and design direction) is complete.

- Implemented: package layout (`src/speechsense`), environment-driven configuration, CWD-independent path resolution, logging setup, opportunistic random seed helper, minimal Streamlit status entrypoint, `.gitignore`, dependency separation, foundation tests, GitHub Actions CI, and project documentation.
- Not implemented yet: dataset download/validation, audio loading or preprocessing, MFCC or mel spectrogram extraction, model training (classical ML, CNN, or LSTM), evaluation reports, inference API, and the interactive Streamlit UI.

No dataset has been downloaded, no models have been trained, and no benchmark metrics exist yet.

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
│   ├── raw/                    # Ignored source recordings
│   └── processed/              # Ignored manifests and extracted features
├── docs/
│   ├── ARCHITECTURE.md
│   ├── DESIGN_SYSTEM.md
│   ├── DEVELOPMENT.md
│   └── PROJECT_PROGRESS.md
├── notebooks/                  # Reserved for exploratory notebooks
├── scripts/                    # Reserved for CLI/training entrypoints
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
│   ├── data/__init__.py        # Planned: ingestion, metadata, splits
│   ├── audio/__init__.py       # Planned: validation, preprocessing
│   ├── features/__init__.py    # Planned: MFCC & mel spectrograms
│   ├── models/__init__.py      # Planned: classical ML, CNN, LSTM
│   ├── evaluation/__init__.py  # Planned: metrics & error analysis
│   └── inference/__init__.py   # Planned: prediction interface
├── tests/
│   └── test_project_structure.py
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

The dataset is not included in this repository and has not been downloaded yet. When Phase 2 begins, place raw RAVDESS speech-only recordings under `data/raw/` (or point `SPEECHSENSE_RAW_DATA_DIR` to an external location) and keep derived manifests and features under `data/processed/`. Both directories and all audio extensions are gitignored. Details are in `data/README.md`.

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
- [ ] Phase 2: Dataset acquisition, licence verification, integrity checks, and metadata indexing
- [ ] Phase 3: Exploratory data analysis and speaker-independent split generation
- [ ] Phase 4: Audio preprocessing and acoustic feature extraction (MFCC and mel spectrograms)
- [ ] Phase 5: Classical ML baselines and evaluation harness
- [ ] Phase 6: PyTorch CNN and LSTM models, training tracking, and model comparison
- [ ] Phase 7: Inference layer and interactive Streamlit application
- [ ] Phase 8: Final QA, packaging, documentation polish, and presentation

## Dataset attribution and licence

Primary planned dataset: **RAVDESS** (Ryerson Audio-Visual Database of Emotional Speech and Song), speech-only subset.

- Citation: Livingstone, S. R., & Russo, F. A. (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English.* PLoS ONE, 13(5), e0196391. https://doi.org/10.1371/journal.pone.0196391
- Canonical Zenodo record: https://zenodo.org/records/1188976 (`10.5281/zenodo.1188976`)
- Licensing note: academic/research use is permitted with attribution, while commercial licensing is handled separately by the creators. Exact Creative Commons and redistribution terms on the Zenodo record must be verified directly before downloading in Phase 2. Do not redistribute dataset files via GitHub.

Secondary datasets under consideration (TESS, EMO-DB) remain deferred until their label alignment and licensing terms are verified.

## Limitations and responsible use

- Outputs represent predicted emotion categories derived from acoustic patterns, paired with model confidence scores. They do not determine a speaker's actual internal emotional state.
- RAVDESS consists of acted North American English speech recorded in controlled studio conditions by a small set of actors. Performance on spontaneous speech, noisy microphones, other accents, or other languages is not guaranteed.
- Do not use SpeechSense for hiring, surveillance, law enforcement, medical/psychological assessment, or any decision affecting a person's rights or wellbeing.
