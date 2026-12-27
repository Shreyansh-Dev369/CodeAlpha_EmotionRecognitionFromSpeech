# Architecture

SpeechSense separates configuration, data validation, signal processing, feature extraction, modeling, evaluation, inference, and UI code so each stage runs reproducibly on CPU without pulling unrelated dependencies.

## Implemented modules

| Responsibility | Module / Path | Status |
| --- | --- | --- |
| Configuration & constants | `src/speechsense/config/settings.py` | Complete (stdlib-only) |
| Exceptions | `src/speechsense/exceptions.py` | Complete |
| Logging & seeding | `src/speechsense/utils/{logging,reproducibility}.py` | Complete |
| RAVDESS validation & manifest | `src/speechsense/data/ravdess.py`, `scripts/validate_ravdess.py` | Complete |
| Speaker-independent splitting | `src/speechsense/data/splits.py` | Complete (`split_id=c9cccf86a5bb`) |
| Deep learning datasets | `src/speechsense/data/deep_datasets.py` | Complete (train/val only) |
| Audio preprocessing | `src/speechsense/audio/preprocessing.py` | Complete (CPU, deterministic) |
| MFCC & Log-Mel extraction | `src/speechsense/features/{config,extractors,cache}.py`, `scripts/extract_features.py` | Complete (`fingerprint=652f7f8bc59f363e`) |
| Classical ML baselines | `src/speechsense/models/classical.py`, `scripts/run_classical_baselines.py` | Complete (14 candidates) |
| CNN & LSTM neural models | `src/speechsense/models/{deep,trainer}.py`, `scripts/train_deep_models.py` | Complete (`LogMelCNN`, `MFCCLSTM`) |
| Metrics, error analysis & plots | `src/speechsense/evaluation/{metrics,plots,deep_plots}.py`, `scripts/run_final_evaluation.py` | Complete (single-pass test) |
| End-to-end inference | `src/speechsense/inference/{classical,pipeline}.py` | Complete (`SpeechSensePredictor`) |
| Interactive Streamlit app | `app/{streamlit_app,validation,service,visualizations,components,theme}.py` | Complete (in-memory only) |

## End-to-end data flow

```mermaid
flowchart LR
    Raw["RAVDESS WAVs (data/raw, gitignored)"] --> Val["Integrity & Hash Validation (ravdess.py)"]
    Val --> Meta["Canonical Manifest (data/metadata)"]
    Meta --> Prep["CPU Preprocessing (22.05 kHz, mono, 5.5 s pad)"]
    Prep --> MFCC["MFCC (40, 474) & Masked Summary (160,)"]
    Prep --> Mel["Log-Mel Spectrogram (64, 474)"]
    Meta --> Split["Speaker-Independent Split (actor_id, c9cccf86a5bb)"]
    Split --> SVM["Classical Baselines (Dummy, RF, RBF SVM)"]
    Split --> LSTM["MFCCLSTM (PyTorch, stride 2)"]
    Split --> CNN["LogMelCNN (PyTorch, 4-block 2D)"]
    MFCC --> SVM
    MFCC --> LSTM
    Mel --> CNN
    SVM --> Eval["Validation Selection -> Single-Pass Test"]
    LSTM --> Eval
    CNN --> Eval
    Eval --> Pkg["Final Inference Bundle (artifacts/final_model)"]
    Pkg --> Infer["SpeechSensePredictor (pipeline.py)"]
    Infer --> App["Streamlit Audio Laboratory (app/)"]
```

## Dependency tiers

Dependencies are split so CI, inference, and training remain cleanly isolated:

- **Foundation (zero third-party runtime deps)**: `speechsense.config`, `speechsense.exceptions`, and `speechsense.utils` use only the Python standard library. NumPy and PyTorch are imported lazily inside `set_global_seed()` only when already installed.
- **Dev (`requirements-dev.txt`, `.[dev]`)**: `pytest>=8.0` and `ruff>=0.9`. This is the full set installed in GitHub Actions.
- **Core & App (`requirements.txt`, `.[core]`, `.[app]`)**: `numpy>=1.26`, `pandas>=2.2`, `scipy>=1.13`, `librosa>=0.11`, `numba>=0.63` (Python `>=3.14` marker), `soundfile>=0.12`, `scikit-learn>=1.5,<1.11`, `matplotlib>=3.9`, `joblib>=1.4`, `pyyaml>=6.0`, and `streamlit>=1.50`.
- **System audio library (`packages.txt`)**: `libsndfile1` for Debian/Ubuntu deployments (Streamlit Community Cloud, Docker, Hugging Face Spaces).
- **Training extra (`pip install -e ".[train]"`)**: `torch>=2.4`. PyTorch is not required to run inference or the Streamlit app.

No TensorFlow, database, message broker, or separate REST backend is used.

## Configuration, imports, and path handling

- `speechsense.config.settings.Settings` is a frozen dataclass validated in `__post_init__`. Invalid seed values, log levels, device strings, or label tuples raise `ConfigurationError`.
- `resolve_project_root()` reads `SPEECHSENSE_ROOT` when set (checking it exists), or derives the root from `Path(__file__).resolve().parents[3]`.
- Relative path environment overrides resolve against `project_root`, keeping behavior independent of the caller's current working directory.
- `app/streamlit_app.py` inserts the repository root and `src/` onto `sys.path` only when `app` or `speechsense` is not already importable, enabling `streamlit run app/streamlit_app.py` directly on hosting platforms without `PYTHONPATH=src`.

## Speaker-independent evaluation and leakage prevention

- `actor_id` is stored strictly as metadata in `ravdess_speech_manifest.csv` and `speaker_independent_split.csv`.
- `assert_no_metadata_features()` rejects any identity or target field from entering `X`.
- All `24` actors are partitioned into disjoint sets (`16` train / `4` val / `4` test, `0` actor overlap, `split_id=c9cccf86a5bb`).
- `StandardScaler` (for SVM), inverse-frequency class weights, and per-channel normalization stats (for CNN/LSTM) are fitted strictly on training speakers.
- Model selection used validation Macro F1 exclusively; the held-out test set (`n=240`) was evaluated exactly once (`test_evaluation_pass_count=1` in `scripts/run_final_evaluation.py`).

## In-memory inference and UI isolation

- Uploaded audio (`.wav`, `.flac`, `.ogg`, `≤ 10 MB`, `≤ 5.5 s`) is decoded via `soundfile` from `io.BytesIO`, validated for finiteness and non-silence (`peak >= 1e-5`), preprocessed via `preprocess_waveform()`, and analyzed in a single pass through `SpeechSensePredictor.analyze_waveform()`.
- Uploaded audio bytes are never written to disk and are cleared when the user selects **Replace or remove audio**.
- `model_manifest.json` stores the serialized `FeaturePipelineConfig` and SHA-256 fingerprint (`652f7f8bc59f363e`); `SpeechSensePredictor` rejects any manifest mismatch at startup.

## Reproducibility metadata

Each experiment stage writes a tracked JSON summary under `data/metadata/` recording:

- Random seed (`42`), split ID (`c9cccf86a5bb`), and disjoint actor IDs
- Git commit SHA and UTC timestamp
- Python and library versions
- Exact preprocessing and feature-extraction parameters plus fingerprint
- Validation metrics, error analysis, and (for Phase 6 only) single-pass test metrics and calibration diagnostics

Exact bitwise reproducibility is not guaranteed across different CPUs/GPUs, operating systems, or library versions (especially for PyTorch kernels).
