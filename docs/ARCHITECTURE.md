# Architecture

SpeechSense separates configuration, data management, signal processing, feature extraction, modeling, evaluation, inference, and UI code so each stage can be tested on CPU without pulling unrelated dependencies.

## Implementation boundary

Only the foundation layer (`config`, `exceptions`, `utils`, packaging, CI, minimal `app/streamlit_app.py` stub, and foundation tests) contains executable code today. The remaining subpackages inside `src/speechsense/` exist as empty namespace boundaries with docstrings describing their planned role.

| Responsibility | Module | Status |
| --- | --- | --- |
| A. Audio ingestion | `speechsense.data` | Planned (Phase 2) |
| B. Audio validation | `speechsense.audio` | Planned (Phase 2–4) |
| C. Audio preprocessing | `speechsense.audio` | Planned (Phase 4) |
| D. MFCC feature extraction | `speechsense.features` | Planned (Phase 4) |
| E. Mel spectrogram extraction | `speechsense.features` | Planned (Phase 4) |
| F. Classical ML baselines | `speechsense.models` | Planned (Phase 5) |
| G. CNN-based classification | `speechsense.models` | Planned (Phase 6) |
| H. LSTM-based classification | `speechsense.models` | Planned (Phase 6) |
| I. Model evaluation | `speechsense.evaluation` | Planned (Phase 5–6) |
| J. Prediction and inference | `speechsense.inference` | Planned (Phase 7) |
| K. Interactive application | `app/streamlit_app.py` | Minimal status stub only (Phase 7 for UI) |

## Planned data flow

```mermaid
flowchart LR
    Raw["Raw audio (data/raw)"] --> Ingest["Data indexing & validation"]
    Ingest --> Split["Speaker-independent splits (data/processed)"]
    Split --> Prep["Audio preprocessing (CPU)"]
    Prep --> MFCC["MFCC summary & sequences"]
    Prep --> Mel["Log-mel spectrograms"]
    MFCC --> Classical["Classical ML baselines (Scikit-learn)"]
    MFCC --> LSTM["LSTM classifier (PyTorch)"]
    Mel --> CNN["CNN classifier (PyTorch)"]
    Classical --> Eval["Evaluation & confusion matrices"]
    LSTM --> Eval
    CNN --> Eval
    Eval --> Artifacts["Saved artifacts & metadata (artifacts/)"]
    Artifacts --> Infer["Inference interface"]
    Infer --> App["Streamlit app"]
```

## Dependency tiers

Dependencies are split so CI and non-training workflows remain fast and minimal:

- **Foundation (zero third-party runtime deps)**: `speechsense.config`, `speechsense.exceptions`, and `speechsense.utils` use only the Python standard library. NumPy and PyTorch are imported lazily inside `set_global_seed()` only when already installed.
- **Dev (`requirements-dev.txt`, `.[dev]`)**: `pytest` and `ruff`. This is the entire dependency set installed in GitHub Actions.
- **Core (`requirements.txt`, `.[core]`, `.[app]`)**: `numpy`, `pandas`, `scipy`, `librosa`, `numba` (with Python 3.14 marker `>=0.63`), `soundfile`, `scikit-learn`, `matplotlib`, `joblib`, `pyyaml`, and `streamlit`.
- **Training extra (`pip install -e ".[train]"`)**: `torch`. Keeping PyTorch separate avoids installing deep learning wheels when only linting, inspecting metadata, or running classical audio workflows.

No TensorFlow, database, message broker, or separate REST backend is planned.

## Configuration and path handling

- `speechsense.config.settings.Settings` is a frozen dataclass validated on construction (`__post_init__`). Invalid seed values, unknown log levels, unknown device strings, or duplicate/empty label tuples raise `ConfigurationError` (which inherits from `SpeechSenseError` and `ValueError`).
- `resolve_project_root()` resolves the repository root from `SPEECHSENSE_ROOT` when set (verifying the directory exists), or from `Path(__file__).resolve().parents[3]` otherwise.
- Relative path overrides in environment variables resolve against `project_root`, ensuring behavior does not depend on the caller's current working directory.
- Secrets and personal absolute paths are excluded from source code and config defaults.

## CPU-first execution

`Settings.device` defaults to `"cpu"`. Audio loading, validation, preprocessing, feature extraction, classical ML baselines, and single-file inference must run on CPU without requiring CUDA or MPS. GPU acceleration will only be optional for PyTorch training runs when explicitly selected via configuration.

## Speaker-independent evaluation plan

RAVDESS filenames encode the actor identifier (24 actors). Random utterance-level splits place the same speaker's voice in both training and test sets, which inflates apparent accuracy through speaker recognition rather than emotion generalization.

To prevent leakage:

- Metadata indexing in Phase 2 will preserve the raw `actor_id` field for every clip.
- Splits created in Phase 3 will partition strictly by `actor_id`, keeping all utterances from each held-out actor inside a single split.
- Saved split manifests will live in `data/processed/` (gitignored if derived directly from data, or stored as reproducible ID-only split specs if verified safe to share).

## Reproducibility and experiment metadata

Rather than introducing a heavyweight tracking server, each future training run will write a small JSON/YAML run record alongside its artifact directory containing:

- Random seed (`set_global_seed`)
- Git commit SHA (when available)
- Python and key library versions
- Feature-extraction parameters (sample rate, FFT/hop settings, MFCC/mel counts)
- Model architecture and training hyperparameters
- Dataset identifier, split spec, and speaker IDs per split
- Training/validation history and held-out evaluation metrics

Exact bitwise reproducibility is not guaranteed across different CPUs/GPUs, operating systems, or library versions (particularly for PyTorch kernels). `set_global_seed()` reduces variance within the same environment but does not eliminate cross-platform numerical differences.
