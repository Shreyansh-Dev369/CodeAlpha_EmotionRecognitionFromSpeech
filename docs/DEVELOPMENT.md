# Development Guide

## Python version policy

- Supported range in `pyproject.toml`: `>=3.11,<3.15`.
- `.python-version` pins `3.12` as a conservative baseline for GitHub Actions and hosting environments.
- Phase 1 foundation checks were originally validated locally on **Python 3.14.6**; final audit, full 77-test suite, and Streamlit app verification also ran on **Python 3.14.6**.
- When installing the audio stack on Python 3.14, `numba>=0.63` is required for `librosa` compatibility (encoded via an environment marker in `pyproject.toml` and `requirements.txt`). Note that `librosa 1.1.0` requires Python `>=3.13`, whereas Python `3.12` resolves `librosa 0.11.x` cleanly.

## Environment setup

Create and activate a virtual environment before installing packages.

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

Install only the tier you need:

```bash
# 1. Foundation tests and linting (fast; matches CI)
pip install -r requirements-dev.txt
pip install --no-deps -e .

# 2. Audio processing, classical ML (scikit-learn<1.11), plotting, and Streamlit (>=1.50)
pip install -r requirements.txt

# 3. Optional PyTorch for CNN/LSTM training (CPU wheel by default unless configured otherwise)
pip install -e ".[train]"
```

For editable extras via `pyproject.toml`, available groups are `core`, `train`, `app`, `dev`, and `all`.

## Environment variables

| Variable | Default | Notes |
| --- | --- | --- |
| `SPEECHSENSE_ROOT` | Derived from package path | Must point to an existing directory |
| `SPEECHSENSE_DATA_DIR` | `<root>/data` | Relative values resolve against `<root>` |
| `SPEECHSENSE_RAW_DATA_DIR` | `<data_dir>/raw` | Relative values resolve against `<root>` |
| `SPEECHSENSE_PROCESSED_DATA_DIR` | `<data_dir>/processed` | Relative values resolve against `<root>` |
| `SPEECHSENSE_ARTIFACTS_DIR` | `<root>/artifacts` | Relative values resolve against `<root>` |
| `SPEECHSENSE_RANDOM_SEED` | `42` | Non-negative integer |
| `SPEECHSENSE_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR`, or `CRITICAL` |
| `SPEECHSENSE_DEVICE` | `cpu` | `cpu`, `cuda`, `mps`, or `auto` |

Do not commit `.env` files or personal machine paths.

## Code quality and tests

Run before committing:

```bash
ruff check .
ruff format --check .
pytest
```

Ruff rules configured in `pyproject.toml`:

- Line length: `100`
- Target version: `py311`
- Enabled rule families: `E`, `F`, `I`, `UP`, `B`, `SIM`, `RUF`

If `pytest` encounters restricted permissions on the system temporary directory on Windows, pass a writable path explicitly:

```powershell
python -m pytest --basetemp="path\to\writable\tmp"
```

## Continuous integration

`.github/workflows/tests.yml` runs on pushes and pull requests to `main`:

1. Checks out the repository with read-only permissions.
2. Installs the Python version declared in `.python-version`.
3. Installs `requirements-dev.txt` and `pip install --no-deps -e .`.
4. Runs `ruff check .`, `ruff format --check .`, and `pytest`.

CI must never download datasets or run model training.

## Dataset and artifact hygiene

- Never commit `.wav`, `.mp3`, `.flac`, `.ogg`, `.m4a`, or other audio files.
- Never commit anything under `data/raw/`, `data/processed/`, `data/external/`, or `artifacts/` — except `.gitkeep` markers and the two verified final inference files (`artifacts/final_model/model.joblib` and `artifacts/final_model/model_manifest.json`, allowed by `.gitignore`).
- Never commit intermediate training checkpoints (`*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.pkl`, or baseline duplicate `*.joblib`).
- Inspect `git status` and `git diff --cached` before every commit.

## Git workflow

- Default branch: `main`.
- Keep commits scoped to logical milestones using conventional prefixes (`chore:`, `docs:`, `feat:`, `fix:`, `test:`, `refactor:`).
- Do not push until `origin` is verified to point to `https://github.com/Shreyansh-Dev369/CodeAlpha_EmotionRecognitionFromSpeech`.
