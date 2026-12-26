# Project Progress

Concise handoff log to avoid rediscovering repository state between phases.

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

Local environment note: default `pytest` `tmp_path` failed with `PermissionError` on the system temporary directory (`%LOCALAPPDATA%\Temp\pytest-of-SVKM`); passing `--basetemp` to a writable directory resolved it without modifying test code or host permissions.

### Git status & commits

- Branch: `main`
- Remote: **none configured** (workspace had no `.git` and no `origin`; no remote invented, no push attempted).
- Commit 1: `8e67077117bd73df15b8a00e9f669677d65c0d83` (`chore: establish SpeechSense project foundation`)
- Commit 2: `docs: define project architecture and design direction` (contains this file; hash reported in completion summary)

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

**Prompt 02/08 — Dataset acquisition and validation** (verify canonical RAVDESS speech-only Zenodo source and licence terms, download locally into gitignored `data/raw/`, validate file integrity/schema, and index metadata preserving `actor_id`).
