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

**Prompt 03/08 — Audio preprocessing and feature extraction** (start from `data/metadata/ravdess_speech_manifest.csv` filtering `validation_status == "valid"`, explicitly handle the 5 stereo files and wide dynamic range, preserve `actor_id` through all stages).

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
- Commit 2: `docs: document RAVDESS dataset and validation results` (contains this update; hash reported in completion summary)
- Remote / push status: **no `origin` remote configured**; not pushed.

### Outstanding items

- Configure the real GitHub `origin` remote (`CodeAlpha_EmotionRecognitionFromSpeech`) and push `main`.
- Filter `validation_status == "valid"` and downmix the 5 stereo clips to mono during Phase 3 preprocessing.
- Install `librosa`, `soundfile`, and `matplotlib` (with `numba>=0.63` on Python 3.14) when Phase 3 begins.
- Secondary corpora (`TESS`, `EMO-DB`) remain deferred until licence/language/domain analysis is done.
