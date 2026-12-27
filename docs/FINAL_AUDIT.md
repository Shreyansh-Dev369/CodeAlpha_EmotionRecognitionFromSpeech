# Final Engineering, ML Integrity & Security Audit

Audit date: **2026-12-27** · Scope: complete **SpeechSense** repository (Phases 1–8) · Branch: `main` · Target remote: `https://github.com/Shreyansh-Dev369/CodeAlpha_EmotionRecognitionFromSpeech`.

## 1. Executive summary

SpeechSense passed code quality, ML integrity, application functionality, CPU inference, and repository hygiene checks after resolving targeted release defects discovered during this audit (most notably a missing `sys.path` fallback for `speechsense` when `PYTHONPATH=src` is unset, Streamlit `use_container_width` deprecations, a missing `scikit-learn<1.11` upper bound, missing `packages.txt`, and a local username in `docs/PROJECT_PROGRESS.md`).

**Release status**: Ready for portfolio review and GitHub publication. **Public deployment remains pending manual steps** (see [docs/DEPLOYMENT.md](DEPLOYMENT.md)): Streamlit Community Cloud account authorization and final choice of artifact hosting for the gitignored `1.33 MB` `model.joblib` under RAVDESS `CC BY-NC-SA 4.0`.

## 2. Audit findings by domain

### A. Code quality & maintainability

- Consistent modular boundaries across `src/speechsense/{config,data,audio,features,models,evaluation,inference,utils}` and `app/{streamlit_app,validation,service,visualizations,components,theme}.py`.
- Zero training code reruns or speculative refactoring performed; all fixes were narrow and verified.
- Minor defects found and fixed:
  - `app/streamlit_app.py`: added `_ensure_src_on_path()` so `streamlit run app/streamlit_app.py` succeeds without `PYTHONPATH=src`; invoked `st.cache_resource` on module-level `load_predictor_uncached` instead of a recreated inner closure; added pre-read `uploaded_file.size` guard; replaced deprecated `use_container_width=True` with `width="stretch"`.
  - `app/components.py`: replaced deprecated `use_container_width=True` with `width="stretch"`; corrected grammar (`"Scores sum to 100%"`); distinguished `Mono`, `Stereo`, and `Multi-channel (>2 ch)`.
  - `app/visualizations.py`: removed redundant `_apply_style = _apply_dark_style` alias; changed `imshow(..., extent=...)` to a 4-tuple for typing accuracy.
  - `scripts/run_final_evaluation.py`: removed duplicate `output_path.parent.mkdir(parents=True, exist_ok=True)`.
  - `src/speechsense/utils/logging.py`: renamed loop variable `handler` → `existing_handler` to resolve mypy assignment narrowing error.
  - `src/speechsense/evaluation/{plots,deep_plots}.py`: passed `tight_layout(rect=...)` as 4-tuples instead of lists.
  - `requirements.txt` & `pyproject.toml`: pinned `scikit-learn>=1.5,<1.11` (protects against removal of `SVC(probability=True)` in `1.11`) and `streamlit>=1.50` (`width="stretch"`).
  - `packages.txt`: added `libsndfile1` for Linux `soundfile` deployments.

### B. ML integrity

- **Speaker independence**: `data/metadata/speaker_independent_split.csv` (`split_id=c9cccf86a5bb`, `seed=42`) enforces `0` actor overlap across `16` train (`959`) / `4` val (`240`) / `4` test (`240`) recordings.
- **No identity leakage**: `actor_id`, filename, path, hash, and label fields are excluded and enforced by `assert_no_metadata_features()`.
- **Class mapping**: consistent 8-class RAVDESS taxonomy (`01 neutral` … `08 surprised`) verified in settings, manifests, deep datasets, final manifest, and predictor alignment logic.
- **Preprocessing parity**: offline extraction and live inference share `FeaturePipelineConfig` verified at runtime via SHA-256 fingerprint (`652f7f8bc59f363e`); mismatched manifests raise `ModelingError`.
- **No test-set tuning**: `svm_rbf_c1_scale_bal` was selected strictly from validation Macro F1 (`0.4749`) prior to single-pass test evaluation (`test_evaluation_pass_count=1`, test Macro F1 `0.4182`, Balanced Acc `0.4375`).
- **Confidence framing & limitations**: pairwise Platt scores are explicitly labeled uncalibrated (`ECE=0.1006`, `Brier=0.7153`), with low-margin ambiguity cautions and responsible-use disclaimers throughout docs and UI.
- **Known ML limitation**: validation actors (`12, 16, 22, 24`) are all even-numbered (female in RAVDESS coding) while test (`14, 15, 17, 20`) is `2` odd / `2` even; retained unchanged to avoid post-hoc split bias.

### C. Application verification

- Upload validation (`.wav` primary, `.flac`, `.ogg`; `≤ 10 MB`, `≤ 5.5 s`, silence `< 1e-5`, NaN/decode checks) exercised in `tests/test_streamlit_app.py`.
- Audio playback, waveform, Log-Mel spectrogram, top prediction readout, 8-class bar chart & exact score table, empty/error states, and `Model & Limitations` tab verified via Streamlit `AppTest` and clean-env headless HTTP startup.
- **No permanent audio storage**: uploads remain in `io.BytesIO` memory only. Post-test filesystem scan confirmed `44` non-raw audio files in the workspace, **all** of which were synthetic pytest fixtures under gitignored `.pytest_cache` (`16`) and `.tmp_audit` (`28`, subsequently deleted). Zero uploaded audio files exist in `app/`, `src/`, `data/`, or `artifacts/`.
- Responsive CSS (`< 900px` collapse, `>= 44px` touch targets, `prefers-reduced-motion`) retained from Phase 7.

### D. Security & dependency audit

- **Secrets & credentials**: regex scan across all non-JSON/CSV tracked files found **0** API keys, passwords, tokens, private keys, or `.env` files.
- **PII / local paths**: scan across all tracked files caught 1 local Windows username inside `docs/PROJECT_PROGRESS.md`; redacted to `<user>`.
- **Unsafe code / deserialization**:
  - **0** occurrences of `eval()`, `exec()`, `os.system`, `shell=True`, `pickle.load`, or unsafe `yaml.load`.
  - Feature caches use `np.load(..., allow_pickle=False)`.
  - PyTorch checkpoints load with `weights_only=True`.
  - `joblib.load()` is restricted strictly to local trusted `artifacts/final_model/model.joblib` (never applied to user uploads); `model.joblib` SHA-256 recorded in `docs/DEPLOYMENT.md` and `docs/MODEL_CARD.md`.
- **Network access**: `urllib.request` exists only in `scripts/validate_ravdess.py` for explicit `--download`. Zero network access during ML inference. `app/theme.py` includes an optional Google Fonts CSS `@import` in the browser with local system font fallbacks.
- **Archive & file handling**: `extract_archive()` validates path traversal; uploads enforce extension, size, duration, finiteness, and silence caps.
- **Known vulnerability scan**: lightweight scanners (`pip-audit`, `safety`, `bandit`) were **not installed** locally, so CVE vulnerability scanning was **not executed** in this offline environment. Manual review and `pip install` metadata inspection confirmed no broken SpeechSense dependencies; run `pip-audit -r requirements.txt` once network access/tooling is available in CI or locally.
- **Global `pip check` note**: the repository `.venv` uses `--system-site-packages`, so `pip check` reported missing optional deps for an unrelated global `transformers 4.57.3` package (not part of SpeechSense). A dedicated check of all SpeechSense requirement edges found `0` missing non-conditional requirements.

## 3. Automated validation results (actual executed outputs)

| Check | Command | Result | Exit |
| --- | --- | --- | ---: |
| Ruff lint | `.venv\Scripts\python.exe -m ruff check .` | `All checks passed!` | `0` |
| Ruff format | `.venv\Scripts\python.exe -m ruff format --check .` | `62 files already formatted` | `0` |
| Full pytest suite | `.venv\Scripts\python.exe -m pytest --basetemp=".tmp_audit\pytest_final"` | `77 passed, 86 warnings in 7.72s` (6 sklearn `SVC(probability=True)` `FutureWarning`s + 80 joblib/NumPy 2.5 `array.shape` `DeprecationWarning`s) | `0` |
| Mypy *(unconfigured; ad-hoc on 5 edited files)* | `.venv\Scripts\python.exe -m mypy app/streamlit_app.py app/visualizations.py src/speechsense/utils/logging.py src/speechsense/evaluation/plots.py src/speechsense/evaluation/deep_plots.py --ignore-missing-imports` | `Success: no issues found in 5 source files` *(full-repo ad-hoc scan surfaced only `librosa` 1.1 / `numpy` 2.5 stub overload mismatches in `extractors.py` and `cache.py`)* | `0` |
| Clean-env AppTest (`PYTHONPATH=""`) | `AppTest.from_file('app/streamlit_app.py')` | `FINAL_CLEAN_APPTEST_OK` (zero exceptions, zero `use_container_width` warnings) | `0` |
| Headless server check (`PYTHONPATH=""`) | `streamlit run app/streamlit_app.py --server.headless true --server.port 8507` | `/_stcore/health` → `200 ok`; `/` → `200` | `0` |
| CPU inference smoke test | `SpeechSensePredictor.predict_audio_file(Actor_14/03-01-01-01-01-01-14.wav)` | `neutral [01]` (`0.346337`), `scores_sum=0.999999`, `deterministic_match=True`, load `72.3 ms`, cold `761.59 ms`, warm `23.53 ms`, `299` valid frames | `0` |
| App RSS memory check | Win32 `GetProcessMemoryInfo` | Start `16.2 MB`, imports `203.1 MB`, model loaded `211.6 MB`, cold infer `284.3 MB`, after 3 plots `292.3 MB`, warm infer `295.8 MB` (peak **`297.5 MB`**) | `0` |
| Dependency edges check | `importlib.metadata` over SpeechSense packages | `Missing non-conditional reqs: []` | `0` |
| Git history hygiene | `git rev-list --objects --all` | `0` forbidden extensions (`.wav/.zip/.pt/.joblib/.env`); largest tracked blob `data/metadata/ravdess_speech_manifest.csv` (`328,024` bytes) | `0` |
| Vulnerability scanner (`pip-audit`/`safety`/`bandit`) | Not installed locally | **Not executed** | N/A |

## 4. Repository hygiene

- `.gitignore` excludes raw audio (`*.wav`, `*.flac`, `*.ogg`, `*.mp3`, etc.), archives (`*.zip`), `data/raw/*`, `data/interim/*`, `data/processed/*`, `data/external/*`, `artifacts/*` (except `.gitkeep` and the two verified deployment files `artifacts/final_model/model.joblib` + `artifacts/final_model/model_manifest.json`), intermediate model binaries (`*.pt`, `*.pth`, `*.ckpt`, `*.onnx`, `*.pkl`, baseline `*.joblib`), caches, `.venv/`, and `.env*`.
- **Duplicate local artifact note**: `artifacts/baselines/selected_baseline_model.joblib` and `artifacts/final_model/model.joblib` are byte-identical (`1,332,009` bytes, SHA-256 `57e874f3ad37c71746acdab2cda2473cf93a52b4046b3a44312431f5d2933f3b`). Both are gitignored locally; left intact to preserve Phase 4 and Phase 6 outputs.
- **No dataset files or raw audio committed**; only safe relative-path manifests and JSON summaries live under `data/metadata/`.
- **Low host disk note**: `C:` had `0.08 GB` free during audit (`D:` had `43.28 GB` free), so temporary test outputs were redirected to `D:` and removed afterward.
