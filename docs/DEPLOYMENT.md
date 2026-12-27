# Deployment Guide & Readiness Assessment

This document evaluates hosting options for **SpeechSense** based on the measured application footprint, dependency graph, model artifact size, and RAVDESS dataset licensing.

> **Deployment status**: **Prepared, not yet live.** No Streamlit Community Cloud or Hugging Face Spaces account authorization is connected in this environment, and the `1.33 MB` `model.joblib` artifact remains gitignored by default pending explicit licence/redistribution sign-off. Do not treat SpeechSense as publicly deployed until the live URL is verified end-to-end.

## 1. Measured runtime & artifact profile

Measured locally on CPU (Python `3.14.6`, Streamlit `1.69.0`, `librosa 1.1.0`, `scikit-learn 1.9.0`, `numpy 2.5.2`, `joblib 1.5.3`):

| Dimension | Measured value |
| --- | --- |
| Selected model | `svm_rbf_c1_scale_bal` (`StandardScaler` + RBF `SVC`) |
| `model.joblib` size | `1,332,009` bytes (`1.27 MiB`) |
| `model_manifest.json` size | `7,112` bytes (`6.95 KiB`) |
| `model.joblib` SHA-256 | `57e874f3ad37c71746acdab2cda2473cf93a52b4046b3a44312431f5d2933f3b` |
| `model_manifest.json` SHA-256 | `dd0a7c985a5363e42be647a4f60f7ff08af27930af3789bd9c2df6e2e53561af` |
| PyTorch required at runtime | **No** (excluded from `requirements.txt`) |
| Process RSS after imports | `203.1 MB` |
| Process RSS after model load | `211.6 MB` |
| Peak RSS (cold infer + 3 Matplotlib plots) | **`297.5 MB`** |
| Model load time | `72.3 ms` |
| First CPU inference (cold, librosa/numba warmup) | `761.6 ms` – `810.0 ms` |
| Repeat CPU inference (warm) | **`23.5 ms` – `30.4 ms`** |
| Disk storage of user uploads | **None** (strictly in-memory `io.BytesIO`) |

## 2. Platform evaluation

| Criterion | Streamlit Community Cloud *(Preferred)* | Hugging Face Spaces *(Alternative)* |
| --- | --- | --- |
| Native app support | Zero-boilerplate Streamlit hosting | Docker / Streamlit SDK |
| Artifact fit (`1.34 MB`) | Trivial if accessible at startup | Trivial (Git/LFS or companion HF Model repo) |
| Peak RAM (`~297.5 MB`) | Fits comfortably under **~1 GB RAM** free-tier limit (~700 MB headroom) | Fits comfortably under standard free CPU Basic (16 GB RAM, 2 vCPU) |
| CPU inference latency | Good (`~24–30 ms` warm, `<1 s` cold) | Good (similar or faster on 2 vCPU) |
| System audio libs | Supported via `packages.txt` (`libsndfile1`) | Supported via `packages.txt` or `Dockerfile` |
| Python version control | **Manual dropdown** in Advanced Settings (ignores `.python-version`) | Full control via `Dockerfile` (`python:3.13-slim` or `3.14-slim`) |
| Licence / weight gating | Public GitHub repo or external fetch URL | Native CC BY-NC-SA 4.0 model-card tag & gating |
| Verdict | **Recommended primary target** once model artifact hosting & licence review are finalized | **Best fallback** if exact Python `3.13`/`3.14` pinning, larger RAM, or future PyTorch CNN/LSTM hosting is needed |

## 3. Required deployment files (already in repo)

- `app/streamlit_app.py` — entrypoint (includes `_ensure_src_on_path()` so `PYTHONPATH=src` is **not** required on cloud hosts).
- `app/{components,service,theme,validation,visualizations}.py` — modular UI, validation, cached inference, and dark-laboratory plotting.
- `src/speechsense/` — preprocessing, feature extraction, config fingerprinting, and `SpeechSensePredictor`.
- `requirements.txt` — runtime dependencies (`scikit-learn>=1.5,<1.11`, `streamlit>=1.50`, no PyTorch).
- `packages.txt` — Debian system library (`libsndfile1`) for `soundfile` WAV/FLAC/OGG decoding.
- `.streamlit/config.toml` — dark theme, `headless = true`, `maxUploadSize = 10`, `gatherUsageStats = false`.
- `data/metadata/final_evaluation_summary.json` — tracked benchmark metrics displayed on the **Model & Limitations** tab.

## 4. Python version & dependency compatibility

| Package | Tested local version | `Requires-Python` | Compatibility note |
| --- | --- | --- | --- |
| `scikit-learn` | `1.9.0` | `>=3.11` | Upper-bounded `<1.11` in `requirements.txt` because `SVC(probability=True)` is deprecated in `1.9` for removal in `1.11` |
| `numpy` | `2.5.2` | `>=3.12` | Matches serialized `model.joblib` |
| `scipy` | `1.18.1` | `>=3.12` | Matches serialized `model.joblib` |
| `joblib` | `1.5.3` | `>=3.9` | Emits harmless NumPy 2.5 `array.shape` deprecation warnings |
| `librosa` | `1.1.0` | **`>=3.13`** | On Python `3.12`, pip resolves `librosa 0.11.x`; pick **Python `3.13`** in Streamlit Cloud for exact `librosa 1.1.0` parity |
| `numba` | `0.68.1` | `>=3.10` | `>=0.63` marker required on Python `>=3.14` |
| `soundfile` | `0.14.0` | `>=3.10` | Paired with `libsndfile1` in `packages.txt` |
| `streamlit` | `1.69.0` | `>=3.11` | App uses `width="stretch"` (`>=1.50`) |

## 5. Model artifact strategy (action required before public deploy)

`artifacts/final_model/model.joblib` (`1.33 MB`) and `artifacts/final_model/model_manifest.json` (`7.1 KB`) are **currently excluded from Git** by `.gitignore` (`artifacts/*`, `*.joblib`), preserving repository hygiene until redistribution terms are reviewed. Without these two files at `artifacts/final_model/`, the hosted app starts cleanly and displays its `MODEL MISSING` status banner.

Choose **one** strategy before clicking Deploy:

### Option A — Track only the two final inference files (simplest for Streamlit Cloud)

First confirm your deployment is **non-commercial**, credits Livingstone & Russo (2018), and applies **CC BY-NC-SA 4.0** terms to the distributed weights (RAVDESS requirement). Then:

1. Add narrow exceptions at the **bottom** of `.gitignore`:
   ```gitignore
   !artifacts/final_model/
   artifacts/final_model/*
   !artifacts/final_model/model.joblib
   !artifacts/final_model/model_manifest.json
   ```
2. Verify the exact files and SHA-256 hashes match Section 1 before staging:
   ```powershell
   git add -f artifacts/final_model/model.joblib artifacts/final_model/model_manifest.json
   git status
   ```
3. Commit and push to `origin main`. Total added repository weight is `1.34 MB` (no Git LFS required).
4. **Warning**: Because `model.joblib` uses Python pickle internally, treat the repository branch as trusted and always verify `scikit-learn` / `numpy` compatibility on the deployed Python version.

### Option B — External immutable artifact host (keeps Git pickle-free)

Upload `model.joblib` and `model_manifest.json` to a GitHub Release asset or a CC BY-NC-SA 4.0 Hugging Face Hub repo, and extend `app/service.py` to fetch them once into a cache directory with mandatory **SHA-256 verification** matching Section 1 before calling `joblib.load()`. Note that Option B introduces one-time network access at container startup (still zero network access during audio inference).

## 6. Ordered manual deployment steps — Streamlit Community Cloud

1. Complete **Option A** (or Option B) in Section 5 so the deployed host can access `artifacts/final_model/`.
2. Confirm `origin main` is up to date at `https://github.com/Shreyansh-Dev369/CodeAlpha_EmotionRecognitionFromSpeech`.
3. Sign in to [share.streamlit.io](https://share.streamlit.io/) with the GitHub account owning the repository.
4. Click **Create app** → **Deploy a public app from GitHub** and enter:
   - **Repository**: `Shreyansh-Dev369/CodeAlpha_EmotionRecognitionFromSpeech`
   - **Branch**: `main`
   - **Main file path**: `app/streamlit_app.py`
5. Open **Advanced settings** and explicitly select **Python `3.13`** (recommended; `3.12` is also supported if `3.13` is unavailable in the dropdown). Streamlit Community Cloud does **not** read `.python-version`.
6. Click **Deploy** and wait for `packages.txt` (`libsndfile1`) and `requirements.txt` installation to complete.
7. **Post-deploy verification checklist** (record outcomes before claiming deployment succeeded):
   - Open the public HTTPS URL and verify `READY · svm_rbf_c1_scale_bal` appears (not `MODEL MISSING`).
   - Upload a valid studio-clean speech `.wav` (`≤ 5.5 s`, `≤ 10 MB`), confirm playback, click **Analyze audio**, and verify prediction, 8-class score chart, waveform, and Log-Mel spectrogram render.
   - Upload an invalid file (e.g., `.mp3`, silent `.wav`, or `> 5.5 s` clip) and verify the accessible validation error card appears without crashing.
   - Switch to **Model & Limitations** and back to **Analyze Audio**; confirm metrics load and active analysis remains intact.
   - Inspect Streamlit Cloud logs for `ImportError`, `scikit-learn` unpickling errors, or OOM restarts.
   - Confirm no uploaded audio files appear anywhere on the app filesystem.
   - Update `README.md` with the verified live URL only after all checks above pass.

## 7. Alternative deployment recipe — Hugging Face Spaces (Docker)

If Streamlit Community Cloud memory, Python version matching, or CC BY-NC-SA 4.0 model-card gating becomes a constraint, deploy via a CPU Basic Docker Space (`python:3.13-slim`, `apt-get install -y libsndfile1`, `pip install --no-cache-dir -r requirements.txt`, exposing port `8501` with `streamlit run app/streamlit_app.py --server.address=0.0.0.0 --server.port=8501`) and set `license: cc-by-nc-sa-4.0` in the Space `README.md` YAML frontmatter.

## 8. Platform-specific limitations

- Streamlit Community Cloud free tier sleeps inactive apps (cold wake + librosa/numba warmup can take ~15–30 seconds on first visitor).
- Ephemeral container filesystem: no permanent server-side audio storage is expected or performed.
- No custom SLA, uptime guarantee, or clinical/production authorization; intended strictly for educational portfolio demonstration.
