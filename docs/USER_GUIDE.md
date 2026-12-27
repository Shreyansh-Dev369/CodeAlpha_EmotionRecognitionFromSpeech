# SpeechSense User Guide

SpeechSense is a local, CPU-friendly speech emotion recognition (SER) laboratory built with Streamlit and Scikit-learn. It analyzes short speech recordings in memory and outputs predicted acoustic emotion categories paired with uncalibrated model confidence scores.

## Prerequisites

- Python `>= 3.11, < 3.15` (repository `.python-version`: `3.12`)
- Core dependencies installed (`pip install -r requirements.txt` and `pip install --no-deps -e .`)
- Packaged final model files present locally at:
  - `artifacts/final_model/model.joblib`
  - `artifacts/final_model/model_manifest.json`

PyTorch is **not** required to run the web application.

## Launching the application

From the repository root:

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

By default, Streamlit loads `.streamlit/config.toml` (dark editorial theme, `maxUploadSize = 10`, usage stats disabled) and serves locally on `http://localhost:8501`.

## Using the workspace

### 1. Analyze Audio

1. **Upload an audio clip** in the left control rail.
   - **Primary format**: `.wav`
   - **Also supported** (decoded by `soundfile`): `.flac`, `.ogg`
   - **Upload size limit**: `10 MB`
   - **Duration limit**: `5.5 s` (clips exceeding `5.5 s` are rejected explicitly rather than silently trimmed)
   - **Silence check**: silent or near-silent audio (`peak < 1e-5`) is rejected safely.
   - **Channels**: mono and multi-channel files are accepted; stereo audio is downmixed explicitly to mono during preprocessing.
2. **Preview playback and metadata**: confirm filename, duration, sample rate, channel count, file size, peak amplitude, and encoding.
3. **Select `Analyze audio`**: extracts MFCC features using the exact training configuration (`config_fingerprint = 652f7f8bc59f363e`) and runs local CPU inference once per uploaded file. Rerenders do not re-run inference.
4. **Inspect results**:
   - **Predicted category readout**: top emotion label (`01`–`08`), uncalibrated score percentage, and a low-margin caution whenever the top score is `< 35%` or leads the runner-up by `< 10` percentage points.
   - **Score distribution chart & exact table**: horizontal bars across all eight RAVDESS classes.
   - **Waveform & Log-Mel spectrogram**: rendered directly from the real uploaded audio after preprocessing.
   - **Technical details**: optional collapsed panel showing model name, split ID, fingerprint, preprocessing metadata, and local CPU runtime.
5. **Replace or remove**: click **Replace or remove audio** (or clear the uploader) to reset the workspace. Uploaded audio is kept only in memory and never stored permanently.

### 2. Model & Limitations

Switch to **Model & Limitations** at the top to inspect the active model specification, verified speaker-independent validation table across all six compared models, single-pass held-out test metrics (`Macro F1 = 0.4182`, `Balanced Accuracy = 0.4375`), calibration diagnostics (`ECE = 0.1006`), known failure modes, and dataset licensing.

## Troubleshooting

- **`MODEL MISSING` banner**: run `scripts/run_final_evaluation.py` locally (after Phases 2–4 artifacts exist) to package `artifacts/final_model/`.
- **`Unsupported audio format` / `Unable to decode`**: export the clip as uncompressed PCM `.wav` (or valid `.flac`/`.ogg`).
- **`Audio duration exceeds the 5.5 s analysis limit`**: trim the clip to a single short spoken phrase (`≤ 5.5 s`) before uploading.
- **First analysis takes ~2–3 seconds**: librosa/numba warms up once per server process; subsequent clips typically analyze in `~100 ms` on CPU.

## Limitations & responsible use

- **Experimental acoustic classification only**: predicted categories and confidence scores are **not** psychological evaluations, medical diagnoses, or true probabilities of someone's inner emotional state.
- **Narrow training domain**: trained exclusively on RAVDESS studio-acted North American English speech (`24` adults, two fixed sentences, **CC BY-NC-SA 4.0**). Performance on noisy rooms, consumer microphones, spontaneous speech, other languages, accents, or age groups is unproven.
- **Weak classes & uncalibrated scores**: held-out test recall was weakest for `sad` (`12.5%`) and `disgust` (`28.1%`); mid-high confidence outputs (`60%–90%`) overstated actual test accuracy (`40%–67%`).
- **Prohibited uses**: do not use SpeechSense for hiring, surveillance, law enforcement, clinical screening, or any high-stakes decision affecting people.
