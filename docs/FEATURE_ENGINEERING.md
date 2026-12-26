# Feature Engineering

This document describes the implemented audio preprocessing, feature extraction, caching, and data-leakage controls for SpeechSense Phase 3 (`src/speechsense/audio/` and `src/speechsense/features/`). No models have been trained yet.

## Audio loading and conversion

- Loader: `soundfile.read(path, dtype="float32", always_2d=True)` inside `speechsense.audio.preprocessing.load_audio()`.
- Raw files in `data/raw/` are never modified.
- Validation checks existence, supported extensions (`.wav`, `.flac`, `.ogg`), non-zero size, valid decoding, positive sample rate, non-empty waveform, and finite values (`np.all(np.isfinite(...))`).
- Mono conversion: arithmetic channel mean (`np.mean(waveform_2d, axis=1, dtype=np.float32)`) so multi-channel files are downmixed explicitly. Verified against the 5 stereo RAVDESS recordings (`DOWNMIXED: 5 / 1,439`).
- In-memory entrypoint `preprocess_waveform()` shares the exact same logic as `preprocess_audio()` so future single-file inference matches offline extraction.

## Sample-rate and amplitude policy

Default experimental settings (`AudioPreprocessConfig`, treated as configurable baselines rather than universal optima):

- `target_sample_rate`: `22,050 Hz` (all `1,439` valid RAVDESS clips resampled from `48,000 Hz`).
- `res_type`: `"soxr_hq"` (deterministic via `librosa.resample` with `librosa 1.1.0` / `soxr 1.2.0`).
- `dtype`: `float32`.
- `normalize_amplitude`: **`false`** by default. RAVDESS shows a wide peak-amplitude span (`0.0061`–`0.9991`), and absolute energy carries expressive intensity cues (e.g., calm vs angry). Peak normalization (`target_peak=0.99`) exists as an explicit opt-in flag (`--normalize-amplitude`) so its effect can be ablated later rather than applied blindly.
- No noise reduction or silence trimming is applied.

## Duration handling

Observed duration distribution across the `1,439` valid RAVDESS speech recordings:

- Min: `2.936 s` | Median: `3.670 s` | p90: `4.137 s` | p95: `4.304 s` | p99: `4.738 s` | Max: `5.272 s` (`255` clips exceed `4.0 s`; `37` exceed `4.5 s`; `3` exceed `5.0 s`).

Policy implemented:

- `target_duration_seconds = 5.5` (`121,275` samples at `22,050 Hz`), right zero-padded (`pad_mode="right_zero"`). All `1,439` valid recordings were padded with **`0` truncated**.
- `overflow_policy = "error"` by default so inputs exceeding `5.5 s` are never silently cropped. Truncation requires explicit `overflow_policy="truncate_right"`, logs a warning, and marks `was_truncated=True`.
- `original_duration_seconds`, `valid_sample_count`, `valid_frames`, and a boolean `frame_mask` are preserved alongside every cached array so downstream LSTM/CNN pooling ignores trailing zero-padding.

## Representations and distinction

| Representation | Purpose | Default config | Output shape |
| --- | --- | --- | --- |
| Power Mel spectrogram | Intermediate spectral energy | `n_mels=64`, `n_fft=1024`, `hop_length=256`, `window="hann"`, `center=True`, `pad_mode="constant"`, `power=2.0`, `fmin=0.0`, `fmax=None` | `(64, 474)` (not persisted separately) |
| Log-Mel spectrogram | CNN 2D time-frequency input | `librosa.power_to_db(ref=1.0, amin=1e-10, top_db=None)` | `(64, 474)` `float32` |
| MFCC matrix | LSTM sequential input | Derived from `log_mel` via `librosa.feature.mfcc(S=log_mel, n_mfcc=40, dct_type=2, norm="ortho", lifter=0.0)` | `(40, 474)` `float32` |
| MFCC summary vector | Classical ML baseline input | Masked over `[:, :valid_frames]`: `mean` (40) + `std` (40) + 1st-order `delta` `mean` (40) + `delta` `std` (40); `min`/`max` optional (`False`) | `(160,)` `float32` |
| Optional acoustic vector | Ablation supplement for classical ML | Computed over unpadded `waveform[:valid_sample_count]`: RMS, ZCR, spectral centroid, spectral bandwidth, spectral rolloff (`roll_percent=0.85`), each `mean` + `std` | `(10,)` `float32` |

Why `ref=1.0` and `top_db=None` matter: using `ref=np.max` or sample-dependent `top_db` clamping shifts each clip's dB floor independently. Fixing `ref=1.0`, `amin=1e-10`, and `top_db=None` ensures silence maps deterministically to `-100.0 dB` across every training and inference clip without per-sample dynamic-range drift.

Computing MFCCs directly from `log_mel` (`S=log_mel`) keeps both representations mathematically aligned and avoids computing the STFT/Mel filterbank twice.

## Storage, caching, and metadata

Outputs live under gitignored `data/processed/`:

- `data/processed/mfcc/<stem>.npz` — keys: `mfcc`, `frame_mask`, `valid_frames`
- `data/processed/log_mel/<stem>.npz` — keys: `log_mel`, `frame_mask`, `valid_frames`
- `data/processed/classical_features/<stem>.npz` — keys: `mfcc_summary`, `optional_summary`, `valid_frames`
- `data/processed/feature_metadata.json` — per-recording cache index keyed by source filename (preserves `actor_id`, `emotion_label`, `emotion_code`, original/processed sample rate & counts, `valid_frames`, preprocessing flags, `source_file_hash`, `config_fingerprint`, `schema_version`, `processing_status`)

Summary run report (safe relative paths, tracked in Git): `data/metadata/feature_extraction_report.json`.

Cache guarantees:

- Pickle-free NumPy storage (`np.savez` / `np.load(..., allow_pickle=False)`).
- Atomic writes via temporary `.tmp.npz` / `.tmp` files renamed into place.
- Staleness checks before reuse verify file existence, `processing_status == "ok"`, `source_file_hash`, `config_fingerprint`, `schema_version`, exact array shapes, and finite values.
- Changing any audio, Mel, MFCC, or optional-feature parameter changes `config_fingerprint` and invalidates affected cache entries automatically.

`data/metadata/ravdess_speech_manifest.csv` remains the single dataset manifest; no competing manifest was created.

## Observed extraction run

Command run once on the `1,439` valid unique RAVDESS recordings (`config_fingerprint = 652f7f8bc59f363e`):

- Subset verification (`--limit 10`): `10` extracted in `5.51s`; immediate rerun hit `10/10` cache in `0.01s`.
- Full run (`--plot-diagnostics`): `1,429` extracted + `10` cached reused = **`1,439 / 1,439` succeeded**, **`0` failed**, **`52.92s`** elapsed.
- Shapes verified across all `1,439` entries: `mfcc=(40, 474)`, `log_mel=(64, 474)`, `mfcc_summary=(160,)`, `optional_summary=(10,)`.
- Preprocessing provenance counts: `5` downmixed (stereo→mono), `1,439` resampled (`48 kHz→22.05 kHz`), `1,439` padded, `0` truncated, `24` actors preserved.
- Diagnostic figures written locally to gitignored `artifacts/diagnostics/` for `Actor_01` angry clip `03-01-05-01-01-01-01`: original waveform, processed waveform (with valid-end marker), MFCC heatmap, and log-Mel spectrogram.

Library versions used: `librosa 1.1.0`, `numba 0.68.1`, `soundfile 0.14.0`, `soxr 1.2.0`, `numpy 2.5.2`, `scipy 1.18.1`, `matplotlib 3.11.2`.

## Reproducibility and data-leakage rules

1. **No global scaling yet**: no dataset-wide mean/std scaler or min-max transform was fitted here. Any feature standardization must be fitted strictly on the **training fold only** during Phases 5–6.
2. **Actor ID is metadata only**: `actor_id` must be used solely to construct speaker-independent splits and evaluate per-speaker generalization — never as an input feature.
3. **No pre-split augmentation**: audio/spectrogram augmentation may only be applied to training data after splitting by `actor_id`.
4. **Filter duplicates**: downstream dataset builders read `validation_status == "valid"` from the canonical manifest (excluding the duplicate `Actor_07/03-01-03-01-02-02-07.wav`).
5. **Deterministic extraction**: running twice with identical waveform and config produces bitwise-identical arrays on the same environment. Cross-platform bit-exactness is not guaranteed across different library versions or CPU architectures.
