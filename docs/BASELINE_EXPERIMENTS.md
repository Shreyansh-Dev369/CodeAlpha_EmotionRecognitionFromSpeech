# Classical Baseline Experiments

This report documents the Phase 4 classical machine learning baselines for SpeechSense (`src/speechsense/data/splits.py`, `src/speechsense/models/classical.py`, `src/speechsense/evaluation/`, `src/speechsense/inference/classical.py`, and `scripts/run_classical_baselines.py`).

> **Scope note**: These are **classical MFCC-summary baselines** evaluated strictly on a **speaker-independent validation partition**. The final test partition remains **untouched**. Deep learning comparisons (CNN on log-Mel spectrograms and LSTM on temporal MFCC matrices) are still pending; no final winning architecture has been identified yet.

## 1. Experiment objective

Predict one of the eight acted RAVDESS speech emotion categories solely from aggregated MFCC acoustic features derived in Phase 3:

| Code | Label | Total valid clips |
| --- | --- | ---: |
| `01` | `neutral` | 96 |
| `02` | `calm` | 192 |
| `03` | `happy` | 191 |
| `04` | `sad` | 192 |
| `05` | `angry` | 192 |
| `06` | `fearful` | 192 |
| `07` | `disgust` | 192 |
| `08` | `surprised` | 192 |

`actor_id`, `filename`, `relative_path`, `file_hash`, and `emotion_code` are excluded from the feature matrix and enforced by `assert_no_metadata_features()`.

## 2. Dataset, feature source, and validation

- Canonical manifest: `data/metadata/ravdess_speech_manifest.csv` (`1,440` discovered rows; `1` exact duplicate excluded via `validation_status == "valid"` — `Actor_07/03-01-03-01-02-02-07.wav`).
- Cached feature index: `data/processed/feature_metadata.json` (`schema_version = "1.0"`, `config_fingerprint = "652f7f8bc59f363e"`).
- Verified counts before training:
  - Valid unique samples: **`1,439`** (`0` duplicate filenames, `0` duplicate SHA-256 hashes, `0` missing labels, `0` actor/label/hash mismatches).
  - Actors preserved: **`24`** (`01`–`24`).
  - Feature vectors: **`1,439 × 160` `float32`** (`0` NaN/Inf values, consistent dimension across all `.npz` archives).
  - Temporal MFCC matrices verified present for later deep learning: **`1,439 / 1,439`** (`(40, 474)` each).

## 3. Feature representation

Primary classical ML input: the precomputed Phase 3 masked `mfcc_summary` vector (`160` dimensions), aggregated strictly over unpadded frames (`[:, :valid_frames]`):

- `mfcc_00_mean` … `mfcc_39_mean` (40)
- `mfcc_00_std` … `mfcc_39_std` (40)
- `mfcc_00_delta_mean` … `mfcc_39_delta_mean` (40, first-order delta)
- `mfcc_00_delta_std` … `mfcc_39_delta_std` (40, first-order delta)

Preprocessing config (`config_fingerprint = 652f7f8bc59f363e`): `22,050 Hz`, mono mean downmix, `soxr_hq`, `normalize_amplitude=false`, `5.5 s` right zero-pad, `64` Mel bands (`n_fft=1024`, `hop_length=256`, `ref=1.0`, `amin=1e-10`, `top_db=None`), `40` MFCCs (`dct_type=2`, `norm="ortho"`). The supplemental 10-dim `optional_summary` vector (RMS, ZCR, centroid, bandwidth, rolloff) was intentionally left out of the primary classical baseline and remains cached for optional ablation.

## 4. Speaker-independent split methodology

Splitting was executed strictly by `actor_id` using a deterministic group-distribution search (`2,000` shuffled actor assignments, `seed=42`) optimizing `(missing_classes, class_proportion_sse, sample_proportion_sse)` solely from label and group counts — never from feature values or model scores.

- Saved split manifest (reused unchanged in later phases): `data/metadata/speaker_independent_split.csv`
- Split summary: `data/metadata/speaker_independent_split_summary.json`
- **`split_id`**: `c9cccf86a5bb`
- Actor overlap across partitions: **`0`**

| Partition | Actors | Sample count | Proportion | Actor IDs |
| --- | ---: | ---: | ---: | --- |
| `train` | 16 | 959 | 66.64% | `01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 13, 18, 19, 21, 23` |
| `val` | 4 | 240 | 16.68% | `12, 16, 22, 24` |
| `test` *(untouched)* | 4 | 240 | 16.68% | `14, 15, 17, 20` |

### Class distribution per partition

| Emotion | Train (`n=959`) | Validation (`n=240`) | Test reserved (`n=240`) |
| --- | ---: | ---: | ---: |
| `neutral` | 64 | 16 | 16 |
| `calm` | 128 | 32 | 32 |
| `happy` | 127 | 32 | 32 |
| `sad` | 128 | 32 | 32 |
| `angry` | 128 | 32 | 32 |
| `fearful` | 128 | 32 | 32 |
| `disgust` | 128 | 32 | 32 |
| `surprised` | 128 | 32 | 32 |

All 8 classes are present in every partition (`missing_classes = []`).

## 5. Model configurations and leakage-safe pipelines

All candidates used Scikit-learn `Pipeline` objects fitted strictly on `train` (`n=959`) and evaluated strictly on `val` (`n=240`). `X_test`/`y_test` were never sliced or scored.

- **Model A — Dummy Classifier** (no scaler): `most_frequent` and `stratified` (`random_state=42`).
- **Model B — Support Vector Machine** (`StandardScaler` → `SVC(kernel="rbf", probability=True, random_state=42)`): `6` configurations varying `C ∈ {1.0, 5.0, 10.0}`, `gamma ∈ {"scale", 0.005}`, and `class_weight ∈ {None, "balanced"}`.
  - Note on probability cost: `probability=True` runs internal 5-fold Platt scaling during `.fit()` solely to enable multiclass one-vs-rest ROC-AUC while `.predict()` continues using SVC one-vs-one voting. Fit time stayed under `0.86 s` per model on CPU.
- **Model C — Random Forest** (no scaler; raw MFCC summary values; `random_state=42`, `n_jobs=1`): `6` configurations varying `n_estimators ∈ {200, 300, 500}`, `max_depth ∈ {None, 12, 16, 20}`, `min_samples_split ∈ {2, 4}`, `min_samples_leaf ∈ {1, 2}`, and `class_weight ∈ {None, "balanced", "balanced_subsample"}`.

Total controlled budget: **14 candidates** (`2` Dummy + `6` SVM + `6` Random Forest). No synthetic oversampling (e.g., SMOTE) was applied.

## 6. Validation results (all 14 candidates)

Primary selection metric: **Validation Macro F1**. These are validation scores, not final generalization performance.

| Candidate | Family | Accuracy | Bal. Acc | Macro Prec | Macro Rec | Macro F1 | Weighted F1 | OvR ROC-AUC (Macro) | Fit (s) | Infer (s) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_most_frequent` | dummy | 0.1333 | 0.1250 | 0.0167 | 0.1250 | 0.0294 | 0.0314 | 0.5000 | 0.017 | 0.001 |
| `dummy_stratified` | dummy | 0.1083 | 0.1094 | 0.1041 | 0.1094 | 0.1056 | 0.1054 | 0.4908 | 0.001 | 0.002 |
| `svm_rbf_c1_scale` | svm | 0.5083 | 0.4766 | 0.4489 | 0.4766 | 0.4541 | 0.4844 | 0.8463 | 0.855 | 0.123 |
| **`svm_rbf_c1_scale_bal`** | **svm** | **0.5125** | **0.4883** | **0.4827** | **0.4883** | **0.4749** | **0.4977** | **0.8471** | **0.756** | **0.120** |
| `svm_rbf_c5_scale_bal` | svm | 0.4833 | 0.4570 | 0.4674 | 0.4570 | 0.4468 | 0.4717 | 0.8458 | 0.550 | 0.053 |
| `svm_rbf_c10_scale` | svm | 0.4833 | 0.4570 | 0.4690 | 0.4570 | 0.4468 | 0.4717 | 0.8457 | 0.412 | 0.051 |
| `svm_rbf_c10_scale_bal` | svm | 0.4833 | 0.4570 | 0.4690 | 0.4570 | 0.4468 | 0.4717 | 0.8457 | 0.413 | 0.052 |
| `svm_rbf_c10_g0005_bal` | svm | 0.4750 | 0.4531 | 0.4769 | 0.4531 | 0.4446 | 0.4647 | 0.8490 | 0.394 | 0.050 |
| `rf_200_dnone_s2_l1` | random_forest | 0.4458 | 0.4180 | 0.3892 | 0.4180 | 0.3915 | 0.4176 | 0.8255 | 1.418 | 0.033 |
| `rf_200_dnone_s2_l1_bal` | random_forest | 0.4500 | 0.4258 | 0.5000 | 0.4258 | 0.3992 | 0.4180 | 0.8393 | 1.308 | 0.033 |
| `rf_300_d12_s4_l2_bal` | random_forest | 0.4417 | 0.4141 | 0.3774 | 0.4141 | 0.3865 | 0.4123 | 0.8463 | 1.804 | 0.055 |
| `rf_300_d16_s4_l2` | random_forest | 0.4583 | 0.4297 | 0.4001 | 0.4297 | 0.3988 | 0.4253 | 0.8440 | 1.791 | 0.047 |
| `rf_300_d16_s4_l2_bal` | random_forest | 0.4375 | 0.4102 | 0.3807 | 0.4102 | 0.3828 | 0.4084 | 0.8486 | 1.776 | 0.054 |
| `rf_500_d20_s2_l1_balsub` | random_forest | 0.4583 | 0.4297 | 0.3844 | 0.4297 | 0.3963 | 0.4227 | 0.8536 | 3.528 | 0.079 |

### Metric limitations

- **Accuracy**: weights `neutral` half as heavily as every other class (`16` vs `32` validation clips); `dummy_most_frequent` scores `0.1333` by predicting a single class (`calm`), while achieving `0.0294` Macro F1.
- **Macro F1 / Balanced Accuracy**: treat all 8 emotions equally, making weak `neutral` performance visible, though with only `16` `neutral` validation samples each single clip shifts `neutral` recall by `0.0625`.
- **OvR ROC-AUC**: computed safely because all 8 classes are present in validation and probabilities sum to 1. It measures ranking separability rather than thresholded decision accuracy (e.g., `rf_500_d20_s2_l1_balsub` achieved slightly higher Macro ROC-AUC `0.8536` despite lower Macro F1 `0.3963`). Note that for `dummy_most_frequent`, constant probabilities yield exact chance AUC (`0.5000`).

## 7. Selected classical baseline and rationale

**Selected baseline**: `svm_rbf_c1_scale_bal` (`StandardScaler` + `SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True)`).

- **Validation Macro F1**: **`0.4749`** (`+0.3693` over `dummy_stratified`, `+0.0757` over best Random Forest `rf_200_dnone_s2_l1_bal`).
- **Balanced Accuracy**: `0.4883` | **Accuracy**: `0.5125` | **Weighted F1**: `0.4977` | **OvR Macro ROC-AUC**: `0.8471`.
- **Regularization & class weighting**: `C=1.0` outperformed higher-capacity `C=5.0`/`C=10.0` settings (`0.4749` vs `0.4468`), indicating stronger generalization across unseen speakers; `class_weight="balanced"` improved Macro F1 by `+0.0208` over unweighted `C=1.0` (`0.4749` vs `0.4541`), partially offsetting `neutral`'s half-sized count.
- **Efficiency**: `0.756 s` fit, `0.120 s` batch inference (`240` clips), `1.33 MB` serialized pipeline artifact.

### Per-class validation metrics (`svm_rbf_c1_scale_bal` vs best RF `rf_200_dnone_s2_l1_bal`)

| Emotion | Support | SVM Prec | SVM Rec | SVM F1 | RF F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `neutral` | 16 | 0.1429 | 0.1250 | 0.1333 | 0.1176 |
| `calm` | 32 | 0.5000 | 0.2500 | 0.3333 | 0.4407 |
| `happy` | 32 | 0.5294 | 0.5625 | 0.5455 | 0.3881 |
| `sad` | 32 | 0.2917 | 0.2188 | 0.2500 | 0.0784 |
| `angry` | 32 | 0.6316 | 0.7500 | 0.6857 | 0.6588 |
| `fearful` | 32 | 0.6296 | 0.5312 | 0.5763 | 0.3846 |
| `disgust` | 32 | 0.3800 | 0.5938 | 0.4634 | 0.4198 |
| `surprised` | 32 | 0.7568 | 0.8750 | 0.8116 | 0.7059 |

### Validation confusion matrix (`svm_rbf_c1_scale_bal`, rows=true, cols=predicted)

| True \ Pred | neu | calm | hap | sad | ang | fea | dis | sur |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `neutral` (16) | **2** | 3 | 2 | 3 | 0 | 0 | 6 | 0 |
| `calm` (32) | 5 | **8** | 1 | 10 | 0 | 0 | 7 | 1 |
| `happy` (32) | 0 | 0 | **18** | 0 | 6 | 4 | 4 | 0 |
| `sad` (32) | 3 | 5 | 2 | **7** | 0 | 5 | 7 | 3 |
| `angry` (32) | 2 | 0 | 0 | 1 | **24** | 0 | 5 | 0 |
| `fearful` (32) | 0 | 0 | 4 | 1 | 4 | **17** | 1 | 5 |
| `disgust` (32) | 2 | 0 | 5 | 2 | 3 | 1 | **19** | 0 |
| `surprised` (32) | 0 | 0 | 2 | 0 | 1 | 0 | 1 | **28** |

## 8. Error analysis

This analysis examines acoustic pattern classification errors on the `240` validation recordings (`117` errors, `48.75%` error rate for `svm_rbf_c1_scale_bal`; `132` errors, `55.00%` error rate for best RF `rf_200_dnone_s2_l1_bal`). It does not claim genuine psychological emotion recognition or speculate about individual utterances.

1. **Commonly confused pairs (SVM)**:
   - `calm` → `sad`: `10 / 32` (`31.25%`); reverse `sad` → `calm`: `5 / 32` (`15.62%`).
   - `calm` → `disgust`: `7 / 32` (`21.88%`) and `sad` → `disgust`: `7 / 32` (`21.88%`).
   - `neutral` → `disgust`: `6 / 16` (`37.50%`), `happy` → `angry`: `6 / 32` (`18.75%`).
   - `fearful` → `surprised`: `5 / 32` (`15.62%`), `angry` → `disgust`: `5 / 32` (`15.62%`), `disgust` → `happy`: `5 / 32` (`15.62%`).
2. **Weakest vs strongest categories**:
   - Low-arousal categories struggled severely: `neutral` (`F1=0.1333`), `sad` (`F1=0.2500`), and `calm` (`F1=0.3333`) account for the majority of off-diagonal confusion. `disgust` acted as a broad attractor (`precision=0.3800`, `recall=0.5938`).
   - High-arousal or spectrally distinct acted categories performed much better: `surprised` (`F1=0.8116`), `angry` (`F1=0.6857`), `fearful` (`F1=0.5763`), and `happy` (`F1=0.5455`).
3. **Model-family differences**:
   - RBF SVM outperformed Random Forest on `7 / 8` classes, especially `sad` (`0.2500` vs `0.0784`), `fearful` (`0.5763` vs `0.3846`), and `happy` (`0.5455` vs `0.3881`).
   - Random Forest beat SVM only on `calm` (`F1=0.4407` vs `0.3333`), while suffering even higher confusion between `fearful` and `happy`/`angry` (`7` errors each) and predicting `neutral` only once (`precision=1.0000`, `recall=0.0625`).
4. **Speaker variation (validation actors)**:

| Actor ID | Samples | SVM Acc | SVM Macro F1 | RF Acc | RF Macro F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `12` | 60 | 0.5333 | 0.5060 | 0.4333 | 0.3727 |
| `16` | 60 | 0.4500 | 0.3434 | 0.4500 | 0.3139 |
| `22` | 60 | 0.4667 | 0.4474 | 0.3833 | 0.3835 |
| `24` | 60 | 0.6000 | 0.5307 | 0.5333 | 0.4643 |

   Validation Macro F1 spans **`0.1873`** across the four unseen speakers for SVM (`0.3434` on Actor `16` vs `0.5307` on Actor `24`), underscoring substantial inter-speaker acoustic variance.
5. **Acoustic interpretation**: Aggregating MFCCs into utterance-level mean/std/delta summaries discards temporal pitch contour, pacing, pause timing, and loudness trajectory — cues that may help separate low-arousal categories (`neutral`, `calm`, `sad`) whose long-term spectral envelopes overlap. Temporal models (CNN/LSTM) will test whether preserving time-frequency structure reduces these confusions.

## 9. Limitations

1. **Validation actor-ID parity imbalance (important)**: The splitter depended strictly on `actor_id` and `emotion_label` distributions (no gender column exists in the canonical manifest). By chance under `seed=42`, all four validation actors (`12, 16, 22, 24`) are **even-numbered** (female in the published RAVDESS naming convention), whereas `train` has `9` odd / `7` even actors and reserved `test` (`14, 15, 17, 20`) has `2` odd / `2` even actors. The split was **not** modified after viewing validation scores to avoid post-hoc selection bias. Phase 5/6 models should be compared on the exact same `split_id=c9cccf86a5bb`, and future robustness work may add grouped cross-validation across all 24 actors.
2. **Small validation panel**: Only `4` actors (`240` clips, `16` `neutral`) determine validation rankings; differences of `0.01–0.02` Macro F1 lie well within single-actor noise.
3. **Acted, studio-clean English corpus**: Results reflect acted speech from 24 North American actors reciting two lexical sentences, not conversational or real-world noisy audio, and do not generalize automatically across languages, accents, or recording conditions.
4. **No test-set evaluation yet**: All metrics in this report are validation metrics only.
5. **Library deprecation notices observed**: `scikit-learn 1.9.0` emits a `FutureWarning` that `SVC(probability=True)` is deprecated in favor of `CalibratedClassifierCV(SVC(), ensemble=False)` (removal in 1.11); `joblib 1.5.3` emits a `DeprecationWarning` on `NumPy 2.5.2` regarding `array.shape` assignment. Both ran cleanly without errors.

## 10. Artifacts and visualizations

Tracked summary data (no model weights or private paths):
- `data/metadata/speaker_independent_split.csv`
- `data/metadata/speaker_independent_split_summary.json`
- `data/metadata/baseline_experiment_summary.json`

Local gitignored outputs (`artifacts/baselines/`):
- `selected_baseline_model.joblib` (`1,332,009` bytes; **load only from trusted local sources**)
- `selected_baseline_metadata.json` (`split_id`, `feature_config`, `feature_dimension`, `emotion_mapping`, `training_seed`, actor IDs, hyperparameters, validation metrics, library versions, `test_evaluated=false`)
- `experiment_results.json`
- `error_analysis.json`
- `plots/01_emotion_distribution_by_partition.png`
- `plots/02_validation_macro_f1_comparison.png`
- `plots/03_validation_confusion_matrix_selected.png`
- `plots/04_per_class_metrics_comparison.png`

Inference smoke check: round-trip load through `speechsense.inference.classical.ClassicalEmotionPredictor` verified matching prediction on the first validation sample.

## 11. Reproduction instructions

From repository root using the existing `.venv` (reuses cached features and saved split without retraining unless `--force` is passed):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts/run_classical_baselines.py
```

Environment recorded during execution: Python `3.14.6`, NumPy `2.5.2`, SciPy `1.18.1`, Scikit-learn `1.9.0`, Joblib `1.5.3`, Matplotlib `3.11.2`, base commit `638e5ea81b01309e559ae60ac11308b00ddc8c8a`, timestamp `2026-12-26T22:55:44.628745+00:00`.
