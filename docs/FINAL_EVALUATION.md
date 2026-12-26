# Final Evaluation, Model Comparison & Robustness Analysis

This document records Phase 6 of SpeechSense: validation comparison across all completed model families, locking of the winning model prior to test evaluation, **single-pass** evaluation on the held-out speaker-independent test set, calibration diagnostics, and robustness/safety probes.

> **Responsible-use disclaimer**: SpeechSense performs experimental acoustic pattern classification trained on acted North American English studio speech (RAVDESS). Predicted emotion labels and uncalibrated confidence scores **do not** identify or diagnose genuine psychological or emotional states.

## 1. Evaluation integrity rules preserved

- Reused locked speaker-independent split `data/metadata/speaker_independent_split.csv` (`split_id = c9cccf86a5bb`, `seed = 42`, `0` actor overlap, `1,439` valid unique recordings):
  - `train`: `16` actors (`01, 02, 03, 04, 05, 06, 07, 08, 09, 10, 11, 13, 18, 19, 21, 23`), `n = 959`.
  - `val`: `4` actors (`12, 16, 22, 24` — all even-numbered), `n = 240`.
  - `test`: `4` actors (`14, 15, 17, 20` — `2` odd / `2` even), `n = 240`.
- All scalers, class weights, and neural channel statistics were fitted strictly on `train`.
- **Selection happened strictly on validation Macro F1** before loading a single test recording.
- Held-out test evaluation executed **exactly once** (`test_evaluation_pass_count = 1`, guarded in `scripts/run_final_evaluation.py`). No hyperparameter tuning, threshold adjustment, feature changes, or model switching occurred after observing test metrics.

## 2. Complete validation model comparison (all completed runs)

Primary selection metric: **Validation Macro F1**.

| Model | Family | Input modality | Params / Artifact size | Train time (CPU) | Val Acc | Val Bal Acc | Val Macro Prec | Val Macro Rec | Val Macro F1 | Val Weighted F1 | Val OvR Macro ROC-AUC |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_most_frequent` | Dummy | MFCC summary (`160`) | — | 0.017 s | 0.1333 | 0.1250 | 0.0167 | 0.1250 | 0.0294 | 0.0314 | 0.5000 |
| `dummy_stratified` | Dummy | MFCC summary (`160`) | — | 0.001 s | 0.1083 | 0.1094 | 0.1041 | 0.1094 | 0.1056 | 0.1054 | 0.4908 |
| `rf_200_dnone_s2_l1_bal` | Random Forest | MFCC summary (`160`) | — | 1.308 s | 0.4500 | 0.4258 | 0.5000 | 0.4258 | 0.3992 | 0.4180 | 0.8393 |
| `LogMelCNN` | CNN | Log-Mel `(1, 64, 474)` | `91,768` / `382 KB` | 415.31 s | 0.4208 | 0.4414 | 0.3596 | 0.4414 | 0.3508 | 0.3446 | 0.8327 |
| `MFCCLSTM` | LSTM | MFCC seq `(474, 40)` stride 2 | `170,568` / `693 KB` | 1,255.76 s | 0.4250 | 0.3984 | 0.4258 | 0.3984 | 0.4008 | 0.4275 | 0.8079 |
| **`svm_rbf_c1_scale_bal`** | **SVM (RBF, scaled)** | **MFCC summary (`160`)** | **Kernel / `1.33 MB`** | **0.756 s** | **0.5125** | **0.4883** | **0.4827** | **0.4883** | **0.4749** | **0.4977** | **0.8471** |

Batch inference time measured on CPU: SVM `0.120 s` (val, `240` clips) / `0.243 s` (test, `240` clips). End-to-end single WAV CPU inference via `SpeechSensePredictor`: `2.62 s` cold start (includes librosa/numba warmup), **`94.95 ms`** warm repeat.

### Selection rationale

`svm_rbf_c1_scale_bal` (`StandardScaler` → `SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True)`) led **every** validation metric simultaneously (`+0.0741` Macro F1 over LSTM, `+0.0757` over Random Forest, `+0.1241` over CNN, `+0.3693` over stratified Dummy), trains in under `1 s` on CPU, and runs without PyTorch runtime overhead. It was locked before touching test data.

## 3. Held-out test evaluation (single pass — `n = 240`, `4` unseen actors)

| Metric | Validation (`12, 16, 22, 24`) | Held-out test (`14, 15, 17, 20`) | Difference (Test − Val) |
| --- | ---: | ---: | ---: |
| **Macro F1** *(primary)* | **0.4749** | **0.4182** | `-0.0567` |
| Balanced Accuracy | 0.4883 | 0.4375 | `-0.0508` |
| Accuracy | 0.5125 | 0.4292 | `-0.0833` |
| Macro Precision | 0.4827 | 0.4440 | `-0.0387` |
| Macro Recall | 0.4883 | 0.4375 | `-0.0508` |
| Weighted F1 | 0.4977 | 0.4238 | `-0.0738` |
| OvR Macro ROC-AUC | 0.8471 | 0.8226 | `-0.0245` |
| OvR Weighted ROC-AUC | 0.8484 | 0.8215 | `-0.0269` |

`0.4182` Macro F1 / `0.4375` Balanced Accuracy clearly outperforms chance (`0.1250` Balanced Accuracy, ~`3.5×` above random), demonstrating meaningful but **modest and speaker-dependent** acoustic generalization rather than production-grade reliability.

### Per-class held-out test metrics

| Emotion | Support | Pred count | Val F1 | Test Prec | Test Rec | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `neutral` | 16 | 38 | 0.1333 | 0.2368 | 0.5625 | 0.3333 |
| `calm` | 32 | 25 | 0.3333 | 0.7600 | 0.5938 | **0.6667** |
| `happy` | 32 | 18 | 0.5455 | 0.5556 | 0.3125 | 0.4000 |
| `sad` | 32 | 15 | 0.2500 | 0.2667 | 0.1250 | **0.1702** |
| `angry` | 32 | 27 | 0.6857 | 0.5556 | 0.4688 | 0.5085 |
| `fearful` | 32 | 38 | 0.5763 | 0.4474 | 0.5312 | 0.4857 |
| `disgust` | 32 | 25 | 0.4634 | 0.3600 | 0.2812 | 0.3158 |
| `surprised` | 32 | 54 | 0.8116 | 0.3704 | 0.6250 | 0.4651 |

### Held-out test confusion matrix (rows = true, cols = predicted)

| True \ Pred | neu | calm | hap | sad | ang | fea | dis | sur |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `neutral` (16) | **9** | 0 | 0 | 1 | 0 | 0 | 4 | 2 |
| `calm` (32) | 8 | **19** | 0 | 3 | 0 | 1 | 0 | 1 |
| `happy` (32) | 3 | 0 | **10** | 0 | 4 | 9 | 0 | 6 |
| `sad` (32) | 7 | 3 | 4 | **4** | 1 | 7 | 2 | 4 |
| `angry` (32) | 1 | 2 | 2 | 1 | **15** | 1 | 5 | 5 |
| `fearful` (32) | 2 | 0 | 1 | 5 | 2 | **17** | 1 | 4 |
| `disgust` (32) | 5 | 1 | 0 | 1 | 4 | 0 | **9** | 12 |
| `surprised` (32) | 3 | 0 | 1 | 0 | 1 | 3 | 4 | **20** |

### Top test error pairs (`137 / 240` errors, `57.08%` error rate)

- `disgust → surprised`: `12 / 32` (`37.5%`)
- `happy → fearful`: `9 / 32` (`28.1%`)
- `calm → neutral`: `8 / 32` (`25.0%`)
- `sad → fearful`: `7 / 32` (`21.9%`) and `sad → neutral`: `7 / 32` (`21.9%`)
- `happy → surprised`: `6 / 32` (`18.8%`)

`calm` and `neutral` shifted sharply upward from validation (`0.333→0.667` and `0.133→0.333`), while `surprised` dropped (`0.812→0.465`), consistent with the Phase 4-documented imbalance where all 4 validation actors were even-numbered vs `2` odd / `2` even test actors. **`sad` remained consistently the weakest class** across both validation (`0.250`) and test (`0.170`, `4 / 32` recalled).

## 4. Per-actor test variance & recording characteristics

| Actor ID | RAVDESS ID parity | Samples | Accuracy | Balanced Acc | Macro F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| `14` | even | 60 | 0.4000 | 0.3906 | 0.3767 |
| `15` | odd | 60 | 0.4167 | 0.4531 | 0.4109 |
| `17` | odd | 60 | 0.4167 | 0.4531 | 0.3399 |
| `20` | even | 60 | 0.4833 | 0.4531 | 0.4136 |

- **Prediction dominance**: `surprised` (`54` vs `32` true) and `neutral` (`38` vs `16` true) were over-predicted; `sad` (`15` vs `32`) and `happy` (`18` vs `32`) were under-predicted.
- **Duration split**: shorter clips (`≤ 3.6036 s`, `n=125`) scored `40.80%` accuracy vs longer clips (`> 3.6036 s`, `n=115`) at `45.22%`.
- **Channel split**: `2` stereo downmixed clips (`Actor_20`) scored `50.0%` (too small for statistical conclusions) vs `238` mono clips at `42.86%`.

## 5. Confidence calibration diagnostic (uncalibrated)

Diagnostics computed strictly on held-out test (`n = 240`, `10` bins; **not** used to recalibrate or tune):

- **Expected Calibration Error (ECE)**: **`0.1006`**
- **Multiclass Brier score**: **`0.7153`**
- Mean confidence — all: `0.5067` | correct: `0.5688` | **incorrect: `0.4601`**
- Notable mid-high overconfidence:
  - `[0.50, 0.60]` (`n=34`): mean conf `0.546` vs accuracy **`0.441`**
  - `[0.60, 0.70]` (`n=25`): mean conf `0.651` vs accuracy **`0.400`**
  - `[0.70, 0.80]` (`n=21`): mean conf `0.741` vs accuracy **`0.571`**
  - `[0.80, 0.90]` (`n=18`): mean conf `0.862` vs accuracy **`0.667`**

Confidence scores from `SVC(probability=True)` pairwise Platt scaling are **uncalibrated** and must not be presented as true probabilities.

## 6. Inference robustness & safety probe

Tested end-to-end through `SpeechSensePredictor` (`src/speechsense/inference/pipeline.py`) on `03-01-01-01-01-01-14.wav` (`neutral`, `3.4701 s`, peak `0.018408`):

- **Deterministic repeat**: exact score dictionary match (`True`).
- **Amplitude scaling** (`0.25×`, `0.5×`, `1.0×`, `2.0×`): predicted `neutral` across all four levels, with confidence shifting mildly (`0.362`, `0.383`, `0.346`, `0.309`).
- **Partial duration (`1.5 s` crop)**: flipped prediction from `neutral` (`0.346`) to **`fearful` (`0.637`)** — demonstrating strong sensitivity to truncated/incomplete utterances.
- **Invalid inputs safely rejected**: silent/near-silent waveforms (`< 1e-5` peak), over-length audio (`> 5.5 s`), unsupported extensions, corrupted headers, and mismatched manifest fingerprints all raise explicit exceptions.

## 7. Out-of-distribution risks & remaining limitations

- **No cross-language, cross-accent, or real-world microphone robustness is claimed.** RAVDESS contains only studio-clean, acted North American English from 24 adults reading two fixed sentences.
- Background noise, music, overlapping speakers, room reverberation, clipping, mobile codecs, spontaneous prosody, and children/older speakers are all out-of-distribution.
- Only 4 unseen test actors (`240` clips, `16` `neutral`) contribute to held-out metrics; confidence intervals around per-class recall are wide.
- `scikit-learn 1.9.0` warns `SVC(probability=True)` is deprecated in favor of `CalibratedClassifierCV(SVC(), ensemble=False)` (removal in 1.11); `joblib 1.5.3` / `NumPy 2.5.2` emits an `array.shape` warning.

## 8. Packaged artifacts & reproduction

Tracked metadata:
- `data/metadata/final_evaluation_summary.json`

Local gitignored inference bundle (`artifacts/final_model/`):
- `model.joblib` (`1,332,009` bytes; **load only from trusted local sources**)
- `model_manifest.json` (exact `FeaturePipelineConfig`, fingerprint `652f7f8bc59f363e`, class mapping, actor splits, uncalibrated note, disclaimer, dataset licence)
- `final_test_report.json`
- `plots/{01_final_model_comparison_val.png, 02_selected_svm_test_confusion_matrix.png, 03_test_per_class_and_calibration.png}`

Reproduce (reuses cached `final_test_report.json` without re-evaluating unless `--force`):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts/run_final_evaluation.py
```
