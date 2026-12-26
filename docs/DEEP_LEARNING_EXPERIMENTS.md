# Deep Learning Experiments (CNN & LSTM)

This report documents Phase 5 of SpeechSense: compact PyTorch CNN and LSTM models trained on cached RAVDESS Log-Mel spectrograms and temporal MFCC sequences against the locked speaker-independent split (`split_id = c9cccf86a5bb`).

> **Scope note**: All metrics below are **validation metrics only** (`4` held-out actors, `n = 240`). The final **test partition (`4` actors: `14, 15, 17, 20`, `n = 240`) remains completely untouched**. Deep learning models trained from scratch on `959` utterances did **not** beat the Phase 4 classical RBF SVM baseline on validation Macro F1.

## 1. Prerequisites and input reuse

- Reused canonical manifest: `data/metadata/ravdess_speech_manifest.csv` (`1,439` valid unique clips, `24` actors).
- Reused cached features (`config_fingerprint = 652f7f8bc59f363e`, zero regeneration):
  - `data/processed/log_mel/*.npz` (`(64, 474)` `float32`, `frame_mask`, `valid_frames`) → CNN input.
  - `data/processed/mfcc/*.npz` (`(40, 474)` `float32`, `frame_mask`, `valid_frames`) → LSTM input (transposed to `(T, C)` = `(474, 40)`).
- Reused locked speaker-independent split: `data/metadata/speaker_independent_split.csv` (`split_id = c9cccf86a5bb`, `0` actor overlap):
  - `train`: `16` actors, `n = 959` (`neutral=64`, `happy=127`, other six `128` each).
  - `val`: `4` actors (`12, 16, 22, 24`), `n = 240` (`neutral=16`, other seven `32` each).
  - `test` *(never loaded from disk)*: `4` actors (`14, 15, 17, 20`), `n = 240`.
- Reused Phase 4 classical baseline reference: `data/metadata/baseline_experiment_summary.json` (`svm_rbf_c1_scale_bal`, validation Macro F1 = `0.4749`).

## 2. Implemented architectures

No TensorFlow, transformers, or hybrid architectures were introduced. Both models output raw 8-class logits matching `EMOTION_LABELS` (`neutral, calm, happy, sad, angry, fearful, disgust, surprised`).

### A. `LogMelCNN` (`src/speechsense/models/deep.py`)

- Input: `(B, 1, 64, 474)` normalized Log-Mel spectrogram + `valid_frames` lengths.
- Backbone: 4 convolutional blocks (`1→16→32→64→96` channels, `3×3` conv, `padding=1`, `bias=False`, `BatchNorm2d`, `ReLU`), 3× `MaxPool2d(2, 2)` after blocks 1–3, spatial `Dropout2d(0.175)` after blocks 2–3.
- Pooling: frequency-mean/max + padding-aware masked temporal mean & max over downsampled valid frames (`clamp(valid_frames // 8, 1, T')`), with `AdaptiveAvgPool2d((1, 1))` fallback when `lengths` is omitted → `192`-dim vector.
- Classifier head: `Dropout(0.35) → Linear(192, 64) → ReLU → Dropout(0.35) → Linear(64, 8)`.
- **Trainable parameters**: **`91,768`**.

### B. `MFCCLSTM` (`src/speechsense/models/deep.py`)

- Input: `(B, 474, 40)` normalized MFCC sequence + `valid_frames` lengths.
- Temporal downsampling: exact padding-invariant stride `temporal_downsample = 2` (`x[:, ::2, :]`, `down_lengths = ceil(valid_frames / 2)` → `T = 237`, effective step `~23.2 ms` / `43.1 frames/sec`), cutting CPU recurrence cost ~`6.5×` while never reading padded indices.
- Recurrent backbone: 2-layer bidirectional `nn.LSTM(input_size=40, hidden_size=64, num_layers=2, dropout=0.3, bidirectional=True)` using `pack_padded_sequence` / `pad_packed_sequence`.
- Pooling: concatenates true final unpadded top-layer hidden states (`[h_n[-2], h_n[-1]]`) with masked temporal mean over valid timesteps → `256`-dim vector.
- Classifier head: `Dropout(0.3) → Linear(256, 64) → ReLU → Dropout(0.3) → Linear(64, 8)`.
- **Trainable parameters**: **`170,568`**.

## 3. Training pipeline and leakage controls

Implemented in `src/speechsense/data/deep_datasets.py` and `src/speechsense/models/trainer.py`, orchestrated via `scripts/train_deep_models.py`:

- **Device handling**: automatic CUDA selection when available (`cuda` if `torch.cuda.is_available()` else `cpu`); executed on **CPU** (`torch 2.14.0+cpu`, `4` threads).
- **Training-only normalization**: per-channel `mean`/`std` fitted strictly over unpadded frames of `train` (`compute_masked_channel_stats`); padded tails deterministically filled with `0.0`. Frozen train statistics are stored inside each checkpoint.
- **Training-only class weights**: inverse-frequency weights from `train` labels normalized to mean `1.0` (`neutral=1.776`, `happy=0.895`, remaining six `0.888`).
- **Mild training-only augmentation**: disabled on validation/test.
  - CNN: Gaussian noise (`std=0.05`) on valid frames + 1 SpecAugment frequency mask (`≤8` of `64` bins) + 1 time mask (`≤32` valid frames), zero-filled.
  - LSTM: Gaussian noise (`std=0.05`) on valid frames + 1 time mask (`≤24` valid frames), zero-filled.
- **Optimization**: `AdamW(lr=1e-3, weight_decay=1e-2)`, `CrossEntropyLoss(weight=class_weights)`, gradient norm clipping `1.0`, `ReduceLROnPlateau(mode="max", factor=0.5, patience=4)` on validation Macro F1, early stopping `patience=10`, checkpoint selection strictly on validation Macro F1 (tie-break: balanced accuracy, lower val loss).
- **Safe serialization**: checkpoints store only tensors and pure Python primitives so `torch.load(..., weights_only=True)` loads without `safe_globals` or arbitrary pickle globals.

### Actual training runs executed

| Run | Batch size | Max / Completed / Best epoch | Wall time (CPU) | Notes |
| --- | ---: | ---: | ---: | --- |
| `LogMelCNN` | 16 | 30 / 26 / **16** | `415.31 s` (~6.9 min) | An initial `batch_size=32` combined run hit a Windows CPU allocator limit (`1.4 GB` free virtual memory, `0.15 GB` free on `C:`) at epoch 9; freeing raw buffers immediately after dataset setup and using `batch_size=16`, `4` threads resolved it cleanly. `TorchVersion` subclass in `library_versions` was converted to `str` and re-verified via strict `weights_only=True` reload without retraining. |
| `MFCCLSTM` | 32 | 35 / 22 / **12** | `1,255.76 s` (~20.9 min) | An initial unstrided `T=474`, `batch_size=16` run (~`90–105 s/epoch`) was cancelled after epoch 5 and replaced by `temporal_downsample=2` (`T=237`, `batch_size=32`, ~`57 s/epoch` actual wall time). Checkpoint saved and verified via strict `weights_only=True` reload. |

## 4. Validation results — classical vs deep learning

All metrics computed on the identical speaker-independent validation split (`n = 240`, `4` actors; **test partition untouched**):

| Model | Params | Modality | Accuracy | Bal. Acc | Macro Prec | Macro Rec | Macro F1 | Weighted F1 | OvR Macro ROC-AUC | Best val loss |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `dummy_stratified` | — | MFCC summary | 0.1083 | 0.1094 | 0.1041 | 0.1094 | 0.1056 | 0.1054 | 0.4908 | — |
| `rf_200_dnone_s2_l1_bal` | — | MFCC summary | 0.4500 | 0.4258 | 0.5000 | 0.4258 | 0.3992 | 0.4180 | 0.8393 | — |
| **`svm_rbf_c1_scale_bal`** | — | **MFCC summary** | **0.5125** | **0.4883** | **0.4827** | **0.4883** | **0.4749** | **0.4977** | **0.8471** | — |
| `LogMelCNN` | 91,768 | Log-Mel `(64, 474)` | 0.4208 | 0.4414 | 0.3596 | 0.4414 | 0.3508 | 0.3446 | 0.8327 | 1.6812 |
| `MFCCLSTM` | 170,568 | MFCC seq `(474, 40)` stride 2 | 0.4250 | 0.3984 | 0.4258 | 0.3984 | 0.4008 | 0.4275 | 0.8079 | 1.6519 |

### Per-class validation F1 comparison

| Emotion | Support | Best SVM | Best RF | `LogMelCNN` | `MFCCLSTM` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `neutral` | 16 | 0.1333 | 0.1176 | **0.4444** | 0.0000 |
| `calm` | 32 | 0.3333 | 0.4407 | **0.7692** | 0.4762 |
| `happy` | 32 | **0.5455** | 0.3881 | 0.0000 | 0.2500 |
| `sad` | 32 | 0.2500 | 0.0784 | 0.2105 | **0.2796** |
| `angry` | 32 | **0.6857** | 0.6588 | 0.5185 | 0.6415 |
| `fearful` | 32 | **0.5763** | 0.3846 | 0.0000 | 0.5000 |
| `disgust` | 32 | **0.4634** | 0.4198 | 0.3636 | 0.3824 |
| `surprised` | 32 | **0.8116** | 0.7059 | 0.5000 | 0.6765 |

### Per-actor validation Macro F1

| Actor ID | Samples | SVM | RF | `LogMelCNN` | `MFCCLSTM` |
| --- | ---: | ---: | ---: | ---: | ---: |
| `12` | 60 | 0.5060 | 0.3727 | 0.3629 | 0.4231 |
| `16` | 60 | 0.3434 | 0.3139 | 0.3023 | 0.4278 |
| `22` | 60 | 0.4474 | 0.3835 | 0.3294 | 0.2437 |
| `24` | 60 | 0.5307 | 0.4643 | 0.3598 | 0.4621 |

## 5. Key findings and error analysis

1. **Classical SVM still leads overall validation Macro F1** (`0.4749` vs LSTM `0.4008` and CNN `0.3508`). With only `16` training actors (`959` utterances), regularized margin learning on summary statistics generalizes more steadily than end-to-end neural weights trained from scratch.
2. **Opposite training regimes**:
   - **`LogMelCNN` underfitted**: training loss stayed higher than validation loss throughout (`1.86` vs `1.68` at best epoch `16`, `1.77` vs `1.63` at epoch `26`), suggesting `dropout=0.35` + SpecAugment + noise constrained learning capacity on 16 speakers. Despite strong ranking separability (`ROC-AUC = 0.8327`) and Balanced Accuracy (`0.4414`, beating RF and LSTM), `happy` and `fearful` collapsed to `0.0` F1 at epoch `16` (`happy → surprised`: `16/32`, `fearful → angry`: `14/32`, `fearful → surprised`: `11/32`).
   - **`MFCCLSTM` overfitted after epoch 12**: training loss dropped from `0.96` (ep 12) to `0.45` (ep 21) while validation loss climbed from `1.65` to `2.38`. `neutral` collapsed (`0/16` recall: `10 → sad`, `6 → calm`), and `calm → sad` (`14/32`) and `angry → disgust` (`14/32`) were the largest errors.
3. **Complementary strengths**: `LogMelCNN` excelled specifically on low-arousal **`calm` (`F1=0.7692`)** and **`neutral` (`F1=0.4444`, recall `0.7500`)** — the exact classes where SVM struggled (`0.3333` and `0.1333`). This provides a grounded hypothesis for future model selection, regularization adjustment, or validation-stage ensembling in Phase 6.

## 6. Limitations

1. **Small speaker count**: `16` training actors and `4` validation actors produce substantial variance (e.g., LSTM Macro F1 drops `0.2184` between `Actor_24` and `Actor_22`).
2. **Validation actor-ID parity imbalance (inherited from locked split `c9cccf86a5bb`)**: all `4` validation actors (`12, 16, 22, 24`) are even-numbered (female in RAVDESS coding), whereas `train` is `9` odd / `7` even and reserved `test` (`14, 15, 17, 20`) is `2` odd / `2` even. The split was intentionally preserved for fair comparison across Phases 4–6.
3. **Single random seed (`seed=42`) and single config per architecture**: deep learning runs have meaningful seed-to-seed variance on small datasets; no multi-seed sweep or large hyperparameter grid was executed under this phase's CPU budget.
4. **Acted studio-clean English speech**: results do not represent spontaneous emotion, noisy audio, or non-English speakers.
5. **Host hardware constraints**: `0.15 GB` free on `C:` and `~1.4 GB` free Windows virtual commit limited batch size and prevented running multiple PyTorch processes simultaneously.
6. **Test set untouched**: final unbiased generalization metrics will only be measured once in Phase 6 after final model selection.

## 7. Artifacts and reproducibility

Tracked summary (no weights or private paths):
- `data/metadata/deep_learning_experiment_summary.json`

Local gitignored outputs (`artifacts/deep_learning/`):
- `cnn/{best_model.pt, config.json, history.json, metrics.json}`
- `lstm/{best_model.pt, config.json, history.json, metrics.json}`
- `plots/01_training_curves.png`
- `plots/02_classical_vs_dl_macro_f1.png`
- `plots/03_cnn_val_confusion_matrix.png`
- `plots/04_lstm_val_confusion_matrix.png`

Reproduce (reuses valid checkpoints and skips retraining unless `--force` is passed):

```powershell
$env:PYTHONPATH = "src"
.\.venv\Scripts\python.exe scripts/train_deep_models.py --model cnn --batch-size 16 --num-threads 4 --epochs 30 --patience 10
.\.venv\Scripts\python.exe scripts/train_deep_models.py --model lstm --batch-size 32 --num-threads 4 --epochs 35 --patience 10
```

Environment: Python `3.14.6`, PyTorch `2.14.0+cpu`, NumPy `2.5.2`, Scikit-learn `1.9.0`, base commit `23477f0e20078d694b695e005d7d185a83d758d1`.
