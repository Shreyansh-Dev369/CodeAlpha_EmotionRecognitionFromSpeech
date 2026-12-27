# Model Card — SpeechSense Classical Baseline (`svm_rbf_c1_scale_bal`)

## Model details

- **Name**: `svm_rbf_c1_scale_bal` (selected SpeechSense v0.1 experimental model)
- **Type**: Scikit-learn `Pipeline` (`StandardScaler` + `SVC(kernel="rbf", C=1.0, gamma="scale", class_weight="balanced", probability=True)`)
- **Artifact**: `artifacts/final_model/model.joblib` (`1,332,009` bytes; tracked under narrow `.gitignore` exception for deployment; SHA-256 `57e874f3ad37c71746acdab2cda2473cf93a52b4046b3a44312431f5d2933f3b`; Joblib/pickle-based — load only trusted copies)
- **Manifest**: `artifacts/final_model/model_manifest.json` (`7,112` bytes; tracked under narrow `.gitignore` exception; SHA-256 `dd0a7c985a5363e42be647a4f60f7ff08af27930af3789bd9c2df6e2e53561af`)
- **Input representation**: `160`-dim masked MFCC summary vector derived from mono `22,050 Hz` audio padded up to `5.5 s` (`40` MFCCs × `{mean, std, delta_mean, delta_std}`, `config_fingerprint = 652f7f8bc59f363e`)
- **Output classes** (`8`, RAVDESS order): `01 neutral`, `02 calm`, `03 happy`, `04 sad`, `05 angry`, `06 fearful`, `07 disgust`, `08 surprised`
- **Training split**: `split_id = c9cccf86a5bb` (`16` training actors, `n = 959` utterances; `4` validation actors, `n = 240`; `4` held-out test actors, `n = 240`)
- **Runtime**: CPU-only (`~24–30 ms` warm / `~760–810 ms` cold single-clip inference on local CPU after librosa/numba warmup); peak app RSS `~297.5 MB`; no GPU or PyTorch required. Requires `scikit-learn>=1.5,<1.11` (`SVC(probability=True)` deprecated in `1.9` for removal in `1.11`).

## Intended use

- Educational and portfolio demonstration of reproducible speaker-independent speech emotion recognition (`SER`) pipelines.
- Interactive acoustic pattern exploration in the SpeechSense Streamlit audio laboratory (`app/streamlit_app.py`).

## Prohibited / out-of-scope uses

- **Not** a psychological, clinical, medical, or mental-health diagnostic tool.
- **Not** intended for hiring, screening, surveillance, proctoring, law enforcement, customer scoring, or any automated decision affecting an individual's rights, safety, or wellbeing.
- Do not interpret the predicted category or confidence score as a speaker's genuine internal emotional state.

## Quantitative performance (speaker-independent)

| Partition | Actors | Samples | Macro F1 | Balanced Acc | Accuracy | OvR Macro ROC-AUC |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Validation *(selection)* | `12, 16, 22, 24` | 240 | 0.4749 | 0.4883 | 0.5125 | 0.8471 |
| **Held-out test *(single pass)*** | `14, 15, 17, 20` | 240 | **0.4182** | **0.4375** | **0.4292** | **0.8226** |

## Calibration & confidence guidance

- Confidence outputs come from `SVC(probability=True)` pairwise Platt scaling and are **uncalibrated** (`ECE = 0.1006`, `Brier = 0.7153` on held-out test).
- Mid-high scores (`0.60–0.90`) overstate empirical test accuracy (`40%–67%`), and mean confidence on wrong test predictions was `0.4601`. Display confidence solely as relative acoustic model scores, never as calibrated truth probabilities.

## Known limitations & bias risks

1. **Modest accuracy & weak classes**: Overall test Macro F1 is `0.4182`; `sad` (`0.1702` F1, `12.5%` recall) and `disgust` (`0.3158` F1) perform poorly, while `surprised` (`54` preds vs `32` true) and `neutral` (`38` vs `16`) are over-predicted.
2. **Demographic & linguistic narrowness**: Trained exclusively on **24 North American English adult actors** reciting two fixed sentences in a quiet studio. Generalization to other languages, accents, ages, speech impairments, spontaneous emotion, or noisy environments is **unproven and expected to degrade**.
3. **Acted vs natural speech**: Prompted studio performances exaggerate prosodic cues compared with real-world speech.
4. **Input sensitivity**: Cropping a `3.47 s` neutral clip to `1.5 s` flipped the prediction to `fearful` (`0.637`). Audio longer than `5.5 s` or near-silent (`peak < 1e-5`) is rejected explicitly by `SpeechSensePredictor`.
5. **Validation panel parity**: All 4 validation actors (`12, 16, 22, 24`) were even-numbered (female in RAVDESS coding); test (`14, 15, 17, 20`) was balanced (`2` odd / `2` even).

## Dataset attribution & licence

- **Dataset**: RAVDESS speech-only subset (`Audio_Speech_Actors_01-24.zip`), Zenodo record `1188976` (`https://doi.org/10.5281/zenodo.1188976`).
- **Citation**: Livingstone, S. R., & Russo, F. A. (2018). *PLoS ONE*, 13(5), e0196391. https://doi.org/10.1371/journal.pone.0196391
- **Licence**: **CC BY-NC-SA 4.0** (attribution required; non-commercial; share-alike). Review CC BY-NC-SA 4.0 terms before redistributing trained weights or hosting any public service. Raw dataset files are never redistributed in this repository.
