# Data Directory Convention

Raw archives, extracted audio, interim files, and processed feature caches are gitignored. Only safe, relative-path metadata under `data/metadata/` and documentation are tracked in Git.

## Layout

- `data/raw/RAVDESS/Audio_Speech_Actors_01-24.zip`: unmodified official speech-only archive (gitignored).
- `data/raw/RAVDESS/Audio_Speech_Actors_01-24/`: unmodified extracted `.wav` recordings grouped under `Actor_01/`–`Actor_24/` (gitignored).
- `data/interim/`: temporary validated processing outputs (gitignored).
- `data/processed/`: cached `.npz` feature bundles (`mfcc/`, `log_mel/`, `classical_features/`) and `feature_metadata.json` (`allow_pickle=False`, gitignored).
- `data/metadata/`: tracked, safe experiment metadata and summaries:
  - `ravdess_speech_manifest.csv` — canonical per-file manifest (`1,440` rows; `1,439` valid unique, `1` duplicate flagged `invalid`).
  - `ravdess_validation_report.json` — archive integrity and dataset validation summary.
  - `feature_extraction_report.json` — Phase 3 preprocessing/extraction run record (`config_fingerprint=652f7f8bc59f363e`).
  - `speaker_independent_split.csv` — canonical `actor_id`-grouped partition assignment (`split_id=c9cccf86a5bb`, `0` overlap).
  - `speaker_independent_split_summary.json` — split counts, actor IDs, and class proportions.
  - `baseline_experiment_summary.json` — Phase 4 validation metrics across 14 classical candidates.
  - `deep_learning_experiment_summary.json` — Phase 5 validation metrics for `LogMelCNN` and `MFCCLSTM`.
  - `final_evaluation_summary.json` — Phase 6 validation comparison, single-pass held-out test metrics, calibration diagnostics, and safety probes.
- `data/external/` (optional local directory): reserved if secondary evaluation datasets (`TESS`, `EMO-DB`) are ever evaluated after compatibility and licence review.

## RAVDESS speech-only filename schema

Filenames use seven hyphen-delimited numeric tokens (`MM-VV-EE-II-SS-RR-AA.wav`):

- `MM` (modality): `03` = audio-only
- `VV` (vocal channel): `01` = speech
- `EE` (emotion): `01` neutral, `02` calm, `03` happy, `04` sad, `05` angry, `06` fearful, `07` disgust, `08` surprised
- `II` (intensity): `01` normal, `02` strong (`01` only for neutral)
- `SS` (statement): `01` or `02`
- `RR` (repetition): `01` or `02`
- `AA` (actor ID): `01`–`24` (preserved as zero-padded strings for speaker-independent splits)

## Source and licence

- Source: https://zenodo.org/records/1188976 (`10.5281/zenodo.1188976`)
- Official page: https://smartlaboratory.org/resources/speech-song-database-ravdess/
- Citation: Livingstone & Russo (2018), PLoS ONE `10.1371/journal.pone.0196391`
- Licence (verified from Zenodo API metadata): **CC BY-NC-SA 4.0** (attribution, non-commercial, share-alike). Never commit raw audio or dataset archives. See `docs/DATASET_CARD.md` for full validation findings.
