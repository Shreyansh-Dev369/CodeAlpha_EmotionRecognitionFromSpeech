# Dataset Card — RAVDESS Speech-Only

## 1. Dataset description

The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS) is a validated corpus of acted emotional vocal expressions in North American English recorded under controlled studio conditions. SpeechSense uses only the audio-only speech subset (`Audio_Speech_Actors_01-24.zip`). Song recordings, audio-visual files, and video-only files are excluded.

## 2. Dataset source

- **Creators**: Steven R. Livingstone and Frank A. Russo
- **Official Zenodo record**: https://zenodo.org/records/1188976 (`10.5281/zenodo.1188976`)
- **Official dataset page**: https://smartlaboratory.org/resources/speech-song-database-ravdess/
- **Research publication**: Livingstone, S. R., & Russo, F. A. (2018). *The Ryerson Audio-Visual Database of Emotional Speech and Song (RAVDESS): A dynamic, multimodal set of facial and vocal expressions in North American English.* PLoS ONE, 13(5), e0196391. https://doi.org/10.1371/journal.pone.0196391
- **Downloaded archive**: `Audio_Speech_Actors_01-24.zip` (`208,468,073` bytes; MD5 `bc696df654c87fed845eb13823edef8a`)

Archive size and MD5 match the official Zenodo API metadata (`https://zenodo.org/api/records/1188976`).

## 3. Dataset licence

Verified via Zenodo record metadata (`"license": {"id": "cc-by-nc-sa-4.0"}`):

- **Licence**: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (**CC BY-NC-SA 4.0**).
- **Attribution**: Credit the original authors, publication, and Zenodo record.
- **Non-commercial**: Use is restricted to non-commercial purposes; commercial licences are managed separately by the creators.
- **Share-alike**: Distributed adaptations based on the material must carry the same licence terms.
- **Redistribution policy**: Raw archives, extracted `.wav` files, and derived audio are excluded from Git and must not be redistributed through GitHub.
- **Deployment/model-weight note**: Whether trained model weights or a publicly hosted demo constitute a derivative/commercial use under CC BY-NC-SA 4.0 is not assumed to be automatically cleared; review before any public deployment or weight release.

## 4. Recording composition

- **Discovered files**: `1,440` WAV recordings across `24` actors (`Actor_01`–`Actor_24`; odd IDs male, even IDs female).
- **Unique valid recordings**: `1,439` (`23` actors with `60` unique valid recordings; `Actor_07` has `59` unique valid recordings and `1` byte-identical duplicate — see Section 9).
- **Statements**: 2 lexically matched statements (`01`, `02`).
- **Repetitions**: 2 trials per statement (`01`, `02`).
- **Intensity (valid unique)**: `767` normal (`01`), `672` strong (`02`).

## 5. Emotion labels

`neutral` and `calm` are kept as distinct classes. Counts below are computed directly from `data/metadata/ravdess_speech_manifest.csv` (`validation_status == "valid"`):

| Code | Label | Valid unique count | Discovered count | Notes |
| --- | --- | ---: | ---: | --- |
| `01` | Neutral | `96` | `96` | Normal intensity (`01`) only — half the size of most other classes |
| `02` | Calm | `192` | `192` | Normal + strong intensity |
| `03` | Happy | `191` | `192` | 1 exact duplicate in `Actor_07` flagged `invalid` (`duplicate_file`) |
| `04` | Sad | `192` | `192` | Normal + strong intensity |
| `05` | Angry | `192` | `192` | Normal + strong intensity |
| `06` | Fearful | `192` | `192` | Normal + strong intensity |
| `07` | Disgust | `192` | `192` | Normal + strong intensity |
| `08` | Surprised | `192` | `192` | Normal + strong intensity |
| — | **Total** | **`1,439`** | **`1,440`** | **Not balanced** (`neutral` is underrepresented; `happy` has 1 duplicate) |

## 6. Filename parsing

Labels are parsed strictly from the seven hyphen-delimited numeric identifiers in each filename (`MM-VV-EE-II-SS-RR-AA.wav`), never from folder names:

| Position | Field | Accepted values |
| --- | --- | --- |
| 1 (`MM`) | Modality | `03` (audio-only) only |
| 2 (`VV`) | Vocal channel | `01` (speech) only |
| 3 (`EE`) | Emotion | `01`–`08` (table above) |
| 4 (`II`) | Intensity | `01` normal, `02` strong (`01` only when `EE=01`) |
| 5 (`SS`) | Statement | `01` or `02` |
| 6 (`RR`) | Repetition | `01` or `02` |
| 7 (`AA`) | Actor ID | `01`–`24` (stored as zero-padded strings) |

Malformed filenames, non-`.wav` files, unsupported modalities/channels, invalid emotion codes, or missing/out-of-range actor IDs are recorded with explicit validation reasons rather than silently dropped.

## 7. Audio characteristics

Measured directly from the `1,439` valid recordings (raw files were not modified, resampled, trimmed, or normalized):

- **Format**: uncompressed PCM WAV (`WAV_NONE` reported by Python `wave.getcomptype()`): `1,439 / 1,439`
- **Sample rate**: `48,000 Hz`: `1,439 / 1,439`
- **Bit depth**: `16-bit` (`sample_width = 2`): `1,439 / 1,439`
- **Channels**: `1,434` mono (`1` channel), `5` stereo (`2` channels)
  - `Actor_01/03-01-02-01-01-02-01.wav`
  - `Actor_01/03-01-08-01-02-02-01.wav`
  - `Actor_05/03-01-02-01-02-02-05.wav`
  - `Actor_20/03-01-03-01-02-01-20.wav`
  - `Actor_20/03-01-06-01-01-02-20.wav`
- **Duration** (`total = 5,325.55 s`, ~88.76 min):
  - Min: `2.936271 s`
  - Max: `5.271937 s`
  - Mean: `3.700871 s`
  - Median: `3.670333 s`
  - Std dev: `0.336584 s`
- **Amplitude (normalized peak relative to full-scale 16-bit PCM)**:
  - Silent files (`peak == 0`): `0`
  - Hard-clipped files (`peak >= 32767`): `0`
  - Min peak: `0.006134`
  - Max peak: `0.999146`
  - Mean peak: `0.17843`

Note: downstream preprocessing must handle stereo-to-mono downmixing explicitly (do not assume all files are mono) and account for the wide dynamic range across clips.

## 8. Known limitations

- **Acted studio speech**: Recordings capture prompted actors using two fixed sentences in controlled acoustics, which does not mirror spontaneous speech, background noise, or consumer microphones.
- **Small speaker count & language**: Only 24 North American English speakers are represented; cross-accent and cross-language generalization is not established.
- **Class imbalance**: `neutral` has `96` clips versus `192` for most other classes (`191` unique valid for `happy`). Evaluation must report macro F1 / balanced accuracy and per-class metrics alongside overall accuracy.
- **Exact duplicate inside official archive**: See Section 9.
- **Channel inconsistency**: 5 clips are 2-channel stereo while 1,434 are mono.
- **Secondary corpora (not downloaded)**: `TESS` (only 2 speakers, different recording setup) and `EMO-DB` (German speech) remain deferred as optional future external evaluation sets pending explicit label-mapping, language, and domain-compatibility analysis.

## 9. Validation findings

Validation outputs live at `data/metadata/ravdess_speech_manifest.csv` and `data/metadata/ravdess_validation_report.json` (generated by `scripts/validate_ravdess.py`, timestamp `2026-12-26T22:43:46.178777+00:00`).

- **Archive integrity**: `size_matches=true`, `md5_matches=true`, `zip_readable=true`, `1,440` WAV members, `0` unexpected members.
- **Corrupted / empty / silent / hard-clipped files**: `0` each.
- **Duplicate finding (`1` group, SHA-256 `ad066a1993793b79c21a8c77e6d4b7dc67dd7d9053efa77e1844491e3681071c`)**:
  - `data/raw/RAVDESS/Audio_Speech_Actors_01-24/Actor_07/03-01-03-01-02-01-07.wav` (`valid`, `376,130` bytes, `3.403396 s`, mono)
  - `data/raw/RAVDESS/Audio_Speech_Actors_01-24/Actor_07/03-01-03-01-02-02-07.wav` (`invalid` — `duplicate_file`, `376,130` bytes, `3.403396 s`, mono)
- **Strict validation status**: `failed` solely because the official archive contains that exact duplicate pair (`1,439` unique valid recordings vs expected `1,440`, and `Actor_07` has `59` unique valid vs `60`). Neither raw file was deleted or edited.
- **Implication for modeling**: Both duplicate files share the same `actor_id` (`07`) and emotion (`happy`), so a speaker-independent split prevents train/test leakage between them. However, downstream dataset builders should filter `validation_status == "valid"` to avoid double-weighting that recording during training or evaluation.

## 10. Responsible-use considerations

- **Speaker-independent evaluation is mandatory**: `actor_id` is preserved as a zero-padded string for every row. Random utterance-level splits place the same speaker in both training and test sets, letting models exploit speaker identity instead of emotional prosody and inflating reported metrics.
- **Non-diagnostic framing**: SpeechSense classifies acoustic patterns from acted speech with associated model confidence; predictions do not measure actual internal emotions or mental states.
- **Prohibited uses**: Do not apply to clinical/psychological diagnosis, hiring, surveillance, law enforcement, or high-stakes decisions affecting people's rights.
