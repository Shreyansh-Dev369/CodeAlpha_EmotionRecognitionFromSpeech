"""Focused CPU tests for final packaged end-to-end audio inference."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("librosa")
pytest.importorskip("sklearn")
joblib = pytest.importorskip("joblib")

from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from speechsense.config import EMOTION_LABELS, RAVDESS_EMOTION_MAP  # noqa: E402
from speechsense.exceptions import AudioProcessingError, ModelingError  # noqa: E402
from speechsense.features import FeaturePipelineConfig  # noqa: E402
from speechsense.inference.pipeline import SpeechSensePredictor  # noqa: E402


def _make_synthetic_tone(sr: int, duration_s: float, freq_hz: float = 320.0) -> np.ndarray:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    return (0.25 * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _create_synthetic_package(tmp_path: Path) -> tuple[Path, Path]:
    cfg = FeaturePipelineConfig()
    dim = cfg.mfcc.summary_dim()
    rng = np.random.default_rng(7)
    X_train = rng.normal(size=(40, dim)).astype(np.float32)
    y_train = np.arange(40, dtype=np.int64) % len(EMOTION_LABELS)

    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)

    model_path = tmp_path / "model.joblib"
    manifest_path = tmp_path / "model_manifest.json"
    joblib.dump(pipe, model_path)
    manifest = {
        "model_name": "synthetic_svm",
        "model_type": "svm",
        "split_id": "synthetic0001",
        "feature_config": cfg.to_dict(),
        "feature_config_fingerprint": cfg.fingerprint(),
        "feature_dimension": dim,
        "emotion_labels": list(EMOTION_LABELS),
        "emotion_mapping": dict(RAVDESS_EMOTION_MAP),
        "calibration_status": "uncalibrated_pairwise_platt_ovo",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return model_path, manifest_path


def test_end_to_end_audio_prediction_schema_and_reproducibility(tmp_path: Path) -> None:
    model_path, manifest_path = _create_synthetic_package(tmp_path)
    predictor = SpeechSensePredictor(model_path, manifest_path)

    wav_path = tmp_path / "sample.wav"
    sr = 48_000
    sf.write(str(wav_path), _make_synthetic_tone(sr, 2.0), sr, subtype="PCM_16")

    first = predictor.predict_audio_file(wav_path)
    second = predictor.predict_audio_file(wav_path)

    assert first.predicted_label in EMOTION_LABELS
    assert RAVDESS_EMOTION_MAP[first.predicted_code] == first.predicted_label
    assert list(first.class_scores.keys()) == list(EMOTION_LABELS)
    assert all(np.isfinite(v) for v in first.class_scores.values())
    assert sum(first.class_scores.values()) == pytest.approx(1.0, abs=1e-4)
    assert np.isfinite(first.model_confidence)
    assert first.model_confidence == pytest.approx(first.class_scores[first.predicted_label])
    assert "uncalibrated" in first.confidence_note.lower()
    assert "ravdess" in first.disclaimer.lower()
    assert first.audio_metadata["was_resampled"] is True
    assert first.audio_metadata["was_padded"] is True
    assert first.to_dict() == second.to_dict()


def test_invalid_silent_corrupted_and_overlength_audio_rejected(tmp_path: Path) -> None:
    model_path, manifest_path = _create_synthetic_package(tmp_path)
    predictor = SpeechSensePredictor(model_path, manifest_path)

    # Silent waveform
    with pytest.raises(AudioProcessingError, match="silent"):
        predictor.predict_waveform(np.zeros(22_050, dtype=np.float32), 22_050)

    # Near-silent waveform
    with pytest.raises(AudioProcessingError, match="silent"):
        predictor.predict_waveform(np.full(22_050, 1e-7, dtype=np.float32), 22_050)

    # Over-length audio (> 5.5 s default)
    with pytest.raises(AudioProcessingError, match="exceeds configured target_duration_seconds"):
        predictor.predict_waveform(_make_synthetic_tone(22_050, 6.2), 22_050)

    # Unsupported extension
    txt_path = tmp_path / "notes.txt"
    txt_path.write_text("not audio", encoding="utf-8")
    with pytest.raises(AudioProcessingError):
        predictor.predict_audio_file(txt_path)

    # Corrupted WAV
    bad_wav = tmp_path / "corrupt.wav"
    bad_wav.write_bytes(b"RIFFbadbytes")
    with pytest.raises(AudioProcessingError):
        predictor.predict_audio_file(bad_wav)


def test_manifest_fingerprint_mismatch_is_rejected(tmp_path: Path) -> None:
    model_path, manifest_path = _create_synthetic_package(tmp_path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest["feature_config_fingerprint"] = "0000000000000000"
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(ModelingError, match="fingerprint mismatch"):
        SpeechSensePredictor(model_path, manifest_path)
