"""Focused tests for the SpeechSense Streamlit app modules, validation, and integration."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("librosa")
pytest.importorskip("matplotlib")
pytest.importorskip("sklearn")
joblib = pytest.importorskip("joblib")

import matplotlib.pyplot as plt  # noqa: E402
from app.service import (  # noqa: E402
    analyze_uploaded_audio,
    build_interpretation_note,
    load_evaluation_summary,
    load_predictor_uncached,
)
from app.validation import (  # noqa: E402
    MAX_DURATION_SECONDS,
    MAX_UPLOAD_BYTES,
    format_file_size,
    validate_uploaded_audio,
)
from app.visualizations import (  # noqa: E402
    build_confidence_bar_figure,
    build_log_mel_figure,
    build_waveform_figure,
)
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402
from sklearn.svm import SVC  # noqa: E402

from speechsense.config import EMOTION_LABELS, RAVDESS_EMOTION_MAP  # noqa: E402
from speechsense.exceptions import AudioProcessingError, ModelingError  # noqa: E402
from speechsense.features import FeaturePipelineConfig  # noqa: E402


def _wav_bytes(sr: int = 22_050, duration_s: float = 1.8, amp: float = 0.25, ch: int = 1) -> bytes:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / float(sr)
    sig = (amp * np.sin(2.0 * np.pi * 330.0 * t)).astype(np.float32)
    if ch == 2:
        sig = np.column_stack([sig, sig * 0.85])
    buf = io.BytesIO()
    sf.write(buf, sig, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _synthetic_model_paths(tmp_path: Path) -> tuple[Path, Path]:
    cfg = FeaturePipelineConfig()
    dim = cfg.mfcc.summary_dim()
    rng = np.random.default_rng(19)
    X_train = rng.normal(size=(40, dim)).astype(np.float32)
    y_train = np.arange(40, dtype=np.int64) % len(EMOTION_LABELS)
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("classifier", SVC(kernel="rbf", C=1.0, probability=True, random_state=42)),
        ]
    )
    pipe.fit(X_train, y_train)
    m_path = tmp_path / "model.joblib"
    cfg_path = tmp_path / "model_manifest.json"
    joblib.dump(pipe, m_path)
    cfg_path.write_text(
        json.dumps(
            {
                "model_name": "synthetic_app_svm",
                "model_type": "svm",
                "split_id": "appsyn001",
                "feature_config": cfg.to_dict(),
                "feature_config_fingerprint": cfg.fingerprint(),
                "feature_dimension": dim,
                "emotion_labels": list(EMOTION_LABELS),
                "emotion_mapping": dict(RAVDESS_EMOTION_MAP),
                "calibration_status": "uncalibrated_pairwise_platt_ovo",
            }
        ),
        encoding="utf-8",
    )
    return m_path, cfg_path


def test_app_modules_import_and_session_helpers() -> None:
    import app.streamlit_app as app_mod

    class _FakeStreamlit:
        def __init__(self) -> None:
            self.session_state: dict[str, object] = {}

    fake = _FakeStreamlit()
    app_mod._init_session_state(fake)
    assert fake.session_state["ss_upload_key"] == 0
    assert fake.session_state["ss_analysis_bundle"] is None
    fake.session_state["ss_active_sha"] = "abc"
    app_mod._clear_active_audio(fake)
    assert fake.session_state["ss_active_sha"] is None
    assert fake.session_state["ss_upload_key"] == 1


def test_upload_validation_happy_path_stereo_and_failures() -> None:
    mono = validate_uploaded_audio("clip_mono.wav", _wav_bytes(ch=1))
    assert mono.channels == 1
    assert mono.sample_rate == 22_050
    assert mono.duration_seconds == pytest.approx(1.8, abs=0.01)
    assert format_file_size(mono.file_size_bytes).endswith("KB")

    stereo = validate_uploaded_audio("clip_stereo.wav", _wav_bytes(ch=2))
    assert stereo.channels == 2
    assert stereo.waveform.ndim == 2

    with pytest.raises(AudioProcessingError, match="Unsupported audio format"):
        validate_uploaded_audio("notes.mp3", b"abc")
    with pytest.raises(AudioProcessingError, match="empty"):
        validate_uploaded_audio("empty.wav", b"")
    with pytest.raises(AudioProcessingError, match="upload limit"):
        validate_uploaded_audio("huge.wav", b"x" * (MAX_UPLOAD_BYTES + 1))
    with pytest.raises(AudioProcessingError, match="Unable to decode"):
        validate_uploaded_audio("bad.wav", b"not-a-valid-wav")
    with pytest.raises(AudioProcessingError, match="silent"):
        validate_uploaded_audio("silent.wav", _wav_bytes(amp=0.0))
    with pytest.raises(AudioProcessingError, match="exceeds the"):
        validate_uploaded_audio("long.wav", _wav_bytes(duration_s=MAX_DURATION_SECONDS + 0.6))


def test_prediction_integration_visualizations_and_interpretation(tmp_path: Path) -> None:
    m_path, cfg_path = _synthetic_model_paths(tmp_path)
    predictor = load_predictor_uncached(m_path, cfg_path)
    upload = validate_uploaded_audio("sample.wav", _wav_bytes(sr=48_000, duration_s=2.0))
    bundle = analyze_uploaded_audio(predictor, upload)

    assert bundle.file_sha256 == upload.file_sha256
    assert bundle.prediction.predicted_label in EMOTION_LABELS
    assert list(bundle.prediction.class_scores.keys()) == list(EMOTION_LABELS)
    assert bundle.extracted.log_mel.shape[0] == 64
    assert bundle.hop_length == 256

    # Render all 3 real signal/score Matplotlib figures without errors
    f1 = build_waveform_figure(
        bundle.processed.waveform,
        bundle.processed.sample_rate,
        bundle.processed.valid_sample_count,
    )
    f2 = build_log_mel_figure(
        bundle.extracted.log_mel,
        bundle.extracted.valid_frames,
        bundle.processed.sample_rate,
        bundle.hop_length,
    )
    f3 = build_confidence_bar_figure(
        bundle.prediction.class_scores,
        bundle.prediction.predicted_label,
    )
    assert f1 is not None and f2 is not None and f3 is not None
    plt.close("all")

    note_ambig, flag_ambig = build_interpretation_note(
        {"neutral": 0.22, "calm": 0.20, "sad": 0.18}, "neutral"
    )
    assert flag_ambig is True
    assert "ambiguous" in note_ambig.lower()

    note_clear, flag_clear = build_interpretation_note(
        {"angry": 0.72, "disgust": 0.12, "calm": 0.04}, "angry"
    )
    assert flag_clear is False
    assert "uncalibrated" in note_clear.lower()


def test_missing_model_and_eval_summary_handling(tmp_path: Path) -> None:
    with pytest.raises(ModelingError, match="not found"):
        load_predictor_uncached(tmp_path / "missing.joblib", tmp_path / "missing.json")
    assert load_evaluation_summary(tmp_path / "no_summary.json") is None
