"""Focused synthetic-audio unit tests for MFCC, log-Mel, optional features, and caching."""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("librosa")

from speechsense.audio import (  # noqa: E402
    AudioPreprocessConfig,
    preprocess_audio,
    preprocess_waveform,
)
from speechsense.exceptions import FeatureExtractionError  # noqa: E402
from speechsense.features import (  # noqa: E402
    FeaturePipelineConfig,
    MelConfig,
    MfccConfig,
    OptionalAcousticConfig,
    extract_features_from_processed,
    get_feature_paths,
    is_cache_entry_valid,
    load_feature_metadata,
    save_feature_bundle,
    save_feature_metadata,
)


def _tone(sr: int, duration_s: float, freq_hz: float = 440.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_feature_shapes_finite_and_determinism() -> None:
    cfg = FeaturePipelineConfig(
        audio=AudioPreprocessConfig(target_sample_rate=22_050, target_duration_seconds=2.0),
        mel=MelConfig(n_mels=64, n_fft=1024, hop_length=256),
        mfcc=MfccConfig(n_mfcc=40, include_delta=True),
        optional=OptionalAcousticConfig(enabled=True),
    )
    proc = preprocess_waveform(_tone(48_000, 1.0), 48_000, cfg.audio)
    first = extract_features_from_processed(proc, cfg)
    second = extract_features_from_processed(proc, cfg)

    expected_frames = cfg.expected_frame_count()
    assert expected_frames == 173
    assert first.log_mel.shape == (64, expected_frames)
    assert first.mfcc.shape == (40, expected_frames)
    assert first.frame_mask.shape == (expected_frames,)
    assert first.mfcc_summary.shape == (160,)
    assert first.optional_summary.shape == (10,)
    assert np.all(np.isfinite(first.log_mel))
    assert np.all(np.isfinite(first.mfcc))
    assert np.all(np.isfinite(first.mfcc_summary))
    assert np.all(np.isfinite(first.optional_summary))
    assert np.array_equal(first.log_mel, second.log_mel)
    assert np.array_equal(first.mfcc, second.mfcc)


def test_silence_uses_fixed_reference_floor() -> None:
    cfg = FeaturePipelineConfig(
        audio=AudioPreprocessConfig(target_sample_rate=22_050, target_duration_seconds=1.0),
    )
    proc = preprocess_waveform(np.zeros(22_050, dtype=np.float32), 22_050, cfg.audio)
    feats = extract_features_from_processed(proc, cfg)
    assert np.allclose(feats.log_mel, -100.0)
    assert np.all(np.isfinite(feats.mfcc))
    assert np.all(np.isfinite(feats.mfcc_summary))
    assert np.all(np.isfinite(feats.optional_summary))


def test_short_signal_and_optional_disable() -> None:
    cfg = FeaturePipelineConfig(
        audio=AudioPreprocessConfig(target_sample_rate=16_000, target_duration_seconds=None),
        optional=OptionalAcousticConfig(enabled=False),
    )
    proc = preprocess_waveform(_tone(16_000, 0.1), 16_000, cfg.audio)
    feats = extract_features_from_processed(proc, cfg)
    assert feats.mfcc.shape[0] == 40
    assert feats.log_mel.shape[0] == 64
    assert feats.optional_summary.shape == (0,)
    assert feats.optional_feature_names == ()
    assert np.all(np.isfinite(feats.mfcc_summary))


def test_padding_does_not_corrupt_masked_summary_features() -> None:
    unpadded_cfg = FeaturePipelineConfig(
        audio=AudioPreprocessConfig(target_sample_rate=22_050, target_duration_seconds=None),
    )
    padded_cfg = FeaturePipelineConfig(
        audio=AudioPreprocessConfig(target_sample_rate=22_050, target_duration_seconds=3.0),
    )
    sig = _tone(22_050, 1.0, freq_hz=330.0)
    f_unpadded = extract_features_from_processed(
        preprocess_waveform(sig, 22_050, unpadded_cfg.audio), unpadded_cfg
    )
    f_padded = extract_features_from_processed(
        preprocess_waveform(sig, 22_050, padded_cfg.audio), padded_cfg
    )
    assert f_padded.valid_frames == f_unpadded.valid_frames
    assert np.allclose(f_padded.optional_summary, f_unpadded.optional_summary, atol=1e-5)
    assert np.allclose(f_padded.mfcc_summary[:80], f_unpadded.mfcc_summary[:80], atol=1e-2)


def test_config_validation() -> None:
    with pytest.raises(FeatureExtractionError, match="cannot exceed"):
        FeaturePipelineConfig(mel=MelConfig(n_mels=32), mfcc=MfccConfig(n_mfcc=40))
    with pytest.raises(FeatureExtractionError):
        MelConfig(n_fft=0)
    with pytest.raises(FeatureExtractionError):
        OptionalAcousticConfig(roll_percent=1.0)


def test_atomic_cache_reuse_invalidation_and_metadata(tmp_path: Path) -> None:
    wav_path = tmp_path / "03-01-05-01-01-01-04.wav"
    sf.write(str(wav_path), _tone(48_000, 0.5), 48_000, subtype="PCM_16")

    cfg = FeaturePipelineConfig(
        audio=AudioPreprocessConfig(target_sample_rate=22_050, target_duration_seconds=1.0),
    )
    proc = preprocess_audio(wav_path, cfg.audio)
    feats = extract_features_from_processed(proc, cfg)

    processed_dir = tmp_path / "processed"
    metadata_path = processed_dir / "feature_metadata.json"
    stem = wav_path.stem
    save_feature_bundle(processed_dir, stem, feats)

    entry = {
        "filename": wav_path.name,
        "actor_id": "04",
        "emotion_label": "angry",
        "emotion_code": "05",
        "processing_status": "ok",
        "source_file_hash": "abc123",
        "config_fingerprint": cfg.fingerprint(),
        "schema_version": cfg.schema_version,
    }
    save_feature_metadata(metadata_path, {wav_path.name: entry}, cfg)
    loaded = load_feature_metadata(metadata_path)
    assert loaded[wav_path.name]["actor_id"] == "04"

    # Valid cache hit
    assert is_cache_entry_valid(processed_dir, stem, loaded[wav_path.name], "abc123", cfg) is True

    # Source hash change invalidates cache
    assert is_cache_entry_valid(processed_dir, stem, loaded[wav_path.name], "changed", cfg) is False

    # Config change invalidates cache
    changed_cfg = FeaturePipelineConfig(
        audio=AudioPreprocessConfig(target_sample_rate=22_050, target_duration_seconds=1.0),
        mfcc=MfccConfig(n_mfcc=20),
    )
    assert (
        is_cache_entry_valid(processed_dir, stem, loaded[wav_path.name], "abc123", changed_cfg)
        is False
    )

    # Corrupted NPZ invalidates cache
    paths = get_feature_paths(processed_dir, stem)
    paths["mfcc"].write_bytes(b"corrupt")
    assert is_cache_entry_valid(processed_dir, stem, loaded[wav_path.name], "abc123", cfg) is False
