"""Focused unit tests for SpeechSense audio preprocessing using synthetic signals."""

from __future__ import annotations

from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
sf = pytest.importorskip("soundfile")
pytest.importorskip("librosa")

from speechsense.audio import (  # noqa: E402
    AudioPreprocessConfig,
    compute_valid_frame_count,
    preprocess_audio,
    preprocess_waveform,
)
from speechsense.exceptions import AudioProcessingError  # noqa: E402


def _sine_wave(sr: int, duration_s: float, freq_hz: float = 440.0, amp: float = 0.25) -> np.ndarray:
    t = np.arange(int(sr * duration_s), dtype=np.float32) / sr
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def test_preprocess_mono_resample_and_pad(tmp_path: Path) -> None:
    wav_path = tmp_path / "mono_48k.wav"
    sig = _sine_wave(48_000, 1.0, amp=0.3)
    sf.write(str(wav_path), sig, 48_000, subtype="PCM_16")

    cfg = AudioPreprocessConfig(target_sample_rate=22_050, target_duration_seconds=2.0)
    out = preprocess_audio(wav_path, cfg)

    assert out.original_sample_rate == 48_000
    assert out.sample_rate == 22_050
    assert out.original_channels == 1
    assert out.was_downmixed is False
    assert out.was_resampled is True
    assert out.was_normalized is False
    assert out.was_padded is True
    assert out.was_truncated is False
    assert out.waveform.dtype == np.float32
    assert out.waveform.shape == (44_100,)
    assert out.valid_sample_count == 22_050
    assert np.allclose(out.waveform[22_050:], 0.0)
    assert out.original_duration_seconds == pytest.approx(1.0, abs=1e-4)
    assert out.processed_peak_amplitude == pytest.approx(out.original_peak_amplitude, abs=0.05)


def test_preprocess_stereo_downmix_and_determinism(tmp_path: Path) -> None:
    wav_path = tmp_path / "stereo_48k.wav"
    left = _sine_wave(48_000, 0.5, freq_hz=440.0, amp=0.4)
    right = _sine_wave(48_000, 0.5, freq_hz=440.0, amp=0.0)
    sf.write(str(wav_path), np.stack([left, right], axis=1), 48_000, subtype="PCM_16")

    cfg = AudioPreprocessConfig(target_sample_rate=22_050, target_duration_seconds=None)
    first = preprocess_audio(wav_path, cfg)
    second = preprocess_audio(wav_path, cfg)

    assert first.original_channels == 2
    assert first.was_downmixed is True
    assert first.waveform.ndim == 1
    assert np.array_equal(first.waveform, second.waveform)
    assert first.processed_peak_amplitude == pytest.approx(0.2, abs=0.02)


def test_silence_and_optional_normalization() -> None:
    silence = np.zeros(16_000, dtype=np.float32)
    cfg_norm = AudioPreprocessConfig(
        target_sample_rate=16_000,
        target_duration_seconds=1.5,
        normalize_amplitude=True,
    )
    out = preprocess_waveform(silence, 16_000, cfg_norm)
    assert out.is_silent is True
    assert out.was_normalized is False
    assert np.all(np.isfinite(out.waveform))
    assert np.all(out.waveform == 0.0)

    quiet = _sine_wave(16_000, 0.5, amp=0.05)
    norm_out = preprocess_waveform(quiet, 16_000, cfg_norm)
    assert norm_out.was_normalized is True
    assert norm_out.processed_peak_amplitude == pytest.approx(0.99, abs=1e-3)


def test_clipping_detection() -> None:
    clipped = np.array([0.0, 1.0, -1.0, 0.2], dtype=np.float32)
    cfg = AudioPreprocessConfig(target_sample_rate=16_000, target_duration_seconds=None)
    out = preprocess_waveform(clipped, 16_000, cfg)
    assert out.has_clipping is True


def test_overflow_policy_errors_or_truncates_explicitly() -> None:
    long_sig = _sine_wave(16_000, 2.0)
    err_cfg = AudioPreprocessConfig(
        target_sample_rate=16_000, target_duration_seconds=1.0, overflow_policy="error"
    )
    with pytest.raises(AudioProcessingError, match="exceeds configured"):
        preprocess_waveform(long_sig, 16_000, err_cfg)

    trunc_cfg = AudioPreprocessConfig(
        target_sample_rate=16_000,
        target_duration_seconds=1.0,
        overflow_policy="truncate_right",
    )
    out = preprocess_waveform(long_sig, 16_000, trunc_cfg)
    assert out.was_truncated is True
    assert out.processed_sample_count == 16_000
    assert out.valid_sample_count == 16_000
    assert out.original_duration_seconds == pytest.approx(2.0, abs=1e-4)


def test_invalid_files_and_waveforms(tmp_path: Path) -> None:
    cfg = AudioPreprocessConfig()
    with pytest.raises(AudioProcessingError, match="not found"):
        preprocess_audio(tmp_path / "missing.wav", cfg)

    txt = tmp_path / "note.txt"
    txt.write_text("hello", encoding="utf-8")
    with pytest.raises(AudioProcessingError, match="Unsupported audio extension"):
        preprocess_audio(txt, cfg)

    empty = tmp_path / "empty.wav"
    empty.write_bytes(b"")
    with pytest.raises(AudioProcessingError, match="empty"):
        preprocess_audio(empty, cfg)

    corrupt = tmp_path / "bad.wav"
    corrupt.write_bytes(b"NOT_A_WAV")
    with pytest.raises(AudioProcessingError, match="Failed to decode"):
        preprocess_audio(corrupt, cfg)

    bad_sig = np.array([0.1, float("nan"), 0.2], dtype=np.float32)
    with pytest.raises(AudioProcessingError, match="NaN or infinite"):
        preprocess_waveform(bad_sig, 22_050, cfg)


def test_config_validation_and_fingerprint() -> None:
    a = AudioPreprocessConfig()
    b = AudioPreprocessConfig(normalize_amplitude=True)
    assert a.fingerprint() == AudioPreprocessConfig().fingerprint()
    assert a.fingerprint() != b.fingerprint()

    with pytest.raises(AudioProcessingError):
        AudioPreprocessConfig(target_sample_rate=0)
    with pytest.raises(AudioProcessingError):
        AudioPreprocessConfig(target_peak=1.5)
    with pytest.raises(AudioProcessingError):
        AudioPreprocessConfig(target_duration_seconds=-1.0)
    with pytest.raises(AudioProcessingError):
        AudioPreprocessConfig(overflow_policy="drop")  # type: ignore[arg-type]


def test_compute_valid_frame_count() -> None:
    assert (
        compute_valid_frame_count(valid_sample_count=22_050, hop_length=256, total_frames=474) == 87
    )
    assert compute_valid_frame_count(valid_sample_count=0, hop_length=256, total_frames=474) == 0
    assert (
        compute_valid_frame_count(valid_sample_count=200_000, hop_length=256, total_frames=474)
        == 474
    )
