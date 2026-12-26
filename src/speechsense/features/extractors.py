"""MFCC, log-Mel spectrogram, and optional acoustic feature extractors."""

from __future__ import annotations

from dataclasses import dataclass

import librosa
import numpy as np

from speechsense.audio import ProcessedAudio, compute_valid_frame_count
from speechsense.exceptions import FeatureExtractionError
from speechsense.features.config import (
    FeaturePipelineConfig,
    MelConfig,
    MfccConfig,
    OptionalAcousticConfig,
)


@dataclass(frozen=True)
class ExtractedFeatures:
    """Feature arrays and masks for a single processed audio recording."""

    log_mel: np.ndarray
    mfcc: np.ndarray
    frame_mask: np.ndarray
    valid_frames: int
    mfcc_summary: np.ndarray
    mfcc_feature_names: tuple[str, ...]
    optional_summary: np.ndarray
    optional_feature_names: tuple[str, ...]


def _assert_finite(array: np.ndarray, label: str) -> None:
    if array.size == 0 and label not in {"optional_summary"}:
        raise FeatureExtractionError(f"Extracted {label} array is empty.")
    if array.size > 0 and not np.all(np.isfinite(array)):
        raise FeatureExtractionError(f"Extracted {label} contains NaN or infinite values.")


def compute_power_mel_spectrogram(
    waveform: np.ndarray,
    sample_rate: int,
    config: MelConfig,
) -> np.ndarray:
    """Compute a 2D ``(n_mels, n_frames)`` power Mel spectrogram in float32."""
    power_mel = librosa.feature.melspectrogram(
        y=waveform,
        sr=sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        win_length=config.win_length,
        window=config.window,
        center=config.center,
        pad_mode=config.pad_mode,
        power=config.power,
        n_mels=config.n_mels,
        fmin=config.fmin,
        fmax=config.fmax,
    )
    result = np.ascontiguousarray(power_mel, dtype=np.float32)
    _assert_finite(result, "power_mel")
    return result


def power_mel_to_log_mel(power_mel: np.ndarray, config: MelConfig) -> np.ndarray:
    """Convert a power Mel spectrogram to decibels with fixed reference and floor."""
    log_mel = librosa.power_to_db(
        power_mel,
        ref=config.log_ref,
        amin=config.amin,
        top_db=config.top_db,
    )
    result = np.ascontiguousarray(log_mel, dtype=np.float32)
    _assert_finite(result, "log_mel")
    return result


def compute_mfcc_matrix(
    log_mel: np.ndarray,
    sample_rate: int,
    config: MfccConfig,
) -> np.ndarray:
    """Derive a ``(n_mfcc, n_frames)`` MFCC matrix directly from a log-Mel spectrogram."""
    mfcc = librosa.feature.mfcc(
        S=log_mel,
        sr=sample_rate,
        n_mfcc=config.n_mfcc,
        dct_type=config.dct_type,
        norm=config.norm,
        lifter=config.lifter,
    )
    result = np.ascontiguousarray(mfcc, dtype=np.float32)
    _assert_finite(result, "mfcc")
    return result


def summarize_mfcc_features(
    mfcc_matrix: np.ndarray,
    valid_frames: int,
    config: MfccConfig,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Aggregate temporal MFCCs strictly over unpadded frames into a fixed-length vector."""
    n_mfcc, total_frames = mfcc_matrix.shape
    end_idx = max(0, min(valid_frames, total_frames))
    active = mfcc_matrix[:, :end_idx] if end_idx > 0 else mfcc_matrix[:, :1]

    blocks: list[np.ndarray] = []
    names: list[str] = []

    blocks.append(np.mean(active, axis=1, dtype=np.float32))
    names.extend(f"mfcc_{i:02d}_mean" for i in range(n_mfcc))

    blocks.append(np.std(active, axis=1, dtype=np.float32))
    names.extend(f"mfcc_{i:02d}_std" for i in range(n_mfcc))

    if config.include_delta:
        if active.shape[1] >= 3:
            width = min(9, active.shape[1])
            if width % 2 == 0:
                width -= 1
            delta = librosa.feature.delta(active, width=width, order=1, axis=-1)
            blocks.append(np.mean(delta, axis=1, dtype=np.float32))
            blocks.append(np.std(delta, axis=1, dtype=np.float32))
        else:
            zeros = np.zeros(n_mfcc, dtype=np.float32)
            blocks.extend([zeros, zeros.copy()])
        names.extend(f"mfcc_{i:02d}_delta_mean" for i in range(n_mfcc))
        names.extend(f"mfcc_{i:02d}_delta_std" for i in range(n_mfcc))

    if config.include_min_max:
        blocks.append(np.min(active, axis=1).astype(np.float32))
        blocks.append(np.max(active, axis=1).astype(np.float32))
        names.extend(f"mfcc_{i:02d}_min" for i in range(n_mfcc))
        names.extend(f"mfcc_{i:02d}_max" for i in range(n_mfcc))

    vector = np.ascontiguousarray(np.concatenate(blocks), dtype=np.float32)
    _assert_finite(vector, "mfcc_summary")
    return tuple(names), vector


def extract_optional_acoustic_features(
    waveform: np.ndarray,
    sample_rate: int,
    valid_sample_count: int,
    mel_config: MelConfig,
    opt_config: OptionalAcousticConfig,
) -> tuple[tuple[str, ...], np.ndarray]:
    """Compute optional energy and spectral summary statistics over unpadded audio."""
    names = opt_config.active_feature_names()
    if not opt_config.enabled or not names:
        return (), np.empty(0, dtype=np.float32)

    active_len = max(1, min(valid_sample_count, waveform.shape[0]))
    active = waveform[:active_len]
    values: list[float] = []

    if opt_config.include_rms:
        rms = librosa.feature.rms(
            y=active,
            frame_length=mel_config.n_fft,
            hop_length=mel_config.hop_length,
            center=mel_config.center,
            pad_mode=mel_config.pad_mode,
        )
        values.extend([float(np.mean(rms)), float(np.std(rms))])

    if opt_config.include_zcr:
        zcr = librosa.feature.zero_crossing_rate(
            y=active,
            frame_length=mel_config.n_fft,
            hop_length=mel_config.hop_length,
            center=mel_config.center,
        )
        values.extend([float(np.mean(zcr)), float(np.std(zcr))])

    if opt_config.include_spectral_centroid:
        centroid = librosa.feature.spectral_centroid(
            y=active,
            sr=sample_rate,
            n_fft=mel_config.n_fft,
            hop_length=mel_config.hop_length,
            win_length=mel_config.win_length,
            window=mel_config.window,
            center=mel_config.center,
            pad_mode=mel_config.pad_mode,
        )
        values.extend([float(np.mean(centroid)), float(np.std(centroid))])

    if opt_config.include_spectral_bandwidth:
        bandwidth = librosa.feature.spectral_bandwidth(
            y=active,
            sr=sample_rate,
            n_fft=mel_config.n_fft,
            hop_length=mel_config.hop_length,
            win_length=mel_config.win_length,
            window=mel_config.window,
            center=mel_config.center,
            pad_mode=mel_config.pad_mode,
        )
        values.extend([float(np.mean(bandwidth)), float(np.std(bandwidth))])

    if opt_config.include_spectral_rolloff:
        rolloff = librosa.feature.spectral_rolloff(
            y=active,
            sr=sample_rate,
            n_fft=mel_config.n_fft,
            hop_length=mel_config.hop_length,
            win_length=mel_config.win_length,
            window=mel_config.window,
            center=mel_config.center,
            pad_mode=mel_config.pad_mode,
            roll_percent=opt_config.roll_percent,
        )
        values.extend([float(np.mean(rolloff)), float(np.std(rolloff))])

    vector = np.asarray(values, dtype=np.float32)
    _assert_finite(vector, "optional_summary")
    return names, vector


def extract_features_from_processed(
    processed: ProcessedAudio,
    config: FeaturePipelineConfig,
) -> ExtractedFeatures:
    """Run the full deterministic feature extraction pipeline on a preprocessed waveform."""
    if processed.waveform.ndim != 1:
        raise FeatureExtractionError(
            f"Feature extraction expects a 1D mono waveform, got shape {processed.waveform.shape}."
        )

    power_mel = compute_power_mel_spectrogram(processed.waveform, processed.sample_rate, config.mel)
    log_mel = power_mel_to_log_mel(power_mel, config.mel)
    mfcc = compute_mfcc_matrix(log_mel, processed.sample_rate, config.mfcc)

    total_frames = int(log_mel.shape[1])
    valid_frames = compute_valid_frame_count(
        valid_sample_count=processed.valid_sample_count,
        hop_length=config.mel.hop_length,
        total_frames=total_frames,
    )
    frame_mask = np.arange(total_frames, dtype=np.int32) < valid_frames

    mfcc_names, mfcc_summary = summarize_mfcc_features(mfcc, valid_frames, config.mfcc)
    opt_names, opt_summary = extract_optional_acoustic_features(
        processed.waveform,
        processed.sample_rate,
        processed.valid_sample_count,
        config.mel,
        config.optional,
    )

    return ExtractedFeatures(
        log_mel=log_mel,
        mfcc=mfcc,
        frame_mask=frame_mask,
        valid_frames=valid_frames,
        mfcc_summary=mfcc_summary,
        mfcc_feature_names=mfcc_names,
        optional_summary=opt_summary,
        optional_feature_names=opt_names,
    )
