"""Deterministic CPU-first audio loading, validation, and preprocessing."""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import librosa
import numpy as np
import soundfile as sf

from speechsense.exceptions import AudioProcessingError

logger = logging.getLogger("speechsense.audio")

OverflowPolicy = Literal["error", "truncate_right"]
PadMode = Literal["right_zero"]


@dataclass(frozen=True)
class AudioPreprocessConfig:
    """Configurable preprocessing parameters shared by offline extraction and inference.

    Default ``target_duration_seconds=5.5`` covers 100% of validated RAVDESS speech
    recordings (observed max 5.272 s) so no speech is truncated by default.
    Amplitude normalization is disabled by default because absolute loudness carries
    expressive intensity cues in emotional speech.
    """

    target_sample_rate: int = 22_050
    res_type: str = "soxr_hq"
    mono: bool = True
    normalize_amplitude: bool = False
    target_peak: float = 0.99
    target_duration_seconds: float | None = 5.5
    overflow_policy: OverflowPolicy = "error"
    pad_mode: PadMode = "right_zero"
    supported_extensions: tuple[str, ...] = (".wav", ".flac", ".ogg")

    def __post_init__(self) -> None:
        if isinstance(self.target_sample_rate, bool) or self.target_sample_rate <= 0:
            raise AudioProcessingError(
                f"target_sample_rate must be a positive integer, got: {self.target_sample_rate!r}"
            )
        if not (0.0 < self.target_peak <= 1.0):
            raise AudioProcessingError(
                f"target_peak must be in (0.0, 1.0], got: {self.target_peak!r}"
            )
        if self.target_duration_seconds is not None and self.target_duration_seconds <= 0.0:
            raise AudioProcessingError(
                "target_duration_seconds must be positive or None, "
                f"got: {self.target_duration_seconds!r}"
            )
        if self.overflow_policy not in {"error", "truncate_right"}:
            raise AudioProcessingError(
                "overflow_policy must be 'error' or 'truncate_right', "
                f"got: {self.overflow_policy!r}"
            )
        if self.pad_mode != "right_zero":
            raise AudioProcessingError(f"Unsupported pad_mode: {self.pad_mode!r}")
        if not self.supported_extensions or any(
            not ext.startswith(".") for ext in self.supported_extensions
        ):
            raise AudioProcessingError(
                "supported_extensions must be non-empty dot-prefixed strings."
            )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass(frozen=True)
class ProcessedAudio:
    """Validated floating-point waveform plus preprocessing provenance metadata."""

    waveform: np.ndarray
    sample_rate: int
    original_sample_rate: int
    original_channels: int
    original_duration_seconds: float
    original_sample_count: int
    valid_sample_count: int
    processed_sample_count: int
    original_peak_amplitude: float
    processed_peak_amplitude: float
    was_downmixed: bool
    was_resampled: bool
    was_normalized: bool
    was_padded: bool
    was_truncated: bool
    is_silent: bool
    has_clipping: bool
    dtype: str


def _validate_finite(waveform: np.ndarray, context: str) -> None:
    if waveform.size == 0:
        raise AudioProcessingError(f"Audio waveform is empty ({context}).")
    if not np.all(np.isfinite(waveform)):
        raise AudioProcessingError(f"Audio waveform contains NaN or infinite values ({context}).")


def load_audio(
    path: Path, config: AudioPreprocessConfig | None = None
) -> tuple[np.ndarray, int, int]:
    """Load an audio file into a 2D ``(samples, channels)`` float32 array without altering it."""
    cfg = config or AudioPreprocessConfig()
    audio_path = Path(path)

    if not audio_path.is_file():
        raise AudioProcessingError(f"Audio file not found: {audio_path}")
    if audio_path.suffix.lower() not in {ext.lower() for ext in cfg.supported_extensions}:
        raise AudioProcessingError(
            f"Unsupported audio extension {audio_path.suffix!r} for file: {audio_path.name}"
        )
    if audio_path.stat().st_size == 0:
        raise AudioProcessingError(f"Audio file is empty (0 bytes): {audio_path.name}")

    try:
        data, sample_rate = sf.read(str(audio_path), dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, OSError, ValueError) as exc:
        raise AudioProcessingError(f"Failed to decode audio file {audio_path.name}: {exc}") from exc

    if sample_rate <= 0:
        raise AudioProcessingError(f"Invalid sample rate {sample_rate} in {audio_path.name}")
    _validate_finite(data, audio_path.name)
    return np.ascontiguousarray(data, dtype=np.float32), int(sample_rate), int(data.shape[1])


def convert_to_mono(waveform_2d: np.ndarray) -> tuple[np.ndarray, bool]:
    """Convert ``(samples, channels)`` audio to 1D mono via arithmetic channel mean."""
    if waveform_2d.ndim == 1:
        return np.ascontiguousarray(waveform_2d, dtype=np.float32), False
    if waveform_2d.ndim != 2 or waveform_2d.shape[1] == 0:
        raise AudioProcessingError(
            f"Expected 2D audio (samples, channels), got shape {waveform_2d.shape}"
        )
    if waveform_2d.shape[1] == 1:
        return np.ascontiguousarray(waveform_2d[:, 0], dtype=np.float32), False
    mono = np.mean(waveform_2d, axis=1, dtype=np.float32)
    return np.ascontiguousarray(mono, dtype=np.float32), True


def resample_waveform(
    waveform: np.ndarray,
    orig_sr: int,
    target_sr: int,
    res_type: str = "soxr_hq",
) -> tuple[np.ndarray, bool]:
    """Resample a 1D or ``(samples, channels)`` waveform deterministically to ``target_sr``."""
    if orig_sr <= 0 or target_sr <= 0:
        raise AudioProcessingError(
            f"Sample rates must be positive (orig_sr={orig_sr}, target_sr={target_sr})."
        )
    if orig_sr == target_sr:
        return np.ascontiguousarray(waveform, dtype=np.float32), False

    if waveform.ndim == 1:
        resampled = librosa.resample(
            waveform, orig_sr=orig_sr, target_sr=target_sr, res_type=res_type
        )
    elif waveform.ndim == 2:
        resampled = librosa.resample(
            waveform.T, orig_sr=orig_sr, target_sr=target_sr, res_type=res_type
        ).T
    else:
        raise AudioProcessingError(f"Unsupported waveform ndim for resampling: {waveform.ndim}")

    result = np.ascontiguousarray(resampled, dtype=np.float32)
    _validate_finite(result, f"resample {orig_sr}->{target_sr}")
    return result, True


def apply_length_policy(
    waveform: np.ndarray, sample_rate: int, config: AudioPreprocessConfig
) -> tuple[np.ndarray, int, bool, bool]:
    """Apply fixed-duration right zero-padding or explicit overflow handling.

    Returns ``(waveform, valid_sample_count, was_padded, was_truncated)``.
    """
    current_len = int(waveform.shape[0])
    if config.target_duration_seconds is None:
        return waveform, current_len, False, False

    target_samples = round(config.target_duration_seconds * sample_rate)
    if target_samples <= 0:
        raise AudioProcessingError(
            f"Computed target_samples must be positive, got: {target_samples}"
        )

    if current_len == target_samples:
        return waveform, current_len, False, False

    if current_len < target_samples:
        pad_width = target_samples - current_len
        if waveform.ndim == 1:
            padded = np.pad(waveform, (0, pad_width), mode="constant", constant_values=0.0)
        else:
            padded = np.pad(
                waveform, ((0, pad_width), (0, 0)), mode="constant", constant_values=0.0
            )
        return np.ascontiguousarray(padded, dtype=np.float32), current_len, True, False

    if config.overflow_policy == "error":
        actual_dur = current_len / sample_rate
        raise AudioProcessingError(
            f"Audio duration ({actual_dur:.3f}s, {current_len} samples) exceeds configured "
            f"target_duration_seconds ({config.target_duration_seconds:.3f}s, {target_samples} "
            "samples). Set overflow_policy='truncate_right' explicitly to allow truncation."
        )

    logger.warning(
        "Truncating audio from %d samples (%.3fs) to %d samples (%.3fs) under truncate_right.",
        current_len,
        current_len / sample_rate,
        target_samples,
        config.target_duration_seconds,
    )
    truncated = np.ascontiguousarray(waveform[:target_samples], dtype=np.float32)
    return truncated, target_samples, False, True


def compute_valid_frame_count(
    valid_sample_count: int,
    hop_length: int,
    total_frames: int,
) -> int:
    """Estimate number of centered STFT frames covering non-padded speech samples."""
    if hop_length <= 0 or total_frames <= 0:
        raise AudioProcessingError(
            f"hop_length and total_frames must be positive (got {hop_length}, {total_frames})."
        )
    if valid_sample_count <= 0:
        return 0
    return int(min(total_frames, 1 + (valid_sample_count - 1) // hop_length))


def preprocess_waveform(
    waveform: np.ndarray,
    sample_rate: int,
    config: AudioPreprocessConfig | None = None,
) -> ProcessedAudio:
    """Preprocess an in-memory waveform using the exact same rules as file ingestion."""
    cfg = config or AudioPreprocessConfig()
    if sample_rate <= 0:
        raise AudioProcessingError(f"sample_rate must be positive, got: {sample_rate}")

    arr = np.asarray(waveform, dtype=np.float32)
    if arr.ndim == 1:
        arr_2d = arr[:, np.newaxis]
    elif arr.ndim == 2:
        arr_2d = arr
    else:
        raise AudioProcessingError(f"Expected 1D or 2D waveform, got shape {arr.shape}")

    _validate_finite(arr_2d, "in-memory waveform")

    orig_channels = int(arr_2d.shape[1])
    orig_samples = int(arr_2d.shape[0])
    orig_duration = round(orig_samples / sample_rate, 6)
    orig_peak = float(np.max(np.abs(arr_2d)))
    is_silent = orig_peak == 0.0
    has_clipping = orig_peak >= 0.9999

    if cfg.mono:
        working, was_downmixed = convert_to_mono(arr_2d)
    else:
        working, was_downmixed = np.ascontiguousarray(arr_2d, dtype=np.float32), False

    working, was_resampled = resample_waveform(
        working,
        orig_sr=sample_rate,
        target_sr=cfg.target_sample_rate,
        res_type=cfg.res_type,
    )

    was_normalized = False
    if cfg.normalize_amplitude and not is_silent:
        current_peak = float(np.max(np.abs(working)))
        if current_peak > 0.0:
            working = np.ascontiguousarray(
                working * (cfg.target_peak / current_peak), dtype=np.float32
            )
            was_normalized = True

    working, valid_samples, was_padded, was_truncated = apply_length_policy(
        working, cfg.target_sample_rate, cfg
    )
    _validate_finite(working, "post-processed waveform")

    processed_peak = float(np.max(np.abs(working)))
    return ProcessedAudio(
        waveform=working,
        sample_rate=cfg.target_sample_rate,
        original_sample_rate=int(sample_rate),
        original_channels=orig_channels,
        original_duration_seconds=orig_duration,
        original_sample_count=orig_samples,
        valid_sample_count=valid_samples,
        processed_sample_count=int(working.shape[0]),
        original_peak_amplitude=round(orig_peak, 6),
        processed_peak_amplitude=round(processed_peak, 6),
        was_downmixed=was_downmixed,
        was_resampled=was_resampled,
        was_normalized=was_normalized,
        was_padded=was_padded,
        was_truncated=was_truncated,
        is_silent=is_silent,
        has_clipping=has_clipping,
        dtype=str(working.dtype),
    )


def preprocess_audio(path: Path, config: AudioPreprocessConfig | None = None) -> ProcessedAudio:
    """Load, validate, and preprocess an audio file without modifying it on disk."""
    cfg = config or AudioPreprocessConfig()
    waveform_2d, orig_sr, _ = load_audio(path, cfg)
    return preprocess_waveform(waveform_2d, orig_sr, cfg)
