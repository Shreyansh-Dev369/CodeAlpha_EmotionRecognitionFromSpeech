"""Centralized, fingerprintable configuration for acoustic feature extraction."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field

from speechsense.audio import AudioPreprocessConfig
from speechsense.exceptions import FeatureExtractionError


@dataclass(frozen=True)
class MelConfig:
    """Configuration for power Mel and fixed-scale log-Mel spectrograms.

    Setting ``log_ref=1.0`` and ``top_db=None`` avoids per-sample dynamic range
    shifting: silence floors deterministically at ``10 * log10(amin)`` (-100 dB).
    """

    n_mels: int = 64
    n_fft: int = 1024
    hop_length: int = 256
    win_length: int | None = None
    window: str = "hann"
    center: bool = True
    pad_mode: str = "constant"
    power: float = 2.0
    fmin: float = 0.0
    fmax: float | None = None
    log_ref: float = 1.0
    amin: float = 1e-10
    top_db: float | None = None

    def __post_init__(self) -> None:
        if self.n_mels <= 0 or self.n_fft <= 0 or self.hop_length <= 0:
            raise FeatureExtractionError("n_mels, n_fft, and hop_length must be positive.")
        if self.win_length is not None and (self.win_length <= 0 or self.win_length > self.n_fft):
            raise FeatureExtractionError("win_length must be in (0, n_fft] or None.")
        if self.power <= 0.0 or self.log_ref <= 0.0 or self.amin <= 0.0:
            raise FeatureExtractionError("power, log_ref, and amin must be positive.")
        if self.top_db is not None and self.top_db <= 0.0:
            raise FeatureExtractionError("top_db must be positive or None.")
        if self.fmin < 0.0 or (self.fmax is not None and self.fmax <= self.fmin):
            raise FeatureExtractionError("Invalid frequency bounds (fmin, fmax).")


@dataclass(frozen=True)
class MfccConfig:
    """Configuration for MFCC sequence extraction and masked summary statistics."""

    n_mfcc: int = 40
    dct_type: int = 2
    norm: str | None = "ortho"
    lifter: float = 0.0
    include_delta: bool = True
    include_min_max: bool = False

    def __post_init__(self) -> None:
        if self.n_mfcc <= 0:
            raise FeatureExtractionError("n_mfcc must be positive.")
        if self.dct_type not in {1, 2, 3, 4}:
            raise FeatureExtractionError(f"Unsupported DCT type: {self.dct_type}")
        if self.norm not in {None, "ortho"}:
            raise FeatureExtractionError(f"Unsupported DCT norm: {self.norm!r}")
        if self.lifter < 0.0:
            raise FeatureExtractionError("lifter must be non-negative.")

    def summary_dim(self) -> int:
        multiplier = 2  # mean + std
        if self.include_delta:
            multiplier += 2  # delta mean + delta std
        if self.include_min_max:
            multiplier += 2  # min + max
        return self.n_mfcc * multiplier


@dataclass(frozen=True)
class OptionalAcousticConfig:
    """Independently toggleable supplemental spectral and energy summary features."""

    enabled: bool = True
    include_rms: bool = True
    include_zcr: bool = True
    include_spectral_centroid: bool = True
    include_spectral_bandwidth: bool = True
    include_spectral_rolloff: bool = True
    roll_percent: float = 0.85

    def __post_init__(self) -> None:
        if not (0.0 < self.roll_percent < 1.0):
            raise FeatureExtractionError("roll_percent must be strictly between 0 and 1.")

    def active_feature_names(self) -> tuple[str, ...]:
        if not self.enabled:
            return ()
        base: list[str] = []
        if self.include_rms:
            base.append("rms")
        if self.include_zcr:
            base.append("zcr")
        if self.include_spectral_centroid:
            base.append("spectral_centroid")
        if self.include_spectral_bandwidth:
            base.append("spectral_bandwidth")
        if self.include_spectral_rolloff:
            base.append("spectral_rolloff")
        names: list[str] = []
        for item in base:
            names.append(f"{item}_mean")
            names.append(f"{item}_std")
        return tuple(names)


@dataclass(frozen=True)
class FeaturePipelineConfig:
    """Complete immutable configuration for preprocessing and feature extraction."""

    audio: AudioPreprocessConfig = field(default_factory=AudioPreprocessConfig)
    mel: MelConfig = field(default_factory=MelConfig)
    mfcc: MfccConfig = field(default_factory=MfccConfig)
    optional: OptionalAcousticConfig = field(default_factory=OptionalAcousticConfig)
    schema_version: str = "1.0"

    def __post_init__(self) -> None:
        if self.mfcc.n_mfcc > self.mel.n_mels:
            raise FeatureExtractionError(
                f"n_mfcc ({self.mfcc.n_mfcc}) cannot exceed n_mels ({self.mel.n_mels})."
            )

    def to_dict(self) -> dict[str, object]:
        return asdict(self)

    def fingerprint(self) -> str:
        payload = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def expected_frame_count(self) -> int | None:
        if self.audio.target_duration_seconds is None:
            return None
        target_samples = round(self.audio.target_duration_seconds * self.audio.target_sample_rate)
        if self.mel.center:
            return 1 + target_samples // self.mel.hop_length
        win = self.mel.win_length or self.mel.n_fft
        if target_samples < win:
            return 0
        return 1 + (target_samples - win) // self.mel.hop_length
