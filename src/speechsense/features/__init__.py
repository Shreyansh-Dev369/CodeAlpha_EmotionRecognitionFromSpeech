"""MFCC, log-Mel spectrogram, optional acoustic features, and atomic NPZ caching."""

from speechsense.features.cache import (
    get_feature_paths,
    is_cache_entry_valid,
    load_feature_metadata,
    save_feature_bundle,
    save_feature_metadata,
)
from speechsense.features.config import (
    FeaturePipelineConfig,
    MelConfig,
    MfccConfig,
    OptionalAcousticConfig,
)
from speechsense.features.extractors import (
    ExtractedFeatures,
    compute_mfcc_matrix,
    compute_power_mel_spectrogram,
    extract_features_from_processed,
    extract_optional_acoustic_features,
    power_mel_to_log_mel,
    summarize_mfcc_features,
)

__all__ = [
    "ExtractedFeatures",
    "FeaturePipelineConfig",
    "MelConfig",
    "MfccConfig",
    "OptionalAcousticConfig",
    "compute_mfcc_matrix",
    "compute_power_mel_spectrogram",
    "extract_features_from_processed",
    "extract_optional_acoustic_features",
    "get_feature_paths",
    "is_cache_entry_valid",
    "load_feature_metadata",
    "power_mel_to_log_mel",
    "save_feature_bundle",
    "save_feature_metadata",
    "summarize_mfcc_features",
]
