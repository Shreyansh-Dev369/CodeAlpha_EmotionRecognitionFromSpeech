"""Package-level exception types for SpeechSense."""


class SpeechSenseError(Exception):
    """Base exception for all SpeechSense errors."""


class ConfigurationError(SpeechSenseError, ValueError):
    """Raised when environment or application configuration is invalid."""


class AudioProcessingError(SpeechSenseError):
    """Raised when audio cannot be loaded, validated, or preprocessed safely."""


class FeatureExtractionError(SpeechSenseError):
    """Raised when feature extraction or cache validation fails."""


class DataValidationError(SpeechSenseError):
    """Raised when dataset manifests, features, or splits fail validation."""


class ModelingError(SpeechSenseError):
    """Raised when model training, evaluation, or artifact loading fails."""
