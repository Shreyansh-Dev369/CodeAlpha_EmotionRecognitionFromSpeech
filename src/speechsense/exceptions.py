"""Package-level exception types for SpeechSense."""


class SpeechSenseError(Exception):
    """Base exception for all SpeechSense errors."""


class ConfigurationError(SpeechSenseError, ValueError):
    """Raised when environment or application configuration is invalid."""
