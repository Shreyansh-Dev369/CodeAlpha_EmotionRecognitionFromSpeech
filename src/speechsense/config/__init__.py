"""Central configuration package for SpeechSense."""

from speechsense.config.settings import (
    EMOTION_LABELS,
    RAVDESS_EMOTION_MAP,
    Settings,
    get_settings,
    resolve_project_root,
)

__all__ = [
    "EMOTION_LABELS",
    "RAVDESS_EMOTION_MAP",
    "Settings",
    "get_settings",
    "resolve_project_root",
]
