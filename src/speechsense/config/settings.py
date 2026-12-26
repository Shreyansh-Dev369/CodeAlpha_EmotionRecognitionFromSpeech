"""Environment-driven settings and canonical constants for SpeechSense."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from speechsense.exceptions import ConfigurationError

RAVDESS_EMOTION_MAP: dict[str, str] = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised",
}

EMOTION_LABELS: tuple[str, ...] = tuple(RAVDESS_EMOTION_MAP.values())

VALID_LOG_LEVELS: frozenset[str] = frozenset({"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"})
VALID_DEVICES: frozenset[str] = frozenset({"cpu", "cuda", "mps", "auto"})


def resolve_project_root() -> Path:
    """Resolve the repository root independently of the current working directory.

    Uses ``SPEECHSENSE_ROOT`` when set and verifies that it points to an existing
    directory. Otherwise derives the root relative to this module's location.
    """
    env_root = os.environ.get("SPEECHSENSE_ROOT")
    if env_root:
        candidate = Path(env_root).expanduser().resolve()
        if not candidate.is_dir():
            raise ConfigurationError(
                f"SPEECHSENSE_ROOT must point to an existing directory, got: {candidate}"
            )
        return candidate

    return Path(__file__).resolve().parents[3]


def _resolve_path(value: str | None, default: Path, base_dir: Path) -> Path:
    if not value:
        return default.resolve()
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return candidate.resolve()


def _parse_random_seed(raw: str | None, default: int = 42) -> int:
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"SPEECHSENSE_RANDOM_SEED must be an integer, got: {raw!r}"
        ) from exc


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings for SpeechSense."""

    project_root: Path
    data_dir: Path
    raw_data_dir: Path
    interim_data_dir: Path
    processed_data_dir: Path
    metadata_dir: Path
    artifacts_dir: Path
    random_seed: int = 42
    log_level: str = "INFO"
    device: str = "cpu"
    emotion_labels: tuple[str, ...] = EMOTION_LABELS

    def __post_init__(self) -> None:
        if self.random_seed < 0:
            raise ConfigurationError(f"random_seed must be non-negative, got: {self.random_seed}")
        if self.log_level not in VALID_LOG_LEVELS:
            raise ConfigurationError(
                f"log_level must be one of {sorted(VALID_LOG_LEVELS)}, got: {self.log_level!r}"
            )
        if self.device not in VALID_DEVICES:
            raise ConfigurationError(
                f"device must be one of {sorted(VALID_DEVICES)}, got: {self.device!r}"
            )
        if not self.emotion_labels or len(set(self.emotion_labels)) != len(self.emotion_labels):
            raise ConfigurationError("emotion_labels must be non-empty and unique.")


def get_settings() -> Settings:
    """Load validated settings from environment variables with safe defaults."""
    root = resolve_project_root()
    data_dir = _resolve_path(os.environ.get("SPEECHSENSE_DATA_DIR"), root / "data", root)
    raw_data_dir = _resolve_path(os.environ.get("SPEECHSENSE_RAW_DATA_DIR"), data_dir / "raw", root)
    interim_data_dir = _resolve_path(
        os.environ.get("SPEECHSENSE_INTERIM_DATA_DIR"), data_dir / "interim", root
    )
    processed_data_dir = _resolve_path(
        os.environ.get("SPEECHSENSE_PROCESSED_DATA_DIR"), data_dir / "processed", root
    )
    metadata_dir = _resolve_path(
        os.environ.get("SPEECHSENSE_METADATA_DIR"), data_dir / "metadata", root
    )
    artifacts_dir = _resolve_path(
        os.environ.get("SPEECHSENSE_ARTIFACTS_DIR"), root / "artifacts", root
    )
    random_seed = _parse_random_seed(os.environ.get("SPEECHSENSE_RANDOM_SEED"))
    log_level = os.environ.get("SPEECHSENSE_LOG_LEVEL", "INFO").upper()
    device = os.environ.get("SPEECHSENSE_DEVICE", "cpu").lower()

    return Settings(
        project_root=root,
        data_dir=data_dir,
        raw_data_dir=raw_data_dir,
        interim_data_dir=interim_data_dir,
        processed_data_dir=processed_data_dir,
        metadata_dir=metadata_dir,
        artifacts_dir=artifacts_dir,
        random_seed=random_seed,
        log_level=log_level,
        device=device,
    )
