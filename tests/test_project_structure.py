"""Foundation tests covering package structure, config, paths, and utilities."""

from __future__ import annotations

import importlib
import random
from pathlib import Path

import pytest

from speechsense import __version__
from speechsense.config import (
    EMOTION_LABELS,
    RAVDESS_EMOTION_MAP,
    Settings,
    get_settings,
    resolve_project_root,
)
from speechsense.exceptions import ConfigurationError
from speechsense.utils import configure_logging, set_global_seed

EXPECTED_MODULES = (
    "speechsense",
    "speechsense.config",
    "speechsense.data",
    "speechsense.audio",
    "speechsense.features",
    "speechsense.models",
    "speechsense.evaluation",
    "speechsense.inference",
    "speechsense.utils",
    "app.streamlit_app",
)

EXPECTED_DIRECTORIES = (
    "app",
    "src/speechsense/config",
    "src/speechsense/data",
    "src/speechsense/audio",
    "src/speechsense/features",
    "src/speechsense/models",
    "src/speechsense/evaluation",
    "src/speechsense/inference",
    "src/speechsense/utils",
    "tests",
    "data/raw",
    "data/interim",
    "data/processed",
    "data/metadata",
    "configs",
    "artifacts",
    "notebooks",
    "scripts",
    ".github/workflows",
)


@pytest.mark.parametrize("module_name", EXPECTED_MODULES)
def test_package_modules_import(module_name: str) -> None:
    module = importlib.import_module(module_name)
    assert module is not None


def test_version_is_defined() -> None:
    assert isinstance(__version__, str)
    assert __version__ == "0.1.0"


def test_required_directory_structure_exists() -> None:
    root = resolve_project_root()
    missing = [rel for rel in EXPECTED_DIRECTORIES if not (root / rel).is_dir()]
    assert not missing, f"Missing expected directories: {missing}"


def test_resolve_project_root_is_cwd_independent(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    expected_root = resolve_project_root()
    monkeypatch.delenv("SPEECHSENSE_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    assert resolve_project_root() == expected_root


def test_resolve_project_root_rejects_missing_env_dir(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    missing = tmp_path / "does_not_exist"
    monkeypatch.setenv("SPEECHSENSE_ROOT", str(missing))
    with pytest.raises(ConfigurationError, match="existing directory"):
        resolve_project_root()


def test_get_settings_defaults_and_env_overrides(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for var in (
        "SPEECHSENSE_ROOT",
        "SPEECHSENSE_DATA_DIR",
        "SPEECHSENSE_RAW_DATA_DIR",
        "SPEECHSENSE_PROCESSED_DATA_DIR",
        "SPEECHSENSE_ARTIFACTS_DIR",
        "SPEECHSENSE_RANDOM_SEED",
        "SPEECHSENSE_LOG_LEVEL",
        "SPEECHSENSE_DEVICE",
    ):
        monkeypatch.delenv(var, raising=False)

    defaults = get_settings()
    assert defaults.raw_data_dir == defaults.data_dir / "raw"
    assert defaults.processed_data_dir == defaults.data_dir / "processed"
    assert defaults.artifacts_dir == defaults.project_root / "artifacts"
    assert defaults.random_seed == 42
    assert defaults.log_level == "INFO"
    assert defaults.device == "cpu"

    monkeypatch.setenv("SPEECHSENSE_ROOT", str(tmp_path))
    monkeypatch.setenv("SPEECHSENSE_DATA_DIR", "custom_data")
    monkeypatch.setenv("SPEECHSENSE_RANDOM_SEED", "123")
    monkeypatch.setenv("SPEECHSENSE_LOG_LEVEL", "debug")
    monkeypatch.setenv("SPEECHSENSE_DEVICE", "CPU")

    override = get_settings()
    assert override.project_root == tmp_path.resolve()
    assert override.data_dir == (tmp_path / "custom_data").resolve()
    assert override.raw_data_dir == (tmp_path / "custom_data" / "raw").resolve()
    assert override.random_seed == 123
    assert override.log_level == "DEBUG"
    assert override.device == "cpu"


def test_settings_validation_rejects_invalid_values(tmp_path: Path) -> None:
    base = {
        "project_root": tmp_path,
        "data_dir": tmp_path / "data",
        "raw_data_dir": tmp_path / "data" / "raw",
        "interim_data_dir": tmp_path / "data" / "interim",
        "processed_data_dir": tmp_path / "data" / "processed",
        "metadata_dir": tmp_path / "data" / "metadata",
        "artifacts_dir": tmp_path / "artifacts",
    }
    with pytest.raises(ConfigurationError, match="non-negative"):
        Settings(**base, random_seed=-1)
    with pytest.raises(ConfigurationError, match="log_level"):
        Settings(**base, log_level="VERBOSE")
    with pytest.raises(ConfigurationError, match="device"):
        Settings(**base, device="tpu")
    with pytest.raises(ConfigurationError, match="unique"):
        Settings(**base, emotion_labels=("happy", "happy"))


def test_parse_invalid_random_seed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("SPEECHSENSE_RANDOM_SEED", "abc")
    with pytest.raises(ConfigurationError, match="integer"):
        get_settings()


def test_emotion_taxonomy_matches_ravdess_map() -> None:
    assert len(RAVDESS_EMOTION_MAP) == 8
    assert tuple(RAVDESS_EMOTION_MAP.values()) == EMOTION_LABELS
    assert EMOTION_LABELS == (
        "neutral",
        "calm",
        "happy",
        "sad",
        "angry",
        "fearful",
        "disgust",
        "surprised",
    )


def test_configure_logging_reuses_single_handler() -> None:
    first = configure_logging("debug")
    second = configure_logging("INFO")
    assert first is second
    assert len(second.handlers) == 1
    assert second.level == 20  # logging.INFO
    with pytest.raises(ConfigurationError, match="log level"):
        configure_logging("INVALID")


def test_set_global_seed_reproduces_python_random() -> None:
    status_a = set_global_seed(7)
    seq_a = [random.random() for _ in range(5)]
    status_b = set_global_seed(7)
    seq_b = [random.random() for _ in range(5)]

    assert status_a["python_random"] is True
    assert status_a == status_b
    assert seq_a == seq_b

    with pytest.raises(ConfigurationError, match="non-negative"):
        set_global_seed(-5)
    with pytest.raises(ConfigurationError, match="non-negative"):
        set_global_seed(True)
