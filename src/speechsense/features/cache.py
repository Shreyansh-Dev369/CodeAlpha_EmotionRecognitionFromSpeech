"""Atomic, pickle-free NumPy feature caching with staleness and dimension checks."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from speechsense.exceptions import FeatureExtractionError
from speechsense.features.config import FeaturePipelineConfig
from speechsense.features.extractors import ExtractedFeatures


def get_feature_paths(processed_dir: Path, stem: str) -> dict[str, Path]:
    """Return canonical NPZ output paths for a recording stem."""
    return {
        "mfcc": processed_dir / "mfcc" / f"{stem}.npz",
        "log_mel": processed_dir / "log_mel" / f"{stem}.npz",
        "classical": processed_dir / "classical_features" / f"{stem}.npz",
    }


def _atomic_save_npz(path: Path, **arrays: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.stem}.tmp.npz")
    try:
        np.savez(str(tmp_path), **arrays)
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def save_feature_bundle(
    processed_dir: Path,
    stem: str,
    features: ExtractedFeatures,
) -> dict[str, Path]:
    """Atomically persist MFCC, log-Mel, and classical summary arrays without pickle."""
    paths = get_feature_paths(processed_dir, stem)
    valid_arr = np.asarray(features.valid_frames, dtype=np.int32)

    _atomic_save_npz(
        paths["mfcc"],
        mfcc=features.mfcc,
        frame_mask=features.frame_mask,
        valid_frames=valid_arr,
    )
    _atomic_save_npz(
        paths["log_mel"],
        log_mel=features.log_mel,
        frame_mask=features.frame_mask,
        valid_frames=valid_arr,
    )
    _atomic_save_npz(
        paths["classical"],
        mfcc_summary=features.mfcc_summary,
        optional_summary=features.optional_summary,
        valid_frames=valid_arr,
    )
    return paths


def _check_npz_array(path: Path, key: str, expected_shape: tuple[int | None, ...]) -> bool:
    if not path.is_file():
        return False
    try:
        with np.load(str(path), allow_pickle=False) as archive:
            if key not in archive.files:
                return False
            arr = archive[key]
    except (OSError, ValueError):
        return False

    if arr.ndim != len(expected_shape):
        return False
    for actual, expected in zip(arr.shape, expected_shape, strict=True):
        if expected is not None and actual != expected:
            return False
    return bool(arr.size == 0 or np.all(np.isfinite(arr)))


def is_cache_entry_valid(
    processed_dir: Path,
    stem: str,
    entry: dict[str, Any] | None,
    source_file_hash: str,
    config: FeaturePipelineConfig,
) -> bool:
    """Verify metadata identity, config fingerprint, schema version, and NPZ integrity."""
    if not entry:
        return False
    if entry.get("processing_status") != "ok":
        return False
    if entry.get("source_file_hash") != source_file_hash:
        return False
    if entry.get("config_fingerprint") != config.fingerprint():
        return False
    if entry.get("schema_version") != config.schema_version:
        return False

    paths = get_feature_paths(processed_dir, stem)
    expected_frames = config.expected_frame_count()
    expected_opt = len(config.optional.active_feature_names())

    return (
        _check_npz_array(paths["mfcc"], "mfcc", (config.mfcc.n_mfcc, expected_frames))
        and _check_npz_array(paths["log_mel"], "log_mel", (config.mel.n_mels, expected_frames))
        and _check_npz_array(paths["classical"], "mfcc_summary", (config.mfcc.summary_dim(),))
        and _check_npz_array(paths["classical"], "optional_summary", (expected_opt,))
    )


def load_feature_metadata(metadata_path: Path) -> dict[str, dict[str, Any]]:
    """Load the per-recording feature cache index if present."""
    if not metadata_path.is_file():
        return {}
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise FeatureExtractionError(f"Corrupted feature metadata file: {metadata_path}") from exc
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), dict):
        return {}
    return payload["records"]


def save_feature_metadata(
    metadata_path: Path,
    records: dict[str, dict[str, Any]],
    config: FeaturePipelineConfig,
) -> None:
    """Atomically write feature extraction metadata keyed by source filename."""
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": config.schema_version,
        "config_fingerprint": config.fingerprint(),
        "config": config.to_dict(),
        "record_count": len(records),
        "records": {key: records[key] for key in sorted(records)},
    }
    tmp_path = metadata_path.with_name(f".{metadata_path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(metadata_path)
