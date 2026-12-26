"""Leakage-safe in-memory PyTorch datasets for cached log-Mel and MFCC sequences."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset

from speechsense.config.settings import EMOTION_LABELS, RAVDESS_EMOTION_MAP
from speechsense.data.splits import PARTITIONS, load_split_manifest, verify_split_integrity
from speechsense.exceptions import DataValidationError


@dataclass(frozen=True)
class PartitionArrays:
    """In-memory unnormalized feature arrays for one partition (train or val only)."""

    features: np.ndarray  # (N, C, T) for log_mel or (N, C, T) before transpose for mfcc
    lengths: np.ndarray  # (N,) int64 valid frame counts
    labels: np.ndarray  # (N,) int64 class indices 0..K-1
    filenames: tuple[str, ...]
    actor_ids: tuple[str, ...]


@dataclass(frozen=True)
class DeepSequenceDataBundle:
    """Validated train/val arrays and provenance metadata (test partition excluded)."""

    modality: str  # "log_mel" or "mfcc"
    train: PartitionArrays
    val: PartitionArrays
    test_count_reserved: int
    test_actor_ids_reserved: tuple[str, ...]
    split_id: str
    config_fingerprint: str
    schema_version: str
    feature_config: dict[str, Any]
    emotion_labels: tuple[str, ...]


@dataclass(frozen=True)
class NormalizationStats:
    """Training-only per-channel mean/std fitted strictly over unpadded frames."""

    mean: tuple[float, ...]
    std: tuple[float, ...]
    pad_fill: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "mean": [round(float(v), 8) for v in self.mean],
            "std": [round(float(v), 8) for v in self.std],
            "pad_fill": float(self.pad_fill),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> NormalizationStats:
        return cls(
            mean=tuple(float(v) for v in payload["mean"]),
            std=tuple(float(v) for v in payload["std"]),
            pad_fill=float(payload.get("pad_fill", 0.0)),
        )


def compute_masked_channel_stats(
    features: np.ndarray,
    lengths: np.ndarray,
    eps: float = 1e-6,
) -> NormalizationStats:
    """Compute per-channel mean/std strictly over valid frames of the training set."""
    if features.ndim != 3:
        raise DataValidationError(
            f"Expected 3D array (N, C, T) for channel stats, got shape {features.shape}."
        )
    n_samples, n_channels, max_t = features.shape
    if lengths.shape != (n_samples,):
        raise DataValidationError("lengths shape must match feature sample count.")

    sum_c = np.zeros(n_channels, dtype=np.float64)
    sum_sq_c = np.zeros(n_channels, dtype=np.float64)
    total_frames = 0

    for idx in range(n_samples):
        valid_len = int(max(1, min(int(lengths[idx]), max_t)))
        active = features[idx, :, :valid_len].astype(np.float64, copy=False)
        sum_c += active.sum(axis=1)
        sum_sq_c += np.square(active).sum(axis=1)
        total_frames += valid_len

    mean = sum_c / float(total_frames)
    var = np.maximum((sum_sq_c / float(total_frames)) - np.square(mean), 0.0)
    std = np.maximum(np.sqrt(var), eps)
    return NormalizationStats(
        mean=tuple(float(v) for v in mean),
        std=tuple(float(v) for v in std),
        pad_fill=0.0,
    )


def apply_masked_channel_normalization(
    features: np.ndarray,
    lengths: np.ndarray,
    stats: NormalizationStats,
) -> np.ndarray:
    """Normalize valid frames using frozen training stats and fill padded tail deterministically."""
    if features.ndim != 3:
        raise DataValidationError(f"Expected 3D array (N, C, T), got {features.shape}.")
    n_samples, n_channels, max_t = features.shape
    if len(stats.mean) != n_channels or len(stats.std) != n_channels:
        raise DataValidationError(
            f"NormalizationStats dim ({len(stats.mean)}) != channels ({n_channels})."
        )

    mean_arr = np.asarray(stats.mean, dtype=np.float32).reshape(n_channels, 1)
    std_arr = np.asarray(stats.std, dtype=np.float32).reshape(n_channels, 1)
    out = np.full_like(features, fill_value=stats.pad_fill, dtype=np.float32)

    for idx in range(n_samples):
        valid_len = int(max(1, min(int(lengths[idx]), max_t)))
        out[idx, :, :valid_len] = (features[idx, :, :valid_len] - mean_arr) / std_arr

    if not np.all(np.isfinite(out)):
        raise DataValidationError("Non-finite values produced during feature normalization.")
    return out


def compute_balanced_class_weights(y_train: np.ndarray, num_classes: int) -> Tensor:
    """Compute inverse-frequency class weights strictly from the training partition."""
    y_arr = np.asarray(y_train, dtype=np.int64)
    counts = np.bincount(y_arr, minlength=num_classes).astype(np.float64)
    if np.any(counts == 0):
        missing = [int(i) for i in np.where(counts == 0)[0]]
        raise DataValidationError(f"Training partition missing classes: {missing}")
    raw = counts.sum() / (float(num_classes) * counts)
    normalized = raw / raw.mean()
    return torch.tensor(normalized, dtype=torch.float32)


def _load_single_npz(
    path: Path,
    array_key: str,
    filename: str,
) -> tuple[np.ndarray, int]:
    if not path.is_file():
        raise DataValidationError(f"Missing cached {array_key} archive for {filename}: {path}")
    try:
        with np.load(str(path), allow_pickle=False) as archive:
            if array_key not in archive.files or "valid_frames" not in archive.files:
                raise DataValidationError(
                    f"{filename}: missing {array_key!r} or 'valid_frames' in {path}"
                )
            arr = np.asarray(archive[array_key], dtype=np.float32)
            valid_frames = int(np.asarray(archive["valid_frames"]).item())
    except DataValidationError:
        raise
    except (OSError, ValueError) as exc:
        raise DataValidationError(f"Corrupted feature file for {filename}: {path}") from exc

    if arr.ndim != 2 or arr.size == 0:
        raise DataValidationError(f"{filename}: expected 2D {array_key}, got {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise DataValidationError(f"{filename}: {array_key} contains NaN or infinite values.")
    if valid_frames <= 0 or valid_frames > arr.shape[1]:
        raise DataValidationError(
            f"{filename}: invalid valid_frames={valid_frames} for shape {arr.shape}."
        )
    return arr, valid_frames


def load_train_val_sequences(
    modality: str,
    manifest_path: Path,
    processed_dir: Path,
    split_csv_path: Path,
    split_summary_path: Path | None = None,
    emotion_labels: tuple[str, ...] = EMOTION_LABELS,
) -> DeepSequenceDataBundle:
    """Load ONLY train and validation tensors using the canonical speaker-independent split.

    The test partition is strictly never read from disk here.
    """
    if modality not in ("log_mel", "mfcc"):
        raise DataValidationError(f"Unsupported modality: {modality!r}")

    split_rows = load_split_manifest(split_csv_path)
    saved_seed = 42
    saved_split_id: str | None = None
    if split_summary_path and split_summary_path.is_file():
        meta = json.loads(split_summary_path.read_text(encoding="utf-8"))
        saved_seed = int(meta.get("seed", 42))
        saved_split_id = str(meta.get("split_id", "")) or None

    summary = verify_split_integrity(split_rows, emotion_labels=emotion_labels, seed=saved_seed)
    if saved_split_id and summary["split_id"] != saved_split_id:
        raise DataValidationError(
            f"Split integrity mismatch: computed {summary['split_id']} != saved {saved_split_id}"
        )

    feat_meta_path = processed_dir / "feature_metadata.json"
    if not feat_meta_path.is_file():
        raise DataValidationError(f"Feature metadata not found: {feat_meta_path}")
    feat_payload = json.loads(feat_meta_path.read_text(encoding="utf-8"))
    feature_records = feat_payload["records"]
    config_fingerprint = str(feat_payload["config_fingerprint"])
    schema_version = str(feat_payload["schema_version"])
    feature_config = dict(feat_payload["config"])

    # Quick cross-check against manifest hash/label/actor without loading test audio arrays.
    import csv

    valid_manifest: dict[str, dict[str, str]] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("validation_status") or "").strip() == "valid":
                valid_manifest[row["filename"].strip()] = row

    label_to_idx = {label: idx for idx, label in enumerate(emotion_labels)}
    part_rows: dict[str, list[dict[str, str]]] = {p: [] for p in PARTITIONS}
    for row in split_rows:
        fname = row["filename"]
        if fname not in valid_manifest:
            raise DataValidationError(f"Split entry missing from valid manifest: {fname}")
        mrow = valid_manifest[fname]
        if mrow["actor_id"].strip() != row["actor_id"]:
            raise DataValidationError(f"{fname}: actor_id mismatch between split and manifest.")
        if mrow["emotion_label"].strip() != row["emotion_label"]:
            raise DataValidationError(f"{fname}: emotion_label mismatch vs manifest.")
        if RAVDESS_EMOTION_MAP.get(mrow["emotion_code"].strip()) != row["emotion_label"]:
            raise DataValidationError(f"{fname}: emotion_code mismatch vs emotion_label.")
        if fname not in feature_records:
            raise DataValidationError(f"{fname}: missing entry in feature_metadata.json.")
        frec = feature_records[fname]
        if frec.get("source_file_hash") != mrow["file_hash"].strip():
            raise DataValidationError(f"{fname}: source_file_hash mismatch vs manifest.")
        if frec.get("config_fingerprint") != config_fingerprint:
            raise DataValidationError(f"{fname}: inconsistent config_fingerprint.")
        part_rows[row["partition"]].append(row)

    def _load_partition(part_name: str) -> PartitionArrays:
        rows = sorted(part_rows[part_name], key=lambda r: r["filename"])
        arrays: list[np.ndarray] = []
        lengths: list[int] = []
        labels: list[int] = []
        filenames: list[str] = []
        actors: list[str] = []
        expected_shape: tuple[int, ...] | None = None

        for row in rows:
            fname = row["filename"]
            npz_path = processed_dir / modality / f"{Path(fname).stem}.npz"
            arr, valid_len = _load_single_npz(npz_path, modality, fname)
            if expected_shape is None:
                expected_shape = arr.shape
            elif arr.shape != expected_shape:
                raise DataValidationError(
                    f"{fname}: inconsistent {modality} shape {arr.shape} vs {expected_shape}."
                )
            arrays.append(arr)
            lengths.append(valid_len)
            labels.append(label_to_idx[row["emotion_label"]])
            filenames.append(fname)
            actors.append(row["actor_id"])

        return PartitionArrays(
            features=np.stack(arrays, axis=0).astype(np.float32, copy=False),
            lengths=np.asarray(lengths, dtype=np.int64),
            labels=np.asarray(labels, dtype=np.int64),
            filenames=tuple(filenames),
            actor_ids=tuple(actors),
        )

    train_data = _load_partition("train")
    val_data = _load_partition("val")

    return DeepSequenceDataBundle(
        modality=modality,
        train=train_data,
        val=val_data,
        test_count_reserved=len(part_rows["test"]),
        test_actor_ids_reserved=tuple(summary["actor_ids_by_partition"]["test"]),
        split_id=summary["split_id"],
        config_fingerprint=config_fingerprint,
        schema_version=schema_version,
        feature_config=feature_config,
        emotion_labels=emotion_labels,
    )


class LogMelDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    """Dataset returning ``((1, n_mels, T), valid_frames, label)`` with optional training aug."""

    def __init__(
        self,
        features: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        freq_mask_width: int = 8,
        time_mask_width: int = 32,
        noise_std: float = 0.05,
    ) -> None:
        if features.ndim != 3:
            raise DataValidationError(f"LogMelDataset expects (N, F, T), got {features.shape}.")
        self.features = torch.from_numpy(np.ascontiguousarray(features, dtype=np.float32))
        self.lengths = torch.from_numpy(np.ascontiguousarray(lengths, dtype=np.int64))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))
        self.augment = augment
        self.freq_mask_width = freq_mask_width
        self.time_mask_width = time_mask_width
        self.noise_std = noise_std

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor]:
        spec = self.features[idx].clone()  # (F, T)
        length = self.lengths[idx]
        valid_t = int(length.item())

        if self.augment:
            n_mels, _ = spec.shape
            if self.noise_std > 0.0:
                noise = torch.randn(n_mels, valid_t) * self.noise_std
                spec[:, :valid_t] = spec[:, :valid_t] + noise
            if self.freq_mask_width > 0 and n_mels > self.freq_mask_width:
                w = int(torch.randint(1, self.freq_mask_width + 1, (1,)).item())
                f0 = int(torch.randint(0, n_mels - w + 1, (1,)).item())
                spec[f0 : f0 + w, :valid_t] = 0.0
            if self.time_mask_width > 0 and valid_t > self.time_mask_width:
                w = int(torch.randint(1, self.time_mask_width + 1, (1,)).item())
                t0 = int(torch.randint(0, valid_t - w + 1, (1,)).item())
                spec[:, t0 : t0 + w] = 0.0

        return spec.unsqueeze(0), length, self.labels[idx]


class MFCCSequenceDataset(Dataset[tuple[Tensor, Tensor, Tensor]]):
    """Dataset returning ``((T, n_mfcc), valid_frames, label)`` with optional training aug."""

    def __init__(
        self,
        features: np.ndarray,
        lengths: np.ndarray,
        labels: np.ndarray,
        augment: bool = False,
        time_mask_width: int = 24,
        noise_std: float = 0.05,
    ) -> None:
        if features.ndim != 3:
            raise DataValidationError(
                f"MFCCSequenceDataset expects (N, C, T), got {features.shape}."
            )
        # Transpose from cached (N, C, T) to PyTorch batch_first LSTM layout (N, T, C).
        transposed = np.ascontiguousarray(np.transpose(features, (0, 2, 1)), dtype=np.float32)
        self.features = torch.from_numpy(transposed)
        self.lengths = torch.from_numpy(np.ascontiguousarray(lengths, dtype=np.int64))
        self.labels = torch.from_numpy(np.ascontiguousarray(labels, dtype=np.int64))
        self.augment = augment
        self.time_mask_width = time_mask_width
        self.noise_std = noise_std

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor, Tensor]:
        seq = self.features[idx].clone()  # (T, C)
        length = self.lengths[idx]
        valid_t = int(length.item())

        if self.augment:
            if self.noise_std > 0.0:
                seq[:valid_t, :] = seq[:valid_t, :] + torch.randn(valid_t, seq.shape[1]) * (
                    self.noise_std
                )
            if self.time_mask_width > 0 and valid_t > self.time_mask_width:
                w = int(torch.randint(1, self.time_mask_width + 1, (1,)).item())
                t0 = int(torch.randint(0, valid_t - w + 1, (1,)).item())
                seq[t0 : t0 + w, :] = 0.0

        return seq, length, self.labels[idx]
