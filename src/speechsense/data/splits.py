"""Canonical dataset loading, feature validation, and speaker-independent splitting."""

from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from speechsense.config.settings import EMOTION_LABELS, RAVDESS_EMOTION_MAP
from speechsense.exceptions import DataValidationError

PARTITIONS: tuple[str, ...] = ("train", "val", "test")
SPLIT_COLUMNS: tuple[str, ...] = ("filename", "actor_id", "emotion_label", "partition")

FORBIDDEN_FEATURE_TOKENS: frozenset[str] = frozenset(
    {
        "filename",
        "actor_id",
        "actor",
        "relative_path",
        "file_path",
        "path",
        "file_hash",
        "hash",
        "emotion_label",
        "emotion_code",
        "partition",
        "speaker",
    }
)


@dataclass(frozen=True)
class DatasetRecord:
    """Validated metadata record for one unique source recording (never passed as features)."""

    filename: str
    relative_path: str
    actor_id: str
    emotion_code: str
    emotion_label: str
    file_hash: str
    valid_frames: int


@dataclass(frozen=True)
class LoadedClassicalDataset:
    """Validated feature matrix and separated metadata for classical ML experiments."""

    X: np.ndarray
    y: np.ndarray
    records: tuple[DatasetRecord, ...]
    feature_names: tuple[str, ...]
    emotion_labels: tuple[str, ...]
    config_fingerprint: str
    schema_version: str
    feature_config: dict[str, Any]
    validation_summary: dict[str, Any]

    @property
    def filenames(self) -> tuple[str, ...]:
        return tuple(record.filename for record in self.records)

    @property
    def actor_ids(self) -> np.ndarray:
        return np.asarray([record.actor_id for record in self.records], dtype=object)

    @property
    def emotion_label_names(self) -> tuple[str, ...]:
        return tuple(record.emotion_label for record in self.records)


def build_mfcc_summary_feature_names(
    n_mfcc: int,
    include_delta: bool = True,
    include_min_max: bool = False,
) -> tuple[str, ...]:
    """Return canonical MFCC summary feature names matching ``summarize_mfcc_features``."""
    names: list[str] = []
    names.extend(f"mfcc_{i:02d}_mean" for i in range(n_mfcc))
    names.extend(f"mfcc_{i:02d}_std" for i in range(n_mfcc))
    if include_delta:
        names.extend(f"mfcc_{i:02d}_delta_mean" for i in range(n_mfcc))
        names.extend(f"mfcc_{i:02d}_delta_std" for i in range(n_mfcc))
    if include_min_max:
        names.extend(f"mfcc_{i:02d}_min" for i in range(n_mfcc))
        names.extend(f"mfcc_{i:02d}_max" for i in range(n_mfcc))
    return tuple(names)


def assert_no_metadata_features(feature_names: tuple[str, ...]) -> None:
    """Reject any feature name referencing identity or target metadata."""
    for name in feature_names:
        lowered = name.strip().lower()
        if lowered in FORBIDDEN_FEATURE_TOKENS:
            raise DataValidationError(f"Forbidden metadata field used as feature: {name!r}")
        for token in ("actor_id", "filename", "file_hash", "relative_path", "emotion_label"):
            if token in lowered:
                raise DataValidationError(
                    f"Feature name {name!r} references forbidden metadata token {token!r}."
                )


def _read_manifest_valid_rows(
    manifest_path: Path,
    emotion_labels: tuple[str, ...],
) -> tuple[list[dict[str, str]], dict[str, int]]:
    if not manifest_path.is_file():
        raise DataValidationError(f"Dataset manifest not found: {manifest_path}")

    required_cols = {
        "filename",
        "relative_path",
        "emotion_code",
        "emotion_label",
        "actor_id",
        "file_hash",
        "validation_status",
    }
    valid_rows: list[dict[str, str]] = []
    seen_filenames: set[str] = set()
    seen_hashes: set[str] = set()
    invalid_count = 0

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or not required_cols.issubset(set(reader.fieldnames)):
            missing = sorted(required_cols - set(reader.fieldnames or ()))
            raise DataValidationError(f"Manifest missing required columns: {missing}")

        for row_idx, row in enumerate(reader, start=2):
            status = (row.get("validation_status") or "").strip()
            if status != "valid":
                invalid_count += 1
                continue

            filename = (row.get("filename") or "").strip()
            actor_id = (row.get("actor_id") or "").strip()
            emotion_code = (row.get("emotion_code") or "").strip()
            emotion_label = (row.get("emotion_label") or "").strip()
            file_hash = (row.get("file_hash") or "").strip()

            if not filename:
                raise DataValidationError(f"Manifest row {row_idx} has empty filename.")
            if not actor_id:
                raise DataValidationError(f"Manifest row {row_idx} ({filename}) missing actor_id.")
            if not emotion_label or emotion_label not in emotion_labels:
                raise DataValidationError(
                    f"Manifest row {row_idx} ({filename}) has invalid emotion_label: "
                    f"{emotion_label!r}."
                )
            mapped = RAVDESS_EMOTION_MAP.get(emotion_code)
            if mapped != emotion_label:
                raise DataValidationError(
                    f"Manifest row {row_idx} ({filename}) emotion_code {emotion_code!r} "
                    f"conflicts with emotion_label {emotion_label!r}."
                )
            if not file_hash:
                raise DataValidationError(f"Manifest row {row_idx} ({filename}) missing file_hash.")
            if filename in seen_filenames:
                raise DataValidationError(f"Duplicate valid filename in manifest: {filename}")
            if file_hash in seen_hashes:
                raise DataValidationError(f"Duplicate valid file_hash in manifest: {filename}")

            seen_filenames.add(filename)
            seen_hashes.add(file_hash)
            valid_rows.append({k: (v or "").strip() for k, v in row.items()})

    if not valid_rows:
        raise DataValidationError(f"No valid recordings found in manifest: {manifest_path}")

    valid_rows.sort(key=lambda r: r["filename"])
    return valid_rows, {
        "total_manifest_rows": len(valid_rows) + invalid_count,
        "valid_manifest_rows": len(valid_rows),
        "excluded_non_valid_rows": invalid_count,
    }


def _load_feature_metadata_payload(feature_metadata_path: Path) -> dict[str, Any]:
    if not feature_metadata_path.is_file():
        raise DataValidationError(f"Feature metadata index not found: {feature_metadata_path}")
    try:
        payload = json.loads(feature_metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DataValidationError(
            f"Corrupted feature metadata JSON: {feature_metadata_path}"
        ) from exc

    for key in ("schema_version", "config_fingerprint", "config", "records"):
        if key not in payload:
            raise DataValidationError(f"Feature metadata missing top-level key {key!r}.")
    if not isinstance(payload["records"], dict) or not payload["records"]:
        raise DataValidationError("Feature metadata 'records' must be a non-empty mapping.")
    return payload


def _infer_feature_names(feature_config: dict[str, Any], dim: int) -> tuple[str, ...]:
    mfcc_cfg = feature_config.get("mfcc")
    if isinstance(mfcc_cfg, dict) and "n_mfcc" in mfcc_cfg:
        names = build_mfcc_summary_feature_names(
            n_mfcc=int(mfcc_cfg["n_mfcc"]),
            include_delta=bool(mfcc_cfg.get("include_delta", True)),
            include_min_max=bool(mfcc_cfg.get("include_min_max", False)),
        )
        if len(names) == dim:
            return names
    return tuple(f"mfcc_summary_{i:03d}" for i in range(dim))


def _load_mfcc_summary_vector(path: Path, filename: str) -> tuple[np.ndarray, int]:
    if not path.is_file():
        raise DataValidationError(f"Missing classical feature file for {filename}: {path}")
    try:
        with np.load(str(path), allow_pickle=False) as archive:
            if "mfcc_summary" not in archive.files:
                raise DataValidationError(f"{filename}: missing 'mfcc_summary' array in {path}")
            if "valid_frames" not in archive.files:
                raise DataValidationError(f"{filename}: missing 'valid_frames' array in {path}")
            vec = np.asarray(archive["mfcc_summary"], dtype=np.float32)
            valid_frames = int(np.asarray(archive["valid_frames"]).item())
    except DataValidationError:
        raise
    except (OSError, ValueError) as exc:
        raise DataValidationError(f"Corrupted feature archive for {filename}: {path}") from exc

    if vec.ndim != 1 or vec.size == 0:
        raise DataValidationError(
            f"{filename}: expected non-empty 1D mfcc_summary vector, got shape {vec.shape}."
        )
    if not np.all(np.isfinite(vec)):
        raise DataValidationError(f"{filename}: mfcc_summary contains NaN or infinite values.")
    if valid_frames <= 0:
        raise DataValidationError(f"{filename}: invalid valid_frames={valid_frames}.")
    return vec, valid_frames


def validate_and_load_classical_dataset(
    manifest_path: Path,
    processed_dir: Path,
    feature_metadata_path: Path | None = None,
    emotion_labels: tuple[str, ...] = EMOTION_LABELS,
    check_temporal_mfcc_exists: bool = True,
) -> LoadedClassicalDataset:
    """Validate manifest/feature consistency and load aggregated MFCC vectors only."""
    meta_path = feature_metadata_path or (processed_dir / "feature_metadata.json")
    manifest_rows, manifest_counts = _read_manifest_valid_rows(manifest_path, emotion_labels)
    payload = _load_feature_metadata_payload(meta_path)

    schema_version = str(payload["schema_version"])
    config_fingerprint = str(payload["config_fingerprint"])
    feature_config = dict(payload["config"])
    feature_records: dict[str, Any] = payload["records"]

    manifest_filenames = {row["filename"] for row in manifest_rows}
    meta_filenames = set(feature_records.keys())
    missing_in_meta = sorted(manifest_filenames - meta_filenames)
    extra_in_meta = sorted(meta_filenames - manifest_filenames)
    if missing_in_meta:
        raise DataValidationError(
            f"Missing feature metadata for {len(missing_in_meta)} valid recordings, "
            f"first: {missing_in_meta[:5]}"
        )
    if extra_in_meta:
        raise DataValidationError(
            f"Found {len(extra_in_meta)} unexpected feature records not in valid manifest, "
            f"first: {extra_in_meta[:5]}"
        )

    label_to_index = {label: idx for idx, label in enumerate(emotion_labels)}
    vectors: list[np.ndarray] = []
    labels: list[int] = []
    records: list[DatasetRecord] = []
    expected_dim: int | None = None
    expected_mfcc_shape: tuple[int, ...] | None = None
    temporal_mfcc_present = 0

    for row in manifest_rows:
        filename = row["filename"]
        stem = Path(filename).stem
        entry = feature_records[filename]
        if not isinstance(entry, dict):
            raise DataValidationError(f"{filename}: malformed feature metadata entry.")
        if entry.get("processing_status") != "ok":
            raise DataValidationError(
                f"{filename}: processing_status={entry.get('processing_status')!r} (expected 'ok')."
            )
        if entry.get("schema_version") != schema_version:
            raise DataValidationError(f"{filename}: inconsistent schema_version.")
        if entry.get("config_fingerprint") != config_fingerprint:
            raise DataValidationError(f"{filename}: inconsistent config_fingerprint.")
        if entry.get("source_file_hash") != row["file_hash"]:
            raise DataValidationError(f"{filename}: source_file_hash mismatch vs manifest.")
        if str(entry.get("actor_id", "")).strip() != row["actor_id"]:
            raise DataValidationError(f"{filename}: actor_id mismatch vs manifest.")
        if str(entry.get("emotion_label", "")).strip() != row["emotion_label"]:
            raise DataValidationError(f"{filename}: emotion_label mismatch vs manifest.")

        mfcc_shape = tuple(int(x) for x in entry.get("mfcc_shape", ()))
        if len(mfcc_shape) != 2:
            raise DataValidationError(f"{filename}: invalid mfcc_shape metadata: {mfcc_shape}")
        if expected_mfcc_shape is None:
            expected_mfcc_shape = mfcc_shape
        elif mfcc_shape != expected_mfcc_shape:
            raise DataValidationError(
                f"{filename}: inconsistent mfcc_shape {mfcc_shape} vs {expected_mfcc_shape}."
            )

        classical_path = processed_dir / "classical_features" / f"{stem}.npz"
        vec, valid_frames = _load_mfcc_summary_vector(classical_path, filename)
        if expected_dim is None:
            expected_dim = int(vec.shape[0])
        elif vec.shape[0] != expected_dim:
            raise DataValidationError(
                f"{filename}: inconsistent mfcc_summary dim {vec.shape[0]} vs {expected_dim}."
            )

        if check_temporal_mfcc_exists:
            mfcc_path = processed_dir / "mfcc" / f"{stem}.npz"
            if not mfcc_path.is_file():
                raise DataValidationError(
                    f"{filename}: temporal MFCC matrix missing at {mfcc_path}"
                )
            temporal_mfcc_present += 1

        vectors.append(vec)
        labels.append(label_to_index[row["emotion_label"]])
        records.append(
            DatasetRecord(
                filename=filename,
                relative_path=row["relative_path"],
                actor_id=row["actor_id"],
                emotion_code=row["emotion_code"],
                emotion_label=row["emotion_label"],
                file_hash=row["file_hash"],
                valid_frames=valid_frames,
            )
        )

    assert expected_dim is not None
    feature_names = _infer_feature_names(feature_config, expected_dim)
    assert_no_metadata_features(feature_names)

    X = np.vstack(vectors).astype(np.float32, copy=False)
    y = np.asarray(labels, dtype=np.int64)
    if not np.all(np.isfinite(X)):
        raise DataValidationError("Assembled feature matrix contains NaN or infinite values.")

    actor_counts = Counter(r.actor_id for r in records)
    class_counts = Counter(r.emotion_label for r in records)
    summary = {
        **manifest_counts,
        "valid_feature_records": len(records),
        "feature_dimension": expected_dim,
        "temporal_mfcc_shape": list(expected_mfcc_shape) if expected_mfcc_shape else None,
        "temporal_mfcc_files_verified": temporal_mfcc_present,
        "actor_count": len(actor_counts),
        "class_counts": {label: class_counts.get(label, 0) for label in emotion_labels},
        "config_fingerprint": config_fingerprint,
        "schema_version": schema_version,
        "nan_or_inf_count": 0,
        "duplicate_filenames": 0,
        "duplicate_hashes": 0,
        "metadata_features_excluded": sorted(
            {
                "filename",
                "relative_path",
                "actor_id",
                "file_hash",
                "emotion_code",
                "emotion_label",
            }
        ),
    }

    return LoadedClassicalDataset(
        X=X,
        y=y,
        records=tuple(records),
        feature_names=feature_names,
        emotion_labels=emotion_labels,
        config_fingerprint=config_fingerprint,
        schema_version=schema_version,
        feature_config=feature_config,
        validation_summary=summary,
    )


def compute_split_id(
    actor_ids_by_partition: dict[str, list[str]],
    seed: int,
    sample_count: int,
) -> str:
    """Compute a deterministic short hash identifying an actor-grouped split."""
    canonical = {
        "actor_ids": {part: sorted(actor_ids_by_partition[part]) for part in PARTITIONS},
        "sample_count": sample_count,
        "seed": seed,
    }
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def _score_actor_assignment(
    assignment: dict[str, list[str]],
    actor_label_counts: dict[str, Counter[str]],
    global_props: dict[str, float],
    target_part_props: dict[str, float],
    total_samples: int,
    emotion_labels: tuple[str, ...],
) -> tuple[int, float, float]:
    """Score candidate actor grouping using ONLY label and sample counts (never model metrics)."""
    missing_classes = 0
    class_prop_sq_err = 0.0
    sample_prop_sq_err = 0.0

    for part in PARTITIONS:
        part_counter: Counter[str] = Counter()
        for actor_id in assignment[part]:
            part_counter.update(actor_label_counts[actor_id])
        part_total = sum(part_counter.values())
        if part_total == 0:
            return (len(emotion_labels) * len(PARTITIONS), 1e9, 1e9)

        sample_prop = part_total / total_samples
        sample_prop_sq_err += (sample_prop - target_part_props[part]) ** 2

        for label in emotion_labels:
            count = part_counter.get(label, 0)
            if count == 0:
                missing_classes += 1
            class_prop_sq_err += (count / part_total - global_props[label]) ** 2

    return (missing_classes, round(class_prop_sq_err, 12), round(sample_prop_sq_err, 12))


def create_speaker_independent_split(
    records: tuple[DatasetRecord, ...] | list[dict[str, str]],
    emotion_labels: tuple[str, ...] = EMOTION_LABELS,
    n_train_actors: int = 16,
    n_val_actors: int = 4,
    n_test_actors: int = 4,
    seed: int = 42,
    max_candidates: int = 2000,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    """Deterministically partition recordings by ``actor_id`` with zero actor overlap."""
    if min(n_train_actors, n_val_actors, n_test_actors) <= 0:
        raise DataValidationError("All partition actor counts must be strictly positive.")
    if max_candidates <= 0:
        raise DataValidationError("max_candidates must be positive.")

    normalized: list[tuple[str, str, str]] = []
    seen_files: set[str] = set()
    actor_label_counts: dict[str, Counter[str]] = {}
    global_counts: Counter[str] = Counter()

    for rec in records:
        if isinstance(rec, DatasetRecord):
            filename, actor_id, label = rec.filename, rec.actor_id, rec.emotion_label
        else:
            filename = str(rec["filename"]).strip()
            actor_id = str(rec["actor_id"]).strip()
            label = str(rec["emotion_label"]).strip()
        if not filename or not actor_id or label not in emotion_labels:
            raise DataValidationError(
                f"Invalid record for splitting: ({filename!r}, {actor_id!r}, {label!r})"
            )
        if filename in seen_files:
            raise DataValidationError(f"Duplicate filename in split input: {filename}")
        seen_files.add(filename)
        normalized.append((filename, actor_id, label))
        actor_label_counts.setdefault(actor_id, Counter())[label] += 1
        global_counts[label] += 1

    unique_actors = sorted(actor_label_counts.keys())
    expected_total = n_train_actors + n_val_actors + n_test_actors
    if len(unique_actors) != expected_total:
        raise DataValidationError(
            f"Expected {expected_total} unique actors ({n_train_actors}/{n_val_actors}/"
            f"{n_test_actors}), found {len(unique_actors)}."
        )

    total_samples = len(normalized)
    global_props = {label: global_counts.get(label, 0) / total_samples for label in emotion_labels}
    target_part_props = {
        "train": n_train_actors / expected_total,
        "val": n_val_actors / expected_total,
        "test": n_test_actors / expected_total,
    }

    rng = np.random.default_rng(seed)
    best_score: tuple[int, float, float] | None = None
    best_assignment: dict[str, list[str]] | None = None
    best_tie_key: tuple[tuple[str, ...], ...] | None = None

    for _ in range(max_candidates):
        perm = [str(x) for x in rng.permutation(unique_actors)]
        candidate = {
            "train": sorted(perm[:n_train_actors]),
            "val": sorted(perm[n_train_actors : n_train_actors + n_val_actors]),
            "test": sorted(perm[n_train_actors + n_val_actors :]),
        }
        score = _score_actor_assignment(
            candidate,
            actor_label_counts,
            global_props,
            target_part_props,
            total_samples,
            emotion_labels,
        )
        tie_key = tuple(tuple(candidate[p]) for p in PARTITIONS)
        if (
            best_score is None
            or score < best_score
            or (score == best_score and best_tie_key is not None and tie_key < best_tie_key)
        ):
            best_score = score
            best_assignment = candidate
            best_tie_key = tie_key

    assert best_assignment is not None
    actor_to_partition: dict[str, str] = {}
    for part, actors in best_assignment.items():
        for actor_id in actors:
            actor_to_partition[actor_id] = part

    split_rows = [
        {
            "filename": filename,
            "actor_id": actor_id,
            "emotion_label": label,
            "partition": actor_to_partition[actor_id],
        }
        for filename, actor_id, label in sorted(normalized, key=lambda item: item[0])
    ]
    summary = verify_split_integrity(
        split_rows,
        emotion_labels=emotion_labels,
        seed=seed,
        strategy=f"deterministic_group_distribution_search({max_candidates}_candidates)",
        selection_criterion="min(missing_classes, class_proportion_sse, sample_proportion_sse)",
    )
    return split_rows, summary


def verify_split_integrity(
    split_rows: list[dict[str, str]],
    emotion_labels: tuple[str, ...] = EMOTION_LABELS,
    seed: int = 42,
    strategy: str = "loaded_split_manifest",
    selection_criterion: str = "label_and_group_distribution_only",
) -> dict[str, Any]:
    """Validate actor independence, partition coverage, and duplicate absence."""
    if not split_rows:
        raise DataValidationError("Split manifest is empty.")

    seen_files: set[str] = set()
    actor_partitions: dict[str, set[str]] = {}
    part_actors: dict[str, set[str]] = {p: set() for p in PARTITIONS}
    part_class_counts: dict[str, Counter[str]] = {p: Counter() for p in PARTITIONS}

    for row in split_rows:
        filename = (row.get("filename") or "").strip()
        actor_id = (row.get("actor_id") or "").strip()
        label = (row.get("emotion_label") or "").strip()
        partition = (row.get("partition") or "").strip()

        if not filename or not actor_id:
            raise DataValidationError(f"Split row missing filename or actor_id: {row!r}")
        if label not in emotion_labels:
            raise DataValidationError(f"Invalid emotion_label in split: {label!r}")
        if partition not in PARTITIONS:
            raise DataValidationError(f"Invalid partition in split: {partition!r}")
        if filename in seen_files:
            raise DataValidationError(f"Duplicate filename in split manifest: {filename}")

        seen_files.add(filename)
        actor_partitions.setdefault(actor_id, set()).add(partition)
        part_actors[partition].add(actor_id)
        part_class_counts[partition][label] += 1

    overlaps = {a: sorted(ps) for a, ps in actor_partitions.items() if len(ps) > 1}
    if overlaps:
        raise DataValidationError(f"Speaker leakage detected (actor overlap): {overlaps}")

    empty_parts = [p for p in PARTITIONS if not part_actors[p]]
    if empty_parts:
        raise DataValidationError(f"Empty partitions detected in split: {empty_parts}")

    total_samples = len(split_rows)
    actor_ids_by_partition = {p: sorted(part_actors[p]) for p in PARTITIONS}
    sample_counts = {p: sum(part_class_counts[p].values()) for p in PARTITIONS}
    sample_proportions = {p: round(sample_counts[p] / total_samples, 6) for p in PARTITIONS}
    class_counts = {
        p: {label: part_class_counts[p].get(label, 0) for label in emotion_labels}
        for p in PARTITIONS
    }
    missing_classes = {
        p: [label for label in emotion_labels if part_class_counts[p].get(label, 0) == 0]
        for p in PARTITIONS
    }
    split_id = compute_split_id(actor_ids_by_partition, seed=seed, sample_count=total_samples)

    return {
        "split_id": split_id,
        "seed": seed,
        "strategy": strategy,
        "selection_criterion": selection_criterion,
        "total_samples": total_samples,
        "total_actors": len(actor_partitions),
        "actor_overlap_count": 0,
        "actor_ids_by_partition": actor_ids_by_partition,
        "actor_counts": {p: len(actor_ids_by_partition[p]) for p in PARTITIONS},
        "sample_counts": sample_counts,
        "sample_proportions": sample_proportions,
        "class_counts_by_partition": class_counts,
        "missing_classes_by_partition": missing_classes,
    }


def save_split_manifest(path: Path, split_rows: list[dict[str, str]]) -> None:
    """Atomically write the canonical speaker-independent split CSV."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        with tmp_path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(SPLIT_COLUMNS))
            writer.writeheader()
            for row in sorted(split_rows, key=lambda r: r["filename"]):
                writer.writerow({col: row[col] for col in SPLIT_COLUMNS})
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def load_split_manifest(path: Path) -> list[dict[str, str]]:
    """Load an existing speaker-independent split CSV and verify its schema."""
    if not path.is_file():
        raise DataValidationError(f"Split manifest not found: {path}")
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != SPLIT_COLUMNS:
            raise DataValidationError(
                f"Split manifest columns must be {list(SPLIT_COLUMNS)}, got {reader.fieldnames}"
            )
        rows = [{col: (row[col] or "").strip() for col in SPLIT_COLUMNS} for row in reader]
    return rows


def save_split_summary(path: Path, summary: dict[str, Any]) -> None:
    """Atomically write the split summary JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def align_dataset_to_split(
    dataset: LoadedClassicalDataset,
    split_rows: list[dict[str, str]],
) -> dict[str, np.ndarray]:
    """Return index arrays for ``train``, ``val``, and ``test`` after strict alignment checks."""
    split_map: dict[str, dict[str, str]] = {}
    for row in split_rows:
        filename = row["filename"]
        if filename in split_map:
            raise DataValidationError(f"Duplicate filename in split manifest: {filename}")
        split_map[filename] = row

    dataset_filenames = set(dataset.filenames)
    split_filenames = set(split_map.keys())
    if dataset_filenames != split_filenames:
        missing = sorted(dataset_filenames - split_filenames)
        extra = sorted(split_filenames - dataset_filenames)
        raise DataValidationError(
            f"Split manifest mismatch with dataset: missing={missing[:5]}, extra={extra[:5]}"
        )

    indices: dict[str, list[int]] = {p: [] for p in PARTITIONS}
    for idx, record in enumerate(dataset.records):
        srow = split_map[record.filename]
        if srow["actor_id"] != record.actor_id:
            raise DataValidationError(
                f"{record.filename}: split actor_id {srow['actor_id']!r} != {record.actor_id!r}"
            )
        if srow["emotion_label"] != record.emotion_label:
            raise DataValidationError(
                f"{record.filename}: split emotion_label {srow['emotion_label']!r} "
                f"!= {record.emotion_label!r}"
            )
        indices[srow["partition"]].append(idx)

    actor_sets = {p: {dataset.records[i].actor_id for i in indices[p]} for p in PARTITIONS}
    for i, part_a in enumerate(PARTITIONS):
        for part_b in PARTITIONS[i + 1 :]:
            overlap = actor_sets[part_a] & actor_sets[part_b]
            if overlap:
                raise DataValidationError(
                    f"Actor overlap between {part_a} and {part_b}: {sorted(overlap)}"
                )

    return {p: np.asarray(indices[p], dtype=np.int64) for p in PARTITIONS}
