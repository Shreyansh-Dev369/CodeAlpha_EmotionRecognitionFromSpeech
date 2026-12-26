"""Focused synthetic unit tests for speaker-independent splits, leakage safety, and baselines."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("sklearn")
pytest.importorskip("joblib")

from speechsense.config import EMOTION_LABELS, RAVDESS_EMOTION_MAP  # noqa: E402
from speechsense.data.splits import (  # noqa: E402
    SPLIT_COLUMNS,
    DatasetRecord,
    align_dataset_to_split,
    assert_no_metadata_features,
    create_speaker_independent_split,
    load_split_manifest,
    save_split_manifest,
    validate_and_load_classical_dataset,
    verify_split_integrity,
)
from speechsense.evaluation.metrics import analyze_errors, evaluate_predictions  # noqa: E402
from speechsense.exceptions import DataValidationError, ModelingError  # noqa: E402
from speechsense.inference.classical import ClassicalEmotionPredictor  # noqa: E402
from speechsense.models.classical import (  # noqa: E402
    CandidateSpec,
    build_pipeline,
    fit_and_predict_validation,
    load_baseline_artifact,
    save_baseline_artifact,
    select_best_candidate,
)


def _synthetic_records(n_actors: int = 12) -> tuple[DatasetRecord, ...]:
    records: list[DatasetRecord] = []
    for actor_idx in range(1, n_actors + 1):
        actor_id = f"{actor_idx:02d}"
        for code, label in RAVDESS_EMOTION_MAP.items():
            filename = f"03-01-{code}-01-01-01-{actor_id}.wav"
            records.append(
                DatasetRecord(
                    filename=filename,
                    relative_path=f"data/raw/Actor_{actor_id}/{filename}",
                    actor_id=actor_id,
                    emotion_code=code,
                    emotion_label=label,
                    file_hash=f"hash_{filename}",
                    valid_frames=100,
                )
            )
    return tuple(records)


def _write_synthetic_dataset_dir(
    tmp_path: Path,
    n_actors: int = 12,
    dim: int = 16,
    corrupt_first: bool = False,
    nan_first: bool = False,
    wrong_dim_first: bool = False,
) -> tuple[Path, Path]:
    manifest_path = tmp_path / "ravdess_speech_manifest.csv"
    processed_dir = tmp_path / "processed"
    classical_dir = processed_dir / "classical_features"
    mfcc_dir = processed_dir / "mfcc"
    classical_dir.mkdir(parents=True, exist_ok=True)
    mfcc_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(7)
    records = _synthetic_records(n_actors=n_actors)
    meta_records: dict[str, dict[str, object]] = {}

    with manifest_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "filename",
                "relative_path",
                "emotion_code",
                "emotion_label",
                "actor_id",
                "file_hash",
                "validation_status",
            ],
        )
        writer.writeheader()
        for idx, rec in enumerate(records):
            writer.writerow(
                {
                    "filename": rec.filename,
                    "relative_path": rec.relative_path,
                    "emotion_code": rec.emotion_code,
                    "emotion_label": rec.emotion_label,
                    "actor_id": rec.actor_id,
                    "file_hash": rec.file_hash,
                    "validation_status": "valid",
                }
            )
            stem = Path(rec.filename).stem
            vec = rng.normal(loc=int(rec.emotion_code) * 0.5, scale=0.4, size=dim).astype(
                np.float32
            )
            if idx == 0 and nan_first:
                vec[0] = np.nan
            if idx == 0 and wrong_dim_first:
                vec = vec[: dim - 2]

            c_path = classical_dir / f"{stem}.npz"
            if idx == 0 and corrupt_first:
                c_path.write_bytes(b"not a valid npz")
            else:
                np.savez(
                    str(c_path), mfcc_summary=vec, valid_frames=np.asarray(100, dtype=np.int32)
                )
            np.savez(str(mfcc_dir / f"{stem}.npz"), mfcc=np.zeros((4, 10), dtype=np.float32))

            meta_records[rec.filename] = {
                "filename": rec.filename,
                "actor_id": rec.actor_id,
                "emotion_label": rec.emotion_label,
                "source_file_hash": rec.file_hash,
                "processing_status": "ok",
                "schema_version": "1.0",
                "config_fingerprint": "deadbeef12345678",
                "mfcc_shape": [4, 10],
            }

    payload = {
        "schema_version": "1.0",
        "config_fingerprint": "deadbeef12345678",
        "config": {"mfcc": {"n_mfcc": 4, "include_delta": True, "include_min_max": False}},
        "records": meta_records,
    }
    (processed_dir / "feature_metadata.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    return manifest_path, processed_dir


def test_split_reproducibility_and_no_actor_overlap() -> None:
    records = _synthetic_records(n_actors=12)
    rows_a, summary_a = create_speaker_independent_split(
        records, n_train_actors=8, n_val_actors=2, n_test_actors=2, seed=42, max_candidates=200
    )
    rows_b, summary_b = create_speaker_independent_split(
        records, n_train_actors=8, n_val_actors=2, n_test_actors=2, seed=42, max_candidates=200
    )

    assert rows_a == rows_b
    assert summary_a["split_id"] == summary_b["split_id"]
    assert summary_a["actor_ids_by_partition"] == summary_b["actor_ids_by_partition"]
    assert summary_a["actor_overlap_count"] == 0

    train_a = set(summary_a["actor_ids_by_partition"]["train"])
    val_a = set(summary_a["actor_ids_by_partition"]["val"])
    test_a = set(summary_a["actor_ids_by_partition"]["test"])
    assert train_a.isdisjoint(val_a)
    assert train_a.isdisjoint(test_a)
    assert val_a.isdisjoint(test_a)
    assert summary_a["missing_classes_by_partition"] == {"train": [], "val": [], "test": []}


def test_verify_split_integrity_detects_actor_leakage(tmp_path: Path) -> None:
    rows = [
        {"filename": "a.wav", "actor_id": "01", "emotion_label": "neutral", "partition": "train"},
        {"filename": "b.wav", "actor_id": "01", "emotion_label": "calm", "partition": "val"},
        {"filename": "c.wav", "actor_id": "02", "emotion_label": "happy", "partition": "test"},
    ]
    with pytest.raises(DataValidationError, match="Speaker leakage"):
        verify_split_integrity(rows, emotion_labels=EMOTION_LABELS)

    valid_rows, _ = create_speaker_independent_split(
        _synthetic_records(6), n_train_actors=4, n_val_actors=1, n_test_actors=1, seed=1
    )
    csv_path = tmp_path / "split.csv"
    save_split_manifest(csv_path, valid_rows)
    loaded = load_split_manifest(csv_path)
    assert tuple(loaded[0].keys()) == SPLIT_COLUMNS
    assert loaded == valid_rows


def test_dataset_validation_mapping_and_metadata_exclusion(tmp_path: Path) -> None:
    manifest_path, processed_dir = _write_synthetic_dataset_dir(tmp_path, n_actors=12, dim=16)
    dataset = validate_and_load_classical_dataset(manifest_path, processed_dir)

    assert dataset.X.shape == (96, 16)
    assert dataset.y.shape == (96,)
    assert dataset.emotion_labels == EMOTION_LABELS
    assert_no_metadata_features(dataset.feature_names)

    for code, label in RAVDESS_EMOTION_MAP.items():
        idx = int(code) - 1
        assert dataset.emotion_labels[idx] == label

    for bad_name in ("actor_id", "filename", "file_hash", "relative_path", "emotion_label"):
        with pytest.raises(DataValidationError, match="metadata"):
            assert_no_metadata_features(("mfcc_00_mean", bad_name))


def test_malformed_feature_files_are_rejected(tmp_path: Path) -> None:
    nan_dir = tmp_path / "nan"
    m_nan, p_nan = _write_synthetic_dataset_dir(nan_dir, n_actors=6, dim=16, nan_first=True)
    with pytest.raises(DataValidationError, match="NaN or infinite"):
        validate_and_load_classical_dataset(m_nan, p_nan)

    bad_dir = tmp_path / "corrupt"
    m_bad, p_bad = _write_synthetic_dataset_dir(bad_dir, n_actors=6, dim=16, corrupt_first=True)
    with pytest.raises(DataValidationError, match="Corrupted"):
        validate_and_load_classical_dataset(m_bad, p_bad)

    dim_dir = tmp_path / "dim"
    m_dim, p_dim = _write_synthetic_dataset_dir(dim_dir, n_actors=6, dim=16, wrong_dim_first=True)
    with pytest.raises(DataValidationError, match="inconsistent mfcc_summary dim"):
        validate_and_load_classical_dataset(m_dim, p_dim)


def test_leakage_safe_pipeline_and_train_val_separation(tmp_path: Path) -> None:
    manifest_path, processed_dir = _write_synthetic_dataset_dir(tmp_path, n_actors=12, dim=16)
    dataset = validate_and_load_classical_dataset(manifest_path, processed_dir)
    split_rows, split_summary = create_speaker_independent_split(
        dataset.records, n_train_actors=8, n_val_actors=2, n_test_actors=2, seed=42
    )
    indices = align_dataset_to_split(dataset, split_rows)

    X_train, y_train = dataset.X[indices["train"]], dataset.y[indices["train"]]
    X_val, y_val = dataset.X[indices["val"]], dataset.y[indices["val"]]

    svm_spec = CandidateSpec(
        name="svm_test",
        family="svm",
        params={"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": "balanced"},
        uses_scaler=True,
        supports_proba=True,
    )
    pipe, y_pred, y_proba, _, _ = fit_and_predict_validation(
        svm_spec, X_train, y_train, X_val, seed=42, num_classes=len(EMOTION_LABELS)
    )
    scaler = pipe.named_steps["scaler"]
    assert np.allclose(scaler.mean_, X_train.mean(axis=0), atol=1e-5)
    assert not np.allclose(scaler.mean_, dataset.X.mean(axis=0), atol=1e-4)
    assert y_pred.shape == (X_val.shape[0],)
    assert y_proba is not None
    assert y_proba.shape == (X_val.shape[0], len(EMOTION_LABELS))
    assert np.allclose(y_proba.sum(axis=1), 1.0, atol=1e-5)

    # Confirm test partition actor IDs never appear in train or val
    test_actors = set(split_summary["actor_ids_by_partition"]["test"])
    assert test_actors.isdisjoint(set(dataset.actor_ids[indices["train"]]))
    assert test_actors.isdisjoint(set(dataset.actor_ids[indices["val"]]))

    # Confirm RF pipeline excludes scaling
    rf_spec = CandidateSpec(
        name="rf_test",
        family="random_forest",
        params={
            "n_estimators": 20,
            "max_depth": 5,
            "min_samples_split": 2,
            "min_samples_leaf": 1,
            "class_weight": "balanced",
        },
        uses_scaler=False,
        supports_proba=True,
    )
    rf_pipe = build_pipeline(rf_spec, seed=42)
    assert "scaler" not in rf_pipe.named_steps
    assert y_val.shape == y_pred.shape


def test_metrics_error_analysis_and_model_selection() -> None:
    y_true = np.array([0, 1, 2, 3, 4, 5, 6, 7], dtype=np.int64)
    y_pred = np.array([0, 1, 2, 3, 4, 5, 6, 6], dtype=np.int64)
    y_proba = np.full((8, 8), 0.02 / 7.0, dtype=np.float64)
    for i in range(8):
        y_proba[i, i] = 0.98

    metrics = evaluate_predictions(y_true, y_pred, EMOTION_LABELS, y_proba=y_proba)
    assert metrics["accuracy"] == pytest.approx(0.875)
    assert metrics["balanced_accuracy"] == pytest.approx(0.875)
    assert metrics["roc_auc_status"] == "computed_ovr"
    assert metrics["roc_auc_ovr_macro"] == pytest.approx(1.0)
    assert len(metrics["confusion_matrix"]) == 8
    assert metrics["confusion_matrix"][7][6] == 1

    # Missing class disables ROC-AUC safely
    partial = evaluate_predictions(
        np.array([0, 1, 0, 1]),
        np.array([0, 1, 0, 1]),
        EMOTION_LABELS,
        y_proba=np.full((4, 8), 1.0 / 8.0),
    )
    assert partial["roc_auc_ovr_macro"] is None
    assert "missing classes" in partial["roc_auc_status"]

    errors = analyze_errors(
        y_true, y_pred, EMOTION_LABELS, actor_ids=np.array(["01"] * 4 + ["02"] * 4)
    )
    assert errors["total_errors"] == 1
    assert errors["top_confused_pairs"][0]["true_emotion"] == "surprised"
    assert errors["top_confused_pairs"][0]["predicted_emotion"] == "disgust"

    best = select_best_candidate(
        [
            {
                "name": "low",
                "family": "dummy",
                "fit_seconds": 0.01,
                "validation_metrics": {"macro_f1": 0.12, "balanced_accuracy": 0.125},
            },
            {
                "name": "high",
                "family": "svm",
                "fit_seconds": 0.5,
                "validation_metrics": {"macro_f1": 0.55, "balanced_accuracy": 0.54},
            },
        ]
    )
    assert best["name"] == "high"


def test_artifact_serialization_and_inference_wrapper(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    X_train = rng.normal(size=(40, 16)).astype(np.float32)
    y_train = np.arange(40, dtype=np.int64) % len(EMOTION_LABELS)
    spec = CandidateSpec(
        name="svm_rt",
        family="svm",
        params={"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": None},
        uses_scaler=True,
        supports_proba=True,
    )
    pipe = build_pipeline(spec, seed=42)
    pipe.fit(X_train, y_train)

    model_path = tmp_path / "model.joblib"
    meta_path = tmp_path / "metadata.json"
    metadata = {
        "model_type": "svm",
        "model_name": "svm_rt",
        "feature_dimension": 16,
        "emotion_labels": list(EMOTION_LABELS),
        "emotion_mapping": dict(RAVDESS_EMOTION_MAP),
        "split_id": "abc123def456",
        "training_seed": 42,
        "train_actor_ids": ["01", "02"],
        "val_actor_ids": ["03"],
        "selected_hyperparameters": spec.params,
        "library_versions": {"scikit_learn": "test"},
    }
    save_baseline_artifact(pipe, metadata, model_path, meta_path)
    loaded_pipe, loaded_meta = load_baseline_artifact(model_path, meta_path)
    assert np.array_equal(pipe.predict(X_train[:5]), loaded_pipe.predict(X_train[:5]))
    assert loaded_meta["split_id"] == "abc123def456"

    predictor = ClassicalEmotionPredictor(model_path, meta_path)
    pred = predictor.predict_summary(X_train[0])
    assert pred.emotion_label in EMOTION_LABELS
    assert pred.emotion_code in RAVDESS_EMOTION_MAP
    assert pred.probabilities is not None
    assert len(pred.probabilities) == len(EMOTION_LABELS)
    assert sum(pred.probabilities.values()) == pytest.approx(1.0, abs=1e-4)

    with pytest.raises(ModelingError, match="dimension mismatch"):
        predictor.predict_summary(np.zeros(8, dtype=np.float32))
    with pytest.raises(ModelingError, match="NaN or infinite"):
        bad = X_train[0].copy()
        bad[0] = np.inf
        predictor.predict_summary(bad)
