"""Classical ML baseline pipelines, controlled experiments, and artifact persistence."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from speechsense.exceptions import ModelingError


@dataclass(frozen=True)
class CandidateSpec:
    """Immutable specification for one classical baseline candidate."""

    name: str
    family: str
    params: dict[str, Any]
    uses_scaler: bool
    supports_proba: bool


def build_default_candidate_specs() -> tuple[CandidateSpec, ...]:
    """Return the controlled, compact classical baseline experiment suite (14 configs)."""
    return (
        # Model A — Dummy baselines
        CandidateSpec(
            name="dummy_most_frequent",
            family="dummy",
            params={"strategy": "most_frequent"},
            uses_scaler=False,
            supports_proba=True,
        ),
        CandidateSpec(
            name="dummy_stratified",
            family="dummy",
            params={"strategy": "stratified"},
            uses_scaler=False,
            supports_proba=True,
        ),
        # Model B — RBF SVM with StandardScaler fitted inside Pipeline
        CandidateSpec(
            name="svm_rbf_c1_scale",
            family="svm",
            params={"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": None},
            uses_scaler=True,
            supports_proba=True,
        ),
        CandidateSpec(
            name="svm_rbf_c1_scale_bal",
            family="svm",
            params={"kernel": "rbf", "C": 1.0, "gamma": "scale", "class_weight": "balanced"},
            uses_scaler=True,
            supports_proba=True,
        ),
        CandidateSpec(
            name="svm_rbf_c5_scale_bal",
            family="svm",
            params={"kernel": "rbf", "C": 5.0, "gamma": "scale", "class_weight": "balanced"},
            uses_scaler=True,
            supports_proba=True,
        ),
        CandidateSpec(
            name="svm_rbf_c10_scale",
            family="svm",
            params={"kernel": "rbf", "C": 10.0, "gamma": "scale", "class_weight": None},
            uses_scaler=True,
            supports_proba=True,
        ),
        CandidateSpec(
            name="svm_rbf_c10_scale_bal",
            family="svm",
            params={"kernel": "rbf", "C": 10.0, "gamma": "scale", "class_weight": "balanced"},
            uses_scaler=True,
            supports_proba=True,
        ),
        CandidateSpec(
            name="svm_rbf_c10_g0005_bal",
            family="svm",
            params={"kernel": "rbf", "C": 10.0, "gamma": 0.005, "class_weight": "balanced"},
            uses_scaler=True,
            supports_proba=True,
        ),
        # Model C — Random Forest on original MFCC summary features (no scaling)
        CandidateSpec(
            name="rf_200_dnone_s2_l1",
            family="random_forest",
            params={
                "n_estimators": 200,
                "max_depth": None,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "class_weight": None,
            },
            uses_scaler=False,
            supports_proba=True,
        ),
        CandidateSpec(
            name="rf_200_dnone_s2_l1_bal",
            family="random_forest",
            params={
                "n_estimators": 200,
                "max_depth": None,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "class_weight": "balanced",
            },
            uses_scaler=False,
            supports_proba=True,
        ),
        CandidateSpec(
            name="rf_300_d12_s4_l2_bal",
            family="random_forest",
            params={
                "n_estimators": 300,
                "max_depth": 12,
                "min_samples_split": 4,
                "min_samples_leaf": 2,
                "class_weight": "balanced",
            },
            uses_scaler=False,
            supports_proba=True,
        ),
        CandidateSpec(
            name="rf_300_d16_s4_l2",
            family="random_forest",
            params={
                "n_estimators": 300,
                "max_depth": 16,
                "min_samples_split": 4,
                "min_samples_leaf": 2,
                "class_weight": None,
            },
            uses_scaler=False,
            supports_proba=True,
        ),
        CandidateSpec(
            name="rf_300_d16_s4_l2_bal",
            family="random_forest",
            params={
                "n_estimators": 300,
                "max_depth": 16,
                "min_samples_split": 4,
                "min_samples_leaf": 2,
                "class_weight": "balanced",
            },
            uses_scaler=False,
            supports_proba=True,
        ),
        CandidateSpec(
            name="rf_500_d20_s2_l1_balsub",
            family="random_forest",
            params={
                "n_estimators": 500,
                "max_depth": 20,
                "min_samples_split": 2,
                "min_samples_leaf": 1,
                "class_weight": "balanced_subsample",
            },
            uses_scaler=False,
            supports_proba=True,
        ),
    )


def build_pipeline(spec: CandidateSpec, seed: int) -> Pipeline:
    """Construct a leakage-safe Scikit-learn Pipeline for a candidate spec."""
    if spec.family == "dummy":
        clf = DummyClassifier(strategy=spec.params["strategy"], random_state=seed)
        return Pipeline([("classifier", clf)])

    if spec.family == "svm":
        # Note: probability=True enables Platt-scaled pairwise probabilities for ROC-AUC;
        # it adds an internal 5-fold CV pass at fit time while predict() still uses SVC voting.
        clf = SVC(
            kernel=spec.params["kernel"],
            C=spec.params["C"],
            gamma=spec.params["gamma"],
            class_weight=spec.params["class_weight"],
            probability=spec.supports_proba,
            random_state=seed,
        )
        return Pipeline([("scaler", StandardScaler()), ("classifier", clf)])

    if spec.family == "random_forest":
        clf = RandomForestClassifier(
            n_estimators=spec.params["n_estimators"],
            max_depth=spec.params["max_depth"],
            min_samples_split=spec.params["min_samples_split"],
            min_samples_leaf=spec.params["min_samples_leaf"],
            class_weight=spec.params["class_weight"],
            random_state=seed,
            n_jobs=1,
        )
        return Pipeline([("classifier", clf)])

    raise ModelingError(f"Unsupported model family: {spec.family!r}")


def fit_and_predict_validation(
    spec: CandidateSpec,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    seed: int,
    num_classes: int,
) -> tuple[Pipeline, np.ndarray, np.ndarray | None, float, float]:
    """Fit strictly on training data and predict only on validation data."""
    if X_train.ndim != 2 or X_val.ndim != 2 or X_train.shape[1] != X_val.shape[1]:
        raise ModelingError(
            f"Incompatible train/val feature shapes: {X_train.shape} vs {X_val.shape}"
        )
    if not np.all(np.isfinite(X_train)) or not np.all(np.isfinite(X_val)):
        raise ModelingError("Non-finite values detected in training or validation features.")

    pipeline = build_pipeline(spec, seed=seed)
    t0 = time.perf_counter()
    pipeline.fit(X_train, y_train)
    fit_seconds = time.perf_counter() - t0

    t1 = time.perf_counter()
    y_pred = pipeline.predict(X_val)
    y_proba: np.ndarray | None = None
    if spec.supports_proba and hasattr(pipeline, "predict_proba"):
        raw_proba = np.asarray(pipeline.predict_proba(X_val), dtype=np.float64)
        clf_classes = np.asarray(pipeline.named_steps["classifier"].classes_, dtype=np.int64)
        if raw_proba.shape[1] == num_classes and np.array_equal(
            clf_classes, np.arange(num_classes)
        ):
            y_proba = raw_proba
        else:
            aligned = np.zeros((raw_proba.shape[0], num_classes), dtype=np.float64)
            for col_idx, cls_id in enumerate(clf_classes):
                if 0 <= cls_id < num_classes:
                    aligned[:, cls_id] = raw_proba[:, col_idx]
            y_proba = aligned
    infer_seconds = time.perf_counter() - t1

    return pipeline, y_pred, y_proba, fit_seconds, infer_seconds


def select_best_candidate(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Select the best baseline strictly using validation Macro F1 and documented tie-breakers."""
    if not results:
        raise ModelingError("No candidate experiment results provided for selection.")

    def _rank_key(entry: dict[str, Any]) -> tuple[float, float, float, float]:
        val_metrics = entry["validation_metrics"]
        is_non_dummy = 1.0 if entry["family"] != "dummy" else 0.0
        return (
            round(float(val_metrics["macro_f1"]), 8),
            round(float(val_metrics["balanced_accuracy"]), 8),
            is_non_dummy,
            -float(entry["fit_seconds"]),
        )

    return max(results, key=_rank_key)


def save_baseline_artifact(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    model_path: Path,
    metadata_path: Path,
) -> None:
    """Persist fitted Scikit-learn pipeline (Joblib) and companion metadata JSON.

    Security note: Joblib uses Python pickle internally. Only load artifacts
    generated by trusted local workflows.
    """
    model_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.parent.mkdir(parents=True, exist_ok=True)

    tmp_model = model_path.with_name(f".{model_path.name}.tmp")
    tmp_meta = metadata_path.with_name(f".{metadata_path.name}.tmp")
    try:
        joblib.dump(pipeline, tmp_model)
        tmp_model.replace(model_path)
        tmp_meta.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
        tmp_meta.replace(metadata_path)
    except Exception:
        if tmp_model.exists():
            tmp_model.unlink()
        if tmp_meta.exists():
            tmp_meta.unlink()
        raise


def load_baseline_artifact(
    model_path: Path,
    metadata_path: Path,
) -> tuple[Pipeline, dict[str, Any]]:
    """Load a trusted Joblib baseline pipeline and validate its companion metadata."""
    if not model_path.is_file():
        raise ModelingError(f"Model artifact not found: {model_path}")
    if not metadata_path.is_file():
        raise ModelingError(f"Model metadata not found: {metadata_path}")

    try:
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ModelingError(f"Corrupted model metadata JSON: {metadata_path}") from exc

    required_keys = (
        "model_type",
        "feature_dimension",
        "emotion_labels",
        "emotion_mapping",
        "split_id",
        "training_seed",
        "train_actor_ids",
        "val_actor_ids",
        "selected_hyperparameters",
        "library_versions",
    )
    missing = [key for key in required_keys if key not in metadata]
    if missing:
        raise ModelingError(f"Model metadata missing required keys: {missing}")

    try:
        model = joblib.load(model_path)
    except Exception as exc:
        raise ModelingError(f"Failed to load model artifact from {model_path}: {exc}") from exc

    if not isinstance(model, Pipeline):
        raise ModelingError(f"Expected sklearn Pipeline artifact, got {type(model).__name__}.")
    return model, metadata
