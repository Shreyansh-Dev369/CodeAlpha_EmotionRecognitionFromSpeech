"""Run speaker-independent classical ML baseline experiments on cached MFCC summaries."""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import scipy
import sklearn

from speechsense.config import EMOTION_LABELS, RAVDESS_EMOTION_MAP, get_settings
from speechsense.data.splits import (
    align_dataset_to_split,
    create_speaker_independent_split,
    load_split_manifest,
    save_split_manifest,
    save_split_summary,
    validate_and_load_classical_dataset,
    verify_split_integrity,
)
from speechsense.evaluation.metrics import analyze_errors, evaluate_predictions
from speechsense.evaluation.plots import generate_baseline_plots
from speechsense.inference.classical import ClassicalEmotionPredictor
from speechsense.models.classical import (
    build_default_candidate_specs,
    fit_and_predict_validation,
    save_baseline_artifact,
    select_best_candidate,
)
from speechsense.utils import configure_logging, set_global_seed


def _get_git_commit(project_root: Path) -> str | None:
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(project_root),
            capture_output=True,
            text=True,
            check=True,
        )
        return proc.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _get_library_versions() -> dict[str, str]:
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "scikit_learn": sklearn.__version__,
        "joblib": joblib.__version__,
        "matplotlib": matplotlib.__version__,
    }


def _load_or_create_split(
    split_csv_path: Path,
    split_summary_path: Path,
    dataset_records: tuple[Any, ...],
    seed: int,
    n_train_actors: int,
    n_val_actors: int,
    n_test_actors: int,
    logger: Any,
) -> tuple[list[dict[str, str]], dict[str, Any]]:
    if split_csv_path.is_file():
        logger.info("Reusing existing speaker-independent split: %s", split_csv_path)
        split_rows = load_split_manifest(split_csv_path)
        saved_seed = seed
        saved_strategy = "loaded_split_manifest"
        saved_criterion = "label_and_group_distribution_only"
        if split_summary_path.is_file():
            existing = json.loads(split_summary_path.read_text(encoding="utf-8"))
            saved_seed = int(existing.get("seed", seed))
            saved_strategy = str(existing.get("strategy", saved_strategy))
            saved_criterion = str(existing.get("selection_criterion", saved_criterion))
        summary = verify_split_integrity(
            split_rows,
            emotion_labels=EMOTION_LABELS,
            seed=saved_seed,
            strategy=saved_strategy,
            selection_criterion=saved_criterion,
        )
        if not split_summary_path.is_file():
            save_split_summary(split_summary_path, summary)
        return split_rows, summary

    logger.info(
        "Creating deterministic speaker-independent split (%d/%d/%d actors, seed=%d)",
        n_train_actors,
        n_val_actors,
        n_test_actors,
        seed,
    )
    split_rows, summary = create_speaker_independent_split(
        dataset_records,
        emotion_labels=EMOTION_LABELS,
        n_train_actors=n_train_actors,
        n_val_actors=n_val_actors,
        n_test_actors=n_test_actors,
        seed=seed,
    )
    save_split_manifest(split_csv_path, split_rows)
    save_split_summary(split_summary_path, summary)
    return split_rows, summary


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate features, create/reuse actor-grouped split, and run baselines."
    )
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--n-train-actors", type=int, default=16)
    parser.add_argument("--n-val-actors", type=int, default=4)
    parser.add_argument("--n-test-actors", type=int, default=4)
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run model fitting even if valid cached experiment outputs exist.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    seed = settings.random_seed if args.seed is None else args.seed
    logger = configure_logging(settings.log_level)
    set_global_seed(seed)

    manifest_path = settings.metadata_dir / "ravdess_speech_manifest.csv"
    split_csv_path = settings.metadata_dir / "speaker_independent_split.csv"
    split_summary_path = settings.metadata_dir / "speaker_independent_split_summary.json"
    tracked_summary_path = settings.metadata_dir / "baseline_experiment_summary.json"

    output_dir = settings.artifacts_dir / "baselines"
    plots_dir = output_dir / "plots"
    results_json_path = output_dir / "experiment_results.json"
    error_json_path = output_dir / "error_analysis.json"
    model_path = output_dir / "selected_baseline_model.joblib"
    metadata_path = output_dir / "selected_baseline_metadata.json"

    logger.info("Validating canonical manifest and cached MFCC summary features...")
    dataset = validate_and_load_classical_dataset(
        manifest_path=manifest_path,
        processed_dir=settings.processed_data_dir,
        emotion_labels=EMOTION_LABELS,
        check_temporal_mfcc_exists=True,
    )
    logger.info(
        "Validated %d samples | dim=%d | actors=%d | fingerprint=%s | temporal_mfcc=%d",
        dataset.validation_summary["valid_feature_records"],
        dataset.validation_summary["feature_dimension"],
        dataset.validation_summary["actor_count"],
        dataset.config_fingerprint,
        dataset.validation_summary["temporal_mfcc_files_verified"],
    )

    split_rows, split_summary = _load_or_create_split(
        split_csv_path=split_csv_path,
        split_summary_path=split_summary_path,
        dataset_records=dataset.records,
        seed=seed,
        n_train_actors=args.n_train_actors,
        n_val_actors=args.n_val_actors,
        n_test_actors=args.n_test_actors,
        logger=logger,
    )
    indices = align_dataset_to_split(dataset, split_rows)

    # Check cache before retraining
    if (
        not args.force
        and results_json_path.is_file()
        and model_path.is_file()
        and metadata_path.is_file()
        and error_json_path.is_file()
    ):
        cached = json.loads(results_json_path.read_text(encoding="utf-8"))
        if (
            cached.get("split_id") == split_summary["split_id"]
            and cached.get("feature_config_fingerprint") == dataset.config_fingerprint
            and cached.get("seed") == seed
        ):
            logger.info(
                "Cached baseline outputs match split_id=%s and fingerprint=%s; skipping retrain.",
                split_summary["split_id"],
                dataset.config_fingerprint,
            )
            return 0

    # Strict speaker-independent isolation: test partition indices are NOT sliced or passed
    # to any scaler, model, hyperparameter search, or metric computation in this phase.
    train_idx = indices["train"]
    val_idx = indices["val"]
    test_count_reserved = int(indices["test"].shape[0])

    X_train, y_train = dataset.X[train_idx], dataset.y[train_idx]
    X_val, y_val = dataset.X[val_idx], dataset.y[val_idx]
    val_actor_ids = dataset.actor_ids[val_idx]

    logger.info(
        "Split ready (split_id=%s) | train=%d (%d actors) | val=%d (%d actors) | "
        "test=%d (%d actors, UNTOUCHED)",
        split_summary["split_id"],
        X_train.shape[0],
        split_summary["actor_counts"]["train"],
        X_val.shape[0],
        split_summary["actor_counts"]["val"],
        test_count_reserved,
        split_summary["actor_counts"]["test"],
    )

    specs = build_default_candidate_specs()
    experiment_results: list[dict[str, Any]] = []
    fitted_pipelines: dict[str, Any] = {}
    val_predictions: dict[str, np.ndarray] = {}

    for spec in specs:
        pipeline, y_pred, y_proba, fit_s, infer_s = fit_and_predict_validation(
            spec=spec,
            X_train=X_train,
            y_train=y_train,
            X_val=X_val,
            seed=seed,
            num_classes=len(EMOTION_LABELS),
        )
        metrics = evaluate_predictions(
            y_true=y_val,
            y_pred=y_pred,
            emotion_labels=EMOTION_LABELS,
            y_proba=y_proba,
        )
        entry = {
            "name": spec.name,
            "family": spec.family,
            "uses_scaler": spec.uses_scaler,
            "supports_proba": spec.supports_proba,
            "params": spec.params,
            "fit_seconds": round(fit_s, 4),
            "infer_seconds": round(infer_s, 4),
            "validation_metrics": metrics,
        }
        experiment_results.append(entry)
        fitted_pipelines[spec.name] = pipeline
        val_predictions[spec.name] = y_pred
        logger.info(
            "%-26s | val_macro_f1=%.4f | bal_acc=%.4f | acc=%.4f | roc_auc=%s | fit=%.3fs",
            spec.name,
            metrics["macro_f1"],
            metrics["balanced_accuracy"],
            metrics["accuracy"],
            (
                f"{metrics['roc_auc_ovr_macro']:.4f}"
                if metrics["roc_auc_ovr_macro"] is not None
                else "N/A"
            ),
            fit_s,
        )

    selected = select_best_candidate(experiment_results)
    selected_name = selected["name"]
    selected_pipeline = fitted_pipelines[selected_name]

    family_best: dict[str, dict[str, Any]] = {}
    for family in ("dummy", "svm", "random_forest"):
        subset = [r for r in experiment_results if r["family"] == family]
        if subset:
            family_best[family] = select_best_candidate(subset)

    logger.info(
        "Selected classical baseline: %s (val Macro F1=%.4f, Balanced Acc=%.4f)",
        selected_name,
        selected["validation_metrics"]["macro_f1"],
        selected["validation_metrics"]["balanced_accuracy"],
    )

    # Focused error analysis across selected model and best model of each non-dummy family
    error_analysis = {
        "split_id": split_summary["split_id"],
        "evaluation_partition": "val",
        "test_evaluated": False,
        "selected_model": selected_name,
        "selected_analysis": analyze_errors(
            y_true=y_val,
            y_pred=val_predictions[selected_name],
            emotion_labels=EMOTION_LABELS,
            actor_ids=val_actor_ids,
            top_n_pairs=12,
        ),
        "family_best_comparisons": {
            fam: analyze_errors(
                y_true=y_val,
                y_pred=val_predictions[res["name"]],
                emotion_labels=EMOTION_LABELS,
                actor_ids=val_actor_ids,
                top_n_pairs=8,
            )
            for fam, res in family_best.items()
            if fam != "dummy"
        },
    }

    lib_versions = _get_library_versions()
    git_commit = _get_git_commit(settings.project_root)
    timestamp_utc = datetime.now(UTC).isoformat()

    model_metadata = {
        "model_type": selected["family"],
        "model_name": selected_name,
        "feature_representation": "mfcc_summary_masked_mean_std_delta_mean_delta_std",
        "feature_config": dataset.feature_config,
        "feature_config_fingerprint": dataset.config_fingerprint,
        "feature_schema_version": dataset.schema_version,
        "feature_dimension": int(dataset.X.shape[1]),
        "feature_names": list(dataset.feature_names),
        "emotion_mapping": dict(RAVDESS_EMOTION_MAP),
        "emotion_labels": list(EMOTION_LABELS),
        "training_seed": seed,
        "train_actor_ids": split_summary["actor_ids_by_partition"]["train"],
        "val_actor_ids": split_summary["actor_ids_by_partition"]["val"],
        "test_actor_ids_reserved": split_summary["actor_ids_by_partition"]["test"],
        "test_sample_count_reserved": test_count_reserved,
        "split_id": split_summary["split_id"],
        "split_manifest_path": "data/metadata/speaker_independent_split.csv",
        "uses_scaler_inside_pipeline": selected["uses_scaler"],
        "selected_hyperparameters": selected["params"],
        "selection_metric": "macro_f1",
        "validation_metrics": selected["validation_metrics"],
        "test_evaluated": False,
        "library_versions": lib_versions,
        "git_commit": git_commit,
        "timestamp_utc": timestamp_utc,
        "artifact_security_note": (
            "Serialized with joblib (pickle-based). Load only artifacts produced by trusted runs."
        ),
    }
    save_baseline_artifact(selected_pipeline, model_metadata, model_path, metadata_path)

    # Smoke-verify round-trip loading through the inference interface on the first val sample
    predictor = ClassicalEmotionPredictor(model_path, metadata_path)
    sample_pred = predictor.predict_summary(X_val[0])
    expected_val_pred = int(val_predictions[selected_name][0])
    if sample_pred.emotion_label != EMOTION_LABELS[expected_val_pred]:
        raise RuntimeError(
            f"Saved artifact round-trip mismatch: {sample_pred.emotion_label!r} != "
            f"{EMOTION_LABELS[expected_val_pred]!r}"
        )

    plot_paths = generate_baseline_plots(
        split_summary=split_summary,
        all_results=experiment_results,
        family_best_results=family_best,
        selected_result=selected,
        emotion_labels=EMOTION_LABELS,
        output_dir=plots_dir,
    )

    full_results = {
        "phase": "04_classical_ml_baselines",
        "split_id": split_summary["split_id"],
        "seed": seed,
        "test_evaluated": False,
        "feature_config_fingerprint": dataset.config_fingerprint,
        "data_validation": dataset.validation_summary,
        "split_summary": split_summary,
        "selection_criterion": "validation macro_f1 (tie-break: balanced_accuracy, non-dummy, fit)",
        "selected_model": selected_name,
        "family_best_summary": {fam: res["name"] for fam, res in family_best.items()},
        "experiments": experiment_results,
        "artifact_paths": {
            "model": "artifacts/baselines/selected_baseline_model.joblib",
            "metadata": "artifacts/baselines/selected_baseline_metadata.json",
            "experiment_results": "artifacts/baselines/experiment_results.json",
            "error_analysis": "artifacts/baselines/error_analysis.json",
            "plots": [str(p.relative_to(settings.project_root).as_posix()) for p in plot_paths],
        },
        "inference_smoke_check": {
            "status": "passed",
            "predicted_label": sample_pred.emotion_label,
            "predicted_code": sample_pred.emotion_code,
            "confidence": sample_pred.confidence,
        },
        "library_versions": lib_versions,
        "git_commit": git_commit,
        "timestamp_utc": timestamp_utc,
    }
    _write_json_atomic(results_json_path, full_results)
    _write_json_atomic(error_json_path, error_analysis)

    tracked_summary = {
        "phase": full_results["phase"],
        "split_id": full_results["split_id"],
        "seed": seed,
        "test_evaluated": False,
        "feature_config_fingerprint": dataset.config_fingerprint,
        "feature_dimension": int(dataset.X.shape[1]),
        "data_validation": dataset.validation_summary,
        "selected_model": selected_name,
        "selected_family": selected["family"],
        "selected_hyperparameters": selected["params"],
        "family_best": {
            fam: {
                "name": res["name"],
                "params": res["params"],
                "fit_seconds": res["fit_seconds"],
                "infer_seconds": res["infer_seconds"],
                "validation_metrics": {
                    k: v for k, v in res["validation_metrics"].items() if k != "confusion_matrix"
                },
            }
            for fam, res in family_best.items()
        },
        "all_candidates_overview": [
            {
                "name": r["name"],
                "family": r["family"],
                "uses_scaler": r["uses_scaler"],
                "params": r["params"],
                "fit_seconds": r["fit_seconds"],
                "infer_seconds": r["infer_seconds"],
                "accuracy": r["validation_metrics"]["accuracy"],
                "balanced_accuracy": r["validation_metrics"]["balanced_accuracy"],
                "macro_precision": r["validation_metrics"]["macro_precision"],
                "macro_recall": r["validation_metrics"]["macro_recall"],
                "macro_f1": r["validation_metrics"]["macro_f1"],
                "weighted_f1": r["validation_metrics"]["weighted_f1"],
                "roc_auc_ovr_macro": r["validation_metrics"]["roc_auc_ovr_macro"],
                "roc_auc_status": r["validation_metrics"]["roc_auc_status"],
            }
            for r in experiment_results
        ],
        "selected_validation_metrics": selected["validation_metrics"],
        "error_analysis_summary": error_analysis["selected_analysis"],
        "library_versions": lib_versions,
        "git_commit": git_commit,
        "timestamp_utc": timestamp_utc,
    }
    _write_json_atomic(tracked_summary_path, tracked_summary)

    logger.info("Saved model artifact to %s", model_path)
    logger.info("Saved tracked summary to %s", tracked_summary_path)
    logger.info("Generated %d plots in %s", len(plot_paths), plots_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
