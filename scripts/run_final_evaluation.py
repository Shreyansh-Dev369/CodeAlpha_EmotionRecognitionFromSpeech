"""Lock validation-selected model, run single-pass held-out test evaluation, and package."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
import librosa
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import scipy
import sklearn

from speechsense.config import EMOTION_LABELS, RAVDESS_EMOTION_MAP, get_settings
from speechsense.data.splits import load_split_manifest, verify_split_integrity
from speechsense.evaluation.metrics import analyze_errors, evaluate_predictions
from speechsense.evaluation.plots import (
    LIGHT_ACCENT,
    LIGHT_BG,
    LIGHT_INK,
    LIGHT_SECONDARY,
    _apply_style,
)
from speechsense.exceptions import AudioProcessingError
from speechsense.inference.pipeline import (
    CONFIDENCE_NOTE,
    RESPONSIBLE_USE_DISCLAIMER,
    SpeechSensePredictor,
)
from speechsense.utils import configure_logging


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


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _compute_calibration_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute ECE, multiclass Brier score, and confidence summary strictly as diagnostics."""
    confidences = np.max(y_proba, axis=1)
    correct = (y_pred == y_true).astype(np.float64)
    n_samples = y_true.shape[0]

    one_hot = np.zeros_like(y_proba, dtype=np.float64)
    one_hot[np.arange(n_samples), y_true] = 1.0
    brier = float(np.mean(np.sum(np.square(y_proba - one_hot), axis=1)))

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_detail: list[dict[str, Any]] = []
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (
            (confidences >= lo) & (confidences <= hi)
            if idx == 0
            else (confidences > lo) & (confidences <= hi)
        )
        count = int(np.sum(mask))
        if count == 0:
            bins_detail.append(
                {
                    "bin_range": [round(lo, 2), round(hi, 2)],
                    "count": 0,
                    "mean_confidence": None,
                    "empirical_accuracy": None,
                }
            )
            continue
        mean_conf = float(np.mean(confidences[mask]))
        emp_acc = float(np.mean(correct[mask]))
        ece += (count / float(n_samples)) * abs(emp_acc - mean_conf)
        bins_detail.append(
            {
                "bin_range": [round(lo, 2), round(hi, 2)],
                "count": count,
                "mean_confidence": round(mean_conf, 4),
                "empirical_accuracy": round(emp_acc, 4),
            }
        )

    correct_mask = correct == 1.0
    incorrect_mask = ~correct_mask
    return {
        "n_bins": n_bins,
        "expected_calibration_error": round(ece, 6),
        "multiclass_brier_score": round(brier, 6),
        "mean_confidence_all": round(float(np.mean(confidences)), 4),
        "mean_confidence_correct": (
            round(float(np.mean(confidences[correct_mask])), 4) if np.any(correct_mask) else None
        ),
        "mean_confidence_incorrect": (
            round(float(np.mean(confidences[incorrect_mask])), 4)
            if np.any(incorrect_mask)
            else None
        ),
        "bins": bins_detail,
    }


def _plot_final_val_comparison(
    comparison_rows: list[dict[str, Any]],
    selected_name: str,
    test_macro_f1: float,
    test_bal_acc: float,
    output_path: Path,
) -> Path:
    _apply_style()
    ordered = sorted(comparison_rows, key=lambda r: r["validation_macro_f1"])
    colors_map = {
        "dummy": "#8F8A7F",
        "random_forest": "#355C7D",
        "svm": "#4E6110",
        "cnn": "#A35A4C",
        "lstm": "#6C5B7B",
    }
    labels = [r["display_name"] for r in ordered]
    val_f1s = [r["validation_macro_f1"] for r in ordered]
    val_bas = [r["validation_balanced_accuracy"] for r in ordered]
    colors = [colors_map.get(r["family"], LIGHT_ACCENT) for r in ordered]

    fig, ax = plt.subplots(figsize=(10.2, 5.2), dpi=160)
    y = np.arange(len(labels))
    bars = ax.barh(y, val_f1s, color=colors, height=0.6, alpha=0.92, label="Val Macro F1")
    ax.scatter(val_bas, y, color=LIGHT_INK, marker="D", s=34, zorder=4, label="Val Balanced Acc")

    # Show held-out test point strictly for the locked selected model only.
    sel_idx = next(i for i, r in enumerate(ordered) if r["model_name"] == selected_name)
    ax.scatter(
        [test_macro_f1],
        [sel_idx],
        color="#DF7A6B",
        edgecolor=LIGHT_INK,
        linewidth=0.9,
        marker="*",
        s=155,
        zorder=6,
        label=f"Test Macro F1 (selected only: {test_macro_f1:.3f})",
    )

    for idx, (bar, f1, ba) in enumerate(zip(bars, val_f1s, val_bas, strict=True)):
        anchor = max(f1, ba, test_macro_f1 if idx == sel_idx else 0.0)
        suffix = f"  [SELECTED | Test BA {test_bal_acc:.3f}]" if idx == sel_idx else ""
        ax.text(
            min(anchor + 0.018, 0.99),
            bar.get_y() + bar.get_height() / 2.0,
            f"Val F1 {f1:.3f}{suffix}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if idx == sel_idx else "normal",
            color=LIGHT_INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=9)
    ax.set_xlabel("Score (speaker-independent split c9cccf86a5bb)")
    ax.set_xlim(0.0, 0.88)
    ax.set_title("SpeechSense Model Comparison (Validation) & Held-Out Test Result")
    ax.grid(axis="x", linestyle="--", alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=8.2)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, facecolor=LIGHT_BG)
    plt.close(fig)
    return output_path


def _plot_val_vs_test_and_calibration(
    val_per_class: dict[str, dict[str, Any]],
    test_per_class: dict[str, dict[str, Any]],
    calibration: dict[str, Any],
    emotion_labels: tuple[str, ...],
    output_path: Path,
) -> Path:
    _apply_style()
    fig, (ax_cls, ax_cal) = plt.subplots(1, 2, figsize=(12.4, 5.0), dpi=160)

    x = np.arange(len(emotion_labels))
    w = 0.36
    val_f1 = [val_per_class[lbl]["f1"] for lbl in emotion_labels]
    test_f1 = [test_per_class[lbl]["f1"] for lbl in emotion_labels]
    ax_cls.bar(x - w / 2, val_f1, width=w, color="#4E6110", label="Validation (n=240, 4 even IDs)")
    ax_cls.bar(x + w / 2, test_f1, width=w, color="#355C7D", label="Test (n=240, 2 odd / 2 even)")
    ax_cls.set_xticks(x)
    ax_cls.set_xticklabels([lbl.capitalize() for lbl in emotion_labels], rotation=28, ha="right")
    ax_cls.set_ylabel("F1-score")
    ax_cls.set_ylim(0.0, 1.08)
    ax_cls.set_title("Selected SVM: Validation vs Held-Out Test F1")
    ax_cls.grid(axis="y", linestyle="--", alpha=0.75)
    ax_cls.set_axisbelow(True)
    ax_cls.spines["top"].set_visible(False)
    ax_cls.spines["right"].set_visible(False)
    ax_cls.legend(frameon=False, loc="upper left", fontsize=8.0)

    # Reliability diagram (diagnostic only)
    confs = [b["mean_confidence"] for b in calibration["bins"] if b["count"] > 0]
    accs = [b["empirical_accuracy"] for b in calibration["bins"] if b["count"] > 0]
    counts = [b["count"] for b in calibration["bins"] if b["count"] > 0]
    ax_cal.plot([0, 1], [0, 1], linestyle="--", color=LIGHT_SECONDARY, linewidth=1.2, label="Ideal")
    ax_cal.plot(confs, accs, marker="o", color="#A35A4C", linewidth=2.0, markersize=6, label="SVM")
    for c_val, a_val, cnt in zip(confs, accs, counts, strict=True):
        ax_cal.text(
            c_val,
            min(a_val + 0.04, 0.96),
            f"n={cnt}",
            ha="center",
            va="bottom",
            fontsize=7.3,
            color=LIGHT_SECONDARY,
        )
    ax_cal.set_xlim(0.0, 1.0)
    ax_cal.set_ylim(0.0, 1.05)
    ax_cal.set_xlabel("Mean uncalibrated model confidence")
    ax_cal.set_ylabel("Empirical test accuracy")
    ax_cal.set_title(
        f"Test Reliability Diagram (ECE={calibration['expected_calibration_error']:.3f}, "
        f"Brier={calibration['multiclass_brier_score']:.3f})"
    )
    ax_cal.grid(True, linestyle="--", alpha=0.7)
    ax_cal.spines["top"].set_visible(False)
    ax_cal.spines["right"].set_visible(False)
    ax_cal.legend(frameon=False, loc="upper left", fontsize=8.5)

    fig.suptitle(
        "Held-Out Test Breakdown & Uncalibrated Confidence Diagnostic (svm_rbf_c1_scale_bal)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(output_path, facecolor=LIGHT_BG)
    plt.close(fig)
    return output_path


def _robustness_checks(
    predictor: SpeechSensePredictor,
    sample_wav_path: Path,
) -> dict[str, Any]:
    """Run lightweight inference sensitivity & invalid-input checks without modifying the model."""
    t0 = time.perf_counter()
    base_res = predictor.predict_audio_file(sample_wav_path)
    first_infer_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    repeat_res = predictor.predict_audio_file(sample_wav_path)
    repeat_infer_ms = (time.perf_counter() - t1) * 1000.0

    # Amplitude scaling probe on the same real clip (no normalization in default preprocessing!)
    import soundfile as sf

    wav, sr = sf.read(str(sample_wav_path), dtype="float32", always_2d=False)
    gain_results: list[dict[str, Any]] = []
    for gain in (0.25, 0.5, 1.0, 2.0):
        scaled = np.clip(wav * gain, -0.99, 0.99).astype(np.float32)
        res = predictor.predict_waveform(scaled, sr, source_name=f"gain_{gain}")
        gain_results.append(
            {
                "gain_multiplier": gain,
                "predicted_label": res.predicted_label,
                "model_confidence": res.model_confidence,
                "peak_amplitude": res.audio_metadata["peak_amplitude"],
            }
        )

    # Duration truncation/padding probe (shorter slice vs over-length waveform)
    short_wav = wav[: int(sr * 1.5)]
    short_res = predictor.predict_waveform(short_wav, sr, source_name="short_1.5s")

    long_wav = np.zeros(int(sr * 6.0), dtype=np.float32)
    long_wav[: min(len(wav), len(long_wav))] = wav[: min(len(wav), len(long_wav))]
    overlength_rejected = False
    try:
        predictor.predict_waveform(long_wav, sr, source_name="long_6.0s")
    except AudioProcessingError:
        overlength_rejected = True

    silent_rejected = False
    try:
        predictor.predict_waveform(np.zeros(sr * 2, dtype=np.float32), sr, source_name="silent")
    except AudioProcessingError:
        silent_rejected = True

    return {
        "sample_file": sample_wav_path.name,
        "deterministic_repeat_match": base_res.class_scores == repeat_res.class_scores,
        "first_inference_ms": round(first_infer_ms, 2),
        "repeat_inference_ms": round(repeat_infer_ms, 2),
        "base_prediction": {
            "label": base_res.predicted_label,
            "confidence": base_res.model_confidence,
            "duration_seconds": base_res.audio_metadata["original_duration_seconds"],
        },
        "amplitude_sensitivity_probe": gain_results,
        "short_1_5s_probe": {
            "predicted_label": short_res.predicted_label,
            "model_confidence": short_res.model_confidence,
        },
        "overlength_6_0s_rejected": overlength_rejected,
        "silent_audio_rejected": silent_rejected,
    }


def _recording_characteristic_breakdown(
    test_rows: list[dict[str, str]],
    manifest_map: dict[str, dict[str, str]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    durations = np.asarray(
        [float(manifest_map[r["filename"]]["duration_seconds"]) for r in test_rows],
        dtype=np.float64,
    )
    channels = [int(manifest_map[r["filename"]]["channels"]) for r in test_rows]
    correct = (y_pred == y_true).astype(np.float64)

    med_dur = float(np.median(durations))
    short_mask = durations <= med_dur
    long_mask = ~short_mask

    stereo_idx = [i for i, ch in enumerate(channels) if ch > 1]
    stereo_acc = float(np.mean(correct[stereo_idx])) if stereo_idx else None

    return {
        "duration_median_seconds": round(med_dur, 4),
        "short_clips_count": int(np.sum(short_mask)),
        "short_clips_accuracy": round(float(np.mean(correct[short_mask])), 4),
        "long_clips_count": int(np.sum(long_mask)),
        "long_clips_accuracy": round(float(np.mean(correct[long_mask])), 4),
        "stereo_clips_count": len(stereo_idx),
        "stereo_clips_accuracy": round(stereo_acc, 4) if stereo_acc is not None else None,
        "mono_clips_count": len(channels) - len(stereo_idx),
        "mono_clips_accuracy": round(
            float(np.mean([correct[i] for i, ch in enumerate(channels) if ch == 1])), 4
        ),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compare validation results, lock winner, and evaluate held-out test once."
    )
    parser.add_argument("--force", action="store_true", help="Rebuild package even if cached.")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    logger = configure_logging(settings.log_level)

    baseline_summary_path = settings.metadata_dir / "baseline_experiment_summary.json"
    dl_summary_path = settings.metadata_dir / "deep_learning_experiment_summary.json"
    split_csv_path = settings.metadata_dir / "speaker_independent_split.csv"
    split_summary_path = settings.metadata_dir / "speaker_independent_split_summary.json"
    manifest_path = settings.metadata_dir / "ravdess_speech_manifest.csv"

    final_dir = settings.artifacts_dir / "final_model"
    plots_dir = final_dir / "plots"
    final_report_path = final_dir / "final_test_report.json"
    tracked_summary_path = settings.metadata_dir / "final_evaluation_summary.json"

    if final_report_path.is_file() and tracked_summary_path.is_file() and not args.force:
        logger.info(
            "Final single-pass test evaluation already exists at %s; skipping.", final_report_path
        )
        return 0

    baseline_summary = json.loads(baseline_summary_path.read_text(encoding="utf-8"))
    dl_summary = json.loads(dl_summary_path.read_text(encoding="utf-8"))
    split_summary = json.loads(split_summary_path.read_text(encoding="utf-8"))
    split_rows = load_split_manifest(split_csv_path)
    verify_integrity = verify_split_integrity(
        split_rows, emotion_labels=EMOTION_LABELS, seed=int(split_summary["seed"])
    )
    if verify_integrity["split_id"] != split_summary["split_id"]:
        raise RuntimeError("Split integrity hash mismatch.")
    if (
        baseline_summary["split_id"] != split_summary["split_id"]
        or dl_summary["split_id"] != split_summary["split_id"]
    ):
        raise RuntimeError("Model experiments do not share the exact same split_id.")

    # Step 1: Assemble complete validation comparison table (test NOT loaded yet).
    comparison_rows: list[dict[str, Any]] = []
    for fam, display in (
        ("dummy", "Dummy (stratified)"),
        ("random_forest", "Random Forest (MFCC summary)"),
        ("svm", "SVM RBF (MFCC summary)"),
    ):
        entry = baseline_summary["family_best"][fam]
        vm = entry["validation_metrics"]
        comparison_rows.append(
            {
                "model_name": entry["name"],
                "display_name": display,
                "family": fam,
                "modality": "mfcc_summary_160d",
                "trainable_parameters": None,
                "artifact_size_bytes": (
                    (settings.artifacts_dir / "baselines" / "selected_baseline_model.joblib")
                    .stat()
                    .st_size
                    if fam == "svm"
                    else None
                ),
                "train_seconds": entry["fit_seconds"],
                "batch_infer_seconds_val": entry["infer_seconds"],
                "validation_accuracy": vm["accuracy"],
                "validation_balanced_accuracy": vm["balanced_accuracy"],
                "validation_macro_precision": vm["macro_precision"],
                "validation_macro_recall": vm["macro_recall"],
                "validation_macro_f1": vm["macro_f1"],
                "validation_weighted_f1": vm["weighted_f1"],
                "validation_roc_auc_ovr_macro": vm["roc_auc_ovr_macro"],
            }
        )

    # Also record dummy_most_frequent explicitly for reference.
    dmf = next(
        r for r in baseline_summary["all_candidates_overview"] if r["name"] == "dummy_most_frequent"
    )
    comparison_rows.append(
        {
            "model_name": dmf["name"],
            "display_name": "Dummy (most_frequent)",
            "family": "dummy",
            "modality": "mfcc_summary_160d",
            "trainable_parameters": None,
            "artifact_size_bytes": None,
            "train_seconds": dmf["fit_seconds"],
            "batch_infer_seconds_val": dmf["infer_seconds"],
            "validation_accuracy": dmf["accuracy"],
            "validation_balanced_accuracy": dmf["balanced_accuracy"],
            "validation_macro_precision": dmf["macro_precision"],
            "validation_macro_recall": dmf["macro_recall"],
            "validation_macro_f1": dmf["macro_f1"],
            "validation_weighted_f1": dmf["weighted_f1"],
            "validation_roc_auc_ovr_macro": dmf["roc_auc_ovr_macro"],
        }
    )

    for m_type, display in (
        ("cnn", "LogMelCNN (Log-Mel spectrogram)"),
        ("lstm", "MFCCLSTM (MFCC sequence, stride 2)"),
    ):
        entry = dl_summary["models"][m_type]
        vm = entry["validation_metrics"]
        ckpt_file = settings.project_root / entry["checkpoint_path"]
        comparison_rows.append(
            {
                "model_name": m_type,
                "display_name": display,
                "family": m_type,
                "modality": entry["modality"],
                "trainable_parameters": entry["trainable_parameters"],
                "artifact_size_bytes": ckpt_file.stat().st_size if ckpt_file.is_file() else None,
                "train_seconds": entry["total_training_seconds"],
                "batch_infer_seconds_val": None,
                "validation_accuracy": vm["accuracy"],
                "validation_balanced_accuracy": vm["balanced_accuracy"],
                "validation_macro_precision": vm["macro_precision"],
                "validation_macro_recall": vm["macro_recall"],
                "validation_macro_f1": vm["macro_f1"],
                "validation_weighted_f1": vm["weighted_f1"],
                "validation_roc_auc_ovr_macro": vm["roc_auc_ovr_macro"],
            }
        )

    # Select winner strictly by validation Macro F1 before touching test data!
    winner = max(comparison_rows, key=lambda r: float(r["validation_macro_f1"]))
    selected_name = str(winner["model_name"])
    logger.info(
        "Locked final model strictly from validation Macro F1: %s (val Macro F1=%.4f)",
        selected_name,
        winner["validation_macro_f1"],
    )
    if selected_name != "svm_rbf_c1_scale_bal":
        raise RuntimeError(f"Unexpected validation winner: {selected_name}")

    # Step 2: Package locked model artifact & manifest under artifacts/final_model/
    src_model = settings.artifacts_dir / "baselines" / "selected_baseline_model.joblib"
    src_meta = json.loads(
        (settings.artifacts_dir / "baselines" / "selected_baseline_metadata.json").read_text(
            encoding="utf-8"
        )
    )
    final_dir.mkdir(parents=True, exist_ok=True)
    dst_model = final_dir / "model.joblib"
    dst_manifest = final_dir / "model_manifest.json"
    shutil.copy2(src_model, dst_model)

    lib_versions = {
        "python": platform.python_version(),
        "numpy": str(np.__version__),
        "scipy": str(scipy.__version__),
        "scikit_learn": str(sklearn.__version__),
        "joblib": str(joblib.__version__),
        "librosa": str(librosa.__version__),
        "matplotlib": str(matplotlib.__version__),
    }
    git_commit = _get_git_commit(settings.project_root)
    timestamp_utc = datetime.now(UTC).isoformat()

    model_manifest = {
        "model_name": src_meta["model_name"],
        "model_type": src_meta["model_type"],
        "selection_criterion": "highest validation macro_f1 across Phases 4 and 5",
        "artifact_filename": "model.joblib",
        "artifact_size_bytes": dst_model.stat().st_size,
        "split_id": split_summary["split_id"],
        "training_seed": src_meta["training_seed"],
        "feature_representation": src_meta["feature_representation"],
        "feature_config": src_meta["feature_config"],
        "feature_config_fingerprint": src_meta["feature_config_fingerprint"],
        "feature_schema_version": src_meta["feature_schema_version"],
        "feature_dimension": src_meta["feature_dimension"],
        "feature_names": src_meta["feature_names"],
        "emotion_mapping": dict(RAVDESS_EMOTION_MAP),
        "emotion_labels": list(EMOTION_LABELS),
        "selected_hyperparameters": src_meta["selected_hyperparameters"],
        "uses_scaler_inside_pipeline": src_meta["uses_scaler_inside_pipeline"],
        "train_actor_ids": src_meta["train_actor_ids"],
        "val_actor_ids": src_meta["val_actor_ids"],
        "test_actor_ids": split_summary["actor_ids_by_partition"]["test"],
        "calibration_status": "uncalibrated_pairwise_platt_ovo",
        "confidence_note": CONFIDENCE_NOTE,
        "disclaimer": RESPONSIBLE_USE_DISCLAIMER,
        "dataset_license": "CC BY-NC-SA 4.0 (RAVDESS, Zenodo 1188976)",
        "library_versions": lib_versions,
        "git_commit": git_commit,
        "packaged_at_utc": timestamp_utc,
    }
    _write_json_atomic(dst_manifest, model_manifest)

    # Step 3: SINGLE-PASS evaluation on held-out test partition (4 actors: 14, 15, 17, 20).
    manifest_map: dict[str, dict[str, str]] = {}
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if (row.get("validation_status") or "").strip() == "valid":
                manifest_map[row["filename"].strip()] = row

    test_rows = sorted(
        (r for r in split_rows if r["partition"] == "test"),
        key=lambda r: r["filename"],
    )
    label_to_idx = {lbl: idx for idx, lbl in enumerate(EMOTION_LABELS)}
    X_test_list: list[np.ndarray] = []
    y_test_list: list[int] = []
    test_actors_list: list[str] = []
    for row in test_rows:
        stem = Path(row["filename"]).stem
        npz_path = settings.processed_data_dir / "classical_features" / f"{stem}.npz"
        with np.load(str(npz_path), allow_pickle=False) as archive:
            vec = np.asarray(archive["mfcc_summary"], dtype=np.float32)
        if vec.shape != (src_meta["feature_dimension"],) or not np.all(np.isfinite(vec)):
            raise RuntimeError(f"Invalid cached test feature vector: {npz_path}")
        X_test_list.append(vec)
        y_test_list.append(label_to_idx[row["emotion_label"]])
        test_actors_list.append(row["actor_id"])

    X_test = np.vstack(X_test_list)
    y_test = np.asarray(y_test_list, dtype=np.int64)
    test_actors_arr = np.asarray(test_actors_list, dtype=object)

    locked_pipeline = joblib.load(dst_model)
    t_inf = time.perf_counter()
    y_pred = locked_pipeline.predict(X_test)
    y_proba = np.asarray(locked_pipeline.predict_proba(X_test), dtype=np.float64)
    test_infer_seconds = time.perf_counter() - t_inf

    test_metrics = evaluate_predictions(y_test, y_pred, EMOTION_LABELS, y_proba=y_proba)
    test_errors = analyze_errors(
        y_test, y_pred, EMOTION_LABELS, actor_ids=test_actors_arr, top_n_pairs=12
    )
    calibration = _compute_calibration_metrics(y_test, y_pred, y_proba, n_bins=10)
    pred_dist_counts = Counter(EMOTION_LABELS[int(p)] for p in y_pred)
    pred_distribution = {lbl: int(pred_dist_counts.get(lbl, 0)) for lbl in EMOTION_LABELS}
    rec_breakdown = _recording_characteristic_breakdown(test_rows, manifest_map, y_test, y_pred)

    # Step 4: End-to-end predictor robustness & safety probe on one held-out WAV file.
    sample_rel = manifest_map[test_rows[0]["filename"]]["relative_path"]
    predictor = SpeechSensePredictor(dst_model, dst_manifest)
    robustness = _robustness_checks(predictor, settings.project_root / sample_rel)

    # Step 5: Generate final evaluation visualizations.
    val_metrics = src_meta["validation_metrics"]
    cm_path = plots_dir / "02_selected_svm_test_confusion_matrix.png"
    _fix_test_cm_plot(
        test_metrics["confusion_matrix"],
        selected_name,
        float(test_metrics["macro_f1"]),
        cm_path,
    )
    plot_paths = [
        _plot_final_val_comparison(
            comparison_rows=comparison_rows,
            selected_name=selected_name,
            test_macro_f1=float(test_metrics["macro_f1"]),
            test_bal_acc=float(test_metrics["balanced_accuracy"]),
            output_path=plots_dir / "01_final_model_comparison_val.png",
        ),
        cm_path,
        _plot_val_vs_test_and_calibration(
            val_per_class=val_metrics["per_class"],
            test_per_class=test_metrics["per_class"],
            calibration=calibration,
            emotion_labels=EMOTION_LABELS,
            output_path=plots_dir / "03_test_per_class_and_calibration.png",
        ),
    ]

    report = {
        "phase": "06_final_evaluation",
        "split_id": split_summary["split_id"],
        "selected_model": selected_name,
        "selected_family": src_meta["model_type"],
        "selected_artifact_size_bytes": dst_model.stat().st_size,
        "selection_rationale": (
            "Highest validation Macro F1 (0.4749) across all classical and deep learning "
            "candidates on locked speaker-independent split c9cccf86a5bb; also led validation "
            "Balanced Accuracy (0.4883), Accuracy (0.5125), Weighted F1 (0.4977), and OvR "
            "Macro ROC-AUC (0.8471)."
        ),
        "test_evaluation_pass_count": 1,
        "test_actor_ids": split_summary["actor_ids_by_partition"]["test"],
        "test_sample_count": int(y_test.shape[0]),
        "test_batch_infer_seconds": round(test_infer_seconds, 4),
        "validation_comparison_table": comparison_rows,
        "selected_validation_metrics": val_metrics,
        "selected_test_metrics": test_metrics,
        "test_error_analysis": test_errors,
        "test_prediction_distribution": pred_distribution,
        "test_calibration_diagnostics": calibration,
        "test_recording_characteristics": rec_breakdown,
        "robustness_and_safety_probe": robustness,
        "plots_generated": [
            str(p.relative_to(settings.project_root).as_posix()) for p in plot_paths
        ],
        "library_versions": lib_versions,
        "git_commit": git_commit,
        "timestamp_utc": timestamp_utc,
        "disclaimer": RESPONSIBLE_USE_DISCLAIMER,
    }
    _write_json_atomic(final_report_path, report)
    _write_json_atomic(tracked_summary_path, report)

    logger.info(
        "HELD-OUT TEST RESULT (%s, n=%d): Macro F1=%.4f | Bal Acc=%.4f | Acc=%.4f | "
        "Weighted F1=%.4f | OvR Macro ROC-AUC=%.4f | ECE=%.4f",
        selected_name,
        y_test.shape[0],
        test_metrics["macro_f1"],
        test_metrics["balanced_accuracy"],
        test_metrics["accuracy"],
        test_metrics["weighted_f1"],
        test_metrics["roc_auc_ovr_macro"],
        calibration["expected_calibration_error"],
    )
    logger.info("Packaged final artifact (%d bytes) to %s", dst_model.stat().st_size, final_dir)
    return 0


def _fix_test_cm_plot(
    cm: list[list[int]],
    model_name: str,
    macro_f1: float,
    output_path: Path,
) -> None:
    _apply_style()
    matrix = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(matrix.sum(axis=1, keepdims=True), 1.0)
    norm_matrix = matrix / row_sums

    fig, ax = plt.subplots(figsize=(8.6, 7.2), dpi=160)
    im = ax.imshow(norm_matrix, cmap="cividis", vmin=0.0, vmax=1.0, aspect="equal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.04)
    cbar.set_label("Row-normalized recall", fontsize=9)

    display_labels = [label.capitalize() for label in EMOTION_LABELS]
    ticks = np.arange(len(display_labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(display_labels, rotation=30, ha="right")
    ax.set_yticklabels(display_labels)
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")
    ax.set_title(
        f"Held-Out Test Confusion Matrix — {model_name} (Macro F1 = {macro_f1:.3f})\n"
        f"Speaker-independent test set (n={int(matrix.sum())}, 4 unseen actors: 14, 15, 17, 20)"
    )

    for i in range(matrix.shape[0]):
        for j in range(matrix.shape[1]):
            count = int(matrix[i, j])
            pct = norm_matrix[i, j] * 100.0
            text_color = LIGHT_INK if norm_matrix[i, j] >= 0.55 else "#FFFFFF"
            ax.text(
                j,
                i,
                f"{count}\n({pct:.0f}%)",
                ha="center",
                va="center",
                fontsize=7.8,
                color=text_color,
                fontweight="bold" if i == j else "normal",
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, facecolor=LIGHT_BG)
    plt.close(fig)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
