"""Train and validate compact PyTorch CNN (log-Mel) and LSTM (MFCC) classifiers."""

from __future__ import annotations

import argparse
import gc
import json
import platform
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import sklearn
import torch
from torch.utils.data import DataLoader

from speechsense.config import EMOTION_LABELS, RAVDESS_EMOTION_MAP, get_settings
from speechsense.data.deep_datasets import (
    LogMelDataset,
    MFCCSequenceDataset,
    apply_masked_channel_normalization,
    compute_balanced_class_weights,
    compute_masked_channel_stats,
    load_train_val_sequences,
)
from speechsense.evaluation.deep_plots import generate_deep_learning_plots
from speechsense.evaluation.metrics import analyze_errors
from speechsense.models.deep import MFCCLSTM, CNNConfig, LogMelCNN, LSTMConfig
from speechsense.models.trainer import (
    TrainingConfig,
    load_deep_checkpoint,
    resolve_device,
    train_classifier,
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
        "torch": str(torch.__version__),
        "numpy": str(np.__version__),
        "scikit_learn": str(sklearn.__version__),
    }


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def _try_load_cached_run(
    model_dir: Path,
    model_type: str,
    split_id: str,
    config_fingerprint: str,
    train_config: TrainingConfig,
    model_config: dict[str, Any],
) -> dict[str, Any] | None:
    ckpt_path = model_dir / "best_model.pt"
    metrics_path = model_dir / "metrics.json"
    history_path = model_dir / "history.json"
    if not (ckpt_path.is_file() and metrics_path.is_file() and history_path.is_file()):
        return None
    try:
        metrics_payload = json.loads(metrics_path.read_text(encoding="utf-8"))
        history_payload = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None

    if (
        metrics_payload.get("model_type") == model_type
        and metrics_payload.get("split_id") == split_id
        and metrics_payload.get("feature_config_fingerprint") == config_fingerprint
        and metrics_payload.get("training_config") == train_config.to_dict()
        and metrics_payload.get("model_config") == model_config
    ):
        return {**metrics_payload, "history": history_payload["history"]}
    return None


def _run_one_model(
    model_type: str,
    args: argparse.Namespace,
    settings: Any,
    logger: Any,
    seed: int,
    git_commit: str | None,
    lib_versions: dict[str, str],
) -> dict[str, Any]:
    modality = "log_mel" if model_type == "cnn" else "mfcc"
    default_epochs = 30 if model_type == "cnn" else 35
    epochs = args.epochs if args.epochs is not None else default_epochs

    train_cfg = TrainingConfig(
        model_type=model_type,
        epochs=epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        early_stopping_patience=args.patience,
        use_class_weights=not args.no_class_weights,
        use_scheduler=not args.no_scheduler,
        augment=not args.no_augment,
        seed=seed,
        device=args.device,
    )

    if model_type == "cnn":
        model_cfg_obj: CNNConfig | LSTMConfig = CNNConfig(num_classes=len(EMOTION_LABELS))
    else:
        model_cfg_obj = LSTMConfig(input_size=40, num_classes=len(EMOTION_LABELS))
    model_cfg_dict = model_cfg_obj.to_dict()

    model_dir = settings.artifacts_dir / "deep_learning" / model_type
    manifest_path = settings.metadata_dir / "ravdess_speech_manifest.csv"
    split_csv_path = settings.metadata_dir / "speaker_independent_split.csv"
    split_summary_path = settings.metadata_dir / "speaker_independent_split_summary.json"

    logger.info("Loading train/val %s sequences (test partition excluded)...", modality)
    bundle = load_train_val_sequences(
        modality=modality,
        manifest_path=manifest_path,
        processed_dir=settings.processed_data_dir,
        split_csv_path=split_csv_path,
        split_summary_path=split_summary_path,
        emotion_labels=EMOTION_LABELS,
    )
    logger.info(
        "[%s] Loaded train=%d (%s) | val=%d | test=%d UNTOUCHED | split_id=%s",
        model_type.upper(),
        bundle.train.features.shape[0],
        tuple(bundle.train.features.shape[1:]),
        bundle.val.features.shape[0],
        bundle.test_count_reserved,
        bundle.split_id,
    )

    if not args.force:
        cached = _try_load_cached_run(
            model_dir=model_dir,
            model_type=model_type,
            split_id=bundle.split_id,
            config_fingerprint=bundle.config_fingerprint,
            train_config=train_cfg,
            model_config=model_cfg_dict,
        )
        if cached is not None:
            logger.info(
                "[%s] Reusing valid cached checkpoint (best ep %d, val Macro F1=%.4f).",
                model_type.upper(),
                cached["best_epoch"],
                cached["validation_metrics"]["macro_f1"],
            )
            return {**cached, "was_reused": True}

    set_global_seed(seed)
    device = resolve_device(args.device)
    if device.type == "cpu" and args.num_threads is not None:
        torch.set_num_threads(args.num_threads)
    logger.info(
        "[%s] Training on device=%s (threads=%d, batch_size=%d)",
        model_type.upper(),
        device,
        torch.get_num_threads(),
        train_cfg.batch_size,
    )

    # Fit channel mean/std strictly on unpadded training frames.
    norm_stats = compute_masked_channel_stats(bundle.train.features, bundle.train.lengths)
    X_train_norm = apply_masked_channel_normalization(
        bundle.train.features, bundle.train.lengths, norm_stats
    )
    X_val_norm = apply_masked_channel_normalization(
        bundle.val.features, bundle.val.lengths, norm_stats
    )

    split_id = bundle.split_id
    config_fingerprint = bundle.config_fingerprint
    schema_version = bundle.schema_version
    feature_config = bundle.feature_config
    train_actor_ids = sorted(set(bundle.train.actor_ids))
    val_actor_ids_list = sorted(set(bundle.val.actor_ids))
    val_actor_ids_arr = np.asarray(bundle.val.actor_ids, dtype=object)
    test_actor_ids_reserved = list(bundle.test_actor_ids_reserved)
    test_count_reserved = bundle.test_count_reserved
    train_lengths = bundle.train.lengths.copy()
    train_labels = bundle.train.labels.copy()
    val_lengths = bundle.val.lengths.copy()
    val_labels = bundle.val.labels.copy()

    # Release raw unnormalized feature buffers immediately to minimize CPU RAM footprint.
    del bundle
    gc.collect()

    class_weights = compute_balanced_class_weights(train_labels, len(EMOTION_LABELS))
    logger.info(
        "[%s] Train-only class weights: %s",
        model_type.upper(),
        {EMOTION_LABELS[i]: round(float(class_weights[i]), 3) for i in range(len(EMOTION_LABELS))},
    )

    if model_type == "cnn":
        train_ds: LogMelDataset | MFCCSequenceDataset = LogMelDataset(
            X_train_norm,
            train_lengths,
            train_labels,
            augment=train_cfg.augment,
        )
        val_ds: LogMelDataset | MFCCSequenceDataset = LogMelDataset(
            X_val_norm,
            val_lengths,
            val_labels,
            augment=False,
        )
        model: LogMelCNN | MFCCLSTM = LogMelCNN(model_cfg_obj)  # type: ignore[arg-type]
    else:
        train_ds = MFCCSequenceDataset(
            X_train_norm,
            train_lengths,
            train_labels,
            augment=train_cfg.augment,
        )
        val_ds = MFCCSequenceDataset(
            X_val_norm,
            val_lengths,
            val_labels,
            augment=False,
        )
        model = MFCCLSTM(model_cfg_obj)  # type: ignore[arg-type]
        del X_train_norm, X_val_norm
        gc.collect()

    gen = torch.Generator()
    gen.manual_seed(seed)
    train_loader = DataLoader(
        train_ds,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=0,
        generator=gen,
        pin_memory=(device.type == "cuda"),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=(device.type == "cuda"),
    )

    timestamp_utc = datetime.now(UTC).isoformat()
    run_meta = {
        "split_id": split_id,
        "modality": modality,
        "feature_config_fingerprint": config_fingerprint,
        "feature_schema_version": schema_version,
        "preprocessing_config": feature_config,
        "normalization_stats": norm_stats.to_dict(),
        "emotion_mapping": dict(RAVDESS_EMOTION_MAP),
        "train_actor_ids": train_actor_ids,
        "val_actor_ids": val_actor_ids_list,
        "test_actor_ids_reserved": test_actor_ids_reserved,
        "test_sample_count_reserved": test_count_reserved,
        "test_evaluated": False,
        "library_versions": lib_versions,
        "git_commit": git_commit,
        "timestamp_utc": timestamp_utc,
    }

    result = train_classifier(
        model=model,
        model_config=model_cfg_dict,
        train_loader=train_loader,
        val_loader=val_loader,
        config=train_cfg,
        emotion_labels=EMOTION_LABELS,
        output_dir=model_dir,
        class_weights=class_weights,
        metadata=run_meta,
        logger=logger,
    )

    # Error analysis strictly on validation set from best epoch predictions.
    err_analysis = analyze_errors(
        y_true=result["best_y_true"],
        y_pred=result["best_y_pred"],
        emotion_labels=EMOTION_LABELS,
        actor_ids=val_actor_ids_arr,
        top_n_pairs=10,
    )

    # Smoke-verify safe weights_only=True checkpoint reload on first validation sample.
    reloaded_model, reloaded_meta = load_deep_checkpoint(
        Path(result["checkpoint_path"]), map_location="cpu"
    )
    sample_x, sample_len, _ = val_ds[0]
    with torch.inference_mode():
        reloaded_logits = reloaded_model(sample_x.unsqueeze(0), sample_len.unsqueeze(0))
        assert torch.isfinite(reloaded_logits).all()
        smoke_pred_idx = int(torch.argmax(reloaded_logits, dim=1).item())
    if smoke_pred_idx != int(result["best_y_pred"][0]):
        raise RuntimeError(
            f"[{model_type.upper()}] Checkpoint reload prediction mismatch: "
            f"{smoke_pred_idx} != {int(result['best_y_pred'][0])}"
        )

    metrics_payload = {
        "model_type": model_type,
        "modality": modality,
        "model_config": model_cfg_dict,
        "trainable_parameters": result["trainable_parameters"],
        "split_id": split_id,
        "feature_config_fingerprint": config_fingerprint,
        "training_config": train_cfg.to_dict(),
        "best_epoch": result["best_epoch"],
        "epochs_completed": result["epochs_completed"],
        "best_val_loss": result["best_val_loss"],
        "total_training_seconds": result["total_training_seconds"],
        "device_used": result["device_used"],
        "test_evaluated": False,
        "validation_metrics": result["validation_metrics"],
        "error_analysis": err_analysis,
        "checkpoint_path": f"artifacts/deep_learning/{model_type}/best_model.pt",
        "config_path": f"artifacts/deep_learning/{model_type}/config.json",
        "history_path": f"artifacts/deep_learning/{model_type}/history.json",
        "metrics_path": f"artifacts/deep_learning/{model_type}/metrics.json",
        "reload_smoke_check": {
            "status": "passed",
            "weights_only": True,
            "best_epoch_verified": int(reloaded_meta["best_epoch"]),
            "predicted_label": EMOTION_LABELS[smoke_pred_idx],
        },
        "library_versions": lib_versions,
        "git_commit": git_commit,
        "timestamp_utc": timestamp_utc,
    }
    _write_json_atomic(model_dir / "metrics.json", metrics_payload)
    logger.info(
        "[%s] Complete | params=%d | best_ep=%d/%d | val_macro_f1=%.4f | bal_acc=%.4f | "
        "acc=%.4f | total=%.1fs",
        model_type.upper(),
        result["trainable_parameters"],
        result["best_epoch"],
        result["epochs_completed"],
        result["validation_metrics"]["macro_f1"],
        result["validation_metrics"]["balanced_accuracy"],
        result["validation_metrics"]["accuracy"],
        result["total_training_seconds"],
    )
    return {**metrics_payload, "history": result["history"], "was_reused": False}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train compact CNN and LSTM baselines on RAVDESS.")
    parser.add_argument("--model", choices=("cnn", "lstm", "all"), default="all")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--no-class-weights", action="store_true")
    parser.add_argument("--no-scheduler", action="store_true")
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    seed = settings.random_seed if args.seed is None else args.seed
    logger = configure_logging(settings.log_level)

    git_commit = _get_git_commit(settings.project_root)
    lib_versions = _get_library_versions()
    targets = ("cnn", "lstm") if args.model == "all" else (args.model,)

    model_results: dict[str, dict[str, Any]] = {}
    for model_type in targets:
        model_results[model_type] = _run_one_model(
            model_type=model_type,
            args=args,
            settings=settings,
            logger=logger,
            seed=seed,
            git_commit=git_commit,
            lib_versions=lib_versions,
        )

    classical_summary_path = settings.metadata_dir / "baseline_experiment_summary.json"
    classical_summary = (
        json.loads(classical_summary_path.read_text(encoding="utf-8"))
        if classical_summary_path.is_file()
        else None
    )

    plots_dir = settings.artifacts_dir / "deep_learning" / "plots"
    plot_paths = generate_deep_learning_plots(
        model_results=model_results,
        classical_summary=classical_summary,
        emotion_labels=EMOTION_LABELS,
        output_dir=plots_dir,
    )

    classical_ref = None
    if classical_summary:
        classical_ref = {
            "selected_model": classical_summary["selected_model"],
            "macro_f1": classical_summary["selected_validation_metrics"]["macro_f1"],
            "balanced_accuracy": classical_summary["selected_validation_metrics"][
                "balanced_accuracy"
            ],
            "accuracy": classical_summary["selected_validation_metrics"]["accuracy"],
        }

    tracked_summary = {
        "phase": "05_deep_learning_cnn_lstm",
        "split_id": next(iter(model_results.values()))["split_id"],
        "seed": seed,
        "test_evaluated": False,
        "classical_baseline_reference": classical_ref,
        "models": {
            m: {k: v for k, v in res.items() if k not in ("history", "was_reused")}
            for m, res in model_results.items()
        },
        "plots_generated": [
            str(p.relative_to(settings.project_root).as_posix()) for p in plot_paths
        ],
        "library_versions": lib_versions,
        "git_commit": git_commit,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }
    tracked_path = settings.metadata_dir / "deep_learning_experiment_summary.json"
    _write_json_atomic(tracked_path, tracked_summary)
    logger.info("Saved tracked summary to %s", tracked_path)
    logger.info("Generated %d comparison plots in %s", len(plot_paths), plots_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
