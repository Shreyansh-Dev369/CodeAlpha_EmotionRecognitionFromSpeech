"""Reusable PyTorch training, evaluation, and safe checkpoint utilities."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from speechsense.evaluation.metrics import evaluate_predictions
from speechsense.exceptions import ModelingError
from speechsense.models.deep import build_deep_model, count_parameters
from speechsense.utils.reproducibility import set_global_seed


@dataclass(frozen=True)
class TrainingConfig:
    """Immutable training hyperparameters for CNN and LSTM experiments."""

    model_type: str
    epochs: int = 35
    batch_size: int = 32
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    grad_clip_norm: float = 1.0
    use_class_weights: bool = True
    use_scheduler: bool = True
    scheduler_factor: float = 0.5
    scheduler_patience: int = 4
    early_stopping_patience: int = 10
    augment: bool = True
    seed: int = 42
    device: str = "auto"

    def __post_init__(self) -> None:
        if self.model_type not in ("cnn", "lstm"):
            raise ModelingError(f"Unsupported model_type: {self.model_type!r}")
        if self.epochs <= 0 or self.batch_size <= 0:
            raise ModelingError("epochs and batch_size must be positive.")
        if self.learning_rate <= 0.0 or self.weight_decay < 0.0:
            raise ModelingError("learning_rate must be positive and weight_decay non-negative.")
        if self.early_stopping_patience <= 0 or self.scheduler_patience <= 0:
            raise ModelingError("patience settings must be positive.")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def resolve_device(requested: str = "auto") -> torch.device:
    """Select CUDA automatically when available if requested=='auto', else CPU."""
    req = requested.strip().lower()
    if req == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if req == "cuda":
        if not torch.cuda.is_available():
            raise ModelingError("CUDA was requested but is not available.")
        return torch.device("cuda")
    if req == "cpu":
        return torch.device("cpu")
    raise ModelingError(f"Unsupported device string: {requested!r} (expected auto, cpu, or cuda).")


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(f".{path.name}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp_path.replace(path)


def save_deep_checkpoint(
    path: Path,
    model: nn.Module,
    model_type: str,
    model_config: dict[str, Any],
    metadata: dict[str, Any],
) -> None:
    """Save weights and primitive metadata so ``weights_only=True`` loads cleanly."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_type": model_type,
        "model_config": model_config,
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metadata": metadata,
    }
    tmp_path = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(payload, str(tmp_path))
        tmp_path.replace(path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise


def load_deep_checkpoint(
    path: Path,
    map_location: str | torch.device = "cpu",
) -> tuple[nn.Module, dict[str, Any]]:
    """Safely load a trusted SpeechSense PyTorch checkpoint with ``weights_only=True``."""
    if not path.is_file():
        raise ModelingError(f"Checkpoint not found: {path}")
    try:
        payload = torch.load(str(path), map_location=map_location, weights_only=True)
    except Exception as exc:
        raise ModelingError(f"Failed to safely load checkpoint {path}: {exc}") from exc

    for key in ("model_type", "model_config", "state_dict", "metadata"):
        if key not in payload:
            raise ModelingError(f"Checkpoint missing required key {key!r}: {path}")

    model = build_deep_model(payload["model_type"], payload["model_config"])
    model.load_state_dict(payload["state_dict"])
    model.to(map_location)
    model.eval()
    return model, dict(payload["metadata"])


@torch.inference_mode()
def evaluate_model(
    model: nn.Module,
    loader: DataLoader[tuple[Tensor, Tensor, Tensor]],
    criterion: nn.Module,
    device: torch.device,
    emotion_labels: tuple[str, ...],
) -> tuple[float, dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate a PyTorch model in eval mode returning loss, metrics, y_true, y_pred, y_proba."""
    model.eval()
    total_loss = 0.0
    total_count = 0
    all_targets: list[np.ndarray] = []
    all_preds: list[np.ndarray] = []
    all_probs: list[np.ndarray] = []

    for inputs, lengths, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs, lengths)
        if not torch.isfinite(logits).all():
            raise ModelingError("Non-finite logits encountered during validation.")

        loss = criterion(logits, targets)
        if not torch.isfinite(loss):
            raise ModelingError("Non-finite loss encountered during validation.")

        batch_n = int(targets.shape[0])
        total_loss += float(loss.item()) * batch_n
        total_count += batch_n

        probs = torch.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        all_targets.append(targets.detach().cpu().numpy())
        all_preds.append(preds.detach().cpu().numpy())
        all_probs.append(probs.detach().cpu().numpy())

    if total_count == 0:
        raise ModelingError("Validation loader yielded zero samples.")

    y_true = np.concatenate(all_targets)
    y_pred = np.concatenate(all_preds)
    y_proba = np.concatenate(all_probs)
    metrics = evaluate_predictions(y_true, y_pred, emotion_labels, y_proba=y_proba)
    return total_loss / float(total_count), metrics, y_true, y_pred, y_proba


def _is_better_epoch(
    candidate_metrics: dict[str, Any],
    candidate_loss: float,
    best_metrics: dict[str, Any] | None,
    best_loss: float,
) -> bool:
    if best_metrics is None:
        return True
    cand_key = (
        round(float(candidate_metrics["macro_f1"]), 6),
        round(float(candidate_metrics["balanced_accuracy"]), 6),
        -round(float(candidate_loss), 6),
    )
    best_key = (
        round(float(best_metrics["macro_f1"]), 6),
        round(float(best_metrics["balanced_accuracy"]), 6),
        -round(float(best_loss), 6),
    )
    return cand_key > best_key


def train_classifier(
    model: nn.Module,
    model_config: dict[str, Any],
    train_loader: DataLoader[tuple[Tensor, Tensor, Tensor]],
    val_loader: DataLoader[tuple[Tensor, Tensor, Tensor]],
    config: TrainingConfig,
    emotion_labels: tuple[str, ...],
    output_dir: Path,
    class_weights: Tensor | None = None,
    metadata: dict[str, Any] | None = None,
    logger: Any | None = None,
) -> dict[str, Any]:
    """Train a classifier with AdamW, CrossEntropyLoss, optional scheduler, and early stopping."""
    set_global_seed(config.seed)
    device = resolve_device(config.device)
    model = model.to(device)

    weight_tensor = (
        class_weights.to(device)
        if (config.use_class_weights and class_weights is not None)
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    val_criterion = nn.CrossEntropyLoss(weight=weight_tensor)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = (
        torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
        )
        if config.use_scheduler
        else None
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best_model.pt"
    history_path = output_dir / "history.json"
    config_path = output_dir / "config.json"

    history: list[dict[str, Any]] = []
    best_metrics: dict[str, Any] | None = None
    best_loss = float("inf")
    best_epoch = 0
    best_y_pred: np.ndarray | None = None
    best_y_true: np.ndarray | None = None
    epochs_without_improvement = 0
    train_start = time.perf_counter()

    base_meta = dict(metadata or {})
    param_count = count_parameters(model, trainable_only=True)

    for epoch in range(1, config.epochs + 1):
        ep_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        seen = 0

        for inputs, lengths, targets in train_loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)
            logits = model(inputs, lengths)
            if not torch.isfinite(logits).all():
                raise ModelingError(f"Non-finite logits at epoch {epoch}.")
            loss = criterion(logits, targets)
            if not torch.isfinite(loss):
                raise ModelingError(f"Non-finite loss at epoch {epoch}.")
            loss.backward()
            if config.grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            optimizer.step()

            batch_n = int(targets.shape[0])
            running_loss += float(loss.item()) * batch_n
            seen += batch_n

        if seen == 0:
            raise ModelingError("Training loader yielded zero samples.")
        train_loss = running_loss / float(seen)

        val_loss, val_metrics, y_true, y_pred, _ = evaluate_model(
            model, val_loader, val_criterion, device, emotion_labels
        )
        current_lr = float(optimizer.param_groups[0]["lr"])
        if scheduler is not None:
            scheduler.step(val_metrics["macro_f1"])
        ep_seconds = time.perf_counter() - ep_start

        epoch_record = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": val_metrics["accuracy"],
            "val_balanced_accuracy": val_metrics["balanced_accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_roc_auc_ovr_macro": val_metrics["roc_auc_ovr_macro"],
            "lr": current_lr,
            "epoch_seconds": round(ep_seconds, 3),
        }
        history.append(epoch_record)

        improved = _is_better_epoch(val_metrics, val_loss, best_metrics, best_loss)
        if improved:
            best_metrics = val_metrics
            best_loss = val_loss
            best_epoch = epoch
            best_y_pred = y_pred.copy()
            best_y_true = y_true.copy()
            epochs_without_improvement = 0
            ckpt_meta = {
                **base_meta,
                "model_type": config.model_type,
                "emotion_labels": list(emotion_labels),
                "trainable_parameters": param_count,
                "best_epoch": best_epoch,
                "best_val_loss": round(best_loss, 6),
                "best_val_macro_f1": val_metrics["macro_f1"],
                "best_val_balanced_accuracy": val_metrics["balanced_accuracy"],
                "training_config": config.to_dict(),
                "class_weights_used": (
                    [round(float(w), 6) for w in class_weights.tolist()]
                    if (config.use_class_weights and class_weights is not None)
                    else None
                ),
            }
            save_deep_checkpoint(
                checkpoint_path,
                model=model,
                model_type=config.model_type,
                model_config=model_config,
                metadata=ckpt_meta,
            )
        else:
            epochs_without_improvement += 1

        if logger is not None:
            marker = " *" if improved else ""
            logger.info(
                "[%s] ep %02d/%02d | tr_loss=%.4f | val_loss=%.4f | val_f1=%.4f | "
                "bal_acc=%.4f | lr=%.2e | %.2fs%s",
                config.model_type.upper(),
                epoch,
                config.epochs,
                train_loss,
                val_loss,
                val_metrics["macro_f1"],
                val_metrics["balanced_accuracy"],
                current_lr,
                ep_seconds,
                marker,
            )

        if epochs_without_improvement >= config.early_stopping_patience:
            if logger is not None:
                logger.info(
                    "[%s] Early stopping at epoch %d (best epoch %d, val Macro F1=%.4f).",
                    config.model_type.upper(),
                    epoch,
                    best_epoch,
                    best_metrics["macro_f1"] if best_metrics else 0.0,
                )
            break

    total_seconds = time.perf_counter() - train_start
    assert best_metrics is not None and best_y_pred is not None and best_y_true is not None

    history_payload = {
        "model_type": config.model_type,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "total_training_seconds": round(total_seconds, 2),
        "device_used": str(device),
        "history": history,
    }
    config_payload = {
        "model_type": config.model_type,
        "model_config": model_config,
        "trainable_parameters": param_count,
        "training_config": config.to_dict(),
        "metadata": base_meta,
        "class_weights_used": (
            [round(float(w), 6) for w in class_weights.tolist()]
            if (config.use_class_weights and class_weights is not None)
            else None
        ),
    }
    _write_json_atomic(history_path, history_payload)
    _write_json_atomic(config_path, config_payload)

    return {
        "model_type": config.model_type,
        "model_config": model_config,
        "trainable_parameters": param_count,
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "best_val_loss": round(best_loss, 6),
        "total_training_seconds": round(total_seconds, 2),
        "device_used": str(device),
        "validation_metrics": best_metrics,
        "history": history,
        "best_y_true": best_y_true,
        "best_y_pred": best_y_pred,
        "checkpoint_path": str(checkpoint_path),
        "history_path": str(history_path),
        "config_path": str(config_path),
    }
