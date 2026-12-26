"""Classification metrics and focused error analysis for SpeechSense."""

from __future__ import annotations

from collections import Counter
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    precision_score,
    recall_score,
    roc_auc_score,
)

from speechsense.exceptions import ModelingError


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    emotion_labels: tuple[str, ...],
    y_proba: np.ndarray | None = None,
) -> dict[str, Any]:
    """Compute multiclass classification metrics with explicit class ordering and safe ROC-AUC."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    if y_true_arr.ndim != 1 or y_pred_arr.ndim != 1 or y_true_arr.shape != y_pred_arr.shape:
        raise ModelingError(
            f"y_true and y_pred must be 1D arrays of equal length, "
            f"got {y_true_arr.shape} and {y_pred_arr.shape}."
        )
    if y_true_arr.size == 0:
        raise ModelingError("Cannot compute metrics on empty prediction arrays.")

    num_classes = len(emotion_labels)
    label_indices = list(range(num_classes))

    prec, rec, f1, supp = precision_recall_fscore_support(
        y_true_arr,
        y_pred_arr,
        labels=label_indices,
        zero_division=0,
    )
    cm = confusion_matrix(y_true_arr, y_pred_arr, labels=label_indices)

    present_classes = set(int(c) for c in np.unique(y_true_arr))
    roc_auc_macro: float | None = None
    roc_auc_weighted: float | None = None
    roc_auc_status = "not_available: model does not provide class probabilities"

    if y_proba is not None:
        proba = np.asarray(y_proba, dtype=np.float64)
        if proba.shape != (y_true_arr.shape[0], num_classes):
            roc_auc_status = (
                f"invalid: probability shape {proba.shape} != {(y_true_arr.shape[0], num_classes)}"
            )
        elif not np.all(np.isfinite(proba)):
            roc_auc_status = "invalid: non-finite probabilities"
        elif present_classes != set(label_indices):
            missing = sorted(emotion_labels[i] for i in set(label_indices) - present_classes)
            roc_auc_status = f"invalid: evaluation split missing classes {missing}"
        elif not np.allclose(np.sum(proba, axis=1), 1.0, atol=1e-2):
            roc_auc_status = "invalid: probability rows do not sum to 1"
        else:
            roc_auc_macro = float(
                roc_auc_score(
                    y_true_arr,
                    proba,
                    labels=label_indices,
                    multi_class="ovr",
                    average="macro",
                )
            )
            roc_auc_weighted = float(
                roc_auc_score(
                    y_true_arr,
                    proba,
                    labels=label_indices,
                    multi_class="ovr",
                    average="weighted",
                )
            )
            roc_auc_status = "computed_ovr"

    per_class = {
        emotion_labels[idx]: {
            "precision": round(float(prec[idx]), 6),
            "recall": round(float(rec[idx]), 6),
            "f1": round(float(f1[idx]), 6),
            "support": int(supp[idx]),
        }
        for idx in label_indices
    }

    return {
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred_arr)), 6),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true_arr, y_pred_arr)), 6),
        "macro_precision": round(
            float(
                precision_score(
                    y_true_arr,
                    y_pred_arr,
                    labels=label_indices,
                    average="macro",
                    zero_division=0,
                )
            ),
            6,
        ),
        "macro_recall": round(
            float(
                recall_score(
                    y_true_arr,
                    y_pred_arr,
                    labels=label_indices,
                    average="macro",
                    zero_division=0,
                )
            ),
            6,
        ),
        "macro_f1": round(
            float(
                f1_score(
                    y_true_arr,
                    y_pred_arr,
                    labels=label_indices,
                    average="macro",
                    zero_division=0,
                )
            ),
            6,
        ),
        "weighted_f1": round(
            float(
                f1_score(
                    y_true_arr,
                    y_pred_arr,
                    labels=label_indices,
                    average="weighted",
                    zero_division=0,
                )
            ),
            6,
        ),
        "roc_auc_ovr_macro": round(roc_auc_macro, 6) if roc_auc_macro is not None else None,
        "roc_auc_ovr_weighted": (
            round(roc_auc_weighted, 6) if roc_auc_weighted is not None else None
        ),
        "roc_auc_status": roc_auc_status,
        "per_class": per_class,
        "confusion_matrix": [[int(v) for v in row] for row in cm.tolist()],
        "sample_count": int(y_true_arr.shape[0]),
    }


def analyze_errors(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    emotion_labels: tuple[str, ...],
    actor_ids: np.ndarray | None = None,
    top_n_pairs: int = 10,
) -> dict[str, Any]:
    """Summarize commonly confused emotion pairs, weakest classes, and per-speaker variance."""
    y_true_arr = np.asarray(y_true, dtype=np.int64)
    y_pred_arr = np.asarray(y_pred, dtype=np.int64)
    metrics = evaluate_predictions(y_true_arr, y_pred_arr, emotion_labels)

    pair_counts: Counter[tuple[str, str]] = Counter()
    true_totals: Counter[str] = Counter()
    for t_idx, p_idx in zip(y_true_arr, y_pred_arr, strict=True):
        t_name = emotion_labels[int(t_idx)]
        p_name = emotion_labels[int(p_idx)]
        true_totals[t_name] += 1
        if t_idx != p_idx:
            pair_counts[(t_name, p_name)] += 1

    confused_pairs = [
        {
            "true_emotion": t_name,
            "predicted_emotion": p_name,
            "count": count,
            "share_of_true_class": round(count / true_totals[t_name], 4),
        }
        for (t_name, p_name), count in pair_counts.most_common(top_n_pairs)
    ]

    ranked_classes = sorted(
        (
            {
                "emotion": name,
                "precision": stats["precision"],
                "recall": stats["recall"],
                "f1": stats["f1"],
                "support": stats["support"],
            }
            for name, stats in metrics["per_class"].items()
        ),
        key=lambda item: (item["f1"], item["recall"], item["emotion"]),
    )

    per_actor: list[dict[str, Any]] = []
    if actor_ids is not None:
        actors_arr = np.asarray(actor_ids, dtype=object)
        if actors_arr.shape != y_true_arr.shape:
            raise ModelingError("actor_ids length must match y_true length.")
        for actor_id in sorted({str(a) for a in actors_arr}):
            mask = actors_arr == actor_id
            actor_metrics = evaluate_predictions(
                y_true_arr[mask],
                y_pred_arr[mask],
                emotion_labels,
            )
            per_actor.append(
                {
                    "actor_id": actor_id,
                    "sample_count": int(np.sum(mask)),
                    "accuracy": actor_metrics["accuracy"],
                    "balanced_accuracy": actor_metrics["balanced_accuracy"],
                    "macro_f1": actor_metrics["macro_f1"],
                }
            )

    return {
        "total_samples": int(y_true_arr.shape[0]),
        "total_errors": int(np.sum(y_true_arr != y_pred_arr)),
        "error_rate": round(float(np.mean(y_true_arr != y_pred_arr)), 6),
        "top_confused_pairs": confused_pairs,
        "classes_ranked_by_f1_asc": ranked_classes,
        "per_actor_validation": per_actor,
    }
