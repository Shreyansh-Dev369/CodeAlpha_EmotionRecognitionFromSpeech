"""Research figures for Phase 5 deep learning experiments using SpeechSense light tokens."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from speechsense.evaluation.plots import (
    LIGHT_ACCENT,
    LIGHT_BG,
    LIGHT_INK,
    LIGHT_SECONDARY,
    _apply_style,
    plot_validation_confusion_matrix,
)

MODEL_COLORS = {
    "dummy": "#8F8A7F",
    "random_forest": "#355C7D",
    "svm": "#4E6110",
    "cnn": "#A35A4C",
    "lstm": "#6C5B7B",
}


def plot_training_curves(
    model_histories: dict[str, dict[str, Any]],
    output_path: Path,
) -> Path:
    """Plot train/val loss and validation Macro F1 curves for CNN and LSTM runs."""
    _apply_style()
    fig, (ax_loss, ax_f1) = plt.subplots(1, 2, figsize=(12.2, 4.8), dpi=160)

    for model_type, payload in model_histories.items():
        hist = payload["history"]
        epochs = [row["epoch"] for row in hist]
        tr_loss = [row["train_loss"] for row in hist]
        val_loss = [row["val_loss"] for row in hist]
        val_f1 = [row["val_macro_f1"] for row in hist]
        best_ep = int(payload["best_epoch"])
        color = MODEL_COLORS.get(model_type, LIGHT_INK)
        label = model_type.upper()

        ax_loss.plot(
            epochs, tr_loss, color=color, linestyle="--", linewidth=1.6, label=f"{label} tr"
        )
        ax_loss.plot(
            epochs, val_loss, color=color, linestyle="-", linewidth=2.0, label=f"{label} val"
        )
        ax_f1.plot(epochs, val_f1, color=color, linewidth=2.0, label=f"{label} (best ep {best_ep})")
        best_row = next((r for r in hist if int(r["epoch"]) == best_ep), None)
        if best_row is not None:
            ax_f1.scatter(
                [best_ep],
                [best_row["val_macro_f1"]],
                color=color,
                s=46,
                edgecolor=LIGHT_INK,
                linewidth=0.8,
                zorder=5,
            )

    ax_loss.set_xlabel("Epoch")
    ax_loss.set_ylabel("Cross-entropy loss")
    ax_loss.set_title("Training & Validation Loss")
    ax_loss.grid(axis="both", linestyle="--", alpha=0.7)
    ax_loss.spines["top"].set_visible(False)
    ax_loss.spines["right"].set_visible(False)
    ax_loss.legend(frameon=False, fontsize=8.5, ncol=2)

    ax_f1.set_xlabel("Epoch")
    ax_f1.set_ylabel("Validation Macro F1")
    ax_f1.set_title("Validation Macro F1 Trajectory")
    ax_f1.set_ylim(0.0, 1.0)
    ax_f1.grid(axis="both", linestyle="--", alpha=0.7)
    ax_f1.spines["top"].set_visible(False)
    ax_f1.spines["right"].set_visible(False)
    ax_f1.legend(frameon=False, fontsize=8.5, loc="lower right")

    fig.suptitle(
        "Deep Learning Training Curves (Speaker-Independent Split, Test Untouched)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    fig.savefig(output_path, facecolor=LIGHT_BG)
    plt.close(fig)
    return output_path


def plot_classical_vs_deep_comparison(
    rows: list[dict[str, Any]],
    output_path: Path,
) -> Path:
    """Horizontal bar comparison of validation Macro F1 and Balanced Accuracy across families."""
    _apply_style()
    ordered = sorted(rows, key=lambda r: r["macro_f1"])
    names = [r["label"] for r in ordered]
    f1s = [r["macro_f1"] for r in ordered]
    bals = [r["balanced_accuracy"] for r in ordered]
    colors = [MODEL_COLORS.get(r["family"], LIGHT_ACCENT) for r in ordered]

    fig, ax = plt.subplots(figsize=(9.8, 4.6), dpi=160)
    y = np.arange(len(names))
    bars = ax.barh(y, f1s, color=colors, height=0.62, alpha=0.92, label="Macro F1")
    ax.scatter(bals, y, color=LIGHT_INK, marker="D", s=34, zorder=4, label="Balanced Accuracy")

    max_val = max(max(f1s), max(bals))
    for bar, f1, bal in zip(bars, f1s, bals, strict=True):
        ax.text(
            min(max(f1, bal) + 0.016, 0.99),
            bar.get_y() + bar.get_height() / 2.0,
            f"F1 {f1:.3f}  |  BA {bal:.3f}",
            va="center",
            ha="left",
            fontsize=8.2,
            color=LIGHT_INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel("Validation score (test partition untouched)")
    ax.set_xlim(0.0, min(1.0, max_val + 0.24))
    ax.set_title("Validation Comparison — Classical Baselines vs CNN & LSTM")
    ax.grid(axis="x", linestyle="--", alpha=0.75)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=8.5)

    ax.text(
        0.0,
        -0.19,
        "All models evaluated on speaker-independent validation split (n=240, 4 held-out actors).",
        transform=ax.transAxes,
        fontsize=8,
        color=LIGHT_SECONDARY,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, facecolor=LIGHT_BG)
    plt.close(fig)
    return output_path


def generate_deep_learning_plots(
    model_results: dict[str, dict[str, Any]],
    classical_summary: dict[str, Any] | None,
    emotion_labels: tuple[str, ...],
    output_dir: Path,
) -> list[Path]:
    """Create training curves, model-family comparison, and per-model confusion matrices."""
    paths: list[Path] = []
    paths.append(plot_training_curves(model_results, output_dir / "01_training_curves.png"))

    comp_rows: list[dict[str, Any]] = []
    if classical_summary and "family_best" in classical_summary:
        fam_labels = {
            "dummy": "Dummy (stratified)",
            "random_forest": "Best RF (MFCC summary)",
            "svm": "Best SVM (MFCC summary)",
        }
        for fam, label in fam_labels.items():
            if fam in classical_summary["family_best"]:
                vm = classical_summary["family_best"][fam]["validation_metrics"]
                comp_rows.append(
                    {
                        "label": label,
                        "family": fam,
                        "macro_f1": float(vm["macro_f1"]),
                        "balanced_accuracy": float(vm["balanced_accuracy"]),
                    }
                )
    for model_type, res in model_results.items():
        vm = res["validation_metrics"]
        label = "CNN (Log-Mel spectrogram)" if model_type == "cnn" else "LSTM (MFCC sequence)"
        comp_rows.append(
            {
                "label": label,
                "family": model_type,
                "macro_f1": float(vm["macro_f1"]),
                "balanced_accuracy": float(vm["balanced_accuracy"]),
            }
        )

    paths.append(
        plot_classical_vs_deep_comparison(
            comp_rows,
            output_dir / "02_classical_vs_dl_macro_f1.png",
        )
    )

    for model_type, res in model_results.items():
        vm = res["validation_metrics"]
        idx = "03" if model_type == "cnn" else "04"
        paths.append(
            plot_validation_confusion_matrix(
                cm=vm["confusion_matrix"],
                emotion_labels=emotion_labels,
                model_name=f"{model_type.upper()} (best ep {res['best_epoch']})",
                macro_f1=float(vm["macro_f1"]),
                output_path=output_dir / f"{idx}_{model_type}_val_confusion_matrix.png",
            )
        )
    return paths
