"""Research visualizations for classical ML baselines using SpeechSense light tokens."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Companion Report / Print Light palette from docs/DESIGN_SYSTEM.md
LIGHT_BG = "#F6F3EC"
LIGHT_PANEL = "#FFFFFF"
LIGHT_INK = "#16191B"
LIGHT_SECONDARY = "#4C5256"
LIGHT_GRID = "#D7D2C7"
LIGHT_ACCENT = "#4E6110"

SERIES_PALETTE = {
    "train": "#355C7D",
    "val": "#4E6110",
    "test": "#A35A4C",
    "precision": "#355C7D",
    "recall": "#B87A2A",
    "f1": "#4E6110",
    "dummy": "#8F8A7F",
    "svm": "#4E6110",
    "random_forest": "#355C7D",
}


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": LIGHT_BG,
            "axes.facecolor": LIGHT_PANEL,
            "axes.edgecolor": LIGHT_GRID,
            "axes.labelcolor": LIGHT_INK,
            "text.color": LIGHT_INK,
            "xtick.color": LIGHT_SECONDARY,
            "ytick.color": LIGHT_SECONDARY,
            "font.family": "DejaVu Sans",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "grid.color": LIGHT_GRID,
            "grid.linewidth": 0.7,
        }
    )


def plot_emotion_distribution_by_partition(
    split_summary: dict[str, Any],
    emotion_labels: tuple[str, ...],
    output_path: Path,
) -> Path:
    """Bar chart of sample counts per emotion across train, validation, and test partitions."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(10.5, 5.2), dpi=160)
    x = np.arange(len(emotion_labels))
    width = 0.26

    part_labels = {
        "train": f"Train ({split_summary['actor_counts']['train']} actors, "
        f"n={split_summary['sample_counts']['train']})",
        "val": f"Validation ({split_summary['actor_counts']['val']} actors, "
        f"n={split_summary['sample_counts']['val']})",
        "test": f"Test reserved ({split_summary['actor_counts']['test']} actors, "
        f"n={split_summary['sample_counts']['test']})",
    }

    for offset, part in ((-width, "train"), (0.0, "val"), (width, "test")):
        counts = [
            split_summary["class_counts_by_partition"][part][label] for label in emotion_labels
        ]
        bars = ax.bar(
            x + offset,
            counts,
            width=width,
            label=part_labels[part],
            color=SERIES_PALETTE[part],
            edgecolor="none",
        )
        for bar, count in zip(bars, counts, strict=True):
            ax.text(
                bar.get_x() + bar.get_width() / 2.0,
                bar.get_height() + 1.5,
                str(count),
                ha="center",
                va="bottom",
                fontsize=7.5,
                color=LIGHT_SECONDARY,
            )

    ax.set_xticks(x)
    ax.set_xticklabels([label.capitalize() for label in emotion_labels])
    ax.set_ylabel("Recording count")
    ax.set_title(
        f"RAVDESS Emotion Distribution Across Speaker-Independent Partitions "
        f"(split_id={split_summary['split_id']})"
    )
    ax.set_ylim(0, max(split_summary["class_counts_by_partition"]["train"].values()) * 1.2)
    ax.grid(axis="y", linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, loc="upper right", fontsize=8.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, facecolor=LIGHT_BG)
    plt.close(fig)
    return output_path


def plot_validation_macro_f1_comparison(
    all_results: list[dict[str, Any]],
    selected_name: str,
    output_path: Path,
) -> Path:
    """Horizontal bar comparison of validation Macro F1 across all evaluated candidates."""
    _apply_style()
    ordered = sorted(all_results, key=lambda r: r["validation_metrics"]["macro_f1"])
    names = [r["name"] for r in ordered]
    macro_f1s = [r["validation_metrics"]["macro_f1"] for r in ordered]
    bal_accs = [r["validation_metrics"]["balanced_accuracy"] for r in ordered]
    colors = [
        LIGHT_ACCENT if r["name"] == selected_name else SERIES_PALETTE.get(r["family"], "#666666")
        for r in ordered
    ]

    fig, ax = plt.subplots(figsize=(10.2, 6.2), dpi=160)
    y = np.arange(len(names))
    bars = ax.barh(y, macro_f1s, color=colors, height=0.68, alpha=0.9, label="Macro F1")
    ax.scatter(
        bal_accs,
        y,
        color=LIGHT_INK,
        marker="D",
        s=26,
        zorder=4,
        label="Balanced Accuracy",
    )

    for bar, r, score, bal in zip(bars, ordered, macro_f1s, bal_accs, strict=True):
        suffix = "  [SELECTED]" if r["name"] == selected_name else ""
        label_x = max(score, bal) + 0.015
        ax.text(
            min(label_x, 0.99),
            bar.get_y() + bar.get_height() / 2.0,
            f"F1 {score:.3f}{suffix}",
            va="center",
            ha="left",
            fontsize=8,
            fontweight="bold" if r["name"] == selected_name else "normal",
            color=LIGHT_INK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlabel("Validation score (test partition untouched)")
    ax.set_xlim(0.0, min(1.0, max(max(macro_f1s), max(bal_accs)) + 0.16))
    ax.set_title("Classical Baseline Validation Comparison — Macro F1 & Balanced Accuracy")
    ax.grid(axis="x", linestyle="--", alpha=0.8)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Compact legend clarifying families + selected marker
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch

    legend_handles = [
        Patch(facecolor=SERIES_PALETTE["dummy"], label="Dummy"),
        Patch(facecolor=SERIES_PALETTE["svm"], label="SVM (RBF, scaled)"),
        Patch(facecolor=SERIES_PALETTE["random_forest"], label="Random Forest"),
        Line2D(
            [0],
            [0],
            marker="D",
            color="none",
            markerfacecolor=LIGHT_INK,
            markersize=5,
            label="Balanced Accuracy",
        ),
    ]
    ax.legend(handles=legend_handles, frameon=False, loc="lower right", fontsize=8.5)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, facecolor=LIGHT_BG)
    plt.close(fig)
    return output_path


def plot_validation_confusion_matrix(
    cm: list[list[int]],
    emotion_labels: tuple[str, ...],
    model_name: str,
    macro_f1: float,
    output_path: Path,
) -> Path:
    """Row-normalized confusion matrix annotated with raw counts and percentages."""
    _apply_style()
    matrix = np.asarray(cm, dtype=np.float64)
    row_sums = np.maximum(matrix.sum(axis=1, keepdims=True), 1.0)
    norm_matrix = matrix / row_sums

    fig, ax = plt.subplots(figsize=(8.6, 7.2), dpi=160)
    im = ax.imshow(norm_matrix, cmap="cividis", vmin=0.0, vmax=1.0, aspect="equal")
    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.04)
    cbar.set_label("Row-normalized recall", fontsize=9)

    display_labels = [label.capitalize() for label in emotion_labels]
    ticks = np.arange(len(display_labels))
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(display_labels, rotation=30, ha="right")
    ax.set_yticklabels(display_labels)
    ax.set_xlabel("Predicted emotion")
    ax.set_ylabel("True emotion")
    ax.set_title(
        f"Validation Confusion Matrix — {model_name} (Macro F1 = {macro_f1:.3f})\n"
        f"Speaker-independent validation set (n={int(matrix.sum())})"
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
    return output_path


def plot_per_class_metrics_comparison(
    selected_result: dict[str, Any],
    family_best_results: dict[str, dict[str, Any]],
    emotion_labels: tuple[str, ...],
    output_path: Path,
) -> Path:
    """Two-panel chart: selected model P/R/F1 and best-per-family F1 comparison."""
    _apply_style()
    fig, (ax_left, ax_right) = plt.subplots(1, 2, figsize=(12.6, 5.2), dpi=160, sharey=True)
    x = np.arange(len(emotion_labels))
    display_labels = [label.capitalize() for label in emotion_labels]

    # Left: Selected model Precision, Recall, F1
    w = 0.26
    sel_pc = selected_result["validation_metrics"]["per_class"]
    for offset, metric_key, title in (
        (-w, "precision", "Precision"),
        (0.0, "recall", "Recall"),
        (w, "f1", "F1-score"),
    ):
        vals = [sel_pc[label][metric_key] for label in emotion_labels]
        ax_left.bar(x + offset, vals, width=w, color=SERIES_PALETTE[metric_key], label=title)

    ax_left.set_xticks(x)
    ax_left.set_xticklabels(display_labels, rotation=28, ha="right")
    ax_left.set_ylabel("Validation score")
    ax_left.set_ylim(0.0, 1.12)
    ax_left.set_title(f"Selected Model: {selected_result['name']}")
    ax_left.grid(axis="y", linestyle="--", alpha=0.8)
    ax_left.set_axisbelow(True)
    ax_left.spines["top"].set_visible(False)
    ax_left.spines["right"].set_visible(False)
    ax_left.legend(frameon=False, loc="upper left", fontsize=8.5)

    # Right: Best-per-family F1 comparison
    families = [fam for fam in ("dummy", "svm", "random_forest") if fam in family_best_results]
    fam_width = 0.26
    offsets = np.linspace(-fam_width, fam_width, len(families)) if len(families) > 1 else [0.0]
    fam_names = {"dummy": "Dummy", "svm": "Best SVM", "random_forest": "Best RF"}
    for offset, fam in zip(offsets, families, strict=True):
        pc = family_best_results[fam]["validation_metrics"]["per_class"]
        vals = [pc[label]["f1"] for label in emotion_labels]
        ax_right.bar(
            x + offset,
            vals,
            width=fam_width,
            color=SERIES_PALETTE[fam],
            label=f"{fam_names[fam]} ({family_best_results[fam]['name']})",
        )

    ax_right.set_xticks(x)
    ax_right.set_xticklabels(display_labels, rotation=28, ha="right")
    ax_right.set_title("Per-Class F1 Comparison Across Model Families")
    ax_right.grid(axis="y", linestyle="--", alpha=0.8)
    ax_right.set_axisbelow(True)
    ax_right.spines["top"].set_visible(False)
    ax_right.spines["right"].set_visible(False)
    ax_right.legend(frameon=False, loc="upper left", fontsize=7.5)

    fig.suptitle(
        "Validation Per-Class Performance Breakdown (Speaker-Independent Split)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.95))
    fig.savefig(output_path, facecolor=LIGHT_BG)
    plt.close(fig)
    return output_path


def generate_baseline_plots(
    split_summary: dict[str, Any],
    all_results: list[dict[str, Any]],
    family_best_results: dict[str, dict[str, Any]],
    selected_result: dict[str, Any],
    emotion_labels: tuple[str, ...],
    output_dir: Path,
) -> list[Path]:
    """Generate the four non-redundant classical baseline research figures."""
    return [
        plot_emotion_distribution_by_partition(
            split_summary,
            emotion_labels,
            output_dir / "01_emotion_distribution_by_partition.png",
        ),
        plot_validation_macro_f1_comparison(
            all_results,
            selected_result["name"],
            output_dir / "02_validation_macro_f1_comparison.png",
        ),
        plot_validation_confusion_matrix(
            selected_result["validation_metrics"]["confusion_matrix"],
            emotion_labels,
            selected_result["name"],
            selected_result["validation_metrics"]["macro_f1"],
            output_dir / "03_validation_confusion_matrix_selected.png",
        ),
        plot_per_class_metrics_comparison(
            selected_result,
            family_best_results,
            emotion_labels,
            output_dir / "04_per_class_metrics_comparison.png",
        ),
    ]
