"""Editorial dark-laboratory Matplotlib visualizations for live uploaded audio."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from app.theme import COLORS, EMOTION_COLORS


def _apply_dark_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": COLORS["surface"],
            "axes.facecolor": COLORS["bg"],
            "axes.edgecolor": COLORS["border"],
            "axes.labelcolor": COLORS["text_secondary"],
            "text.color": COLORS["text_primary"],
            "xtick.color": COLORS["text_muted"],
            "ytick.color": COLORS["text_muted"],
            "font.family": "DejaVu Sans Mono",
            "font.size": 8.5,
            "axes.titlesize": 9.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.2,
            "grid.color": COLORS["border"],
            "grid.linewidth": 0.65,
        }
    )


def build_waveform_figure(
    waveform_mono: np.ndarray,
    sample_rate: int,
    valid_sample_count: int,
    title: str = "Waveform (mono, preprocessed)",
) -> plt.Figure:
    """Plot the actual uploaded mono waveform amplitude trace against time in seconds."""
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(7.6, 2.35), dpi=140)

    active = np.asarray(waveform_mono[:valid_sample_count], dtype=np.float32)
    # Downsample solely for rendering clarity on long waveforms while preserving peaks.
    max_points = 4000
    if active.shape[0] > max_points:
        step = int(np.ceil(active.shape[0] / max_points))
        trimmed = active[: (active.shape[0] // step) * step].reshape(-1, step)
        mins = trimmed.min(axis=1)
        maxs = trimmed.max(axis=1)
        t_axis = (np.arange(mins.shape[0]) * step) / float(sample_rate)
        ax.fill_between(t_axis, mins, maxs, color=COLORS["accent"], alpha=0.72, linewidth=0.0)
    else:
        t_axis = np.arange(active.shape[0]) / float(sample_rate)
        ax.plot(t_axis, active, color=COLORS["accent"], linewidth=0.85, alpha=0.92)

    duration_s = float(active.shape[0]) / float(sample_rate)
    peak = max(float(np.max(np.abs(active))) if active.size else 0.1, 0.05)
    y_lim = min(1.02, peak * 1.18)

    ax.axhline(0.0, color=COLORS["border"], linewidth=0.8, zorder=0)
    ax.set_xlim(0.0, max(duration_s, 0.1))
    ax.set_ylim(-y_lim, y_lim)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.set_title(title, loc="left", pad=7, color=COLORS["text_primary"])
    ax.grid(axis="x", linestyle=":", alpha=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.9)
    return fig


def build_log_mel_figure(
    log_mel: np.ndarray,
    valid_frames: int,
    sample_rate: int,
    hop_length: int,
    title: str = "Log-Mel Spectrogram (dB, fixed reference)",
) -> plt.Figure:
    """Plot the actual Log-Mel spectrogram produced by the preprocessing pipeline."""
    _apply_dark_style()
    fig, ax = plt.subplots(figsize=(7.6, 2.9), dpi=140)

    n_mels, total_frames = log_mel.shape
    end_idx = max(1, min(int(valid_frames), total_frames))
    active = np.asarray(log_mel[:, :end_idx], dtype=np.float32)
    duration_s = (end_idx * hop_length) / float(sample_rate)

    vmin = float(np.percentile(active, 5))
    vmax = float(np.max(active))
    if vmax <= vmin:
        vmax = vmin + 1.0

    im = ax.imshow(
        active,
        origin="lower",
        aspect="auto",
        extent=[0.0, max(duration_s, 0.1), 0, n_mels],
        cmap="magma",
        vmin=vmin,
        vmax=vmax,
        interpolation="nearest",
    )
    cbar = fig.colorbar(im, ax=ax, pad=0.02, aspect=22)
    cbar.set_label("dB", color=COLORS["text_muted"], fontsize=7.8)
    cbar.ax.yaxis.set_tick_params(color=COLORS["text_muted"], labelcolor=COLORS["text_muted"])
    cbar.outline.set_edgecolor(COLORS["border"])

    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mel band")
    ax.set_title(title, loc="left", pad=7, color=COLORS["text_primary"])
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.9)
    return fig


def build_confidence_bar_figure(
    class_scores: dict[str, float],
    predicted_label: str,
) -> plt.Figure:
    """Horizontal bar distribution of uncalibrated model scores for all 8 emotion classes."""
    _apply_style = _apply_dark_style
    _apply_style()
    ordered = sorted(class_scores.items(), key=lambda kv: kv[1])
    labels = [name.capitalize() for name, _ in ordered]
    scores = [float(val) for _, val in ordered]
    colors = [
        COLORS["accent"] if name == predicted_label else EMOTION_COLORS.get(name, "#8F8A7F")
        for name, _ in ordered
    ]

    fig, ax = plt.subplots(figsize=(7.6, 3.35), dpi=140)
    y = np.arange(len(labels))
    bars = ax.barh(y, scores, color=colors, height=0.62, alpha=0.93)

    for bar, (name, _), score in zip(bars, ordered, scores, strict=True):
        tag = "  [TOP]" if name == predicted_label else ""
        ax.text(
            min(score + 0.015, 0.99),
            bar.get_y() + bar.get_height() / 2.0,
            f"{score * 100.0:5.1f}%{tag}",
            va="center",
            ha="left",
            fontsize=8.0,
            fontweight="bold" if name == predicted_label else "normal",
            color=COLORS["text_primary"] if name == predicted_label else COLORS["text_secondary"],
        )

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8.5, color=COLORS["text_primary"])
    ax.set_xlim(0.0, min(1.06, max(max(scores), 0.35) + 0.22))
    ax.set_xlabel("Uncalibrated model score")
    ax.set_title(
        "Model Score Distribution Across All 8 RAVDESS Categories",
        loc="left",
        pad=7,
        color=COLORS["text_primary"],
    )
    ax.grid(axis="x", linestyle=":", alpha=0.7)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(pad=0.9)
    return fig
