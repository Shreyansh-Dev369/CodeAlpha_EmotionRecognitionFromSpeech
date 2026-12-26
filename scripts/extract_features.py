"""CLI to extract cached MFCC, log-Mel, and optional acoustic features from RAVDESS."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from speechsense.audio import AudioPreprocessConfig, load_audio, preprocess_audio
from speechsense.config import get_settings
from speechsense.exceptions import SpeechSenseError
from speechsense.features import (
    FeaturePipelineConfig,
    OptionalAcousticConfig,
    extract_features_from_processed,
    is_cache_entry_valid,
    load_feature_metadata,
    save_feature_bundle,
    save_feature_metadata,
)
from speechsense.utils import configure_logging


def _to_rel_posix(path: Path, base_dir: Path) -> str:
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.name


def _generate_diagnostics(
    sample_row: dict[str, str],
    project_root: Path,
    cfg: FeaturePipelineConfig,
    output_dir: Path,
) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    output_dir.mkdir(parents=True, exist_ok=True)
    audio_path = project_root / sample_row["relative_path"]
    raw_2d, orig_sr, orig_ch = load_audio(audio_path, cfg.audio)
    processed = preprocess_audio(audio_path, cfg.audio)
    feats = extract_features_from_processed(processed, cfg)

    bg, surface, ink, muted, accent = "#0F1214", "#161A1D", "#ECE7DC", "#B5B0A4", "#C6E05E"
    plt.rcParams.update(
        {
            "figure.facecolor": bg,
            "axes.facecolor": surface,
            "axes.edgecolor": "#2A3136",
            "axes.labelcolor": muted,
            "text.color": ink,
            "xtick.color": muted,
            "ytick.color": muted,
        }
    )

    stem = Path(sample_row["filename"]).stem
    saved: list[str] = []

    raw_mono = raw_2d[:, 0] if orig_ch == 1 else np.mean(raw_2d, axis=1)
    t_raw = np.arange(len(raw_mono)) / orig_sr
    t_proc = np.arange(len(processed.waveform)) / processed.sample_rate
    t_frames = np.arange(feats.log_mel.shape[1]) * cfg.mel.hop_length / processed.sample_rate
    label_desc = f"{sample_row['emotion_label']} | actor {sample_row['actor_id']} | {stem}"

    # 1. Original waveform
    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=140)
    ax.plot(t_raw, raw_mono, color=accent, linewidth=0.6)
    ax.set_title(f"Original waveform ({orig_sr} Hz, {orig_ch} ch) — {label_desc}", fontsize=10)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.grid(True, color="#2A3136", linewidth=0.5)
    p = output_dir / f"{stem}_01_waveform_original.png"
    fig.tight_layout()
    fig.savefig(p, facecolor=bg)
    plt.close(fig)
    saved.append(_to_rel_posix(p, project_root))

    # 2. Processed waveform
    fig, ax = plt.subplots(figsize=(9, 2.8), dpi=140)
    ax.plot(t_proc, processed.waveform, color=accent, linewidth=0.6)
    valid_end_s = processed.valid_sample_count / processed.sample_rate
    ax.axvline(valid_end_s, color="#D9A441", linestyle="--", linewidth=1.0, label="Valid end")
    ax.set_title(
        f"Processed waveform ({processed.sample_rate} Hz, mono, padded to "
        f"{cfg.audio.target_duration_seconds}s) — {label_desc}",
        fontsize=10,
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    ax.legend(facecolor=surface, edgecolor="#2A3136", labelcolor=ink, fontsize=8)
    ax.grid(True, color="#2A3136", linewidth=0.5)
    p = output_dir / f"{stem}_02_waveform_processed.png"
    fig.tight_layout()
    fig.savefig(p, facecolor=bg)
    plt.close(fig)
    saved.append(_to_rel_posix(p, project_root))

    # 3. MFCC heatmap
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=140)
    im = ax.imshow(
        feats.mfcc,
        aspect="auto",
        origin="lower",
        cmap="cividis",
        extent=[t_frames[0], t_frames[-1], 0, cfg.mfcc.n_mfcc],
    )
    ax.axvline(valid_end_s, color=accent, linestyle="--", linewidth=1.0)
    ax.set_title(f"MFCC matrix ({cfg.mfcc.n_mfcc} coefficients) — {label_desc}", fontsize=10)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("MFCC index")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Coefficient value", color=muted)
    p = output_dir / f"{stem}_03_mfcc.png"
    fig.tight_layout()
    fig.savefig(p, facecolor=bg)
    plt.close(fig)
    saved.append(_to_rel_posix(p, project_root))

    # 4. Log-Mel spectrogram
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=140)
    im = ax.imshow(
        feats.log_mel,
        aspect="auto",
        origin="lower",
        cmap="magma",
        extent=[t_frames[0], t_frames[-1], 0, cfg.mel.n_mels],
    )
    ax.axvline(valid_end_s, color=accent, linestyle="--", linewidth=1.0)
    ax.set_title(
        f"Log-Mel spectrogram ({cfg.mel.n_mels} bands, ref=1.0, top_db=None) — {label_desc}",
        fontsize=10,
    )
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Mel band index")
    cb = fig.colorbar(im, ax=ax, pad=0.02)
    cb.set_label("Power (dB)", color=muted)
    p = output_dir / f"{stem}_04_log_mel.png"
    fig.tight_layout()
    fig.savefig(p, facecolor=bg)
    plt.close(fig)
    saved.append(_to_rel_posix(p, project_root))

    return saved


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract MFCC, log-Mel, and optional acoustic features from validated RAVDESS."
    )
    parser.add_argument("--limit", type=int, default=None, help="Process only the first N records.")
    parser.add_argument("--force", action="store_true", help="Ignore existing cache entries.")
    parser.add_argument(
        "--normalize-amplitude",
        action="store_true",
        help="Enable optional peak normalization (disabled by default).",
    )
    parser.add_argument(
        "--no-optional-features",
        action="store_true",
        help="Disable optional RMS, ZCR, and spectral summary features.",
    )
    parser.add_argument(
        "--plot-diagnostics",
        action="store_true",
        help="Generate 4 diagnostic PNGs into gitignored artifacts/diagnostics/.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    logger = configure_logging(settings.log_level)

    manifest_path = settings.metadata_dir / "ravdess_speech_manifest.csv"
    if not manifest_path.is_file():
        logger.error("Canonical dataset manifest not found: %s", manifest_path)
        return 1

    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        valid_rows = [
            row for row in csv.DictReader(handle) if row.get("validation_status") == "valid"
        ]

    if not valid_rows:
        logger.error("Manifest contains no valid records to process.")
        return 1

    if args.limit is not None:
        if args.limit <= 0:
            logger.error("--limit must be a positive integer.")
            return 1
        target_rows = valid_rows[: args.limit]
    else:
        target_rows = valid_rows

    cfg = FeaturePipelineConfig(
        audio=AudioPreprocessConfig(normalize_amplitude=args.normalize_amplitude),
        optional=OptionalAcousticConfig(enabled=not args.no_optional_features),
    )
    fingerprint = cfg.fingerprint()
    metadata_path = settings.processed_data_dir / "feature_metadata.json"
    existing_records = load_feature_metadata(metadata_path)
    updated_records: dict[str, dict[str, Any]] = dict(existing_records)

    started = time.perf_counter()
    processed_count = 0
    cached_count = 0
    failed: list[dict[str, str]] = []
    sample_mfcc_shape: list[int] | None = None
    sample_log_mel_shape: list[int] | None = None
    sample_mfcc_summary_dim: int | None = None
    sample_opt_dim: int | None = None

    logger.info(
        "Starting feature extraction: target=%d config_fp=%s normalize=%s optional=%s",
        len(target_rows),
        fingerprint,
        cfg.audio.normalize_amplitude,
        cfg.optional.enabled,
    )

    for idx, row in enumerate(target_rows, start=1):
        filename = row["filename"]
        stem = Path(filename).stem
        source_hash = row["file_hash"]
        audio_path = settings.project_root / row["relative_path"]

        if not args.force and is_cache_entry_valid(
            settings.processed_data_dir, stem, existing_records.get(filename), source_hash, cfg
        ):
            cached_count += 1
            cached_entry = existing_records[filename]
            if sample_mfcc_shape is None:
                sample_mfcc_shape = cached_entry.get("mfcc_shape")
                sample_log_mel_shape = cached_entry.get("log_mel_shape")
                sample_mfcc_summary_dim = cached_entry.get("mfcc_summary_dim")
                sample_opt_dim = cached_entry.get("optional_summary_dim")
            continue

        try:
            processed = preprocess_audio(audio_path, cfg.audio)
            feats = extract_features_from_processed(processed, cfg)
            bundle_paths = save_feature_bundle(settings.processed_data_dir, stem, feats)

            sample_mfcc_shape = list(feats.mfcc.shape)
            sample_log_mel_shape = list(feats.log_mel.shape)
            sample_mfcc_summary_dim = int(feats.mfcc_summary.shape[0])
            sample_opt_dim = int(feats.optional_summary.shape[0])

            updated_records[filename] = {
                "filename": filename,
                "relative_path": row["relative_path"],
                "emotion_label": row["emotion_label"],
                "emotion_code": row["emotion_code"],
                "actor_id": row["actor_id"],
                "original_sample_rate": processed.original_sample_rate,
                "processed_sample_rate": processed.sample_rate,
                "original_channels": processed.original_channels,
                "original_duration_seconds": processed.original_duration_seconds,
                "original_sample_count": processed.original_sample_count,
                "valid_sample_count": processed.valid_sample_count,
                "processed_sample_count": processed.processed_sample_count,
                "valid_frames": feats.valid_frames,
                "was_downmixed": processed.was_downmixed,
                "was_resampled": processed.was_resampled,
                "was_normalized": processed.was_normalized,
                "was_padded": processed.was_padded,
                "was_truncated": processed.was_truncated,
                "mfcc_shape": sample_mfcc_shape,
                "log_mel_shape": sample_log_mel_shape,
                "mfcc_summary_dim": sample_mfcc_summary_dim,
                "optional_summary_dim": sample_opt_dim,
                "mfcc_path": _to_rel_posix(bundle_paths["mfcc"], settings.project_root),
                "log_mel_path": _to_rel_posix(bundle_paths["log_mel"], settings.project_root),
                "classical_path": _to_rel_posix(bundle_paths["classical"], settings.project_root),
                "mfcc_config": {
                    "n_mfcc": cfg.mfcc.n_mfcc,
                    "dct_type": cfg.mfcc.dct_type,
                    "norm": cfg.mfcc.norm,
                    "include_delta": cfg.mfcc.include_delta,
                },
                "mel_config": {
                    "n_mels": cfg.mel.n_mels,
                    "n_fft": cfg.mel.n_fft,
                    "hop_length": cfg.mel.hop_length,
                    "window": cfg.mel.window,
                    "log_ref": cfg.mel.log_ref,
                    "amin": cfg.mel.amin,
                    "top_db": cfg.mel.top_db,
                },
                "processing_status": "ok",
                "source_file_hash": source_hash,
                "config_fingerprint": fingerprint,
                "schema_version": cfg.schema_version,
            }
            processed_count += 1
        except SpeechSenseError as exc:
            logger.error("Failed processing %s: %s", filename, exc)
            failed.append({"filename": filename, "reason": str(exc)})
            updated_records[filename] = {
                "filename": filename,
                "actor_id": row["actor_id"],
                "processing_status": "failed",
                "error": str(exc),
                "source_file_hash": source_hash,
                "config_fingerprint": fingerprint,
                "schema_version": cfg.schema_version,
            }

        if idx % 200 == 0 or idx == len(target_rows):
            logger.info(
                "Progress %d/%d (processed=%d cached=%d failed=%d)",
                idx,
                len(target_rows),
                processed_count,
                cached_count,
                len(failed),
            )

    save_feature_metadata(metadata_path, updated_records, cfg)
    elapsed_s = round(time.perf_counter() - started, 2)

    diagnostic_files: list[str] = []
    if args.plot_diagnostics:
        diag_row = next(
            (r for r in target_rows if r["emotion_label"] == "angry" and r["actor_id"] == "01"),
            target_rows[0],
        )
        diag_dir = settings.artifacts_dir / "diagnostics"
        diagnostic_files = _generate_diagnostics(diag_row, settings.project_root, cfg, diag_dir)
        logger.info("Generated %d diagnostic plots under %s", len(diagnostic_files), diag_dir.name)

    report = {
        "schema_version": cfg.schema_version,
        "config_fingerprint": fingerprint,
        "config": cfg.to_dict(),
        "is_subset_run": args.limit is not None,
        "target_records": len(target_rows),
        "processed_records": processed_count,
        "cached_records": cached_count,
        "failed_records": len(failed),
        "failed_details": failed,
        "mfcc_shape": sample_mfcc_shape,
        "log_mel_shape": sample_log_mel_shape,
        "mfcc_summary_dim": sample_mfcc_summary_dim,
        "optional_summary_dim": sample_opt_dim,
        "elapsed_seconds": elapsed_s,
        "metadata_index": _to_rel_posix(metadata_path, settings.project_root),
        "diagnostic_plots": diagnostic_files,
        "timestamp_utc": datetime.now(UTC).isoformat(),
    }

    report_path = settings.metadata_dir / "feature_extraction_report.json"
    if args.limit is None:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Finished in %.2fs: processed=%d cached=%d failed=%d mfcc=%s log_mel=%s",
        elapsed_s,
        processed_count,
        cached_count,
        len(failed),
        sample_mfcc_shape,
        sample_log_mel_shape,
    )
    return 0 if not failed else 1


if __name__ == "__main__":
    sys.exit(main())
