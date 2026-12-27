"""Model loading, cached inference service, and evaluation metadata helpers."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.validation import ValidatedAudioUpload
from speechsense.audio.preprocessing import ProcessedAudio
from speechsense.config import get_settings
from speechsense.exceptions import ModelingError
from speechsense.features.extractors import ExtractedFeatures
from speechsense.inference.pipeline import AudioPredictionResult, SpeechSensePredictor


@dataclass(frozen=True)
class AnalysisBundle:
    """Single-pass result bundling prediction and real signal artifacts for display."""

    file_sha256: str
    prediction: AudioPredictionResult
    processed: ProcessedAudio
    extracted: ExtractedFeatures
    hop_length: int
    inference_ms: float


def get_final_artifact_paths(project_root: Path | None = None) -> tuple[Path, Path, Path]:
    """Return canonical paths to final model, manifest, and tracked evaluation summary."""
    settings = get_settings()
    root = settings.project_root if project_root is None else project_root
    model_path = root / "artifacts" / "final_model" / "model.joblib"
    manifest_path = root / "artifacts" / "final_model" / "model_manifest.json"
    eval_summary_path = root / "data" / "metadata" / "final_evaluation_summary.json"
    return model_path, manifest_path, eval_summary_path


def load_predictor_uncached(
    model_path: Path | None = None,
    manifest_path: Path | None = None,
) -> SpeechSensePredictor:
    """Load the packaged ``SpeechSensePredictor`` once from local trusted artifacts."""
    default_model, default_manifest, _ = get_final_artifact_paths()
    m_path = default_model if model_path is None else model_path
    cfg_path = default_manifest if manifest_path is None else manifest_path
    if not m_path.is_file() or not cfg_path.is_file():
        raise ModelingError(
            "Final packaged model artifact not found at artifacts/final_model/. "
            "Run Phase 6 packaging (`scripts/run_final_evaluation.py`) before launching the UI."
        )
    return SpeechSensePredictor(m_path, cfg_path)


def load_evaluation_summary(summary_path: Path | None = None) -> dict[str, Any] | None:
    """Load tracked Phase 6 evaluation summary JSON if available (never fabricates metrics)."""
    _, _, default_summary = get_final_artifact_paths()
    path = default_summary if summary_path is None else summary_path
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def analyze_uploaded_audio(
    predictor: SpeechSensePredictor,
    upload: ValidatedAudioUpload,
) -> AnalysisBundle:
    """Run single-pass preprocessing, feature extraction, and emotion prediction on CPU."""
    t0 = time.perf_counter()
    waveform = np.asarray(upload.waveform, dtype=np.float32)
    prediction, processed, extracted = predictor.analyze_waveform(
        waveform=waveform,
        sample_rate=upload.sample_rate,
        source_name=upload.filename,
    )
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return AnalysisBundle(
        file_sha256=upload.file_sha256,
        prediction=prediction,
        processed=processed,
        extracted=extracted,
        hop_length=int(predictor.feature_config.mel.hop_length),
        inference_ms=round(elapsed_ms, 1),
    )


def build_interpretation_note(
    class_scores: dict[str, float], predicted_label: str
) -> tuple[str, bool]:
    """Produce concise, honest acoustic score framing and a low-margin caution flag."""
    ordered = sorted(class_scores.items(), key=lambda kv: kv[1], reverse=True)
    top_label, top_score = ordered[0]
    runner_label, runner_score = ordered[1] if len(ordered) > 1 else ("", 0.0)
    margin = top_score - runner_score

    if top_score < 0.35 or margin < 0.10:
        note = (
            f"Close acoustic match: {top_label.capitalize()} ({top_score * 100:.1f}%) leads "
            f"{runner_label.capitalize()} ({runner_score * 100:.1f}%) by only "
            f"{margin * 100:.1f} percentage points. Treat this output as ambiguous."
        )
        return note, True

    note = (
        f"Acoustic features aligned most closely with acted RAVDESS {predicted_label} patterns "
        f"({top_score * 100:.1f}% uncalibrated score), ahead of {runner_label.capitalize()} "
        f"({runner_score * 100:.1f}%). Scores are model outputs, not true emotional probability."
    )
    return note, False
