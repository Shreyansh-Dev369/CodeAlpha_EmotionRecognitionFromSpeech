"""Minimal inference wrapper for saved classical ML baseline artifacts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from speechsense.exceptions import ModelingError
from speechsense.models.classical import load_baseline_artifact


@dataclass(frozen=True)
class EmotionPrediction:
    """Single-clip prediction output from a classical SpeechSense baseline."""

    emotion_code: str
    emotion_label: str
    confidence: float | None
    probabilities: dict[str, float] | None
    model_type: str
    split_id: str


class ClassicalEmotionPredictor:
    """Reusable inference interface wrapping a saved Scikit-learn classical pipeline."""

    def __init__(self, model_path: Path, metadata_path: Path) -> None:
        self.model, self.metadata = load_baseline_artifact(model_path, metadata_path)
        self.feature_dimension = int(self.metadata["feature_dimension"])
        self.emotion_labels = tuple(str(x) for x in self.metadata["emotion_labels"])
        self.emotion_mapping: dict[str, str] = {
            str(k): str(v) for k, v in self.metadata["emotion_mapping"].items()
        }
        self._label_to_code = {v: k for k, v in self.emotion_mapping.items()}

    def predict_summary(self, mfcc_summary: np.ndarray) -> EmotionPrediction:
        """Predict emotion category from a single 1D aggregated MFCC feature vector."""
        vec = np.asarray(mfcc_summary, dtype=np.float32)
        if vec.ndim != 1:
            raise ModelingError(f"Expected 1D MFCC summary vector, got shape {vec.shape}.")
        if vec.shape[0] != self.feature_dimension:
            raise ModelingError(
                f"Feature dimension mismatch: expected {self.feature_dimension}, got {vec.shape[0]}"
            )
        if not np.all(np.isfinite(vec)):
            raise ModelingError("Input MFCC summary vector contains NaN or infinite values.")

        batch = vec.reshape(1, -1)
        pred_idx = int(self.model.predict(batch)[0])
        if not (0 <= pred_idx < len(self.emotion_labels)):
            raise ModelingError(f"Predicted class index out of bounds: {pred_idx}")
        pred_label = self.emotion_labels[pred_idx]
        pred_code = self._label_to_code.get(pred_label, f"{pred_idx + 1:02d}")

        probabilities: dict[str, float] | None = None
        confidence: float | None = None
        if hasattr(self.model, "predict_proba"):
            raw = np.asarray(self.model.predict_proba(batch)[0], dtype=np.float64)
            classes = np.asarray(self.model.named_steps["classifier"].classes_, dtype=np.int64)
            probs = np.zeros(len(self.emotion_labels), dtype=np.float64)
            for col_idx, cls_id in enumerate(classes):
                if 0 <= cls_id < len(self.emotion_labels):
                    probs[cls_id] = raw[col_idx]
            probabilities = {
                label: round(float(probs[i]), 6) for i, label in enumerate(self.emotion_labels)
            }
            confidence = round(float(probs[pred_idx]), 6)

        return EmotionPrediction(
            emotion_code=pred_code,
            emotion_label=pred_label,
            confidence=confidence,
            probabilities=probabilities,
            model_type=str(self.metadata["model_type"]),
            split_id=str(self.metadata["split_id"]),
        )

    def info(self) -> dict[str, Any]:
        """Return safe model metadata for downstream diagnostics."""
        return {
            "model_type": self.metadata["model_type"],
            "model_name": self.metadata.get("model_name"),
            "feature_dimension": self.feature_dimension,
            "emotion_labels": list(self.emotion_labels),
            "split_id": self.metadata["split_id"],
            "training_seed": self.metadata["training_seed"],
        }
