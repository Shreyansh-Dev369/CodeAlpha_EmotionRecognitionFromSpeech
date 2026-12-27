"""Reusable editorial UI components for the SpeechSense Streamlit application."""

from __future__ import annotations

import html
import re
from typing import Any

import matplotlib.pyplot as plt
import streamlit as st

from app.service import AnalysisBundle, build_interpretation_note
from app.validation import ValidatedAudioUpload, format_file_size
from app.visualizations import (
    build_confidence_bar_figure,
    build_log_mel_figure,
    build_waveform_figure,
)

WAVEFORM_LOGO_SVG = (
    '<svg width="34" height="28" viewBox="0 0 34 28" fill="none" aria-hidden="true" '
    'xmlns="http://www.w3.org/2000/svg">'
    '<rect x="1" y="10" width="2.5" height="8" rx="1" fill="#8F8A7F"/>'
    '<rect x="6" y="6" width="2.5" height="16" rx="1" fill="#B5B0A4"/>'
    '<rect x="11" y="2" width="2.5" height="24" rx="1" fill="#C6E05E"/>'
    '<rect x="16" y="7" width="2.5" height="14" rx="1" fill="#ECE7DC"/>'
    '<rect x="21" y="4" width="2.5" height="20" rx="1" fill="#C6E05E"/>'
    '<rect x="26" y="9" width="2.5" height="10" rx="1" fill="#B5B0A4"/>'
    '<rect x="31" y="12" width="2" height="4" rx="1" fill="#8F8A7F"/>'
    "</svg>"
)


def _render_html(markup: str) -> None:
    """Collapse HTML onto one line so CommonMark never parses indentation as a code block."""
    compact = re.sub(r"\s+", " ", markup).strip()
    st.markdown(compact, unsafe_allow_html=True)


def render_header(model_ready: bool, model_name: str | None = None) -> None:
    """Render minimal top laboratory header with live model status."""
    status_label = (
        f"READY · {html.escape(model_name or 'model')}" if model_ready else "MODEL MISSING"
    )
    dot_style = "" if model_ready else ' style="background:#DF7A6B;"'
    _render_html(
        f'<header class="ss-header" role="banner">'
        f'<div class="ss-brand">{WAVEFORM_LOGO_SVG}'
        f'<div><h1 class="ss-brand-title">SpeechSense</h1>'
        f'<p class="ss-brand-sub">Speech Emotion Recognition and Audio Intelligence</p></div></div>'
        f'<div class="ss-status-tag" aria-label="Model status">'
        f'<span class="ss-dot"{dot_style}></span><span>{status_label}</span></div></header>'
    )


def render_empty_state() -> None:
    """Show a crisp laboratory empty state before any audio clip is uploaded."""
    _render_html(
        '<section class="ss-empty" aria-label="Awaiting audio upload">'
        '<svg width="260" height="42" viewBox="0 0 260 42" fill="none" aria-hidden="true" '
        'xmlns="http://www.w3.org/2000/svg">'
        '<line x1="0" y1="21" x2="260" y2="21" stroke="#2A3136" stroke-width="1"/>'
        '<path d="M0 21 H24 L30 15 L36 27 L42 9 L48 33 L54 18 L60 24 L66 13 L72 29 L78 21 '
        "H112 L118 16 L124 26 L130 6 L136 36 L142 12 L148 30 L154 21 "
        'H192 L198 17 L204 25 L210 14 L216 28 L222 21 H260" '
        'stroke="#C6E05E" stroke-opacity="0.6" stroke-width="1.35"/></svg>'
        '<h2 class="ss-empty-title">Upload a speech recording to inspect acoustic patterns</h2>'
        '<p class="ss-empty-copy">Select a short studio-clean speech clip in the control rail. '
        "SpeechSense validates the signal in memory, displays the real waveform and Log-Mel "
        "spectrogram, and scores eight acted RAVDESS emotion categories locally on CPU. "
        "Uploaded audio is never saved to disk.</p>"
        '<div class="ss-spec-list">'
        '<span class="ss-spec-chip">WAV / FLAC / OGG</span>'
        '<span class="ss-spec-chip">MAX 10 MB</span>'
        '<span class="ss-spec-chip">MAX 5.5 s</span>'
        '<span class="ss-spec-chip">LOCAL CPU INFERENCE</span></div></section>'
    )


def render_audio_metadata(upload: ValidatedAudioUpload) -> None:
    """Render concise tabular metadata for the active uploaded recording."""
    if upload.channels == 1:
        ch_text = "Mono (1 ch)"
    elif upload.channels == 2:
        ch_text = "Stereo (2 ch → mono)"
    else:
        ch_text = f"Multi-channel ({upload.channels} ch → mono)"
    safe_name = html.escape(upload.filename)
    size_text = html.escape(format_file_size(upload.file_size_bytes))
    _render_html(
        f'<div class="ss-panel"><p class="ss-panel-label">Active Signal</p>'
        f'<div class="ss-meta-grid">'
        f'<div class="ss-meta-item" style="grid-column: span 2;">'
        f'<span class="ss-meta-key">Filename</span>'
        f'<span class="ss-meta-val" title="{safe_name}">{safe_name}</span></div>'
        f'<div class="ss-meta-item"><span class="ss-meta-key">Duration</span>'
        f'<span class="ss-meta-val">{upload.duration_seconds:.2f} s</span></div>'
        f'<div class="ss-meta-item"><span class="ss-meta-key">Sample rate</span>'
        f'<span class="ss-meta-val">{upload.sample_rate:,} Hz</span></div>'
        f'<div class="ss-meta-item"><span class="ss-meta-key">Channels</span>'
        f'<span class="ss-meta-val">{html.escape(ch_text)}</span></div>'
        f'<div class="ss-meta-item"><span class="ss-meta-key">File size</span>'
        f'<span class="ss-meta-val">{size_text}</span></div>'
        f'<div class="ss-meta-item"><span class="ss-meta-key">Peak amplitude</span>'
        f'<span class="ss-meta-val">{upload.peak_amplitude:.4f}</span></div>'
        f'<div class="ss-meta-item"><span class="ss-meta-key">Encoding</span>'
        f'<span class="ss-meta-val">{html.escape(upload.subtype)}</span></div>'
        f"</div></div>"
    )


def render_error_box(message: str) -> None:
    """Render an accessible validation or loading error card."""
    _render_html(
        '<div class="ss-error" role="alert"><strong>Validation error:</strong> '
        f"{html.escape(message)}</div>"
    )


def render_prediction_and_visuals(bundle: AnalysisBundle) -> None:
    """Render top prediction readout, score chart, real waveform, and Log-Mel spectrogram."""
    pred = bundle.prediction
    note_text, is_ambiguous = build_interpretation_note(pred.class_scores, pred.predicted_label)

    _render_html(
        '<section class="ss-pred-box" aria-label="Predicted emotion category">'
        '<p class="ss-panel-label">Predicted Acoustic Category · Uncalibrated Model Output</p>'
        '<div class="ss-pred-row">'
        f'<h2 class="ss-pred-emotion">{html.escape(pred.predicted_label.capitalize())}'
        f'<span class="ss-pred-code">[{html.escape(pred.predicted_code)}]</span></h2>'
        f'<span class="ss-pred-score">{pred.model_confidence * 100.0:.1f}%</span></div>'
        f'<p class="ss-pred-note">{html.escape(note_text)}</p></section>'
    )

    if is_ambiguous:
        _render_html(
            '<div class="ss-caution" role="status">'
            "<strong>Low-margin caution:</strong> The top category score is close to competing "
            "classes. Uncalibrated confidence scores should not be read as certainty.</div>"
        )

    fig_scores = build_confidence_bar_figure(pred.class_scores, pred.predicted_label)
    st.pyplot(fig_scores, width="stretch")
    plt.close(fig_scores)
    st.caption(
        "Figure: Uncalibrated model scores across all eight RAVDESS categories "
        "(pairwise Platt scaling from the selected RBF SVM). Scores sum to 100%, "
        "not the probability that a speaker genuinely feels that emotion."
    )

    with st.expander("View exact score table", expanded=False):
        rows = [
            {
                "Category": label.capitalize(),
                "Code": f"{idx + 1:02d}",
                "Model score (%)": round(pred.class_scores[label] * 100.0, 2),
                "Rank": rank,
            }
            for rank, (label, _) in enumerate(
                sorted(pred.class_scores.items(), key=lambda kv: kv[1], reverse=True),
                start=1,
            )
            for idx, ref in enumerate(pred.model_metadata["emotion_labels"])
            if ref == label
        ]
        st.dataframe(rows, hide_index=True, width="stretch")

    _render_html('<p class="ss-panel-label" style="margin-top:0.85rem;">Signal Analysis</p>')
    fig_wav = build_waveform_figure(
        waveform_mono=bundle.processed.waveform,
        sample_rate=bundle.processed.sample_rate,
        valid_sample_count=bundle.processed.valid_sample_count,
    )
    st.pyplot(fig_wav, width="stretch")
    plt.close(fig_wav)

    fig_mel = build_log_mel_figure(
        log_mel=bundle.extracted.log_mel,
        valid_frames=bundle.extracted.valid_frames,
        sample_rate=bundle.processed.sample_rate,
        hop_length=bundle.hop_length,
    )
    st.pyplot(fig_mel, width="stretch")
    plt.close(fig_mel)
    st.caption(
        f"Preprocessed at {bundle.processed.sample_rate:,} Hz mono · "
        f"{bundle.extracted.valid_frames} active STFT frames · "
        f"CPU analysis time: {bundle.inference_ms:.1f} ms."
    )

    with st.expander("Technical details (model & preprocessing)", expanded=False):
        st.json(
            {
                "model_name": pred.model_metadata["model_name"],
                "model_type": pred.model_metadata["model_type"],
                "split_id": pred.model_metadata["split_id"],
                "feature_config_fingerprint": pred.model_metadata["feature_config_fingerprint"],
                "calibration_status": pred.model_metadata["calibration_status"],
                "audio_preprocessing": pred.audio_metadata,
                "inference_ms": bundle.inference_ms,
            }
        )


def render_model_overview_page(
    manifest: dict[str, Any],
    eval_summary: dict[str, Any] | None,
) -> None:
    """Render honest model specs, verified validation/test metrics, and limitations."""
    _render_html(
        '<div class="ss-panel"><p class="ss-panel-label">Active Model Specification</p>'
        '<p class="ss-section-heading">Selected Classical Baseline - RBF SVM on MFCC Summaries</p>'
        '<p class="ss-pred-note">SpeechSense locks the highest-scoring model from '
        "speaker-independent validation before running a single-pass evaluation on four "
        "held-out unseen speakers. No test data was used for model selection or tuning.</p></div>"
    )

    col_a, col_b, col_c = st.columns(3)
    with col_a:
        _render_html(
            '<div class="ss-panel"><p class="ss-panel-label">Selected Model</p>'
            f'<span class="ss-meta-val">{html.escape(str(manifest["model_name"]))}</span></div>'
        )
    with col_b:
        _render_html(
            '<div class="ss-panel"><p class="ss-panel-label">Split ID</p>'
            f'<span class="ss-meta-val">{html.escape(str(manifest["split_id"]))}</span></div>'
        )
    with col_c:
        _render_html(
            '<div class="ss-panel"><p class="ss-panel-label">Feature Dim</p>'
            f'<span class="ss-meta-val">{int(manifest["feature_dimension"])} MFCC stats</span>'
            "</div>"
        )

    if eval_summary is not None:
        _render_html('<p class="ss-panel-label">Verified Benchmark Results</p>')
        val_rows = [
            {
                "Model": row["display_name"],
                "Val Macro F1": round(float(row["validation_macro_f1"]), 4),
                "Val Balanced Acc": round(float(row["validation_balanced_accuracy"]), 4),
                "Val Accuracy": round(float(row["validation_accuracy"]), 4),
                "Val OvR ROC-AUC": round(float(row["validation_roc_auc_ovr_macro"]), 4),
            }
            for row in sorted(
                eval_summary["validation_comparison_table"],
                key=lambda r: float(r["validation_macro_f1"]),
                reverse=True,
            )
        ]
        st.dataframe(val_rows, hide_index=True, width="stretch")

        tm = eval_summary["selected_test_metrics"]
        cal = eval_summary["test_calibration_diagnostics"]
        _render_html(
            f'<div class="ss-panel"><p class="ss-panel-label">'
            f"Single-Pass Held-Out Test Summary (n={tm['sample_count']}, 4 unseen actors)</p>"
            f'<div class="ss-meta-grid-4">'
            f'<div class="ss-meta-item"><span class="ss-meta-key">Macro F1</span>'
            f'<span class="ss-meta-val">{tm["macro_f1"]:.4f}</span></div>'
            f'<div class="ss-meta-item"><span class="ss-meta-key">Balanced Acc</span>'
            f'<span class="ss-meta-val">{tm["balanced_accuracy"]:.4f}</span></div>'
            f'<div class="ss-meta-item"><span class="ss-meta-key">OvR ROC-AUC</span>'
            f'<span class="ss-meta-val">{tm["roc_auc_ovr_macro"]:.4f}</span></div>'
            f'<div class="ss-meta-item"><span class="ss-meta-key">ECE (uncal.)</span>'
            f'<span class="ss-meta-val">{cal["expected_calibration_error"]:.4f}</span></div>'
            f"</div></div>"
        )

    _render_html(
        '<div class="ss-panel"><p class="ss-panel-label">Known Limitations &amp; Licence</p>'
        '<p class="ss-pred-note">'
        "1. <strong>Dataset scope:</strong> Trained only on RAVDESS studio-acted North American "
        "English speech (24 adults, two fixed sentences). Generalization to noisy environments, "
        "spontaneous conversation, other languages, accents, or age groups is unproven.<br/>"
        "2. <strong>Weak classes &amp; calibration:</strong> On held-out test speakers, "
        "<code>sad</code> (F1 0.17) and <code>disgust</code> (F1 0.32) showed low recall, while "
        "mid-high confidence outputs (60%-90%) overstated empirical accuracy (40%-67%).<br/>"
        "3. <strong>Truncation sensitivity:</strong> Short or clipped utterances can shift "
        "predictions sharply compared with full spoken phrases.<br/>"
        "4. <strong>Licence:</strong> RAVDESS is licensed under <strong>CC BY-NC-SA 4.0</strong> "
        "(Livingstone &amp; Russo, 2018; Zenodo record 1188976). Review licence requirements "
        "before commercial use or public redistribution.</p></div>"
    )


def render_responsible_use_notice() -> None:
    """Render concise always-visible responsible-use disclaimer."""
    _render_html(
        '<div class="ss-disclaimer" role="contentinfo">'
        "<strong>Responsible-use notice:</strong> SpeechSense performs experimental acoustic "
        "pattern classification trained on acted RAVDESS studio speech. Predictions and confidence "
        "scores are <strong>not</strong> psychological assessments, medical diagnoses, or "
        "definitive measurements of a person's genuine emotional state. Uploaded audio is "
        "processed strictly in memory and is never stored permanently.</div>"
    )
