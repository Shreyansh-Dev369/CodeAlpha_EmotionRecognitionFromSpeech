"""SpeechSense — Editorial Audio Laboratory Streamlit application.

Third-party UI and audio imports remain lazy inside ``main()`` so foundation
module-import checks stay green in minimal CI environments.
"""

from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path
from typing import Any


def _ensure_src_on_path() -> None:
    """Allow ``streamlit run app/streamlit_app.py`` to run without PYTHONPATH=src."""
    repo_root = Path(__file__).resolve().parents[1]
    root_str = str(repo_root)
    if importlib.util.find_spec("app") is None and repo_root.is_dir() and root_str not in sys.path:
        sys.path.insert(0, root_str)
    src_dir = repo_root / "src"
    src_str = str(src_dir)
    if (
        importlib.util.find_spec("speechsense") is None
        and src_dir.is_dir()
        and src_str not in sys.path
    ):
        sys.path.insert(0, src_str)


def _init_session_state(st: Any) -> None:
    defaults: dict[str, object] = {
        "ss_upload_key": 0,
        "ss_active_sha": None,
        "ss_validated_upload": None,
        "ss_analysis_bundle": None,
        "ss_validation_error": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


def _clear_active_audio(st: Any) -> None:
    st.session_state["ss_active_sha"] = None
    st.session_state["ss_validated_upload"] = None
    st.session_state["ss_analysis_bundle"] = None
    st.session_state["ss_validation_error"] = None
    st.session_state["ss_upload_key"] = int(st.session_state["ss_upload_key"]) + 1


def _render_analyze_workspace(st: Any, predictor: Any) -> None:
    from app.components import (
        render_audio_metadata,
        render_empty_state,
        render_error_box,
        render_prediction_and_visuals,
    )
    from app.service import analyze_uploaded_audio
    from app.validation import (
        MAX_DURATION_SECONDS,
        MAX_UPLOAD_BYTES,
        SUPPORTED_UPLOAD_TYPES,
        format_file_size,
        validate_uploaded_audio,
    )
    from speechsense.exceptions import AudioProcessingError, ModelingError

    rail_col, stage_col = st.columns([1.0, 2.25], gap="large")

    with rail_col:
        st.markdown('<p class="ss-panel-label">Audio Input</p>', unsafe_allow_html=True)
        uploaded_file = st.file_uploader(
            "Upload speech audio",
            type=SUPPORTED_UPLOAD_TYPES,
            accept_multiple_files=False,
            key=f"ss_uploader_{st.session_state['ss_upload_key']}",
            help=(
                f"Primary format: WAV (also FLAC, OGG). Max {format_file_size(MAX_UPLOAD_BYTES)}, "
                f"max {MAX_DURATION_SECONDS:.1f} s. Processed in memory only."
            ),
            label_visibility="collapsed",
        )
        st.caption(
            f"WAV (primary), FLAC, or OGG · ≤ {format_file_size(MAX_UPLOAD_BYTES)} · "
            f"≤ {MAX_DURATION_SECONDS:.1f} s · never stored."
        )

        # Validate new uploads once per unique SHA-256 to prevent duplicate work on rerenders.
        if uploaded_file is not None:
            reported_size = getattr(uploaded_file, "size", None)
            if isinstance(reported_size, int) and reported_size > MAX_UPLOAD_BYTES:
                st.session_state["ss_active_sha"] = None
                st.session_state["ss_analysis_bundle"] = None
                st.session_state["ss_validated_upload"] = None
                st.session_state["ss_validation_error"] = (
                    f"File exceeds the {format_file_size(MAX_UPLOAD_BYTES)} upload limit "
                    f"({format_file_size(reported_size)})."
                )
            else:
                raw_bytes = uploaded_file.getvalue()
                cur_sha = hashlib.sha256(raw_bytes).hexdigest()
                prev_sha = st.session_state["ss_active_sha"]
                if cur_sha != prev_sha:
                    st.session_state["ss_active_sha"] = cur_sha
                    st.session_state["ss_analysis_bundle"] = None
                    st.session_state["ss_validation_error"] = None
                    try:
                        st.session_state["ss_validated_upload"] = validate_uploaded_audio(
                            uploaded_file.name, raw_bytes
                        )
                    except AudioProcessingError as exc:
                        st.session_state["ss_validated_upload"] = None
                        st.session_state["ss_validation_error"] = str(exc)
                elif (
                    st.session_state["ss_validated_upload"] is None
                    and st.session_state["ss_validation_error"] is None
                ):
                    try:
                        st.session_state["ss_validated_upload"] = validate_uploaded_audio(
                            uploaded_file.name, raw_bytes
                        )
                    except AudioProcessingError as exc:
                        st.session_state["ss_validation_error"] = str(exc)
        # Active audio & analysis remain intact across navigation tab switches until cleared.

        active_upload = st.session_state["ss_validated_upload"]
        err_msg: str | None = st.session_state["ss_validation_error"]

        if err_msg:
            render_error_box(err_msg)
            st.button(
                "Clear file",
                type="secondary",
                width="stretch",
                on_click=lambda: _clear_active_audio(st),
            )
        elif active_upload is not None:
            ext = active_upload.filename.rsplit(".", 1)[-1].lower()
            st.audio(active_upload.raw_bytes, format=f"audio/{ext}")
            bundle = st.session_state["ss_analysis_bundle"]
            analyze_clicked = st.button(
                "Analyze audio" if bundle is None else "Analysis complete",
                type="primary",
                width="stretch",
                disabled=(bundle is not None),
            )
            if analyze_clicked and bundle is None:
                with st.spinner("Extracting acoustic features and scoring on CPU..."):
                    try:
                        st.session_state["ss_analysis_bundle"] = analyze_uploaded_audio(
                            predictor, active_upload
                        )
                    except (AudioProcessingError, ModelingError) as exc:
                        st.session_state["ss_validation_error"] = str(exc)
                        st.rerun()

            render_audio_metadata(active_upload)
            st.button(
                "Replace or remove audio",
                type="secondary",
                width="stretch",
                on_click=lambda: _clear_active_audio(st),
            )

    with stage_col:
        bundle = st.session_state["ss_analysis_bundle"]
        active_upload = st.session_state["ss_validated_upload"]
        if bundle is not None:
            render_prediction_and_visuals(bundle)
        elif active_upload is not None:
            st.markdown(
                """
                <section class="ss-empty" aria-label="Ready to analyze">
                  <h2 class="ss-empty-title">Audio validated — ready for acoustic analysis</h2>
                  <p class="ss-empty-copy">
                    Preview playback in the control rail, then select <strong>Analyze audio</strong>
                    to extract MFCC features and inspect the waveform, Log-Mel spectrogram, and
                    eight-class model score distribution.
                  </p>
                </section>
                """,
                unsafe_allow_html=True,
            )
        else:
            render_empty_state()


def main() -> None:
    """Entrypoint for the SpeechSense Streamlit application."""
    _ensure_src_on_path()
    try:
        import streamlit as st
    except ImportError as exc:
        raise ImportError(
            "Streamlit is not installed. Install app dependencies with "
            '`pip install -r requirements.txt` or `pip install -e ".[app]"`.'
        ) from exc

    from app.components import (
        render_error_box,
        render_header,
        render_model_overview_page,
        render_responsible_use_notice,
    )
    from app.service import load_evaluation_summary, load_predictor_uncached
    from app.theme import CUSTOM_CSS
    from speechsense.exceptions import ModelingError

    st.set_page_config(
        page_title="SpeechSense — Audio Emotion Laboratory",
        layout="wide",
        initial_sidebar_state="collapsed",
    )
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _init_session_state(st)

    try:
        cached_loader = st.cache_resource(show_spinner=False)(load_predictor_uncached)
        predictor = cached_loader()
        model_name = str(predictor.manifest.get("model_name"))
    except ModelingError as exc:
        render_header(model_ready=False)
        render_error_box(str(exc))
        render_responsible_use_notice()
        return

    render_header(model_ready=True, model_name=model_name)

    page = st.radio(
        "Navigation",
        options=("Analyze Audio", "Model & Limitations"),
        horizontal=True,
        label_visibility="collapsed",
        key="ss_nav_page",
    )

    if page == "Analyze Audio":
        _render_analyze_workspace(st, predictor)
    else:
        eval_summary = load_evaluation_summary()
        render_model_overview_page(predictor.manifest, eval_summary)

    render_responsible_use_notice()


if __name__ == "__main__":
    main()
