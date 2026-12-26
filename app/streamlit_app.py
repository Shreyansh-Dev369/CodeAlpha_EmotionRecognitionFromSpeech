"""Minimal foundation entrypoint for the SpeechSense Streamlit app.

The full audio analysis interface is scheduled for a later development phase.
"""

from __future__ import annotations

from speechsense import __version__
from speechsense.config import EMOTION_LABELS


def main() -> None:
    """Render a minimal status view without loading unimplemented pipelines."""
    try:
        import streamlit as st
    except ImportError as exc:
        raise ImportError(
            "Streamlit is not installed. Install app dependencies with "
            '`pip install -r requirements.txt` or `pip install -e ".[app]"`.'
        ) from exc

    st.set_page_config(page_title="SpeechSense", layout="wide")
    st.title("SpeechSense")
    st.caption(f"Speech Emotion Recognition and Audio Intelligence · v{__version__}")
    st.info(
        "Foundation setup complete. Dataset ingestion, audio preprocessing, "
        "model training, and interactive inference are not implemented in this phase."
    )
    st.subheader("Target RAVDESS emotion categories")
    st.write(", ".join(label.capitalize() for label in EMOTION_LABELS))
    st.caption(
        "Educational acoustic pattern classification project, not a psychological diagnostic tool."
    )


if __name__ == "__main__":
    main()
