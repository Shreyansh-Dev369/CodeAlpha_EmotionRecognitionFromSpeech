"""Upload validation and in-memory audio decoding for the SpeechSense web app."""

from __future__ import annotations

import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf

from speechsense.exceptions import AudioProcessingError

SUPPORTED_UPLOAD_EXTENSIONS: tuple[str, ...] = (".wav", ".flac", ".ogg")
SUPPORTED_UPLOAD_TYPES: list[str] = ["wav", "flac", "ogg"]
MAX_UPLOAD_BYTES: int = 10 * 1024 * 1024  # 10 MB safety limit
MAX_DURATION_SECONDS: float = 5.5
MIN_PEAK_AMPLITUDE: float = 1e-5


@dataclass(frozen=True)
class ValidatedAudioUpload:
    """In-memory validated audio upload — never persisted to disk."""

    filename: str
    file_sha256: str
    file_size_bytes: int
    raw_bytes: bytes
    waveform: np.ndarray  # (samples,) mono or (samples, channels)
    sample_rate: int
    channels: int
    duration_seconds: float
    subtype: str
    peak_amplitude: float
    rms_amplitude: float


def compute_upload_sha256(raw_bytes: bytes) -> str:
    """Return a short deterministic SHA-256 fingerprint identifying an upload."""
    return hashlib.sha256(raw_bytes).hexdigest()


def format_file_size(num_bytes: int) -> str:
    """Format byte size cleanly for UI metadata display."""
    if num_bytes < 1024:
        return f"{num_bytes} B"
    if num_bytes < 1024 * 1024:
        return f"{num_bytes / 1024.0:.1f} KB"
    return f"{num_bytes / (1024.0 * 1024.0):.2f} MB"


def validate_uploaded_audio(
    filename: str,
    raw_bytes: bytes,
    max_upload_bytes: int = MAX_UPLOAD_BYTES,
    max_duration_seconds: float = MAX_DURATION_SECONDS,
    min_peak_amplitude: float = MIN_PEAK_AMPLITUDE,
    allowed_extensions: tuple[str, ...] = SUPPORTED_UPLOAD_EXTENSIONS,
) -> ValidatedAudioUpload:
    """Validate uploaded audio bytes safely in memory without writing to disk."""
    clean_name = Path(filename).name.strip() or "uploaded_audio"
    ext = Path(clean_name).suffix.lower()
    if ext not in allowed_extensions:
        allowed_list = ", ".join(allowed_extensions)
        raise AudioProcessingError(
            f"Unsupported audio format ({ext or 'unknown'}). Supported formats: {allowed_list}."
        )

    size_bytes = len(raw_bytes)
    if size_bytes == 0:
        raise AudioProcessingError("Uploaded file is empty (0 bytes).")
    if size_bytes > max_upload_bytes:
        raise AudioProcessingError(
            f"File exceeds the {format_file_size(max_upload_bytes)} upload limit "
            f"({format_file_size(size_bytes)})."
        )

    try:
        info = sf.info(io.BytesIO(raw_bytes))
        waveform_2d, sample_rate = sf.read(
            io.BytesIO(raw_bytes),
            dtype="float32",
            always_2d=True,
        )
    except Exception as exc:
        raise AudioProcessingError(
            f"Unable to decode '{clean_name}'. Please upload a valid PCM/FLAC/OGG audio file."
        ) from exc

    if sample_rate <= 0 or waveform_2d.shape[0] == 0:
        raise AudioProcessingError("Decoded audio contains no usable samples.")
    if not np.all(np.isfinite(waveform_2d)):
        raise AudioProcessingError("Decoded audio contains NaN or infinite amplitude values.")

    n_samples, channels = waveform_2d.shape
    duration_s = float(n_samples) / float(sample_rate)
    if duration_s > max_duration_seconds:
        raise AudioProcessingError(
            f"Audio duration ({duration_s:.2f} s) exceeds the {max_duration_seconds:.1f} s "
            f"analysis limit. Please trim the clip and upload again."
        )

    mono_preview = (
        waveform_2d[:, 0] if channels == 1 else np.mean(waveform_2d, axis=1, dtype=np.float32)
    )
    peak = float(np.max(np.abs(mono_preview)))
    rms = float(np.sqrt(np.mean(np.square(mono_preview, dtype=np.float64))))
    if peak < min_peak_amplitude or rms == 0.0:
        raise AudioProcessingError(
            f"Audio appears silent or near-silent (peak {peak:.2e}). "
            "Please provide an audible speech recording."
        )

    waveform_out = waveform_2d[:, 0].copy() if channels == 1 else waveform_2d.copy()
    return ValidatedAudioUpload(
        filename=clean_name,
        file_sha256=compute_upload_sha256(raw_bytes),
        file_size_bytes=size_bytes,
        raw_bytes=raw_bytes,
        waveform=waveform_out,
        sample_rate=int(sample_rate),
        channels=int(channels),
        duration_seconds=duration_s,
        subtype=str(info.subtype or "unknown"),
        peak_amplitude=peak,
        rms_amplitude=rms,
    )
