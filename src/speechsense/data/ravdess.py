"""RAVDESS speech-only dataset verification, parsing, and manifest generation."""

from __future__ import annotations

import csv
import hashlib
import json
import statistics
import struct
import wave
import zipfile
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from speechsense.config import RAVDESS_EMOTION_MAP, Settings
from speechsense.exceptions import SpeechSenseError

DATASET_NAME = "RAVDESS (Ryerson Audio-Visual Database of Emotional Speech and Song) — Speech-Only"
ZENODO_RECORD_URL = "https://zenodo.org/records/1188976"
OFFICIAL_INFO_URL = "https://smartlaboratory.org/resources/speech-song-database-ravdess/"
PUBLICATION_DOI_URL = "https://doi.org/10.1371/journal.pone.0196391"
DATASET_LICENSE = (
    "Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)"
)
ARCHIVE_NAME = "Audio_Speech_Actors_01-24.zip"
ARCHIVE_DOWNLOAD_URL = (
    "https://zenodo.org/api/records/1188976/files/Audio_Speech_Actors_01-24.zip/content"
)
EXPECTED_ARCHIVE_SIZE_BYTES = 208_468_073
EXPECTED_ARCHIVE_MD5 = "bc696df654c87fed845eb13823edef8a"

EXPECTED_TOTAL_RECORDINGS = 1440
EXPECTED_ACTOR_IDS: tuple[str, ...] = tuple(f"{i:02d}" for i in range(1, 25))
EXPECTED_RECORDINGS_PER_ACTOR = 60

SUPPORTED_MODALITY = "03"  # audio-only
SUPPORTED_CHANNEL = "01"  # speech
KNOWN_MODALITIES: frozenset[str] = frozenset({"01", "02", "03"})
KNOWN_CHANNELS: frozenset[str] = frozenset({"01", "02"})
VALID_INTENSITIES: frozenset[str] = frozenset({"01", "02"})
VALID_STATEMENTS: frozenset[str] = frozenset({"01", "02"})
VALID_REPETITIONS: frozenset[str] = frozenset({"01", "02"})
VALID_ACTOR_IDS: frozenset[str] = frozenset(EXPECTED_ACTOR_IDS)

MANIFEST_COLUMNS: tuple[str, ...] = (
    "filename",
    "relative_path",
    "modality",
    "channel",
    "emotion_code",
    "emotion_label",
    "intensity_code",
    "statement_code",
    "repetition_code",
    "actor_id",
    "sample_rate",
    "channels",
    "duration_seconds",
    "sample_width",
    "file_size_bytes",
    "file_hash",
    "validation_status",
    "validation_reason",
)


@dataclass(frozen=True)
class ParsedRavdessFilename:
    """Structured identifiers parsed from a RAVDESS speech-only WAV filename."""

    modality: str
    channel: str
    emotion_code: str
    emotion_label: str
    intensity_code: str
    statement_code: str
    repetition_code: str
    actor_id: str


@dataclass(frozen=True)
class AudioInspection:
    """Technical metadata read directly from a WAV file without modifying it."""

    sample_rate: int | None
    channels: int | None
    frame_count: int | None
    duration_seconds: float | None
    sample_width: int | None
    audio_format: str | None
    peak_amplitude: float | None
    is_silent: bool | None
    has_clipping: bool | None
    error_reason: str | None


@dataclass(frozen=True)
class ArchiveVerification:
    """Integrity verification summary for the downloaded RAVDESS ZIP archive."""

    exists: bool
    archive_relative_path: str
    size_bytes: int | None
    md5_hex: str | None
    expected_size_bytes: int | None
    expected_md5: str | None
    size_matches: bool | None
    md5_matches: bool | None
    zip_readable: bool
    member_count: int
    wav_member_count: int
    unexpected_members: list[str]
    errors: list[str]


def get_ravdess_paths(settings: Settings) -> dict[str, Path]:
    """Return canonical dataset paths derived from application settings."""
    ravdess_root = settings.raw_data_dir / "RAVDESS"
    return {
        "ravdess_root": ravdess_root,
        "archive_path": ravdess_root / ARCHIVE_NAME,
        "extract_dir": ravdess_root / "Audio_Speech_Actors_01-24",
        "manifest_path": settings.metadata_dir / "ravdess_speech_manifest.csv",
        "report_path": settings.metadata_dir / "ravdess_validation_report.json",
    }


def _to_relative_posix(path: Path, base_dir: Path) -> str:
    """Convert a path under base_dir to a POSIX-formatted relative string."""
    try:
        return path.resolve().relative_to(base_dir.resolve()).as_posix()
    except ValueError:
        return path.name


def compute_file_hash(path: Path, algorithm: str = "sha256", chunk_size: int = 1024 * 1024) -> str:
    """Compute a streaming digest for a file without loading it fully into memory."""
    hasher = hashlib.new(algorithm)
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            hasher.update(chunk)
    return hasher.hexdigest()


def parse_ravdess_filename(filename: str) -> tuple[ParsedRavdessFilename | None, list[str]]:
    """Parse and validate a 7-part RAVDESS speech-only filename.

    Returns ``(parsed, reasons)`` where ``reasons`` is empty for valid files.
    Folder names are never consulted; only the filename identifiers are trusted.
    """
    path = Path(filename)
    reasons: list[str] = []

    if path.suffix.lower() != ".wav":
        return None, ["unexpected_format"]

    parts = path.stem.split("-")
    if len(parts) != 7 or any(
        len(part) != 2 or not (part.isascii() and part.isdigit()) for part in parts
    ):
        return None, ["invalid_filename"]

    modality, channel, emotion_code, intensity_code, statement_code, repetition_code, actor_id = (
        parts
    )

    if modality != SUPPORTED_MODALITY:
        reasons.append(
            "unsupported_modality" if modality in KNOWN_MODALITIES else "invalid_filename"
        )

    if channel != SUPPORTED_CHANNEL:
        reasons.append("unsupported_channel" if channel in KNOWN_CHANNELS else "invalid_filename")

    emotion_label = RAVDESS_EMOTION_MAP.get(emotion_code)
    if emotion_label is None:
        reasons.append("invalid_emotion_identifier")

    if intensity_code not in VALID_INTENSITIES:
        reasons.append("invalid_filename")
    elif emotion_code == "01" and intensity_code == "02":
        # RAVDESS defines normal intensity only for neutral speech.
        reasons.append("invalid_filename")

    if statement_code not in VALID_STATEMENTS:
        reasons.append("invalid_filename")

    if repetition_code not in VALID_REPETITIONS:
        reasons.append("invalid_filename")

    if actor_id not in VALID_ACTOR_IDS:
        reasons.append("missing_actor_identifier" if actor_id == "00" else "invalid_filename")

    parsed = ParsedRavdessFilename(
        modality=modality,
        channel=channel,
        emotion_code=emotion_code,
        emotion_label=emotion_label or "",
        intensity_code=intensity_code,
        statement_code=statement_code,
        repetition_code=repetition_code,
        actor_id=actor_id,
    )
    deduped_reasons = list(dict.fromkeys(reasons))
    return parsed, deduped_reasons


def _analyze_pcm_amplitude(raw_frames: bytes, sample_width: int) -> tuple[float, bool, bool]:
    """Compute normalized peak amplitude, silence flag, and clipping flag for integer PCM."""
    if not raw_frames:
        return 0.0, True, False

    if sample_width == 1:
        max_abs = 128.0
        peak = max(abs(byte - 128) for byte in raw_frames)
    elif sample_width == 2:
        max_abs = 32768.0
        usable = len(raw_frames) - (len(raw_frames) % 2)
        if usable == 0:
            return 0.0, True, False
        samples = struct.unpack(f"<{usable // 2}h", raw_frames[:usable])
        peak = max(abs(min(samples)), abs(max(samples)))
    elif sample_width == 3:
        max_abs = 8388608.0
        usable = len(raw_frames) - (len(raw_frames) % 3)
        if usable == 0:
            return 0.0, True, False
        peak = 0
        for idx in range(0, usable, 3):
            value = int.from_bytes(raw_frames[idx : idx + 3], byteorder="little", signed=True)
            magnitude = abs(value)
            if magnitude > peak:
                peak = magnitude
    elif sample_width == 4:
        max_abs = 2147483648.0
        usable = len(raw_frames) - (len(raw_frames) % 4)
        if usable == 0:
            return 0.0, True, False
        samples = struct.unpack(f"<{usable // 4}i", raw_frames[:usable])
        peak = max(abs(min(samples)), abs(max(samples)))
    else:
        raise ValueError(f"Unsupported PCM sample width: {sample_width}")

    peak_normalized = min(peak / max_abs, 1.0)
    is_silent = peak == 0
    # Full-scale positive (max_abs - 1) or negative (-max_abs) indicates hard clipping.
    has_clipping = peak >= 127 if sample_width == 1 else peak >= (max_abs - 1.0)
    return round(peak_normalized, 6), is_silent, has_clipping


def inspect_wav_file(path: Path) -> AudioInspection:
    """Inspect a WAV file's format, duration, and PCM amplitude characteristics."""
    if not path.is_file():
        return AudioInspection(
            None, None, None, None, None, None, None, None, None, "corrupted_audio"
        )
    if path.stat().st_size == 0:
        return AudioInspection(
            None, None, None, None, None, None, None, None, None, "empty_recording"
        )

    try:
        with wave.open(str(path), "rb") as reader:
            sample_rate = reader.getframerate()
            channels = reader.getnchannels()
            sample_width = reader.getsampwidth()
            frame_count = reader.getnframes()
            comp_type = reader.getcomptype()
            audio_format = f"WAV_{comp_type}"
            if sample_rate <= 0 or channels <= 0 or sample_width <= 0:
                return AudioInspection(
                    sample_rate,
                    channels,
                    frame_count,
                    None,
                    sample_width,
                    audio_format,
                    None,
                    None,
                    None,
                    "corrupted_audio",
                )
            if frame_count <= 0:
                return AudioInspection(
                    sample_rate,
                    channels,
                    frame_count,
                    0.0,
                    sample_width,
                    audio_format,
                    0.0,
                    True,
                    False,
                    "empty_recording",
                )
            raw_frames = reader.readframes(frame_count)
    except (wave.Error, EOFError, OSError):
        return AudioInspection(
            None, None, None, None, None, None, None, None, None, "corrupted_audio"
        )

    duration = round(frame_count / sample_rate, 6)
    expected_bytes = frame_count * channels * sample_width
    if len(raw_frames) == 0:
        return AudioInspection(
            sample_rate,
            channels,
            frame_count,
            duration,
            sample_width,
            audio_format,
            0.0,
            True,
            False,
            "empty_recording",
        )
    if len(raw_frames) < expected_bytes:
        return AudioInspection(
            sample_rate,
            channels,
            frame_count,
            duration,
            sample_width,
            audio_format,
            None,
            None,
            None,
            "corrupted_audio",
        )

    try:
        peak_normalized, is_silent, has_clipping = _analyze_pcm_amplitude(raw_frames, sample_width)
    except ValueError:
        return AudioInspection(
            sample_rate,
            channels,
            frame_count,
            duration,
            sample_width,
            audio_format,
            None,
            None,
            None,
            "unexpected_format",
        )

    return AudioInspection(
        sample_rate=sample_rate,
        channels=channels,
        frame_count=frame_count,
        duration_seconds=duration,
        sample_width=sample_width,
        audio_format=audio_format,
        peak_amplitude=peak_normalized,
        is_silent=is_silent,
        has_clipping=has_clipping,
        error_reason=None,
    )


def verify_archive(
    archive_path: Path,
    project_root: Path,
    expected_size_bytes: int | None = EXPECTED_ARCHIVE_SIZE_BYTES,
    expected_md5: str | None = EXPECTED_ARCHIVE_MD5,
) -> ArchiveVerification:
    """Verify existence, size, MD5 checksum, readability, and members of the RAVDESS archive."""
    rel_path = _to_relative_posix(archive_path, project_root)
    if not archive_path.is_file():
        return ArchiveVerification(
            exists=False,
            archive_relative_path=rel_path,
            size_bytes=None,
            md5_hex=None,
            expected_size_bytes=expected_size_bytes,
            expected_md5=expected_md5,
            size_matches=None,
            md5_matches=None,
            zip_readable=False,
            member_count=0,
            wav_member_count=0,
            unexpected_members=[],
            errors=["archive_missing"],
        )

    errors: list[str] = []
    size_bytes = archive_path.stat().st_size
    md5_hex = compute_file_hash(archive_path, algorithm="md5")
    size_matches = None if expected_size_bytes is None else (size_bytes == expected_size_bytes)
    md5_matches = None if expected_md5 is None else (md5_hex.lower() == expected_md5.lower())

    if size_matches is False:
        errors.append("archive_size_mismatch")
    if md5_matches is False:
        errors.append("archive_md5_mismatch")

    if not zipfile.is_zipfile(archive_path):
        errors.append("archive_unreadable")
        return ArchiveVerification(
            exists=True,
            archive_relative_path=rel_path,
            size_bytes=size_bytes,
            md5_hex=md5_hex,
            expected_size_bytes=expected_size_bytes,
            expected_md5=expected_md5,
            size_matches=size_matches,
            md5_matches=md5_matches,
            zip_readable=False,
            member_count=0,
            wav_member_count=0,
            unexpected_members=[],
            errors=errors,
        )

    wav_members = 0
    unexpected_members: list[str] = []
    file_members = 0
    try:
        with zipfile.ZipFile(archive_path, "r") as zf:
            bad_member = zf.testzip()
            if bad_member is not None:
                errors.append(f"archive_crc_error:{bad_member}")
            for info in zf.infolist():
                if info.is_dir():
                    continue
                file_members += 1
                member_name = info.filename
                if member_name.lower().endswith(".wav"):
                    wav_members += 1
                else:
                    unexpected_members.append(member_name)
    except (zipfile.BadZipFile, OSError):
        errors.append("archive_unreadable")
        return ArchiveVerification(
            exists=True,
            archive_relative_path=rel_path,
            size_bytes=size_bytes,
            md5_hex=md5_hex,
            expected_size_bytes=expected_size_bytes,
            expected_md5=expected_md5,
            size_matches=size_matches,
            md5_matches=md5_matches,
            zip_readable=False,
            member_count=file_members,
            wav_member_count=wav_members,
            unexpected_members=sorted(unexpected_members),
            errors=errors,
        )

    return ArchiveVerification(
        exists=True,
        archive_relative_path=rel_path,
        size_bytes=size_bytes,
        md5_hex=md5_hex,
        expected_size_bytes=expected_size_bytes,
        expected_md5=expected_md5,
        size_matches=size_matches,
        md5_matches=md5_matches,
        zip_readable=not any(e.startswith("archive_crc_error") for e in errors),
        member_count=file_members,
        wav_member_count=wav_members,
        unexpected_members=sorted(unexpected_members),
        errors=errors,
    )


def extract_archive(archive_path: Path, extract_dir: Path) -> int:
    """Safely extract a ZIP archive into ``extract_dir`` with path-traversal checks."""
    if not archive_path.is_file():
        raise SpeechSenseError(f"Archive not found: {archive_path}")

    extract_dir.mkdir(parents=True, exist_ok=True)
    target_root = extract_dir.resolve()
    extracted_files = 0

    with zipfile.ZipFile(archive_path, "r") as zf:
        for member in zf.infolist():
            member_path = (target_root / member.filename).resolve()
            try:
                member_path.relative_to(target_root)
            except ValueError as exc:
                raise SpeechSenseError(
                    f"Unsafe archive member escapes destination directory: {member.filename!r}"
                ) from exc

        for member in zf.infolist():
            zf.extract(member, target_root)
            if not member.is_dir():
                extracted_files += 1

    return extracted_files


def _duration_summary(durations: list[float]) -> dict[str, float | int | None]:
    if not durations:
        return {
            "count": 0,
            "min_seconds": None,
            "max_seconds": None,
            "mean_seconds": None,
            "median_seconds": None,
            "std_seconds": None,
            "total_seconds": 0.0,
        }
    return {
        "count": len(durations),
        "min_seconds": round(min(durations), 6),
        "max_seconds": round(max(durations), 6),
        "mean_seconds": round(statistics.fmean(durations), 6),
        "median_seconds": round(statistics.median(durations), 6),
        "std_seconds": round(statistics.pstdev(durations), 6) if len(durations) > 1 else 0.0,
        "total_seconds": round(sum(durations), 6),
    }


def build_manifest_and_report(
    settings: Settings,
    dataset_dir: Path,
    archive_verification: ArchiveVerification | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Scan an extracted RAVDESS directory and produce manifest rows and a validation report."""
    if not dataset_dir.is_dir():
        raise SpeechSenseError(f"Dataset directory does not exist: {dataset_dir}")

    discovered_files = sorted(
        (path for path in dataset_dir.rglob("*") if path.is_file()),
        key=lambda item: _to_relative_posix(item, settings.project_root),
    )

    manifest_rows: list[dict[str, Any]] = []
    seen_hashes: dict[str, str] = {}
    duplicate_groups: dict[str, list[str]] = defaultdict(list)

    actor_counts: Counter[str] = Counter()
    emotion_counts: Counter[str] = Counter()
    intensity_counts: Counter[str] = Counter()
    format_counts: Counter[str] = Counter()
    sample_rate_counts: Counter[str] = Counter()
    channel_counts: Counter[str] = Counter()
    bit_depth_counts: Counter[str] = Counter()
    durations: list[float] = []
    silent_files: list[str] = []
    clipped_files: list[str] = []
    corrupted_files: list[str] = []
    invalid_records: list[dict[str, str]] = []
    peak_values: list[float] = []

    for file_path in discovered_files:
        rel_path = _to_relative_posix(file_path, settings.project_root)
        file_size = file_path.stat().st_size
        file_hash = compute_file_hash(file_path, algorithm="sha256")
        parsed, reasons = parse_ravdess_filename(file_path.name)

        if file_hash in seen_hashes:
            reasons.append("duplicate_file")
            if not duplicate_groups[file_hash]:
                duplicate_groups[file_hash].append(seen_hashes[file_hash])
            duplicate_groups[file_hash].append(rel_path)
        else:
            seen_hashes[file_hash] = rel_path

        inspection: AudioInspection | None = None
        if file_path.suffix.lower() == ".wav":
            inspection = inspect_wav_file(file_path)
            if inspection.error_reason is not None:
                reasons.append(inspection.error_reason)
                if inspection.error_reason == "corrupted_audio":
                    corrupted_files.append(rel_path)

        deduped_reasons = list(dict.fromkeys(reasons))
        is_valid = len(deduped_reasons) == 0
        validation_status = "valid" if is_valid else "invalid"
        validation_reason = ";".join(deduped_reasons) if deduped_reasons else ""

        row: dict[str, Any] = {
            "filename": file_path.name,
            "relative_path": rel_path,
            "modality": parsed.modality if parsed else "",
            "channel": parsed.channel if parsed else "",
            "emotion_code": parsed.emotion_code if parsed else "",
            "emotion_label": parsed.emotion_label if parsed else "",
            "intensity_code": parsed.intensity_code if parsed else "",
            "statement_code": parsed.statement_code if parsed else "",
            "repetition_code": parsed.repetition_code if parsed else "",
            "actor_id": parsed.actor_id if parsed else "",
            "sample_rate": inspection.sample_rate if inspection and inspection.sample_rate else "",
            "channels": inspection.channels if inspection and inspection.channels else "",
            "duration_seconds": (
                inspection.duration_seconds
                if inspection and inspection.duration_seconds is not None
                else ""
            ),
            "sample_width": (
                inspection.sample_width if inspection and inspection.sample_width else ""
            ),
            "file_size_bytes": file_size,
            "file_hash": file_hash,
            "validation_status": validation_status,
            "validation_reason": validation_reason,
        }
        manifest_rows.append(row)

        if not is_valid:
            invalid_records.append({"relative_path": rel_path, "reason": validation_reason})

        if is_valid and parsed is not None and inspection is not None:
            actor_counts[parsed.actor_id] += 1
            emotion_counts[parsed.emotion_label] += 1
            intensity_counts[parsed.intensity_code] += 1
            if inspection.audio_format:
                format_counts[inspection.audio_format] += 1
            if inspection.sample_rate:
                sample_rate_counts[str(inspection.sample_rate)] += 1
            if inspection.channels:
                channel_counts[str(inspection.channels)] += 1
            if inspection.sample_width:
                bit_depth_counts[f"{inspection.sample_width * 8}-bit"] += 1
            if inspection.duration_seconds is not None:
                durations.append(inspection.duration_seconds)
            if inspection.peak_amplitude is not None:
                peak_values.append(inspection.peak_amplitude)
            if inspection.is_silent:
                silent_files.append(rel_path)
            if inspection.has_clipping:
                clipped_files.append(rel_path)

    valid_count = sum(1 for row in manifest_rows if row["validation_status"] == "valid")
    invalid_count = len(manifest_rows) - valid_count

    expected_actor_set = set(EXPECTED_ACTOR_IDS)
    observed_actor_set = set(actor_counts.keys())
    expected_emotion_set = set(RAVDESS_EMOTION_MAP.values())
    observed_emotion_set = set(emotion_counts.keys())

    completeness = {
        "expected_total_recordings": EXPECTED_TOTAL_RECORDINGS,
        "total_matches_expected": valid_count == EXPECTED_TOTAL_RECORDINGS,
        "expected_actor_count": len(EXPECTED_ACTOR_IDS),
        "actors_complete": observed_actor_set == expected_actor_set,
        "missing_actors": sorted(expected_actor_set - observed_actor_set),
        "unexpected_actors": sorted(observed_actor_set - expected_actor_set),
        "expected_recordings_per_actor": EXPECTED_RECORDINGS_PER_ACTOR,
        "all_actors_have_expected_count": (
            observed_actor_set == expected_actor_set
            and all(
                actor_counts[actor] == EXPECTED_RECORDINGS_PER_ACTOR for actor in EXPECTED_ACTOR_IDS
            )
        ),
        "expected_emotion_count": len(expected_emotion_set),
        "all_emotions_present": observed_emotion_set == expected_emotion_set,
        "missing_emotions": sorted(expected_emotion_set - observed_emotion_set),
    }

    duplicate_list = [
        {"sha256": digest, "files": sorted(paths)}
        for digest, paths in sorted(duplicate_groups.items())
    ]

    archive_ok = True if archive_verification is None else not archive_verification.errors
    structural_ok = (
        archive_ok
        and invalid_count == 0
        and completeness["total_matches_expected"]
        and completeness["actors_complete"]
        and completeness["all_actors_have_expected_count"]
        and completeness["all_emotions_present"]
    )
    has_warnings = bool(silent_files or clipped_files)
    if not structural_ok:
        validation_status = "failed"
    elif has_warnings:
        validation_status = "passed_with_warnings"
    else:
        validation_status = "passed"

    report: dict[str, Any] = {
        "dataset_name": DATASET_NAME,
        "source_url": ZENODO_RECORD_URL,
        "official_info_url": OFFICIAL_INFO_URL,
        "publication_doi": PUBLICATION_DOI_URL,
        "license": DATASET_LICENSE,
        "archive_verification": asdict(archive_verification) if archive_verification else None,
        "total_discovered_recordings": len(manifest_rows),
        "total_valid_recordings": valid_count,
        "total_invalid_recordings": invalid_count,
        "num_actors": len(actor_counts),
        "recordings_per_actor": {actor: actor_counts[actor] for actor in sorted(actor_counts)},
        "emotion_distribution": {
            label: emotion_counts.get(label, 0) for label in RAVDESS_EMOTION_MAP.values()
        },
        "intensity_distribution": {
            code: intensity_counts[code] for code in sorted(intensity_counts)
        },
        "audio_format_distribution": dict(sorted(format_counts.items())),
        "sample_rate_distribution": dict(sorted(sample_rate_counts.items())),
        "channel_distribution": dict(sorted(channel_counts.items())),
        "bit_depth_distribution": dict(sorted(bit_depth_counts.items())),
        "duration_summary": _duration_summary(durations),
        "amplitude_summary": {
            "silent_file_count": len(silent_files),
            "silent_files": silent_files,
            "clipped_file_count": len(clipped_files),
            "clipped_files": clipped_files,
            "min_peak_amplitude": round(min(peak_values), 6) if peak_values else None,
            "max_peak_amplitude": round(max(peak_values), 6) if peak_values else None,
            "mean_peak_amplitude": (
                round(statistics.fmean(peak_values), 6) if peak_values else None
            ),
        },
        "duplicate_findings": {
            "duplicate_group_count": len(duplicate_list),
            "duplicate_groups": duplicate_list,
        },
        "corrupted_file_findings": {
            "corrupted_file_count": len(corrupted_files),
            "corrupted_files": corrupted_files,
        },
        "invalid_records": invalid_records,
        "completeness_checks": completeness,
        "validation_timestamp_utc": datetime.now(UTC).isoformat(),
        "validation_status": validation_status,
    }
    return manifest_rows, report


def write_manifest_csv(rows: list[dict[str, Any]], output_path: Path) -> None:
    """Write the canonical dataset manifest CSV with stable column order and UTF-8 encoding."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MANIFEST_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_validation_report_json(report: dict[str, Any], output_path: Path) -> None:
    """Write the JSON validation report with stable formatting."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, sort_keys=False)
        handle.write("\n")
