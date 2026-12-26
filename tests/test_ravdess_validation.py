"""Unit tests for RAVDESS filename parsing, validation, and manifest generation."""

from __future__ import annotations

import csv
import struct
import wave
import zipfile
from pathlib import Path

import pytest

from speechsense.config import EMOTION_LABELS, RAVDESS_EMOTION_MAP, Settings
from speechsense.data import (
    MANIFEST_COLUMNS,
    build_manifest_and_report,
    compute_file_hash,
    extract_archive,
    get_ravdess_paths,
    inspect_wav_file,
    parse_ravdess_filename,
    verify_archive,
    write_manifest_csv,
)
from speechsense.exceptions import SpeechSenseError


def _make_settings(root: Path) -> Settings:
    data_dir = root / "data"
    return Settings(
        project_root=root,
        data_dir=data_dir,
        raw_data_dir=data_dir / "raw",
        interim_data_dir=data_dir / "interim",
        processed_data_dir=data_dir / "processed",
        metadata_dir=data_dir / "metadata",
        artifacts_dir=root / "artifacts",
    )


def _write_pcm_wav(
    path: Path,
    samples: list[int],
    sample_rate: int = 48_000,
    channels: int = 1,
    sample_width: int = 2,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as writer:
        writer.setnchannels(channels)
        writer.setsampwidth(sample_width)
        writer.setframerate(sample_rate)
        writer.writeframes(struct.pack(f"<{len(samples)}h", *samples))


@pytest.mark.parametrize(("code", "label"), sorted(RAVDESS_EMOTION_MAP.items()))
def test_parse_valid_filename_all_emotions(code: str, label: str) -> None:
    parsed, reasons = parse_ravdess_filename(f"03-01-{code}-01-02-01-07.wav")
    assert reasons == []
    assert parsed is not None
    assert parsed.modality == "03"
    assert parsed.channel == "01"
    assert parsed.emotion_code == code
    assert parsed.emotion_label == label
    assert parsed.intensity_code == "01"
    assert parsed.statement_code == "02"
    assert parsed.repetition_code == "01"
    assert parsed.actor_id == "07"


def test_neutral_and_calm_remain_distinct() -> None:
    neutral, _ = parse_ravdess_filename("03-01-01-01-01-01-01.wav")
    calm, _ = parse_ravdess_filename("03-01-02-01-01-01-01.wav")
    assert neutral is not None and calm is not None
    assert neutral.emotion_label == "neutral"
    assert calm.emotion_label == "calm"
    assert neutral.emotion_label != calm.emotion_label
    assert "neutral" in EMOTION_LABELS and "calm" in EMOTION_LABELS


@pytest.mark.parametrize(
    ("filename", "expected_reason"),
    [
        ("01-01-03-01-01-01-01.wav", "unsupported_modality"),
        ("02-01-03-01-01-01-01.wav", "unsupported_modality"),
        ("03-02-03-01-01-01-01.wav", "unsupported_channel"),
        ("03-01-09-01-01-01-01.wav", "invalid_emotion_identifier"),
        ("03-01-01-02-01-01-01.wav", "invalid_filename"),
        ("03-01-03-01-01-01-00.wav", "missing_actor_identifier"),
        ("03-01-03-01-01-01-25.wav", "invalid_filename"),
        ("not-a-ravdess-file.wav", "invalid_filename"),
        ("03-01-03-01-01-01-01.mp4", "unexpected_format"),
    ],
)
def test_parse_invalid_filenames(filename: str, expected_reason: str) -> None:
    _, reasons = parse_ravdess_filename(filename)
    assert expected_reason in reasons


def test_inspect_wav_file_variants(tmp_path: Path) -> None:
    valid_wav = tmp_path / "valid.wav"
    _write_pcm_wav(valid_wav, [0, 1200, -1200, 800] * 120, sample_rate=48_000)
    info = inspect_wav_file(valid_wav)
    assert info.error_reason is None
    assert info.sample_rate == 48_000
    assert info.channels == 1
    assert info.sample_width == 2
    assert info.duration_seconds == pytest.approx(0.01, abs=1e-6)
    assert info.is_silent is False
    assert info.has_clipping is False

    silent_wav = tmp_path / "silent.wav"
    _write_pcm_wav(silent_wav, [0] * 100)
    assert inspect_wav_file(silent_wav).is_silent is True

    clipped_wav = tmp_path / "clipped.wav"
    _write_pcm_wav(clipped_wav, [0, 32767, -32768, 0])
    assert inspect_wav_file(clipped_wav).has_clipping is True

    empty_wav = tmp_path / "empty.wav"
    empty_wav.write_bytes(b"")
    assert inspect_wav_file(empty_wav).error_reason == "empty_recording"

    corrupt_wav = tmp_path / "corrupt.wav"
    corrupt_wav.write_bytes(b"NOT_A_WAV_HEADER")
    assert inspect_wav_file(corrupt_wav).error_reason == "corrupted_audio"


def test_get_ravdess_paths_uses_settings(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    paths = get_ravdess_paths(settings)
    assert paths["ravdess_root"] == settings.raw_data_dir / "RAVDESS"
    assert paths["archive_path"].name == "Audio_Speech_Actors_01-24.zip"
    assert paths["extract_dir"] == paths["ravdess_root"] / "Audio_Speech_Actors_01-24"
    assert paths["manifest_path"] == settings.metadata_dir / "ravdess_speech_manifest.csv"
    assert paths["report_path"] == settings.metadata_dir / "ravdess_validation_report.json"


def test_manifest_schema_ordering_and_duplicate_detection(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    extract_dir = settings.raw_data_dir / "RAVDESS" / "Audio_Speech_Actors_01-24"

    clip_a = extract_dir / "Actor_01" / "03-01-03-01-01-01-01.wav"
    clip_b = extract_dir / "Actor_02" / "03-01-04-01-01-01-02.wav"
    clip_dup = extract_dir / "Actor_02" / "03-01-03-01-01-02-02.wav"
    unexpected = extract_dir / "notes.txt"

    _write_pcm_wav(clip_a, [100, -100, 200, -200])
    _write_pcm_wav(clip_b, [300, -300, 400, -400])
    clip_dup.parent.mkdir(parents=True, exist_ok=True)
    clip_dup.write_bytes(clip_a.read_bytes())
    unexpected.write_text("stray file", encoding="utf-8")

    rows, report = build_manifest_and_report(settings, extract_dir)
    assert [r["relative_path"] for r in rows] == sorted(r["relative_path"] for r in rows)
    assert len(rows) == 4

    by_name = {r["filename"]: r for r in rows}
    assert by_name["03-01-03-01-01-01-01.wav"]["validation_status"] == "valid"
    assert by_name["03-01-03-01-01-01-01.wav"]["actor_id"] == "01"
    assert "duplicate_file" in by_name["03-01-03-01-01-02-02.wav"]["validation_reason"]
    assert by_name["notes.txt"]["validation_reason"] == "unexpected_format"
    assert report["duplicate_findings"]["duplicate_group_count"] == 1
    assert report["total_valid_recordings"] == 2
    assert report["total_invalid_recordings"] == 2
    assert report["validation_status"] == "failed"

    manifest_path = settings.metadata_dir / "ravdess_speech_manifest.csv"
    write_manifest_csv(rows, manifest_path)
    with manifest_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames or ()) == MANIFEST_COLUMNS
        loaded = list(reader)
    assert len(loaded) == 4
    assert loaded[0]["actor_id"] == "01"
    assert not Path(loaded[0]["relative_path"]).is_absolute()


def test_verify_and_extract_archive_with_traversal_guard(tmp_path: Path) -> None:
    archive_path = tmp_path / "sample.zip"
    wav_source = tmp_path / "03-01-01-01-01-01-01.wav"
    _write_pcm_wav(wav_source, [0, 500, -500])

    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.write(wav_source, arcname="Actor_01/03-01-01-01-01-01-01.wav")

    md5_hex = compute_file_hash(archive_path, algorithm="md5")
    verification = verify_archive(
        archive_path,
        project_root=tmp_path,
        expected_size_bytes=archive_path.stat().st_size,
        expected_md5=md5_hex,
    )
    assert verification.exists is True
    assert verification.size_matches is True
    assert verification.md5_matches is True
    assert verification.zip_readable is True
    assert verification.wav_member_count == 1
    assert verification.errors == []

    dest = tmp_path / "extracted"
    assert extract_archive(archive_path, dest) == 1
    assert (dest / "Actor_01" / "03-01-01-01-01-01-01.wav").is_file()

    evil_zip = tmp_path / "evil.zip"
    with zipfile.ZipFile(evil_zip, "w") as zf:
        zf.writestr("../escape.wav", b"bad")
    with pytest.raises(SpeechSenseError, match="Unsafe archive member"):
        extract_archive(evil_zip, dest)
