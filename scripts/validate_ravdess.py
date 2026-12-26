"""CLI to download (once), extract (once), and validate the RAVDESS speech-only dataset."""

from __future__ import annotations

import argparse
import logging
import sys
import urllib.error
import urllib.request
from pathlib import Path

from speechsense.config import get_settings
from speechsense.data import (
    ARCHIVE_DOWNLOAD_URL,
    EXPECTED_ARCHIVE_MD5,
    EXPECTED_ARCHIVE_SIZE_BYTES,
    build_manifest_and_report,
    compute_file_hash,
    extract_archive,
    get_ravdess_paths,
    verify_archive,
    write_manifest_csv,
    write_validation_report_json,
)
from speechsense.exceptions import SpeechSenseError
from speechsense.utils import configure_logging


def _download_archive(url: str, destination: Path, logger: logging.Logger) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.is_file():
        size = destination.stat().st_size
        md5_hex = compute_file_hash(destination, algorithm="md5")
        if size == EXPECTED_ARCHIVE_SIZE_BYTES and md5_hex.lower() == EXPECTED_ARCHIVE_MD5.lower():
            logger.info("Archive already present and matches expected size/MD5; skipping download.")
            return
        raise SpeechSenseError(
            f"Existing archive at {destination.name} does not match expected size/MD5 "
            f"(size={size}, md5={md5_hex}). Remove or replace it before re-downloading."
        )

    part_path = destination.with_suffix(destination.suffix + ".part")
    logger.info("Downloading %s from official Zenodo endpoint...", destination.name)
    request = urllib.request.Request(url, headers={"User-Agent": "SpeechSense/0.1"})
    try:
        with urllib.request.urlopen(request, timeout=120) as response, part_path.open("wb") as out:
            while chunk := response.read(1024 * 1024):
                out.write(chunk)
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        if part_path.exists():
            part_path.unlink()
        raise SpeechSenseError(f"Download failed: {exc}") from exc

    size = part_path.stat().st_size
    md5_hex = compute_file_hash(part_path, algorithm="md5")
    if size != EXPECTED_ARCHIVE_SIZE_BYTES or md5_hex.lower() != EXPECTED_ARCHIVE_MD5.lower():
        part_path.unlink()
        raise SpeechSenseError(
            f"Downloaded archive checksum mismatch (size={size}, md5={md5_hex}); "
            "partial file removed."
        )

    part_path.replace(destination)
    logger.info("Download verified: %s (%d bytes, md5=%s)", destination.name, size, md5_hex)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the official RAVDESS speech-only dataset and generate metadata."
    )
    parser.add_argument(
        "--download",
        action="store_true",
        help="Download Audio_Speech_Actors_01-24.zip from Zenodo if not already present.",
    )
    parser.add_argument(
        "--extract",
        action="store_true",
        help="Extract Audio_Speech_Actors_01-24.zip if the target directory has no WAV files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    settings = get_settings()
    logger = configure_logging(settings.log_level)
    paths = get_ravdess_paths(settings)

    try:
        if args.download:
            _download_archive(ARCHIVE_DOWNLOAD_URL, paths["archive_path"], logger)

        archive_verification = verify_archive(paths["archive_path"], settings.project_root)
        if archive_verification.exists:
            logger.info(
                "Archive check: size_ok=%s md5_ok=%s readable=%s wav_members=%d unexpected=%d",
                archive_verification.size_matches,
                archive_verification.md5_matches,
                archive_verification.zip_readable,
                archive_verification.wav_member_count,
                len(archive_verification.unexpected_members),
            )
        else:
            logger.warning("Archive not found at %s", archive_verification.archive_relative_path)

        if args.extract:
            existing_wavs = (
                any(paths["extract_dir"].rglob("*.wav")) if paths["extract_dir"].is_dir() else False
            )
            if existing_wavs:
                logger.info("Extracted WAV files already exist; skipping extraction.")
            elif not archive_verification.exists or archive_verification.errors:
                raise SpeechSenseError(
                    "Cannot extract archive due to verification errors: "
                    f"{archive_verification.errors}"
                )
            else:
                count = extract_archive(paths["archive_path"], paths["extract_dir"])
                logger.info("Extracted %d files.", count)

        rows, report = build_manifest_and_report(
            settings=settings,
            dataset_dir=paths["extract_dir"],
            archive_verification=archive_verification,
        )
        write_manifest_csv(rows, paths["manifest_path"])
        write_validation_report_json(report, paths["report_path"])

        logger.info(
            "Validation status=%s discovered=%d valid=%d invalid=%d actors=%d duplicates=%d",
            report["validation_status"],
            report["total_discovered_recordings"],
            report["total_valid_recordings"],
            report["total_invalid_recordings"],
            report["num_actors"],
            report["duplicate_findings"]["duplicate_group_count"],
        )
        return 0 if report["validation_status"] in {"passed", "passed_with_warnings"} else 1
    except SpeechSenseError as exc:
        logger.error("%s", exc)
        return 1


if __name__ == "__main__":
    sys.exit(main())
