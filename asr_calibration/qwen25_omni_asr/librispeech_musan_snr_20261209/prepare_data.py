"""Verify and prepare the OpenSLR LibriSpeech test-clean release for ASR evaluation."""

import argparse
import hashlib
import json
import re
import shutil
import tarfile
import tempfile
import wave
from pathlib import Path, PurePosixPath


TEST_CLEAN_MD5 = "32fa31d27d2e1cad72775fee3f4849a9"
TEST_CLEAN_COUNT = 2620
SAMPLE_RATE = 16000
UTT_ID = re.compile(r"\d+-\d+-\d{4}")
CHAPTER_PREFIX = Path("LibriSpeech/test-clean")


def file_hash(path, algorithm):
    digest = hashlib.new(algorithm, usedforsecurity=False)
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def extract_split(archive, destination):
    """Stream only the two expected file types from the test-clean split."""
    with tarfile.open(archive, mode="r|gz") as tar:
        for member in tar:
            path = PurePosixPath(member.name)
            if path.parts[:2] != CHAPTER_PREFIX.parts or member.isdir():
                continue
            parts = path.parts
            if (
                len(parts) != 5 or not parts[2].isdigit() or not parts[3].isdigit()
                or not member.isfile()
            ):
                raise ValueError(f"Unexpected archive entry: {member.name}")
            speaker, chapter, name = parts[2:]
            prefix = f"{speaker}-{chapter}"
            if name != f"{prefix}.trans.txt" and not re.fullmatch(
                rf"{prefix}-\d{{4}}\.flac", name
            ):
                raise ValueError(f"Unexpected archive filename: {member.name}")
            target = destination / speaker / chapter / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with tar.extractfile(member) as source, target.open("xb") as output:
                shutil.copyfileobj(source, output)


def samples_in_flac(path):
    # The 34-byte FLAC STREAMINFO block stores the original sampling parameters.
    with path.open("rb") as audio:
        header = audio.read(42)
    if (
        len(header) != 42 or header[:4] != b"fLaC" or (header[4] & 127) != 0
        or int.from_bytes(header[5:8], "big") != 34
    ):
        raise ValueError(f"Invalid FLAC STREAMINFO: {path}")
    info = int.from_bytes(header[18:26], "big")
    rate = info >> 44
    channels = ((info >> 41) & 7) + 1
    frames = info & ((1 << 36) - 1)
    if rate != SAMPLE_RATE or channels != 1 or not frames:
        raise ValueError(f"Expected nonempty mono 16 kHz FLAC: {path}")
    return frames


def make_manifest(split_dir):
    paths = list(split_dir.glob("*/*/*.flac"))
    audio_by_id = {path.stem: path for path in paths}
    if len(paths) != len(audio_by_id):
        raise ValueError("Duplicate audio utterance IDs")
    rows = {}
    for transcript in sorted(split_dir.glob("*/*/*.trans.txt")):
        speaker, chapter = transcript.relative_to(split_dir).parts[:2]
        for line in transcript.read_text(encoding="utf-8").splitlines():
            parts = line.split(maxsplit=1)
            if len(parts) != 2 or not UTT_ID.fullmatch(parts[0]):
                raise ValueError(f"Invalid transcript line in {transcript}: {line!r}")
            utterance_id, reference = parts
            audio = audio_by_id.get(utterance_id)
            if (
                utterance_id in rows or not utterance_id.startswith(f"{speaker}-{chapter}-")
                or audio is None or audio.parent != transcript.parent
            ):
                raise ValueError(f"Unmatched or duplicate utterance in {transcript}: {utterance_id}")
            rows[utterance_id] = {
                "id": utterance_id,
                "audio": str(audio.resolve()),
                "ref": reference,
                "duration_seconds": samples_in_flac(audio) / SAMPLE_RATE,
            }
    if len(rows) != TEST_CLEAN_COUNT or rows.keys() != audio_by_id.keys():
        raise ValueError(
            f"Expected {TEST_CLEAN_COUNT} matching test-clean audio and transcript pairs. "
            f"Found {len(rows)} transcripts and {len(audio_by_id)} audio files."
        )
    return sorted(rows.values(), key=lambda row: row["id"])


def validate_noise(path, offset, longest_duration, expected_sha256):
    if offset < 0 or abs(offset * SAMPLE_RATE - round(offset * SAMPLE_RATE)) > 1e-6:
        raise ValueError("The noise start must be a nonnegative 16 kHz sample boundary")
    observed_sha256 = file_hash(path, "sha256")
    if expected_sha256 and observed_sha256 != expected_sha256.lower():
        raise ValueError(f"MUSAN SHA-256 mismatch for {path}: {observed_sha256}")
    with wave.open(str(path), "rb") as audio:
        frames = audio.getnframes()
        rate = audio.getframerate()
        channels = audio.getnchannels()
    if rate != SAMPLE_RATE or channels != 1:
        raise ValueError(f"Expected a mono 16 kHz noise WAV: {path}")
    if frames < round((offset + longest_duration) * rate):
        raise ValueError(f"Fixed MUSAN clip {path} does not cover the longest utterance")
    return {
        "audio": str(path.resolve()),
        "sha256": observed_sha256,
        "duration_seconds": frames / rate,
        "fixed_start_seconds": offset,
    }


def write_atomic(path, lines):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=f".{path.name}.", mode="w", encoding="utf-8", delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            stream.writelines(lines)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--archive", type=Path, help="Defaults to DATA_DIR/test-clean.tar.gz")
    parser.add_argument("--manifest", type=Path, help="Defaults to DATA_DIR/test-clean.jsonl")
    parser.add_argument("--noise", type=Path, help="Validate the fixed MUSAN noise WAV")
    parser.add_argument("--noise-offset", type=float, default=0.0)
    parser.add_argument("--noise-sha256")
    args = parser.parse_args()

    archive = args.archive or args.data_dir / "test-clean.tar.gz"
    manifest = args.manifest or args.data_dir / "test-clean.jsonl"
    if not archive.is_file():
        parser.error(f"Missing {archive}. Download the official LibriSpeech test-clean archive.")
    observed_md5 = file_hash(archive, "md5")
    if observed_md5 != TEST_CLEAN_MD5:
        raise ValueError(f"LibriSpeech OpenSLR MD5 mismatch for {archive}: {observed_md5}")
    print(f"ARCHIVE_VERIFIED {archive} MD5 {observed_md5}", flush=True)

    split_dir = args.data_dir / CHAPTER_PREFIX
    if not split_dir.exists():
        split_dir.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix=".test-clean-", dir=split_dir.parent) as stage:
            stage = Path(stage)
            extract_split(archive, stage)
            rows = make_manifest(stage)
            for row in rows:
                relative = Path(row["audio"]).relative_to(stage.resolve())
                row["audio"] = str(split_dir.resolve() / relative)
            stage.rename(split_dir)
    else:
        rows = make_manifest(split_dir)

    longest_duration = max(row["duration_seconds"] for row in rows)
    summary = {
        "utterances": len(rows),
        "hours": sum(row["duration_seconds"] for row in rows) / 3600,
        "max_duration_seconds": longest_duration,
        "manifest": str(manifest.resolve()),
        "archive_md5": observed_md5,
    }
    if args.noise is not None:
        summary["noise"] = validate_noise(
            args.noise, args.noise_offset, longest_duration, args.noise_sha256
        )
    write_atomic(manifest, (json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    write_atomic(args.data_dir / "test-clean-data.json", [json.dumps(summary, indent=2) + "\n"])
    print("DATA_COMPLETE", json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
