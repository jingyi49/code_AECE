"""Stage missing Open38k TAR members as disjoint, independently verified chunks."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import tarfile

from prepare_original import stream_audio_members
from resume_open38k import BLOCK, check_plan, expected, expected_digest, scan, snapshot, tail_digest


MANIFEST = "parts.json"
BUFFER = 1024 * 1024


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checksum(handle):
    handle.seek(0)
    digest = hashlib.sha256()
    for block in iter(lambda: handle.read(BUFFER), b""):
        digest.update(block)
    return digest.hexdigest()


def stage(sources, plan, output, count):
    names = list(sources.values())
    check_plan(plan, names)
    start = len(plan["done_members"])
    remaining = len(names) - start
    if not 1 <= count <= remaining:
        raise ValueError(f"Requested {count} parts for {remaining} remaining members")
    output.mkdir(parents=True, exist_ok=True)
    if (output / MANIFEST).exists():
        raise FileExistsError(f"Parts manifest already exists in {output}")
    entries = list(sources.items())
    parts = []
    for number in range(count):
        left = start + remaining * number // count
        right = start + remaining * (number + 1) // count
        name = f"part-{number:02d}.tar"
        part = output / name
        if not part.exists():
            temporary = part.with_suffix(".tar.partial")
            with temporary.open("wb") as target, tarfile.open(fileobj=target, mode="w|") as archive:
                stream_audio_members(archive, dict(entries[left:right]))
            temporary.replace(part)
        with part.open("rb") as source:
            _, end = scan(source, names[left:right], require_complete=True)
            parts.append(dict(name=name, start=left, stop=right, payload_end=end,
                              bytes=part.stat().st_size, sha256=checksum(source)))
        print(f"OPEN38K_PART_READY {name} {left}:{right} {parts[-1]['bytes']}", flush=True)
    metadata = dict(expected_sha256=expected_digest(names), expected_members=len(names),
                    first_member=start, parts=parts)
    temporary = output / (MANIFEST + ".tmp")
    temporary.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    temporary.replace(output / MANIFEST)


def verify_parts(directory, names, done_count):
    metadata = load_json(directory / MANIFEST)
    if metadata["expected_members"] != len(names) or metadata["expected_sha256"] != expected_digest(names):
        raise ValueError("Parts manifest does not match the ordered originals")
    position = metadata["first_member"]
    if not 0 <= position <= done_count:
        raise ValueError("The chunks start after the last complete member in the partial TAR")
    checked = []
    for number, part in enumerate(metadata["parts"]):
        name, end = part["name"], part["stop"]
        if name != f"part-{number:02d}.tar" or part["start"] != position or not position < end <= len(names):
            raise ValueError(f"Invalid, overlapping or noncontiguous part: {part}")
        if end > done_count:
            fd = os.open(directory / name, os.O_RDONLY | os.O_NOFOLLOW)
            with os.fdopen(fd, "rb") as handle:
                info = snapshot(handle)
                if info["original_size"] != part["bytes"] or checksum(handle) != part["sha256"]:
                    raise ValueError(f"Checksum or size mismatch: {name}")
                handle.seek(0)
                _, payload = scan(handle, names[position:end], require_complete=True)
                if payload != part["payload_end"]:
                    raise ValueError(f"Padding boundary mismatch: {name}")
                handle.seek(0)
                with tarfile.open(fileobj=handle, mode="r:") as archive:
                    skip = max(0, done_count - position)
                    for _ in range(skip):
                        archive.next()
                    left = archive.next().offset
                checked.append((directory / name, info, left, payload))
        position = end
    if position != len(names):
        raise ValueError(f"Part coverage ends at {position}, expected {len(names)}")
    return checked


def assemble(sources, plan, path, lock_path, parts_directory):
    names = list(sources.values())
    check_plan(plan, names)
    if str(path.resolve()) != plan["archive"]:
        raise ValueError("Partial archive differs from the inspected archive")
    prefix = plan["prefix_size"]
    if not 0 <= prefix <= plan["original_size"] or prefix % BLOCK:
        raise ValueError("Invalid archive resume boundary")
    parts = verify_parts(parts_directory, names, len(plan["done_members"]))
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    with os.fdopen(lock_fd, "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        archive_fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
        with os.fdopen(archive_fd, "r+b") as target:
            actual = snapshot(target)
            if actual != {key: plan[key] for key in actual} or tail_digest(target, prefix) != plan["prefix_tail_sha256"]:
                raise ValueError("Partial archive changed since inspection")
            target.truncate(prefix)
            target.seek(prefix)
            for part, identity, left, end in parts:
                fd = os.open(part, os.O_RDONLY | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as source:
                    if snapshot(source) != identity:
                        raise ValueError(f"Verified part changed during assembly: {part}")
                    source.seek(left)
                    remaining = end - left
                    while remaining:
                        block = source.read(min(BUFFER, remaining))
                        if not block:
                            raise OSError(f"Short read from {part}")
                        target.write(block)
                        remaining -= len(block)
                    if snapshot(source) != identity:
                        raise ValueError(f"Verified part changed during assembly: {part}")
            target.write(b"\0" * (2 * BLOCK))
            target.flush()
            os.fsync(target.fileno())
            target.seek(0)
            scan(target, names, require_complete=True)
    print(f"OPEN38K_ASSEMBLED {len(names)} {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    stage_command = commands.add_parser("stage")
    stage_command.add_argument("--parts", type=int, default=12)
    assemble_command = commands.add_parser("assemble")
    assemble_command.add_argument("--archive", type=Path, required=True)
    assemble_command.add_argument("--lock", type=Path, required=True)
    for command in (stage_command, assemble_command):
        command.add_argument("--original", type=Path, required=True)
        command.add_argument("--plan", type=Path, required=True)
        command.add_argument("--parts-dir", type=Path, required=True)
    args = parser.parse_args()
    sources = expected(args.original)
    plan = load_json(args.plan)
    if args.action == "stage":
        stage(sources, plan, args.parts_dir, args.parts)
    else:
        assemble(sources, plan, args.archive, args.lock, args.parts_dir)


if __name__ == "__main__":
    main()
