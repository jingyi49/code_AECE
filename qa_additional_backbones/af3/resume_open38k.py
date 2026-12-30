"""Resume a partial Open38k TAR at its last complete padded member."""

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import stat
import sys
import tarfile

from prepare_original import domain_members, original_splits, stream_audio_members


BLOCK = tarfile.BLOCKSIZE


def snapshot(handle):
    info = os.fstat(handle.fileno())
    if not stat.S_ISREG(info.st_mode):
        raise ValueError("Expected a regular archive file")
    return dict(original_size=info.st_size, mtime_ns=info.st_mtime_ns,
                device=info.st_dev, inode=info.st_ino)


def expected(root):
    return dict(sorted(domain_members(original_splits(root), "general").items()))


def expected_digest(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()


def tail_digest(handle, end):
    start = max(0, end - 1024 * 1024)
    handle.seek(start)
    return hashlib.sha256(handle.read(end - start)).hexdigest()


def scan(handle, names, require_complete=False):
    size = snapshot(handle)["original_size"]
    done = []
    prefix = 0
    if size >= BLOCK:
        with tarfile.open(fileobj=handle, mode="r:") as archive:
            while True:
                try:
                    member = archive.next()
                except tarfile.ReadError:
                    if require_complete:
                        raise
                    break
                if member is None:
                    break
                if not member.isfile() or member.offset != prefix:
                    raise ValueError(f"Unexpected TAR member or gap at {prefix}: {member.name}")
                if len(done) >= len(names) or member.name != names[len(done)]:
                    raise ValueError(f"TAR member order differs from the original at {prefix}: {member.name}")
                # offset includes extended headers, whereas offset_data begins at the payload.
                end = member.offset_data + ((member.size + BLOCK - 1) // BLOCK) * BLOCK
                if end > size:
                    break
                prefix = end
                done.append(member.name)

    if require_complete:
        if len(done) != len(names):
            raise ValueError(f"TAR is incomplete: {len(done)}/{len(names)} members")
        trailing = size - prefix
        if trailing < 2 * BLOCK or trailing % BLOCK:
            raise ValueError(f"Invalid TAR terminal padding of {trailing} bytes")
        handle.seek(prefix)
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            if chunk.strip(b"\0"):
                raise ValueError("Unexpected data after the last expected TAR member")
    return done, prefix


def inspect(path, names):
    with path.open("rb") as handle:
        original = snapshot(handle)
        done, prefix = scan(handle, names)
        checksum = tail_digest(handle, prefix)
        if snapshot(handle) != original:
            raise ValueError("Partial archive changed during inspection")
    return dict(**original, archive=str(path.resolve()), prefix_size=prefix, done_members=done,
                expected_members=len(names), expected_sha256=expected_digest(names),
                prefix_tail_sha256=checksum)


def check_plan(plan, names):
    done = plan["done_members"]
    if (plan["expected_members"] != len(names)
            or plan["expected_sha256"] != expected_digest(names)
            or done != names[:len(done)]):
        raise ValueError("Resume plan does not match the original ordered audio manifest")


def apply(path, lock_path, plan, append):
    if str(path.resolve()) != plan["archive"]:
        raise ValueError("Partial archive path differs from the inspected path")
    prefix = plan["prefix_size"]
    if not (0 <= prefix <= plan["original_size"]) or prefix % BLOCK:
        raise ValueError("Invalid TAR prefix boundary")
    lock_fd = os.open(lock_path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o644)
    with os.fdopen(lock_fd, "rb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fd = os.open(path, os.O_RDWR | os.O_NOFOLLOW)
        with os.fdopen(fd, "r+b") as handle:
            actual = snapshot(handle)
            if actual != {key: plan[key] for key in actual}:
                raise ValueError("Partial archive changed since inspection")
            if tail_digest(handle, prefix) != plan["prefix_tail_sha256"]:
                raise ValueError("Inspected TAR prefix checksum changed")
            handle.truncate(prefix)
            handle.seek(prefix)
            print(f"OPEN38K_RESUME_PREFIX {prefix} {len(plan['done_members'])}", file=sys.stderr, flush=True)
            if append:
                shutil.copyfileobj(sys.stdin.buffer, handle, length=1024 * 1024)
            handle.flush()
            os.fsync(handle.fileno())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("inspect", "verify", "pack"):
        command = sub.add_parser(action)
        command.add_argument("--original", type=Path, required=True)
        command.add_argument("--plan" if action == "pack" else "--archive", type=Path, required=True)
    command = sub.add_parser("apply")
    command.add_argument("--archive", type=Path, required=True)
    command.add_argument("--lock", type=Path, required=True)
    command.add_argument("--plan", type=Path, required=True)
    command.add_argument("--truncate-only", action="store_true")
    args = parser.parse_args()
    if args.action == "apply":
        apply(args.archive, args.lock, json.loads(args.plan.read_text()), not args.truncate_only)
        return
    sources = expected(args.original)
    names = list(sources.values())
    if args.action == "inspect":
        print(json.dumps(inspect(args.archive, names)))
    elif args.action == "pack":
        plan = json.loads(args.plan.read_text())
        check_plan(plan, names)
        done = set(plan["done_members"])
        remaining = {ref: name for ref, name in sources.items() if name not in done}
        with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
            stream_audio_members(archive, remaining)
    else:
        with args.archive.open("rb") as handle:
            done, _ = scan(handle, names, require_complete=True)
        print(f"DOMAIN_AUDIO_VERIFIED general {len(done)} {args.archive}")


if __name__ == "__main__":
    main()
