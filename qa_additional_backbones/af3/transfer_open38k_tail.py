"""Transfer disjoint Open38k tail shards while the prefix stream continues."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time

from resume_open38k import expected, inspect
from split_open38k import MANIFEST, assemble, load_json, verify_parts


def run_link(link, destination, command, **kwargs):
    return subprocess.run(
        ["ssh", "-T", "-S", str(link), "-p", "22",
         "-o", "BatchMode=yes", "-o", "ConnectTimeout=12", destination, command],
        check=True, **kwargs,
    )


def send_part(link, destination, target_dir, source_dir, part):
    name = part["name"]
    final = shlex.quote(str(target_dir / name))
    partial = shlex.quote(str(target_dir / (name + ".partial")))
    size = int(part["bytes"])
    offset_result = run_link(
        link, destination, f"if test -f {final}; then stat -c %s {final}; "
        f"elif test -f {partial}; then stat -c %s {partial}; else echo 0; fi",
        capture_output=True, text=True, timeout=40,
    )
    offset = int(offset_result.stdout)
    if not 0 <= offset <= size:
        raise ValueError(f"Invalid destination offset {offset} for {name}")
    if offset < size:
        with (source_dir / name).open("rb") as source:
            source.seek(offset)
            write = (
                f"set -eu; current=0; "
                f"if test -f {partial}; then current=$(stat -c %s {partial}); fi; "
                f'test "$current" = {offset}; exec gzip -dc >> {partial}'
            )
            with subprocess.Popen(["gzip", "-1"], stdin=source, stdout=subprocess.PIPE) as compressor:
                try:
                    run_link(link, destination, write, stdin=compressor.stdout)
                finally:
                    compressor.stdout.close()
                if compressor.wait() != 0:
                    raise OSError(f"Compression failed for {name}")
    digest = shlex.quote(part["sha256"])
    validate = (
        f"set -eu; candidate={final}; "
        f'if ! test -f "$candidate"; then candidate={partial}; fi; '
        f'test "$(stat -c %s "$candidate")" = {size}; '
        f'actual=$(sha256sum "$candidate"); test "${{actual%% *}}" = {digest}; '
        f'if test "$candidate" = {partial}; then mv -n -- {partial} {final}; fi'
    )
    run_link(link, destination, validate, timeout=180)
    print(f"OPEN38K_DIRECT_PART_VERIFIED {name} bytes={size}", flush=True)


def send(args):
    metadata = load_json(args.parts_dir / MANIFEST)
    parts = metadata["parts"][-args.tail_parts:]
    links = [path for path in sorted(args.links.glob("m[0-9]*")) if path.is_socket()]
    if not links or len(parts) != args.tail_parts:
        raise ValueError("Missing direct SSH sockets or requested tail shards")
    final = shlex.quote(str(args.target_dir / MANIFEST))
    temporary = shlex.quote(str(args.target_dir / (MANIFEST + ".partial")))
    with (args.parts_dir / MANIFEST).open("rb") as manifest:
        run_link(links[0], args.destination, f"set -eu; mkdir -p {shlex.quote(str(args.target_dir))}; "
                 f"cat > {temporary}; mv -- {temporary} {final}", stdin=manifest, timeout=40)
    print(f"OPEN38K_DIRECT_PARALLEL_START links={len(links)} tail_parts={len(parts)} "
          f"bytes={sum(p['bytes'] for p in parts)}", flush=True)

    def worker(index):
        for part in list(reversed(parts))[index::len(links)]:
            for attempt in range(3):
                try:
                    send_part(links[index], args.destination, args.target_dir, args.parts_dir, part)
                    break
                except (OSError, subprocess.SubprocessError) as error:
                    if attempt == 2:
                        raise
                    print(f"OPEN38K_DIRECT_RETRY {part['name']} {error}", flush=True)
                    time.sleep(15)

    with ThreadPoolExecutor(max_workers=len(links)) as pool:
        list(pool.map(worker, range(len(links))))
    print("OPEN38K_DIRECT_TAIL_COMPLETE", flush=True)


def stop_prefix_receiver(pid, archive):
    proc = Path(f"/proc/{pid}")
    if not proc.exists():
        return
    args = (proc / "cmdline").read_bytes().split(b"\0")
    if not args[0]:
        return
    try:
        archive_index = args.index(b"--archive") + 1
    except ValueError as error:
        raise RuntimeError(f"PID {pid} is no longer the archive receiver") from error
    configured_archive = proc.joinpath("cwd", os.fsdecode(args[archive_index])).resolve()
    if configured_archive != archive.resolve() or b"apply" not in args or not any(
        argument.endswith(b"resume_open38k.py") for argument in args
    ):
        raise RuntimeError(f"PID {pid} is no longer the expected prefix receiver")
    try:
        os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        pass


def finish(args):
    sources = expected(args.original)
    names = list(sources.values())
    waiting = args.parts_dir / MANIFEST
    print("OPEN38K_WAIT_FOR_PREFIX_AND_TAIL", flush=True)
    while not args.final.exists():
        if waiting.is_file():
            manifest_parts = load_json(waiting)["parts"]
            first = len(manifest_parts) - args.tail_parts
            if first < 0:
                raise ValueError("The direct tail manifest is incomplete")
            # Earlier verified parts can shorten the remaining prefix transfer.
            while first > 0 and (args.parts_dir / manifest_parts[first - 1]["name"]).is_file():
                first -= 1
            parts = manifest_parts[first:]
            if all((args.parts_dir / part["name"]).is_file() for part in parts):
                try:
                    plan = inspect(args.archive, names)
                except FileNotFoundError:
                    if args.final.exists():
                        return
                    raise
                except ValueError as error:
                    if "changed during inspection" not in str(error):
                        raise
                    time.sleep(15)
                    continue
                if len(plan["done_members"]) >= parts[0]["start"]:
                    verify_parts(args.parts_dir, names, len(plan["done_members"]))
                    stop_prefix_receiver(args.receiver_pid, args.archive)
                    for _ in range(20):
                        if args.final.exists():
                            return
                        try:
                            assemble(sources, inspect(args.archive, names), args.archive, args.lock,
                                     args.parts_dir)
                            break
                        except BlockingIOError:
                            time.sleep(1)
                    else:
                        raise RuntimeError("Prefix writer did not release the archive lock")
                    args.archive.replace(args.final)
                    print(f"DOMAIN_AUDIO_VERIFIED general {len(names)} {args.final}", flush=True)
                    return
        time.sleep(60)
    print(f"OPEN38K_ALREADY_PUBLISHED {args.final}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    send_cmd = commands.add_parser("send")
    send_cmd.add_argument("--parts-dir", type=Path, required=True)
    send_cmd.add_argument("--links", type=Path, required=True)
    send_cmd.add_argument("--target-dir", type=Path, required=True)
    send_cmd.add_argument("--destination", required=True)
    finish_cmd = commands.add_parser("finish")
    for name in ("original", "parts-dir", "archive", "lock", "final"):
        finish_cmd.add_argument(f"--{name}", type=Path, required=True)
    finish_cmd.add_argument("--receiver-pid", type=int, required=True)
    for command in (send_cmd, finish_cmd):
        command.add_argument("--tail-parts", type=int, default=7)
    args = parser.parse_args()
    if args.tail_parts < 1:
        parser.error("--tail-parts must be positive")
    if args.action == "send":
        send(args)
    else:
        finish(args)


if __name__ == "__main__":
    main()
