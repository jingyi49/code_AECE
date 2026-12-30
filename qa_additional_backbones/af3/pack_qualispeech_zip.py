"""Pack the exact QualiSpeech audio references from official local ZIPs."""

import argparse
from collections import defaultdict
import hashlib
import io
from pathlib import Path, PurePosixPath
import shutil
import tarfile
from zipfile import ZipFile

from prepare_original import domain_members, original_splits


def write_tar(sources, zip_root, output, source_hashes):
    paths = {"train": zip_root / "train_wav.zip", "val": zip_root / "val.zip"}
    by_split = defaultdict(list)
    for (kind, name, member), output_name in sources.items():
        source = PurePosixPath(name)
        if kind != "file" or member or source.parent.name not in paths:
            raise ValueError(f"Unexpected QualiSpeech source {name}")
        by_split[source.parent.name].append((source, output_name))
    with tarfile.open(output, "w") as out:
        for split, entries in sorted(by_split.items()):
            with ZipFile(paths[split]) as source_zip:
                by_name = defaultdict(list)
                for info in source_zip.infolist():
                    if not info.is_dir() and PurePosixPath(info.filename).suffix.lower() == ".wav":
                        by_name[PurePosixPath(info.filename).name].append(info)
                for source, out_name in entries:
                    matches = by_name[source.name]
                    if len(matches) != 1:
                        raise ValueError(f"Expected one ZIP member for {source}, got {len(matches)}")
                    info = matches[0]
                    with source_zip.open(info) as stream:
                        data = stream.read()
                    if hashlib.sha256(data).hexdigest() != source_hashes[str(source)]:
                        raise ValueError(f"ZIP audio differs from source: {source}")
                    entry = tarfile.TarInfo(out_name)
                    entry.mode = 0o644
                    entry.size = info.file_size
                    out.addfile(entry, io.BytesIO(data))
            print(f"QUALISPEECH_PACKED {split} {len(entries)} clips", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--emit-reference-hashes", action="store_true")
    modes.add_argument("--zip-root", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--source-hashes", type=Path)
    args = parser.parse_args()
    sources = domain_members(original_splits(args.original), "qualispeech")
    if args.emit_reference_hashes:
        for (kind, path, member), _ in sorted(sources.items()):
            if kind != "file" or member:
                raise ValueError(f"Unexpected QualiSpeech source {path}")
            with open(path, "rb") as stream:
                print(hashlib.file_digest(stream, "sha256").hexdigest(), path, sep="\t")
        return

    if args.out is None or args.source_hashes is None:
        parser.error("--zip-root requires --out and --source-hashes")
    hashes = {}
    for line in args.source_hashes.read_text(encoding="utf-8").splitlines():
        digest, path = line.split("\t", 1)
        if path in hashes:
            raise ValueError(f"Duplicate checksum for {path}")
        hashes[path] = digest
    if set(hashes) != {name for _kind, name, _member in sources}:
        raise ValueError("cluster checksums do not cover the selected recordings")
    if shutil.disk_usage(args.out.parent).free < 3 * 2**30:
        raise OSError("Insufficient space for the QualiSpeech audio archive")
    write_tar(sources, args.zip_root, args.out, hashes)
    print(f"QUALISPEECH_LOCAL_AUDIO_COMPLETE {len(sources)} {args.out}", flush=True)


if __name__ == "__main__":
    main()
