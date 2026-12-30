"""Build the exact cluster domain splits and optionally pack a small cross-domain smoke run."""

import argparse
from collections import Counter
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile


MIX = {"general": 0.30, "speech": 0.35, "qualispeech": 0.35}
EXPECTED = {"train": (34887, 18000, 73906), "val": (3000, 1500, 3500)}


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"Duplicate question IDs in {path}")
    return rows


def allow(rows, path):
    ids = path.read_text(encoding="utf-8").split()
    ids_set = set(ids)
    selected = [row for row in rows if row["id"] in ids_set]
    if len(selected) != len(ids) or len(ids_set) != len(ids):
        raise ValueError(f"Unexpected allowlist entries in {path}")
    return selected


def original_splits(root):
    general = read_rows(root / "open38k.train.jsonl")
    general_root = root / "val3k_exp"
    speech = root / "mmsu_speech_exp"
    quality = root / "qs_full_exp"
    sources = {
        "train": (
            allow(general, general_root / "train35k.allowlist.txt"),
            read_rows(speech / "mmsu_speech_train_18000.manifest.jsonl"),
            read_rows(quality / "qs_train_73906.manifest.jsonl"),
        ),
        "val": (
            allow(general, general_root / "val3k.allowlist.txt"),
            read_rows(speech / "mmsu_speech_val_1500.manifest.jsonl"),
            allow(read_rows(quality / "qs_val_15169.manifest.jsonl"), quality / "qs_val_3500.allowlist.txt"),
        ),
    }
    for split, groups in sources.items():
        sizes = tuple(map(len, groups))
        if sizes != EXPECTED[split]:
            raise ValueError(f"{split} counts {sizes} != {EXPECTED[split]}")
    result = {
        split: [dict(row, domain=domain, split=split)
                for domain, rows in zip(MIX, groups)
                for row in rows]
        for split, groups in sources.items()
    }
    identifiers = [{row["id"] for row in rows} for rows in result.values()]
    if any(len(ids) != len(rows) for ids, rows in zip(identifiers, result.values())) or identifiers[0] & identifiers[1]:
        raise ValueError("Duplicate question IDs within or between domain splits")
    return result


def digest(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def ref_key(row):
    ref = row["audio_ref"]
    return ref["kind"], ref["path"], ref.get("member", "")


def encode_rows(rows):
    return "".join(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in rows).encode()


def summary(splits, smoke):
    return {
        "original_fir_manifests": True,
        "smoke_subset": smoke,
        "domain_mix": MIX,
        "split_counts": {split: dict(Counter(row["domain"] for row in rows)) for split, rows in splits.items()},
    }


def smoke_rows(splits, per_domain):
    selected = {}
    for split, rows in splits.items():
        selected[split] = []
        for domain in MIX:
            domain_rows = (row for row in rows if row["domain"] == domain)
            ranked = sorted(domain_rows, key=lambda row: digest("af3-fir-smoke/" + row["id"]))
            chosen, seen = [], set()
            for row in ranked:
                key = ref_key(row)
                if key in seen:
                    continue
                seen.add(key)
                chosen.append(row)
                if len(chosen) == per_domain:
                    break
            if len(chosen) != per_domain:
                raise ValueError(f"Too few recordings in {split}/{domain}")
            selected[split].extend(chosen)
    return selected


def add_bytes(archive, path, payload):
    member = tarfile.TarInfo(path)
    member.mode = 0o644
    member.size = len(payload)
    archive.addfile(member, io.BytesIO(payload))


def packed_audio_name(ref):
    return digest(json.dumps(ref)) + Path(ref[2] or ref[1]).suffix


def stream_audio_members(archive, sources):
    source_tar = None
    source_tar_path = None
    try:
        for (kind, path, member), dest in sorted(sources.items()):
            if kind == "file":
                archive.add(path, arcname=dest, recursive=False)
                continue
            if kind != "tar":
                raise ValueError(f"Unsupported source audio reference: {kind}")
            if path != source_tar_path:
                if source_tar is not None:
                    source_tar.close()
                source_tar = tarfile.open(path, "r:")
                source_tar_path = path
            source_info = source_tar.getmember(member)
            info = tarfile.TarInfo(dest)
            info.size = source_info.size
            info.mode = 0o644
            with source_tar.extractfile(source_info) as audio:
                archive.addfile(info, audio)
    finally:
        if source_tar is not None:
            source_tar.close()


def stream_smoke(splits, stream):
    sources = {}
    bundle_rows = {}
    for split, rows in splits.items():
        bundle_rows[split] = []
        for row in rows:
            ref = ref_key(row)
            dest = f"audio/{packed_audio_name(ref)}"
            sources[ref] = dest
            bundle_rows[split].append(dict(
                row, audio_key=dest, original_audio_ref=row["audio_ref"],
                audio_ref={"kind": "file", "path": dest},
            ))

    with tarfile.open(fileobj=stream, mode="w|") as out:
        for split, rows in bundle_rows.items():
            add_bytes(out, f"manifests/{split}.jsonl", encode_rows(rows))
        add_bytes(out, "manifests/summary.json", json.dumps(summary(bundle_rows, True), indent=2).encode())
        stream_audio_members(out, sources)


def domain_members(splits, domain):
    return {ref_key(row): packed_audio_name(ref_key(row)) for rows in splits.values()
            for row in rows if row["domain"] == domain}


def verify_bundle(splits, bundle_root, domain):
    expected = set(domain_members(splits, domain).values())
    bundle = bundle_root.resolve() / f"{domain}.tar"
    with tarfile.open(bundle, "r:") as archive:
        names = [info.name for info in archive if info.isfile()]
    if len(names) != len(expected) or set(names) != expected:
        raise ValueError(f"Audio bundle differs from original manifests: {bundle}")
    print(f"DOMAIN_AUDIO_VERIFIED {domain} {len(expected)} {bundle}", flush=True)


def use_bundles(splits, bundle_root):
    for rows in splits.values():
        for row in rows:
            row["original_audio_ref"] = row["audio_ref"]
            name = packed_audio_name(ref_key(row))
            row["audio_key"] = name
            row["audio_ref"] = {"kind": "tar", "path": str(bundle_root.resolve() / f"{row['domain']}.tar"), "member": name}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--smoke-per-domain", type=int, default=0)
    parser.add_argument("--pack-domain", choices=tuple(MIX))
    parser.add_argument("--audio-bundles", type=Path)
    parser.add_argument("--verify-domain", choices=tuple(MIX))
    parser.add_argument("--index-only", action="store_true",
                        help="Write archive references before transfer. Verify each archive before extraction.")
    args = parser.parse_args()
    splits = original_splits(args.original)
    if args.smoke_per_domain > 0:
        stream_smoke(smoke_rows(splits, args.smoke_per_domain), sys.stdout.buffer)
        return
    if args.pack_domain:
        with tarfile.open(fileobj=sys.stdout.buffer, mode="w|") as archive:
            stream_audio_members(archive, domain_members(splits, args.pack_domain))
        return
    if args.verify_domain:
        if args.audio_bundles is None:
            parser.error("--verify-domain requires --audio-bundles")
        verify_bundle(splits, args.audio_bundles, args.verify_domain)
        return
    if args.out is None:
        parser.error("--out is required for full manifests")
    if args.audio_bundles:
        if not args.index_only:
            for domain in MIX:
                verify_bundle(splits, args.audio_bundles, domain)
        use_bundles(splits, args.audio_bundles)
    args.out.mkdir(parents=True, exist_ok=True)
    for split, rows in splits.items():
        temp = args.out / f"{split}.jsonl.tmp"
        temp.write_bytes(encode_rows(rows))
        temp.replace(args.out / f"{split}.jsonl")
    report = json.dumps(summary(splits, False), indent=2)
    report_tmp = args.out / "summary.json.tmp"
    report_tmp.write_text(report + "\n", encoding="utf-8")
    report_tmp.replace(args.out / "summary.json")
    print(report)


if __name__ == "__main__":
    main()
