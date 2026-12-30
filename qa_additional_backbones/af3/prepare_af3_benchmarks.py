"""Remap the original cluster test manifests to matching AutoDL recordings."""

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import tarfile


BENCHMARKS = {
    "mmau": ("mmau_1000.manifest.jsonl", "MMAU/test-mini-audios", 1000, 1000),
    "mmsu": ("mmsu_5000.manifest.jsonl", "MMSU/audio", 5000, 5000),
    "qualispeech": (
        "qualispeech_12964.manifest.jsonl", "QualiSpeech/data/test_wavs/test", 12964, 1852
    ),
}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg"}


def read_rows(path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            if line.strip():
                yield json.loads(line)


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def prepare(benchmark, manifest, audio_dir, expected_rows, expected_audio):
    audio_by_stem = {}
    for path in audio_dir.iterdir():
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
            if path.stem in audio_by_stem:
                raise ValueError(f"Multiple AutoDL recordings for {path.stem} in {audio_dir}")
            audio_by_stem[path.stem] = path

    rows, paths, identifiers = [], set(), set()
    for row in read_rows(manifest):
        identifier = row["id"]
        if row["task"] != benchmark or row["split"] != "test" or identifier in identifiers:
            raise ValueError(f"Unexpected or duplicate test row {identifier} in {manifest}")
        choices = row["choices"]
        gold = row["gold_index"]
        accepted = row.get("gold_indices", [gold])
        if (
            not 2 <= len(choices) <= 8
            or gold not in accepted
            or any(not isinstance(index, int) or not 0 <= index < len(choices) for index in accepted)
            or any(choices[index] != row["answer"] for index in accepted)
        ):
            raise ValueError(f"Invalid candidate annotation for {identifier}")
        reference = row["audio_ref"]
        if reference["kind"] != "file":
            raise ValueError(f"Expected cluster audio file for {identifier}")
        original = Path(reference["path"])
        wav = audio_by_stem.get(original.stem)
        if wav is None or wav.stat().st_size == 0:
            raise FileNotFoundError(f"Missing AutoDL recording {original.name} for {identifier}")
        identifiers.add(identifier)
        paths.add(wav)
        rows.append(dict(
            row,
            gold_indices=accepted,
            audio_ref={"kind": "file", "path": str(wav)},
            original_audio_ref=reference,
        ))

    if len(rows) != expected_rows or len(paths) != expected_audio:
        raise ValueError(f"Unexpected {benchmark} counts: {len(rows)} questions, {len(paths)} audio")
    return rows, paths


def audit(benchmarks, train_val):
    test_ids = {row["id"] for rows, _ in benchmarks.values() for row in rows}
    test_groups = {row["source_group"] for rows, _ in benchmarks.values() for row in rows}
    test_paths = set().union(*(paths for _, paths in benchmarks.values()))
    test_sizes = {path.stat().st_size for path in test_paths}
    test_audio = defaultdict(list)
    for path in sorted(test_paths):
        test_audio[sha256(path)].append(str(path))

    archives = defaultdict(lambda: defaultdict(set))
    counts = {}
    for split, expected in (("train", 126793), ("val", 8000)):
        n = 0
        for row in read_rows(train_val / f"{split}.jsonl"):
            n += 1
            if row["id"] in test_ids or row["source_group"] in test_groups:
                raise ValueError(f"Test row or source group overlaps {split}: {row['id']}")
            ref = row["audio_ref"]
            if ref["kind"] != "tar":
                raise ValueError(f"Expected tar-based training audio for {row['id']}")
            archives[Path(ref["path"])][ref["member"]].add(split)
        if n != expected:
            raise ValueError(f"Expected {expected} {split} rows, found {n}")
        counts[split] = n

    n_audio = 0
    overlap_audio = defaultdict(set)
    for archive, members in sorted(archives.items()):
        found = set()
        with tarfile.open(archive, "r:") as handle:
            for member in handle:
                if not member.isfile() or member.name not in members:
                    continue
                found.add(member.name)
                if member.size in test_sizes:
                    with handle.extractfile(member) as audio:
                        matches = test_audio.get(hashlib.file_digest(audio, "sha256").hexdigest(), ())
                    for path in matches:
                        overlap_audio[path].update(members[member.name])
        if found != members.keys():
            raise ValueError(f"Missing {len(members.keys() - found)} training recordings in {archive}")
        n_audio += len(found)
    overlap_splits = {}
    overlap_counts = {}
    for name, (rows, _) in benchmarks.items():
        matches = {
            row["id"]: sorted(overlap_audio[row["audio_ref"]["path"]])
            for row in rows
            if row["audio_ref"]["path"] in overlap_audio
        }
        overlap_splits.update(matches)
        overlap_counts[name] = len(matches)
    return {
        "checked_train_val_rows": counts,
        "checked_train_val_audio": n_audio,
        "test_audio_checked": len(test_paths),
        "matching_test_ids_or_source_groups": 0,
        "matching_exact_audio_sha256": len(overlap_audio),
        "matching_exact_audio_by_benchmark": overlap_counts,
        "overlapping_test_ids": sorted(overlap_splits),
        "overlap_splits_by_test_id": overlap_splits,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="Original cluster test JSONL directory")
    parser.add_argument("--datasets", required=True, type=Path, help="AutoDL datasets directory")
    parser.add_argument("--train-val", required=True, type=Path, help="AF3 streaming manifest directory")
    parser.add_argument("--output", type=Path, help="Write the remapped manifests and audit here")
    args = parser.parse_args()

    benchmarks, summary = {}, {}
    for name, (filename, relative_dir, n, audio_n) in BENCHMARKS.items():
        source = args.source / filename
        rows, paths = prepare(name, source, args.datasets.resolve() / relative_dir, n, audio_n)
        benchmarks[name] = rows, paths
        summary[name] = {
            "questions": len(rows),
            "audio": len(paths),
            "multiple_gold": sum(len(row["gold_indices"]) > 1 for row in rows),
            "source": filename,
            "source_sha256": sha256(source),
        }
    summary["leakage_audit"] = audit(benchmarks, args.train_val)
    for rows, _ in benchmarks.values():
        overlap = summary["leakage_audit"]["overlap_splits_by_test_id"]
        for row in rows:
            row["audio_overlap_train_val"] = overlap.get(row["id"], [])

    report = json.dumps(summary, ensure_ascii=False, sort_keys=True, indent=2)
    if args.output is not None:
        for name, (rows, _) in benchmarks.items():
            directory = args.output / name
            directory.mkdir(parents=True, exist_ok=True)
            temp = directory / "test.jsonl.tmp"
            with temp.open("w", encoding="utf-8") as output:
                for row in rows:
                    output.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
            temp.replace(directory / "test.jsonl")
        temp = args.output / "manifest_summary.json.tmp"
        temp.write_text(report + "\n", encoding="utf-8")
        temp.replace(args.output / "manifest_summary.json")
    print(report, flush=True)


if __name__ == "__main__":
    main()
