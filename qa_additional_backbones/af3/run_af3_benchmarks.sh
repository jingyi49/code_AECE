#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
run_dir="$(realpath "${1:?Pass the directory containing official_fir_manifests}")"
python_bin="${AF3_PYTHON:-/path/to/deployment/venv/bin/python}"
dataset_root="${AF3_TEST_DATASETS:-/path/to/workspace/datasets}"
checkpoint_dir="$PWD/results"
probe_dir="$run_dir/linear_probe_train"

exec 9>"$run_dir/benchmark.lock"
flock -n 9
"$python_bin" -u prepare_af3_benchmarks.py \
    --source "$run_dir/official_fir_manifests" --datasets "$dataset_root" \
    --train-val "$PWD/streaming_manifests" --output "$run_dir/manifests"

tasks=(mmau mmsu qualispeech)
counts=(1000 5000 12964)
for i in "${!tasks[@]}"; do
    task="${tasks[i]}"
    count="${counts[i]}"
    task_dir="$run_dir/$task"
    feature_dir="$task_dir/cache"
    free_gib=5
    if [[ "$task" == qualispeech && -n "${AF3_TEST_QUALISPEECH_CACHE:-}" ]]; then
        feature_dir="$AF3_TEST_QUALISPEECH_CACHE"
        free_gib=2
    fi
    printf 'AF3_BENCHMARK_START %s count=%s\n' "$task" "$count"
    if [[ ! -s "$task_dir/softgate/metrics.json" ]]; then
        "$python_bin" -u extract_af3.py --manifests "$run_dir/manifests/$task" \
            --out "$feature_dir" --split test --compress-features --min-free-gib "$free_gib"
        "$python_bin" -u eval_af3_softgate.py --cache "$feature_dir" \
            --checkpoints "$checkpoint_dir" --output "$task_dir/softgate" --expect-test "$count"
    fi
    if [[ ! -s "$task_dir/linear_probe/metrics.json" ]]; then
        flock "$run_dir/probe.lock" true
        test -s "$probe_dir/training.json" && test -s "$probe_dir/best.pt"
        "$python_bin" -u eval_af3_linear_probe.py test --cache "$feature_dir" \
            --checkpoint "$probe_dir/best.pt" --output "$task_dir/linear_probe" --expect-test "$count"
    fi
    "$python_bin" -u - "$task" "$count" "$task_dir" "$run_dir/manifests/manifest_summary.json" <<'PY'
import json
from pathlib import Path
import sys

from train_af3_head import summarize, write_json

task, expected, directory, manifest_summary = sys.argv[1:]
directory = Path(directory)
soft_path = directory / "softgate"
probe_path = directory / "linear_probe"


def predictions(path):
    with path.open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source if line.strip()]
    by_id = {row["id"]: row for row in rows}
    if len(by_id) != len(rows):
        raise ValueError(f"Duplicate prediction IDs in {path}")
    return by_id


soft = predictions(soft_path / "test_predictions.jsonl")
probe = predictions(probe_path / "predictions.jsonl")
if (
    soft.keys() != probe.keys()
    or len(soft) != int(expected)
    or any(soft[key]["correct"] != probe[key]["correct"] for key in soft)
):
    raise ValueError(f"Mismatched prediction coverage for {task}")


def comparison(ids):
    soft_rows = [soft[key] for key in ids]
    probe_rows = [probe[key] for key in ids]
    return {
        "n": len(ids),
        "af3_base_accuracy": sum(row["correct"] for row in soft_rows) / len(ids),
        "linear_probe": summarize(probe_rows, "linear_probe_confidence")["pooled"],
        "our_method": summarize(soft_rows, "blended_confidence", "reranked_index")["pooled"],
        "ftp": summarize(soft_rows, "ftp")["pooled"],
    }


audit = json.loads(Path(manifest_summary).read_text())["leakage_audit"]
overlap = set(audit["overlapping_test_ids"]).intersection(soft)
report = {"benchmark": task, "exact_overlap_rows": len(overlap), "official": comparison(list(soft))}
if overlap:
    report["excluding_exact_overlaps"] = comparison([key for key in soft if key not in overlap])
write_json(directory / "comparison.json", report)
print("AF3_BENCHMARK_COMPLETE", task, flush=True)
PY
done
printf 'AF3_ALL_BENCHMARKS_COMPLETE\n'
