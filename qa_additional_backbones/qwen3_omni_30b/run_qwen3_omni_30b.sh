#!/usr/bin/env bash
# Run the three-domain QA experiment with frozen Qwen3-Omni-30B-A3B-Instruct.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
experiment="$PWD"
shared="${QWEN3_SHARED_SOURCE_DIR:-$experiment/../af3_3dom_qa_20261209}"
summarizer="${QWEN3_SUMMARIZER:-$experiment/../salmonn2_3dom_qa_20261211/summarize_benchmarks.py}"
manifests="${QWEN3_MANIFESTS:-$shared/streaming_manifests}"
test_manifests="${QWEN3_TEST_MANIFESTS:-$shared/benchmark_eval_20261211/manifests}"
mmsu_metadata="${QWEN3_MMSU_METADATA:-}"
python_bin="${QWEN3_PYTHON:-/path/to/deployment/venv/bin/python}"
model="${QWEN3_MODEL_DIR:-/path/to/workspace/models/Qwen3-Omni-30B-A3B-Instruct}"
general_cache="${QWEN3_GENERAL_CACHE:-$experiment/cache}"
speech_cache="${QWEN3_SPEECH_CACHE:-$general_cache}"
# Override this directory to retain the QualiSpeech cache across instance restarts.
quality_cache="${QWEN3_QUALISPEECH_CACHE:-/dev/shm/qwen3_omni_30b_3dom_qa_cache}"
results="${QWEN3_RESULTS:-$experiment/results}"
tests="${QWEN3_BENCHMARKS:-$experiment/benchmarks}"
test_cache="${QWEN3_TEST_CACHE:-$tests}"
min_free="${QWEN3_MIN_FREE_GIB:-5}"
quality_min_free="${QWEN3_QUALISPEECH_MIN_FREE_GIB:-$min_free}"
batch_size="${QWEN3_BATCH_SIZE:-16}"
backbone="Qwen/Qwen3-Omni-30B-A3B-Instruct"
feature_dim=2048

exec 9>"$experiment/full.lock"
flock -n 9

tasks=(mmau mmsu qualispeech)
sizes=(1000 5000 12964)
for required in "$manifests/train.jsonl" "$manifests/val.jsonl" \
    "$test_manifests/manifest_summary.json" "$summarizer"; do
    if [[ ! -s "$required" ]]; then
        printf 'Missing input file %s\n' "$required" >&2
        exit 1
    fi
done
for task in "${tasks[@]}"; do
    if [[ ! -s "$test_manifests/$task/test.jsonl" ]]; then
        printf 'Missing test manifest for %s under %s\n' "$task" "$test_manifests" >&2
        exit 1
    fi
done

mkdir -p "$general_cache" "$speech_cache" "$quality_cache" "$tests"
general_cache="$(cd -- "$general_cache" && pwd -P)"
speech_cache="$(cd -- "$speech_cache" && pwd -P)"
quality_cache="$(cd -- "$quality_cache" && pwd -P)"
export QWEN3_OMNI_SHARED_SOURCE_DIR="$shared"
export PYTHONPATH="$shared${PYTHONPATH:+:$PYTHONPATH}"

cache_args=(--cache "$general_cache")
if [[ "$speech_cache" != "$general_cache" ]]; then
    cache_args+=(--cache-shard "$speech_cache")
fi
if [[ "$quality_cache" != "$general_cache" && "$quality_cache" != "$speech_cache" ]]; then
    cache_args+=(--cache-shard "$quality_cache")
fi

extract() {
    "$python_bin" -u "$experiment/extract_qwen3_omni_30b.py" --model-dir "$model" \
        --compress-features --batch-size "$batch_size" "$@"
}

if [[ ! -s "$results/metrics.json" ]]; then
    domains=(speech qualispeech general)
    domain_caches=("$speech_cache" "$quality_cache" "$general_cache")
    free_floors=("$min_free" "$quality_min_free" "$min_free")
    for i in "${!domains[@]}"; do
        printf 'QWEN3_EXTRACT_DOMAIN %s batch=%s cache=%s\n' "${domains[i]}" "$batch_size" "${domain_caches[i]}"
        extract --manifests "$manifests" --out "${domain_caches[i]}" \
            --split val --split train --domain "${domains[i]}" --min-free-gib "${free_floors[i]}"
    done

    "$python_bin" -u "$shared/train_af3_head.py" "${cache_args[@]}" --output "$results" \
        --backbone "$backbone" --feature-dim "$feature_dim" \
        --letter-embeddings "$general_cache/qwen3_omni_30b_letter_embs.pt" \
        --domain-mix general=.30,speech=.35,qualispeech=.35 \
        --expect-train 126793 --expect-val 8000 --skip-test
fi

probe_track="$tests/probe_train"
probe_pid=
stop_probe() {
    if [[ -n "$probe_pid" ]]; then
        kill "$probe_pid" 2>/dev/null || true
        wait "$probe_pid" 2>/dev/null || true
    fi
}
trap stop_probe EXIT
if [[ ! -s "$probe_track/training.json" ]]; then
    "$python_bin" -u "$shared/eval_af3_linear_probe.py" train "${cache_args[@]}" \
        --feature-dim "$feature_dim" --output "$probe_track" >> "$tests/probe.log" 2>&1 &
    probe_pid=$!
fi

for i in "${!tasks[@]}"; do
    task="${tasks[i]}"
    size="${sizes[i]}"
    test_dir="$tests/$task"
    task_cache="$test_cache/$task/cache"
    printf 'QWEN3_TEST_START %s count=%s\n' "$task" "$size"
    need_softgate=0
    need_probe=0
    if [[ ! -s "$test_dir/softgate/metrics.json" || ! -s "$test_dir/softgate/test_predictions.jsonl" ]]; then
        need_softgate=1
    fi
    if [[ ! -s "$test_dir/linear_probe/metrics.json" || ! -s "$test_dir/linear_probe/predictions.jsonl" ]]; then
        need_probe=1
    fi
    if (( need_softgate )) || { (( need_probe )) && [[ ! -s "$task_cache/test.sqlite" ]]; }; then
        extract --manifests "$test_manifests/$task" --out "$task_cache" \
            --split test --min-free-gib "$min_free"
    fi
    if (( need_softgate )); then
        "$python_bin" -u "$shared/eval_af3_softgate.py" --cache "$task_cache" \
            --checkpoints "$results" --output "$test_dir/softgate" \
            --feature-dim "$feature_dim" --expect-test "$size"
    fi
    if [[ -n "$probe_pid" ]]; then
        wait "$probe_pid"
        probe_pid=
    fi
    if (( need_probe )); then
        "$python_bin" -u "$shared/eval_af3_linear_probe.py" test --cache "$task_cache" \
            --checkpoint "$probe_track/best.pt" --output "$test_dir/linear_probe" \
            --feature-dim "$feature_dim" --expect-test "$size"
    fi
    printf 'QWEN3_TEST_COMPLETE %s\n' "$task"
done

"$python_bin" -u "$summarizer" "${cache_args[@]}" --benchmarks "$tests" \
    --manifest-summary "$test_manifests/manifest_summary.json"
if [[ -n "$mmsu_metadata" ]]; then
    PYTHONPATH="$(dirname -- "$summarizer"):$PYTHONPATH" \
        "$python_bin" -u "$experiment/summarize_mmsu_subset.py" --benchmarks "$tests" \
        --metadata "$mmsu_metadata" --manifest-summary "$test_manifests/manifest_summary.json"
fi
printf 'QWEN3_ALL_BENCHMARKS_COMPLETE\n'
