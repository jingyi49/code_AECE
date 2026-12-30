#!/usr/bin/env bash
# Replicate the three-domain QA experiment with the frozen SALMONN-2 backbone.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
experiment="$PWD"
shared="${SALMONN2_SHARED_SOURCE_DIR:-$experiment/../af3_3dom_qa_20261209}"
manifests="$shared/streaming_manifests"
test_manifests="$shared/benchmark_eval_20261211/manifests"
python_bin="${SALMONN2_PYTHON:-/path/to/deployment/venv/bin/python}"
cache="$experiment/cache"
quality_cache="${SALMONN2_QUALISPEECH_CACHE:-$cache}"
results="$experiment/results"
tests="$experiment/benchmarks"
backbone="marcoyang/SALMONN-2-8B"
feature_dim=4096

exec 9>"$experiment/full.lock"
flock -n 9
mkdir -p "$cache" "$quality_cache" "$tests"
export SALMONN2_SHARED_SOURCE_DIR="$shared"
export PYTHONPATH="$shared${PYTHONPATH:+:$PYTHONPATH}"

if [[ "$quality_cache" == "$cache" ]]; then
    cache_args=(--cache "$cache")
else
    cache_args=(--cache "$cache" --cache-shard "$quality_cache")
fi

if [[ ! -s "$results/metrics.json" ]]; then
    for domain in speech qualispeech general; do
        domain_cache="$cache"
        min_free=5
        if [[ "$domain" == qualispeech ]]; then
            domain_cache="$quality_cache"
            if [[ "$quality_cache" != "$cache" ]]; then
                min_free=3
            fi
        fi
        printf 'SALMONN2_EXTRACT_DOMAIN %s\n' "$domain"
        "$python_bin" -u extract_salmonn2.py --manifests "$manifests" --out "$domain_cache" \
            --split val --split train --domain "$domain" --compress-features --min-free-gib "$min_free"
    done

    "$python_bin" -u "$shared/train_af3_head.py" "${cache_args[@]}" --output "$results" \
        --backbone "$backbone" --feature-dim "$feature_dim" \
        --letter-embeddings "$cache/salmonn2_letter_embs.pt" \
        --domain-mix general=.30,speech=.35,qualispeech=.35 \
        --expect-train 126793 --expect-val 8000 --skip-test
fi

probe_track="$tests/probe_train"
probe_pid=
if [[ ! -s "$probe_track/training.json" ]]; then
    "$python_bin" -u "$shared/eval_af3_linear_probe.py" train "${cache_args[@]}" \
        --feature-dim "$feature_dim" --output "$probe_track" >> "$tests/probe.log" 2>&1 &
    probe_pid=$!
fi

tasks=(mmau mmsu qualispeech)
sizes=(1000 5000 12964)
for i in "${!tasks[@]}"; do
    task="${tasks[i]}"
    size="${sizes[i]}"
    test_dir="$tests/$task"
    printf 'SALMONN2_TEST_START %s count=%s\n' "$task" "$size"
    if [[ ! -s "$test_dir/softgate/metrics.json" ]]; then
        "$python_bin" -u extract_salmonn2.py --manifests "$test_manifests/$task" \
            --out "$test_dir/cache" --split test --compress-features --min-free-gib 5
        "$python_bin" -u "$shared/eval_af3_softgate.py" --cache "$test_dir/cache" \
            --checkpoints "$results" --output "$test_dir/softgate" \
            --feature-dim "$feature_dim" --expect-test "$size"
    fi
    if [[ -n "$probe_pid" ]]; then
        wait "$probe_pid"
        probe_pid=
    fi
    if [[ ! -s "$test_dir/linear_probe/metrics.json" ]]; then
        "$python_bin" -u "$shared/eval_af3_linear_probe.py" test --cache "$test_dir/cache" \
            --checkpoint "$probe_track/best.pt" --output "$test_dir/linear_probe" \
            --feature-dim "$feature_dim" --expect-test "$size"
    fi
    printf 'SALMONN2_TEST_COMPLETE %s\n' "$task"
done

"$python_bin" -u summarize_benchmarks.py "${cache_args[@]}" --benchmarks "$tests" \
    --manifest-summary "$test_manifests/manifest_summary.json"
printf 'SALMONN2_ALL_BENCHMARKS_COMPLETE\n'
