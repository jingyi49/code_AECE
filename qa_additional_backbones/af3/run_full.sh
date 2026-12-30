#!/usr/bin/env bash
# Run the original three-domain QA train/validation splits with frozen AF3.
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
run_root="$PWD"
python_bin="${AF3_PYTHON:-/path/to/deployment/venv/bin/python}"
manifest_dir="${AF3_MANIFEST_DIR:-$run_root/streaming_manifests}"
cache_dir="${AF3_CACHE_DIR:-$run_root/cache}"
results_dir="${AF3_RESULTS_DIR:-$run_root/results}"
audio_dir="$run_root/audio_bundles"
quality_cache="${AF3_QUALISPEECH_CACHE_DIR:-$cache_dir}"
extra_cache_args=()
if [[ "$quality_cache" != "$cache_dir" ]]; then
    extra_cache_args=(--cache-shard "$quality_cache")
fi

exec 9>"$run_root/full.lock"
flock -n 9
mkdir -p "$cache_dir" "$quality_cache"

if [[ -n "${AF3_MANIFEST_DIR:-}" ]]; then
    "$python_bin" -u extract_af3.py \
        --manifests "$manifest_dir" --out "$cache_dir" --split val --split train --compress-features
else
    "$python_bin" -u prepare_original.py --original original_manifests \
        --out "$manifest_dir" --audio-bundles "$audio_dir" --index-only
    for domain in speech qualispeech general; do
        printf 'WAITING_FOR_DOMAIN_AUDIO %s\n' "$domain"
        until [[ -s "$audio_dir/$domain.tar" ]]; do
            sleep 30
        done
        "$python_bin" -u prepare_original.py --original original_manifests \
            --audio-bundles "$audio_dir" --verify-domain "$domain"
        domain_cache="$cache_dir"
        if [[ "$domain" == qualispeech ]]; then
            domain_cache="$quality_cache"
        fi
        free_gib=5
        if [[ ! -s "$audio_dir/general.tar" && "$(stat -c %d "$audio_dir")" == "$(stat -c %d "$domain_cache")" ]]; then
            free_gib=25
        fi
        "$python_bin" -u extract_af3.py --manifests "$manifest_dir" --out "$domain_cache" \
            --split val --split train --domain "$domain" --min-free-gib "$free_gib" --compress-features
    done
fi

"$python_bin" -u train_af3_head.py \
    --cache "$cache_dir" --output "$results_dir" \
    --domain-mix general=.30,speech=.35,qualispeech=.35 \
    --expect-train 126793 --expect-val 8000 --skip-test "${extra_cache_args[@]}"
