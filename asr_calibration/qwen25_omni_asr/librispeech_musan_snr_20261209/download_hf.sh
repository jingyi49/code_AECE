#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/data"
file=test-clean.tar.gz
sha=39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23
md5=32fa31d27d2e1cad72775fee3f4849a9
if [[ ! -s "$file" ]]; then
    curl -fL --retry 5 --retry-delay 2 --connect-timeout 12 --max-time 420 \
        -C - 'https://hf-mirror.com/datasets/k2-fsa/LibriSpeech/resolve/b84d8a42f9260b38890333f5913825c38e9541a3/test-clean.tar.gz' \
        -o "$file.hf.part"
    printf '%s  %s\n' "$sha" "$file.hf.part" | sha256sum -c -
    printf '%s  %s\n' "$md5" "$file.hf.part" | md5sum -c -
    mv "$file.hf.part" "$file"
fi
stat -c 'ARCHIVE_READY %s bytes %n' "$file"

