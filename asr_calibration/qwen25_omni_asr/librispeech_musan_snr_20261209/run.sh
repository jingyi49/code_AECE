#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
exec 9>.evaluate.lock
flock -n 9
python=/path/to/deployment/venv/bin/python
echo "WAITING_FOR_VERIFIED_ARCHIVE"
while [[ ! -s data/test-clean.tar.gz ]]; do
    active=0
    for pidfile in download_hf.pid download.pid; do
        if [[ -s "$pidfile" ]]; then
            pid=$(cat "$pidfile")
            if ps -p "$pid" -o stat= | grep -qv '^Z'; then active=1; fi
        fi
    done
    if (( active == 0 )); then
        bash download_hf.sh >>download_hf.log 2>&1
    fi
    sleep 8
done
"$python" -u prepare_data.py --data-dir data \
    --noise data/noise-free-sound-0030.wav \
    --noise-sha256 ead234fde2621c274d6643d3b7db046609bf7ccaf22505e258cb2959601e4c8e
echo "STARTING_FULL_EVALUATION"
exec "$python" -u evaluate_snr.py --manifest data/test-clean.jsonl \
    --noise data/noise-free-sound-0030.wav --out results --batch-size "${1:-32}"

