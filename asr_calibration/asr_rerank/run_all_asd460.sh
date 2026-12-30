#!/usr/bin/env bash
set -euo pipefail
PY=/path/to/deployment/venv/bin/python
DIR=/path/to/workspace/audio_calibration_final/asr_rerank_exp
for m in qwen af3 salmonn2; do
  echo ">>> STARTING $m at $(date)"
  $PY -u $DIR/run_asd460_rerank.py --model $m
done
echo "ALL_ASD460_RERANK_DONE at $(date)"
