#!/usr/bin/env bash
set -euo pipefail
PY=/path/to/deployment/venv/bin/python
DIR=/path/to/workspace/audio_calibration_final/asr_rerank_exp
for m in qwen af3 salmonn2; do
  echo ">>> STARTING SAP500 $m at $(date)"
  $PY -u $DIR/run_sap_rerank.py --model $m
done
echo "ALL_SAP500_RERANK_DONE at $(date)"
