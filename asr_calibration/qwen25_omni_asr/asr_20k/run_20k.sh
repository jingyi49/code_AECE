#!/usr/bin/env bash
set -euo pipefail
cd /path/to/workspace/audio_calibration_final/asr_exp_20k
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
/path/to/deployment/venv/bin/python -u extract_20k.py
/path/to/deployment/venv/bin/python -u extract_transcript_embs_20k.py
/path/to/deployment/venv/bin/python -u train_eval_20k.py
