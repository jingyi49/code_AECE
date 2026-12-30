#!/bin/bash
#SBATCH --job-name=lp-3dom
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:30:00
#SBATCH --output=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp/logs/lp-3dom-%j.log
set -euo pipefail
source /path/to/scratch/audiomcq_attention_cem_20261123/cluster.env
EXP=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp
QSE=$EXP/qs_full_exp
SPE=$EXP/mmsu_speech_exp
srun "$PYTHON" "$SPE/train_3dom_s1.py"   --gen-cache "$EXP/cache"   --gen-manifest "$EXP/open38k.train.jsonl"   --gen-train-allowlist "$EXP/val3k_exp/train35k.allowlist.txt"   --gen-val-allowlist "$EXP/val3k_exp/val3k.allowlist.txt"   --sp-train-cache "$SPE/sp_train_cache"   --sp-train-manifest "$SPE/mmsu_speech_train_18000.manifest.jsonl"   --sp-val-cache "$SPE/sp_val_cache"   --sp-val-manifest "$SPE/mmsu_speech_val_1500.manifest.jsonl"   --qs-train-cache "$QSE/qs_train_cache"   --qs-train-manifest "$QSE/qs_train_73906.manifest.jsonl"   --qs-val-cache "$QSE/qs_val_cache"   --qs-val-manifest "$QSE/qs_val_15169.manifest.jsonl"   --qs-val-allowlist "$QSE/qs_val_3500.allowlist.txt"   --cache-stats "$EXP/cache_stats"   --head-source "$SPE/head_linear_probe.py"   --output "$SPE/linear_probe_m30_35_35"   --mix 0.30,0.35,0.35   --steps-per-epoch 3000   --batch-questions 8   --epochs 8   --lr 3e-4   --bce-only   --io-workers 2
