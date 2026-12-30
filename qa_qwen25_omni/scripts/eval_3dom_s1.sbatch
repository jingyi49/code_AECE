#!/bin/bash
#SBATCH --job-name=eval-3dom
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp/logs/eval-3dom-%A_%a.log
set -euo pipefail
AMCQ=/path/to/scratch/audiomcq_attention_cem_20261123
EXP=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp
OFF=$EXP/official_eval
SPE=$EXP/mmsu_speech_exp
source "$AMCQ/cluster.env"
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
NAMES=(mmau_1000 mmsu_5000 qs_test_p0 qs_test_p1)
MANIFESTS=(
  "$OFF/mmau_1000.manifest.jsonl"
  "$OFF/mmsu_5000.manifest.jsonl"
  "$OFF/qualispeech_12964_part0.jsonl"
  "$OFF/qualispeech_12964_part1.jsonl"
)
NAME=${NAMES[$SLURM_ARRAY_TASK_ID]}
MAN=${MANIFESTS[$SLURM_ARRAY_TASK_ID]}
srun "$PYTHON" "$OFF/eval_bench_e2e.py"   --manifest "$MAN"   --model "$MODEL"   --head-source "$EXP/head_abcd_letter_ctx.py"   --out-dir "$SPE/official_eval_3dom/res_$NAME"   --ckpt "m35_30_35_best=$SPE/s1_m35_30_35/best.pt"   --ckpt "m35_30_35_last=$SPE/s1_m35_30_35/last.pt"   --ckpt "m35_25_40_best=$SPE/s1_m35_25_40/best.pt"   --ckpt "m35_25_40_last=$SPE/s1_m35_25_40/last.pt"   --ckpt "m30_35_35_best=$SPE/s1_m30_35_35/best.pt"   --ckpt "m30_35_35_last=$SPE/s1_m30_35_35/last.pt"
echo "EVAL_3DOM_DONE_$NAME"
