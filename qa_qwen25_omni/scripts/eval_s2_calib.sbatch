#!/bin/bash
#SBATCH --job-name=eval-s2nc
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=02:00:00
#SBATCH --array=0-3
#SBATCH --output=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp/logs/eval-s2nc-%A_%a.log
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
srun "$PYTHON" "$OFF/eval_bench_e2e.py"   --manifest "$MAN"   --model "$MODEL"   --head-source "$EXP/head_abcd_letter_ctx.py"   --out-dir "$SPE/official_eval_s2_noce/res_$NAME"   --ckpt "s2_bce_best=$SPE/s2_noce_bce/best.pt"   --ckpt "s2_bce_last=$SPE/s2_noce_bce/last.pt"   --ckpt "s2_bb_best=$SPE/s2_noce_bcebrier/best.pt"   --ckpt "s2_bb_last=$SPE/s2_noce_bcebrier/last.pt"
echo "EVAL_S2NC_DONE_$NAME"
