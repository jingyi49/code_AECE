#!/bin/bash
#SBATCH --job-name=mmsu-sag
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=01:15:00
#SBATCH --array=0-1
#SBATCH --output=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp/mmsu_sa_grid/logs/mmsu-sag-%A_%a.log
set -euo pipefail
AMCQ=/path/to/scratch/audiomcq_attention_cem_20261123
EXP=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp
OFF=$EXP/official_eval
SPE=$EXP/mmsu_speech_exp
GRD=$SPE/mmsu_sa_grid
source "$AMCQ/cluster.env"
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

if [ "$SLURM_ARRAY_TASK_ID" -eq 0 ]; then
  TAG=sa_15_70_2_32
  PARAMS="15 70 2 32"
else
  TAG=sa_30_100_4_48
  PARAMS="30 100 4 48"
fi

srun "$PYTHON" "$GRD/make_mmsu_sa.py" $PARAMS "$GRD/$TAG"
srun "$PYTHON" "$OFF/eval_bench_e2e.py"   --manifest "$GRD/$TAG/manifest.jsonl"   --model "$MODEL"   --head-source "$EXP/head_abcd_letter_ctx.py"   --out-dir "$GRD/$TAG/res"   --ckpt "s1_last=$SPE/s1_m30_35_35/last.pt"   --ckpt "s2_bb_best=$SPE/s2_noce_bcebrier/best.pt"   --ckpt "s2_bce_best=$SPE/s2_noce_bce/best.pt"
echo "MMSU_SA_DONE_$TAG"
