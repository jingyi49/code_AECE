#!/bin/bash
#SBATCH --job-name=full-misa
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --array=0-5
#SBATCH --output=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp/shuffled_a_exp/logs/full-misa-%A_%a.log
set -euo pipefail
AMCQ=/path/to/scratch/audiomcq_attention_cem_20261123
EXP=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp
SPE=$EXP/mmsu_speech_exp
INP=$SPE/mmsu_perc_gate_probe
OUT=$SPE/shuffled_a_exp
source "$AMCQ/cluster.env"
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

JOBS=(clean_p0 clean_p1 sa10_p0 sa10_p1 sa15_p0 sa15_p1)
JOB=${JOBS[$SLURM_ARRAY_TASK_ID]}

rm -rf "$OUT/res_full_misa_${JOB}"
srun "$PYTHON" "$OUT/eval_mismatched_a.py" \
  --manifest "$INP/${JOB}.manifest.jsonl" \
  --model "$MODEL" \
  --head-source "$EXP/head_abcd_letter_ctx.py" \
  --out-dir "$OUT/res_full_misa_${JOB}" \
  --ckpt "s1=$SPE/s1_m30_35_35/last.pt" \
  --ckpt "s2=$SPE/s2_noce_bcebrier/best.pt" \
  --gate-params "$SPE/selective_gate_params.json"
echo "FULL_MISA_DONE_${JOB}"
