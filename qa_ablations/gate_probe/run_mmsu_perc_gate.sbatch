#!/bin/bash
#SBATCH --job-name=mmsu-gate
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=00:30:00
#SBATCH --array=0-7
#SBATCH --output=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp/mmsu_perc_gate_probe/logs/mmsu-gate-%A_%a.log
set -euo pipefail
AMCQ=/path/to/scratch/audiomcq_attention_cem_20261123
EXP=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp
SPE=$EXP/mmsu_speech_exp
OUT=$SPE/mmsu_perc_gate_probe
source "$AMCQ/cluster.env"
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false

JOBS=(clean_p0 clean_p1 sa10_p0 sa10_p1 sa15_p0 sa15_p1 sa30_p0 sa30_p1)
JOB=${JOBS[$SLURM_ARRAY_TASK_ID]}

srun "$PYTHON" "$SPE/qs_gate_probe/eval_gate_probe.py" \
  --manifest "$OUT/${JOB}.manifest.jsonl" \
  --model "$MODEL" \
  --head-source "$EXP/head_abcd_letter_ctx.py" \
  --out-dir "$OUT/res_${JOB}" \
  --ckpt "s1=$SPE/s1_m30_35_35/last.pt" \
  --ckpt "s2=$SPE/s2_noce_bcebrier/best.pt" \
  --gate-params "$SPE/selective_gate_params.json"
echo "MMSU_PERC_GATE_DONE_${JOB}"
