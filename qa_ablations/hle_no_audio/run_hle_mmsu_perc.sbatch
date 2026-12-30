#!/bin/bash
#SBATCH --job-name=hle-mmsu
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --array=0-7
#SBATCH --output=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp/hle_no_audio_exp/logs/hle-mmsu-%A_%a.log
set -euo pipefail
AMCQ=/path/to/scratch/audiomcq_attention_cem_20261123
EXP=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp
SPE=$EXP/mmsu_speech_exp
INP=$SPE/mmsu_perc_gate_probe
OUT=$SPE/hle_no_audio_exp
source "$AMCQ/cluster.env"
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

JOBS=(clean_p0 clean_p1 sa10_p0 sa10_p1 sa15_p0 sa15_p1 sa30_p0 sa30_p1)
JOB=${JOBS[$SLURM_ARRAY_TASK_ID]}

srun "$PYTHON" "$SPE/msu_bench_eval/eval_softgate_rerank_novis.py" \
  --manifest "$INP/${JOB}.manifest.jsonl" \
  --model "$MODEL" \
  --head-source "$OUT/head_hle_no_audio.py" \
  --out-dir "$OUT/res_mmsu_perc_${JOB}" \
  --ckpt "s1=$OUT/s1_hle/last.pt" \
  --ckpt "s2=$OUT/s2_hle_bcebrier/best.pt" \
  --gate-params "$OUT/hle_gate_params.json"
echo "HLE_MMSU_PERC_DONE_${JOB}"
