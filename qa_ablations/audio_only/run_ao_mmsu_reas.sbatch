#!/bin/bash
#SBATCH --job-name=ao-reas
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --array=0-5
#SBATCH --output=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp/audio_only_exp/logs/ao-reas-%A_%a.log
set -euo pipefail
AMCQ=/path/to/scratch/audiomcq_attention_cem_20261123
EXP=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp
SPE=$EXP/mmsu_speech_exp
OUT=$SPE/audio_only_exp
REAS=$SPE/mmsu_sa_grid/reas_sa_10_50_2_20
MDIR=$SPE/hle_no_audio_exp/mmsu_reas_manifests
source "$AMCQ/cluster.env"
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

JOBS=(clean_p0 clean_p1 sa10_p0 sa10_p1 sa15_p0 sa15_p1)
MANS=(
  "$REAS/mmsu_reas_p0.manifest.jsonl"
  "$REAS/mmsu_reas_p1.manifest.jsonl"
  "$REAS/work_p0/manifest.jsonl"
  "$REAS/work_p1/manifest.jsonl"
  "$MDIR/sa15_p0.manifest.jsonl"
  "$MDIR/sa15_p1.manifest.jsonl"
)
JOB=${JOBS[$SLURM_ARRAY_TASK_ID]}
MAN=${MANS[$SLURM_ARRAY_TASK_ID]}

rm -rf "$OUT/res_mmsu_reas_${JOB}"
srun "$PYTHON" "$SPE/msu_bench_eval/eval_softgate_rerank_novis.py" \
  --manifest "$MAN" \
  --model "$MODEL" \
  --head-source "$OUT/head_audio_only.py" \
  --out-dir "$OUT/res_mmsu_reas_${JOB}" \
  --ckpt "s1=$OUT/s1_ao/last.pt" \
  --ckpt "s2=$OUT/s2_ao_bcebrier/best.pt" \
  --gate-params "$OUT/ao_gate_params.json"
echo "AO_MMSU_REAS_DONE_${JOB}"
