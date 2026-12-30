#!/bin/bash
#SBATCH --job-name=mmau-abl3
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:25:00
#SBATCH --array=0-6
#SBATCH --output=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp/mmau_sa_grid/logs/abl3-%A_%a.log
set -euo pipefail
AMCQ=/path/to/scratch/audiomcq_attention_cem_20261123
EXP=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp
SPE=$EXP/mmsu_speech_exp
GRD=$SPE/mmau_sa_grid
HLE=$SPE/hle_no_audio_exp
AO=$SPE/audio_only_exp
source "$AMCQ/cluster.env"
export TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MAN_CLEAN="$EXP/official_eval/mmau_1000.manifest.jsonl"
MAN_SA10="$GRD/sa_10_50_2_20/manifest.jsonl"
MAN_SA15="$GRD/sa_15_70_2_32/manifest.jsonl"

case $SLURM_ARRAY_TASK_ID in
  0) TAG=hle_clean; MAN="$MAN_CLEAN"; HS="$HLE/head_hle_no_audio.py"; S1="$HLE/s1_hle/last.pt"; S2="$HLE/s2_hle_bcebrier/best.pt"; GP="$HLE/hle_gate_params.json"; OUT="$HLE/res_mmau_clean" ;;
  1) TAG=hle_sa10;  MAN="$MAN_SA10";  HS="$HLE/head_hle_no_audio.py"; S1="$HLE/s1_hle/last.pt"; S2="$HLE/s2_hle_bcebrier/best.pt"; GP="$HLE/hle_gate_params.json"; OUT="$HLE/res_mmau_sa10"  ;;
  2) TAG=hle_sa15;  MAN="$MAN_SA15";  HS="$HLE/head_hle_no_audio.py"; S1="$HLE/s1_hle/last.pt"; S2="$HLE/s2_hle_bcebrier/best.pt"; GP="$HLE/hle_gate_params.json"; OUT="$HLE/res_mmau_sa15"  ;;
  3) TAG=ao_clean;  MAN="$MAN_CLEAN"; HS="$AO/head_audio_only.py";    S1="$AO/s1_ao/last.pt";   S2="$AO/s2_ao_bcebrier/best.pt";   GP="$AO/ao_gate_params.json";   OUT="$AO/res_mmau_clean"  ;;
  4) TAG=ao_sa10;   MAN="$MAN_SA10";  HS="$AO/head_audio_only.py";    S1="$AO/s1_ao/last.pt";   S2="$AO/s2_ao_bcebrier/best.pt";   GP="$AO/ao_gate_params.json";   OUT="$AO/res_mmau_sa10"   ;;
  5) TAG=ao_sa15;   MAN="$MAN_SA15";  HS="$AO/head_audio_only.py";    S1="$AO/s1_ao/last.pt";   S2="$AO/s2_ao_bcebrier/best.pt";   GP="$AO/ao_gate_params.json";   OUT="$AO/res_mmau_sa15"   ;;
  6) TAG=full_sa10; MAN="$MAN_SA10";  HS="$EXP/head_abcd_letter_ctx.py"; S1="$SPE/s1_m30_35_35/last.pt"; S2="$SPE/s2_noce_bcebrier/best.pt"; GP="$SPE/selective_gate_params.json"; OUT="$GRD/sa_10_50_2_20/res" ;;
esac

rm -rf "$OUT"
srun "$PYTHON" "$SPE/msu_bench_eval/eval_softgate_rerank_novis.py" \
  --manifest "$MAN" --model "$MODEL" --head-source "$HS" \
  --out-dir "$OUT" --ckpt "s1=$S1" --ckpt "s2=$S2" --gate-params "$GP"
echo "MMAU_ABL3_DONE_${TAG}"
