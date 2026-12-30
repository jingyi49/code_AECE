#!/bin/bash
#SBATCH --job-name=shufa-gate
#SBATCH --gpus=nvidia_h100_80gb_hbm3_1g.10gb:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --output=/path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp/shuffled_a_exp/logs/shufa-gate-%j.log
set -euo pipefail
source /path/to/scratch/audiomcq_attention_cem_20261123/cluster.env
srun "$PYTHON" /path/to/scratch/expanded_pool_20261126/abcd_e2e_exp/mmsu_speech_exp/shuffled_a_exp/fit_gate_shuf_a.py
