#!/bin/bash
#SBATCH --job-name=setup
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -t 00:20:00
#SBATCH --output=logs/slurm/setup_%j.out
#SBATCH --error=logs/slurm/setup_%j.err

# Usage (logs/slurm must exist BEFORE sbatch: mkdir -p logs/slurm):
#   sbatch run_setup.sh SETUP [RUN] [N_TASKS] [MODEL]
#   sbatch run_setup.sh A 1 20 llama
# Defaults: RUN 1, N_TASKS 20, MODEL qwen

module load nvidia/latest
source ~/mbpp_env/bin/activate

export HF_HOME=/scratch/vep66zip/hf_cache
export HF_HUB_OFFLINE=1

python run_setup.py "$@"
