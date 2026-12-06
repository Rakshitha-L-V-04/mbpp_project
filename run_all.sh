#!/bin/bash
#SBATCH --job-name=run_all
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -t 01:30:00
#SBATCH --output=logs/slurm/run_all_%j.out
#SBATCH --error=logs/slurm/run_all_%j.err

# Usage (logs/slurm must exist BEFORE sbatch: mkdir -p logs/slurm):
#   sbatch run_all.sh 1            # run 1, 20 tasks, both models
#   sbatch run_all.sh 2 20 llama   # run 2, 20 tasks, only llama
#   sbatch run_all.sh 1 5          # quick test: 5 tasks, both models

module load nvidia/latest
source ~/mbpp_env/bin/activate

export HF_HOME=/scratch/vep66zip/hf_cache
export HF_HUB_OFFLINE=1

RUN=${1:-1}                 # run number
N_TASKS=${2:-20}            # number of tasks
MODELS=${3:-"qwen llama"}   # which models (names from common.MODELS)

for MODEL in $MODELS; do
    for SETUP in A B C; do
        python run_setup.py "$SETUP" "$RUN" "$N_TASKS" "$MODEL"
    done
done
