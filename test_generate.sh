#!/bin/bash
#SBATCH --job-name=test_gen
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH -t 00:15:00
#SBATCH --output=test_gen_%j.out

module load nvidia/latest
source ~/mbpp_env/bin/activate

export HF_HOME=/scratch/vep66zip/hf_cache
export HF_HUB_OFFLINE=1

python test_generate.py "$@"
