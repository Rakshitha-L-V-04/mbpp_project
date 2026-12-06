#!/bin/bash
#SBATCH --job-name=gpu_test
#SBATCH --ntasks=1
#SBATCH --gres=gpu:1
#SBATCH -t 00:05:00
#SBATCH --output=gpu_test_%j.out

module load nvidia/latest
source ~/mbpp_env/bin/activate

nvidia-smi
python -c "import torch; \
print('CUDA available:', torch.cuda.is_available()); \
print('GPU:', torch.cuda.get_device_name(0))"
