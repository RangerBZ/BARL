#!/bin/bash

#SBATCH --job-name=BARL
#SBATCH --mail-user=1155210946@link.cuhk.edu.hk
#SBATCH --mail-type=ALL
#SBATCH --output=/research/d7/spc/zbing3/logs/training-%j.out
#SBATCH --gres=gpu:rtx3090:3
#SBATCH --cpus-per-task=6
#SBATCH --time=2:00:00

source ~/.bashrc
export PATH=/research/d7/spc/zbing3/miniconda3/bin:$PATH
source activate /research/d7/spc/zbing3/conda/envs/barl

cd /research/d7/spc/zbing3/codes/BARL

export NCCL_DEBUG=INFO
export TORCH_DISTRIBUTED_DEBUG=DETAIL
export WORLD_SIZE=$SLURM_NTASKS
export RANK=$SLURM_PROCID
export DS_BUCKET_VIEW_DEBUG=1
export DEEPSPEED_LOG_LEVEL=debug


bash new_train.sh slurm
bash batch_test.sh slurm
