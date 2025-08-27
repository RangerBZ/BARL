#!/bin/bash

# Set custom cache/tmp dirs
export TMPDIR=/research/d7/spc/zbing3/tmp
export PIP_CACHE_DIR=$TMPDIR/pip_cache
export PIP_TEMP_DIR=$TMPDIR/pip_tmp
export TORCH_HOME=$TMPDIR/torch_cache
export HF_HOME=/research/d7/spc/zbing3/cache/huggingface
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_HUB_CACHE=$HF_HOME/hub
export CACHE_ROOT=/research/d7/spc/zbing3/cache
export DS_MATMUL_CACHE_PATH=$CACHE_ROOT/deepspeed
export XDG_CACHE_HOME=$CACHE_ROOT/xdg
export TRITON_CACHE_DIR=$CACHE_ROOT/triton_cache
export HF_TOKEN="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"

# Ensure cache directories exist
mkdir -p $TRITON_CACHE_DIR $HF_HOME $TORCH_HOME

# Clean up old env vars that may interfere
unset CUDA_VISIBLE_DEVICES
export DS_SKIP_CUDA_CHECK=0
export CUDA_LAUNCH_BLOCKING=1
export SLURM_GPUS_ON_NODE=3

set -x
DEEPSPEED_BIN=/research/d7/spc/zbing3/conda/envs/barl/lib/python3.10/site-packages/deepspeed

read -r -d '' training_commands <<EOF
openrlhf.cli.train_barl \
   --pretrain Qwen/Qwen2.5-Math-1.5B \
   --save_path ./checkpoints/qwen1_5b \
   --logging_steps 10 \
   --eval_steps -1 \
   --micro_train_batch_size 6 \
   --train_batch_size 72 \
   --micro_rollout_batch_size 12 \
   --rollout_batch_size 72 \
   --max_epochs 1 \
   --prompt_max_len 256 \
   --generate_max_len 512 \
   --zero_stage 2 \
   --bf16 \
   --actor_learning_rate 5e-7 \
   --prompt_data /research/d7/spc/zbing3/cache/huggingface/SynthLabsAI_Big-Math-RL-Verified \
   --input_key problem \
   --output_key answer \
   --adam_offload \
   --flash_attn \
   --gradient_checkpointing \
   --apply_chat_template \
   --n_samples_per_prompt 3 \
   --max_samples 2500 \
EOF

# --critic_pretrain and --reward_pretrain, --data_chunk
# --use_kl_estimator_k3 ## for GRPO use
# mind the rename colmun for gsm8k

if [[ "${1}" != "slurm" ]]; then
    # Auto-detect number of GPUs
    NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv | tail -n +2 | wc -l)

    if [[ "$NUM_GPUS" -eq 0 ]]; then
        echo "No GPUs available."
        exit 1
    fi

    GPU_LIST=$(seq -s, 0 $((NUM_GPUS - 1)))
    deepspeed --include localhost:${GPU_LIST} --module $training_commands

else
    # SLURM mode: assume GPUs allocated by SLURM
    export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
    export MASTER_PORT=12345
    deepspeed --num_gpus=$SLURM_GPUS_ON_NODE --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT --module $training_commands
fi
# possible conflicts: flash-attn and CUDA, build from source: pip install git+https://github.com/Dao-AILab/flash-attention.git 
