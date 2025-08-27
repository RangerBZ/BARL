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
export SLURM_GPUS_ON_NODE=2

set -x

# Model and dataset paths
TEST_MODEL_PATH="/research/d7/spc/zbing3/codes/BARL/checkpoints/qwen1_5b_Direct_b"
MODEL_PATH="/research/d7/spc/zbing3/cache/huggingface/hub/models--Qwen--Qwen2.5-Math-1.5B"
DATASET_PATH="/research/d7/spc/zbing3/cache/huggingface/gsm8k"
INPUT_KEY="question"
OUTPUT_KEY="answer"
OUTPUT_FILE="./inference/another_old_inference_results.jsonl"
SPLIT="test"

# Batch inference command using openrlhf.cli.batch_inference
read -r -d '' inference_commands <<EOF
openrlhf.cli.batch_inference \
    --pretrain ${TEST_MODEL_PATH} \
	--dataset ${DATASET_PATH} \
	 --input_key ${INPUT_KEY} \
	 --dataset_split ${SPLIT} \
	 --output_key ${OUTPUT_KEY} \
	   --output_path ${OUTPUT_FILE} \
	  --max_new_tokens 768 \
      --greedy_sampling \
	   --micro_batch_size 6 \
		--bf16 \
        --max_samples 2000 \
       --eval_task generate \
	  --flash_attn \
      --best_of_n 1 \
	 --apply_chat_template
EOF

## --top_p 0.9 temperature 0.7 greedy_sampling
if [[ "${1}" != "slurm" ]]; then
														    # Auto-detect number of GPUs
NUM_GPUS=$(nvidia-smi --query-gpu=name --format=csv | tail -n +2 | wc -l)

if [[ "$NUM_GPUS" -eq 0 ]]; then
	echo "No GPUs available."
	exit 1
fi

GPU_LIST=$(seq -s, 0 $((NUM_GPUS - 1)))
deepspeed --include localhost:${GPU_LIST} --module $inference_commands
else
# SLURM mode: assume GPUs allocated by SLURM
export MASTER_ADDR=$(scontrol show hostname $SLURM_NODELIST | head -n 1)
export MASTER_PORT=12345
deepspeed --num_gpus=$SLURM_GPUS_ON_NODE --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT --module $inference_commands
fi
