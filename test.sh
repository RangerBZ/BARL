
export HF_HOME=/research/d7/spc/zbing3/cache/huggingface
export HF_DATASETS_CACHE=$HF_HOME/datasets
export HF_HUB_CACHE=$HF_HOME/hub
export CACHE_ROOT=/research/d7/spc/zbing3/cache
export DS_MATMUL_CACHE_PATH=$CACHE_ROOT/deepspeed
export XDG_CACHE_HOME=$CACHE_ROOT/xdg
export TRITON_CACHE_DIR=$CACHE_ROOT/triton_cache
export HF_TOKEN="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"


python test.py
