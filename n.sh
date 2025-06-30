export TMPDIR=/research/d7/spc/zbing3/tmp
export PIP_CACHE_DIR=$TMPDIR/pip_cache
export PIP_TEMP_DIR=$TMPDIR/pip_tmp
export TORCH_HOME=$TMPDIR/torch_cache

#find . -name "*.so" -delete
#find . -name "__pycache__" -delete
rm -rf build dist *.egg-info

pip install -e .

