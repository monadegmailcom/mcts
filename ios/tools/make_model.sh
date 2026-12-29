#!/bin/sh
# Makes the iOS solver's network of a cube size and the tests' reference data from the checkpoint
# of the one network for all sizes:
#   ios/generated/fixtures<size>.json                  (the Rust solver's results, for CubeCore's tests)
#   ios/CubeSolver/CubeSolver/CubeNet<size>.mlpackage  (Core ML, float16)
#
#   ios/tools/make_model.sh [size: 2, 3 or 4; default all three] [checkpoint name, default scramble234]
#
# Needs coremltools (Python 3.13 or older) in ios/.venv:
#   uv venv -p 3.13 ios/.venv && VIRTUAL_ENV=ios/.venv uv pip install coremltools numpy
set -e
cd "$(dirname "$0")/../.."
name=${2:-scramble234}
python=${PYTHON:-ios/.venv/bin/python}
export LIBTORCH=${LIBTORCH:-$PWD/libtorch}
for size in ${1:-2 3 4}; do
    fixtures=ios/generated/fixtures$size.json
    model=ios/CubeSolver/CubeSolver/CubeNet$size.mlpackage
    LIBTORCH_BYPASS_VERSION_CHECK=1 DYLD_LIBRARY_PATH=$LIBTORCH/lib \
        cargo run --release --locked --features metal,tch --example cube_fixtures -- \
        cube="$size" model="$name.safetensors" out="$fixtures"
    rm -rf "$model"
    "$python" -I ios/tools/convert_coreml.py "checkpoints/$name.safetensors" "$fixtures" "$model"
done
