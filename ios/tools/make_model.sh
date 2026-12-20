#!/bin/sh
# Makes the iOS solver's network and the tests' reference data from a checkpoint:
#   ios/CubeSolver/CubeSolver/CubeNet.mlpackage  (Core ML, float16)
#   ios/generated/fixtures.json                   (the Rust solver's results, for CubeCore's tests)
#
#   ios/tools/make_model.sh [checkpoint name, default rubiks_best_t2]
#
# Needs coremltools (Python 3.13 or older) in ios/.venv:
#   uv venv -p 3.13 ios/.venv && VIRTUAL_ENV=ios/.venv uv pip install coremltools numpy
set -e
cd "$(dirname "$0")/../.."
name=${1:-rubiks_best_t2}
python=${PYTHON:-ios/.venv/bin/python}

export LIBTORCH=${LIBTORCH:-$PWD/libtorch}
LIBTORCH_BYPASS_VERSION_CHECK=1 DYLD_LIBRARY_PATH=$LIBTORCH/lib \
    cargo run --release --locked --features metal,tch --example cube_fixtures -- \
    model="$name.safetensors" out=ios/generated/fixtures.json
rm -rf ios/CubeSolver/CubeSolver/CubeNet.mlpackage
"$python" -I ios/tools/convert_coreml.py "checkpoints/$name.safetensors" ios/CubeSolver/CubeSolver/CubeNet.mlpackage \
    --fixtures ios/generated/fixtures.json
