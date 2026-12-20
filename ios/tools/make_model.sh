#!/bin/sh
# Makes the iOS solver's network for a cube size and the tests' reference data from a checkpoint:
#   ios/CubeSolver/CubeSolver/CubeNet<size>.mlpackage  (Core ML, float16)
#   ios/generated/fixtures.json, fixtures2.json        (the Rust solver's results, for CubeCore's tests)
#
#   ios/tools/make_model.sh [size, 3 or 2, default 3] [checkpoint name]
#
# The default checkpoints are rubiks_best_t2 (3x3x3) and cube2_pilot (2x2x2).
# Needs coremltools (Python 3.13 or older) in ios/.venv:
#   uv venv -p 3.13 ios/.venv && VIRTUAL_ENV=ios/.venv uv pip install coremltools numpy
set -e
cd "$(dirname "$0")/../.."
size=${1:-3}
case $size in
    3) name=${2:-rubiks_best_t2}; fixtures=ios/generated/fixtures.json ;;
    2) name=${2:-cube2_pilot}; fixtures=ios/generated/fixtures2.json ;;
    *) echo "size $size: only 2 and 3" >&2; exit 1 ;;
esac
python=${PYTHON:-ios/.venv/bin/python}
model=ios/CubeSolver/CubeSolver/CubeNet$size.mlpackage

export LIBTORCH=${LIBTORCH:-$PWD/libtorch}
LIBTORCH_BYPASS_VERSION_CHECK=1 DYLD_LIBRARY_PATH=$LIBTORCH/lib \
    cargo run --release --locked --features metal,tch --example cube_fixtures -- \
    cube="$size" model="$name.safetensors" out="$fixtures"
rm -rf "$model"
"$python" -I ios/tools/convert_coreml.py "checkpoints/$name.safetensors" "$model" --fixtures "$fixtures"
