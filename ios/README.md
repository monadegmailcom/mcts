# Cube Solver for iPhone

The lab's cube solvers for the 3×3×3 and the 2×2×2 as an iOS app: the trained networks run on the
phone with Core ML on the GPU, and the beam search is a Swift port of `src/games/rubiks_beam.rs`,
with the lab's "thorough" settings for the 3×3×3 and the ones `tune_beam` found for the 2×2×2.

- `CubeCore/`: Swift package with the cubes (a port of `src/games/ncube.rs`), notation, beam search
  and the Core ML networks, and tests that check them against the Rust solver.
- `CubeSolver/`: the SwiftUI app. It picks the cube size, shows the cube in 3-D (drag to turn it,
  double-tap to set it straight, buttons turn the layers and write the moves down), scrambles it at
  random, solves it with a beam width from a slider and plays the solution. The 2×2×2 turns only
  U, R and F, as its official scrambles do: its D, L and B faces stay put.
- `tools/make_icon.swift`: draws the app icon (`swift ios/tools/make_icon.swift <out.png>`).
- `tools/`: makes the Core ML model from a checkpoint.

## Making the model

The models aren't in git. Make each from a checkpoint in `checkpoints/`, by default the best
networks, `rubiks_best_t2` (3×3×3) and `cube2_pilot` (2×2×2). This needs `coremltools` once, which
supports Python up to 3.13:

```bash
uv venv -p 3.13 ios/.venv && VIRTUAL_ENV=ios/.venv uv pip install coremltools numpy
```

```bash
ios/tools/make_model.sh 3
```

```bash
ios/tools/make_model.sh 2
```

These write `ios/CubeSolver/CubeSolver/CubeNet3.mlpackage` (float16, 27 MB) and `CubeNet2.mlpackage`
(5 MB). They also write `ios/generated/fixtures.json` and `fixtures2.json`: the Rust solver's network
outputs and solves of 100 random cubes, for the tests. A checkpoint other than the default goes
second, as in `make_model.sh 2 cube2_rounds`.

## Tests

On the Mac, against the Rust results. `CUBE_COMPUTE_UNITS` can be `all`, `gpu`, `ane` or `cpu`:

```bash
cd ios/CubeCore && swift test -c release
```

## Running the app

Open `ios/CubeSolver/CubeSolver.xcodeproj` in Xcode and run it on a simulator, or on an iPhone after
choosing your team under Signing & Capabilities.

The Simulator runs Core ML on the CPU only, so solves there are several times slower than on a
phone.
