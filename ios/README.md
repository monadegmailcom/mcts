# Cube Solver for iPhone

The lab's Rubik's cube solver as an iOS app: the trained network runs on the phone with Core ML
on the GPU, and the beam search is a Swift port of `src/games/rubiks_beam.rs` with the lab's
"thorough" settings.

- `CubeCore/`: Swift package with the cube, notation, beam search and the Core ML network, and tests
  that check them against the Rust solver.
- `CubeSolver/`: the SwiftUI app. It shows the cube in 3-D (drag to turn it, double-tap to set it
  straight, buttons turn the layers and write the moves down), scrambles it at random, solves it with
  a beam width from a slider and plays the solution.
- `tools/make_icon.swift`: draws the app icon (`swift ios/tools/make_icon.swift <out.png>`).
- `tools/`: makes the Core ML model from a checkpoint.

## Making the model

The model isn't in git. Make it from a checkpoint in `checkpoints/`, by default the best network,
`rubiks_best_t2`. This needs `coremltools` once, which supports Python up to 3.13:

```bash
uv venv -p 3.13 ios/.venv && VIRTUAL_ENV=ios/.venv uv pip install coremltools numpy
```

```bash
ios/tools/make_model.sh rubiks_best_t2
```

This writes `ios/CubeSolver/CubeSolver/CubeNet.mlpackage` (float16, 27 MB). It also writes
`ios/generated/fixtures.json`: the Rust solver's network outputs and solves of 100 random cubes,
for the tests.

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
