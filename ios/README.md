# Cube Solver for iPhone

The lab's cube solver for the 2×2×2, the 3×3×3 and the 4×4×4 as an iOS app. One trained network
(`scramble234`, 3.3M numbers, section 16 of `docs/playbooks/cube-ladder-plan.md`) solves all three
sizes. It runs on the phone with Core ML on the GPU, and the beam search is a Swift port of
`src/games/rubiks_beam.rs`.

- `CubeCore/`: Swift package with the cube in the hand (`Cube`: every layer turns), the cube as the
  network sees it (`NetCube`, a port of `src/games/ncube.rs`), notation, the beam search with its
  tries and the Core ML network, and tests that check them against the Rust solver.
- `CubeSolver/`: the SwiftUI app. It picks the cube size from a menu, shows the cube in 3-D (drag
  to turn it, double-tap to set it straight; the buttons turn the layers, a row per axis, and
  write the turns down), scrambles it at random, solves it with a beam width from a slider and
  plays the solution.
- `tools/make_model.sh`: makes the Core ML models from a checkpoint.
- `tools/make_icon.swift`: draws the app icon (`swift ios/tools/make_icon.swift <out.png>`).

## How it solves

A search that ends without a solution is run again on the cube seen from another side: the cube
turned as a whole and its colours renamed, which is another cube to the network. There are 24
such views, so a cube gets up to 24 tries; the app shows the try it is on beside Stop. A narrow
beam is cheap per try and needs more tries, a wide one the other way round. The default width of
each size is the one that takes the least time per cube, tries included:

| cube | width (slider) | ranking | moves kept per cube | move limit | what the default does |
|---|---|---|---|---|---|
| 2×2×2 | 16 (1 to 256) | policy | all | 30 | every cube at the first try, 11.0 turns |
| 3×3×3 | 64 (4 to 1024) | policy | 35% of the probability | 100 | 1.03 tries per cube, 31 turns |
| 4×4×4 | 4096 (1024 to 16,384) | parent's value + 0.0307 × policy | 35% of the probability | 200 | about 3 tries per cube, about 120 turns |

On the 4×4×4 the time changes little from width 2048 to 16,384 (fewer tries make up for the
wider beam): 2.2M evaluations per cube at 4096, 2.8M at 16,384, 13 to 16 s on an M-series Mac. A
narrow beam leaves cubes unsolved after 24 tries: one in 100 at width 2048, 13 in 100 at 1024,
and those cost all 24 tries (27 s on the Mac at 1024). A single try at width 16,384 takes up to
18 s on the Mac, where the app's memory peaks at 0.4 GB, which is why the slider ends there.

**On the phone none of this is measured yet.** An iPhone SE (A13) is estimated four to eight times
slower than the Mac: one to two minutes for a 4×4×4 on average, under a second for the smaller
cubes. The status line under Solve shows the evaluations and seconds of each solve, so the
phone's own speed can be read there.

The turns:

- **2×2×2**: the buttons turn all six faces; a random scramble turns U, R and F, as official
  ones do. The network holds one corner still and turns the three faces away from it, so a
  solution turns three faces that meet in a corner (which three depends on how the cube lies),
  and the solved cube may lie turned.
- **3×3×3**: the network turns the middle layers too (`M`, `E`, `S`). With "Middle turns" on, the
  solution is written and played that way, and the solved cube may lie turned (its centres have
  moved). With it off, the two faces beside a middle layer turn in its place, so the centres stay
  where they are and the solution is longer.
- **4×4×4**: every one of the 12 layers turns on its own: the faces and the inner layers (`2U` is
  the layer under U). There are no wide turns (`Uw`) and nothing to switch off. An even cube has
  no fixed centres, so the solved cube may show its colours on other faces than before.

## Making the models

The models aren't in git. Make them from a checkpoint in `checkpoints/`, by default
`scramble234`. This needs `coremltools` once, which supports Python up to 3.13:

```bash
uv venv -p 3.13 ios/.venv && VIRTUAL_ENV=ios/.venv uv pip install coremltools numpy
```

```bash
ios/tools/make_model.sh
```

This writes `ios/CubeSolver/CubeSolver/CubeNet2.mlpackage`, `CubeNet3.mlpackage` and
`CubeNet4.mlpackage` (float16, 7 to 10 MB each: the same weights, with each size's geometry built
in). It also writes `ios/generated/fixtures<size>.json`: the Rust solver's moves, views, network
outputs and solves of random cubes, for the tests. One size and another checkpoint go as
arguments, as in `make_model.sh 4 cube234s`.

## Tests

On the Mac, against the Rust results, with Core ML on the GPU as in the app. `CUBE_COMPUTE_UNITS`
can also be `cpu`, `all` or `ane`; with the Neural Engine in play (`all`, `ane`) Core ML on an
M-series Mac answers wrongly at batch size 64 or not at all at 16, which the tests report. The
app checks the same when it loads a network: every batch size must answer alike, or it says so
instead of solving.

```bash
cd ios/CubeCore && swift test -c release
```

What a beam width costs in seconds, tries included, per size and width:

```bash
cd ios/CubeCore && CUBE_WIDTHS="3:16,32,64,128 2:1,16" swift test -c release --filter testWidths
```

## Running the app

Open `ios/CubeSolver/CubeSolver.xcodeproj` in Xcode and run it on a simulator, or on an iPhone after
choosing your team under Signing & Capabilities.

The Simulator runs Core ML on the CPU only, so solves there are several times slower than on a
phone.
