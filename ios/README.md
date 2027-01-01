# Cube Solver for iPhone

The lab's cube solver for the 2×2×2, the 3×3×3 and the 4×4×4 as an iOS app. One trained network
(`chosen234`, 3.3M numbers, sections 22 and 23 of `docs/playbooks/cube-ladder-plan.md`) solves all
three sizes. It runs on the phone with Core ML on the GPU, and the beam search is a Swift port of
`src/games/rubiks_beam.rs`.

- `CubeCore/`: Swift package with the cube in the hand (`Cube`: every layer turns), the cube as the
  network sees it (`NetCube`, a port of `src/games/ncube.rs`), the moves the network solves with
  (`MoveSet`: the turns and sequences of turns), notation, the beam search with its tries and the
  Core ML network, and tests that check them against the Rust solver.
- `CubeSolver/`: the SwiftUI app. It picks the cube size from a menu, shows the cube in 3-D (drag
  to turn it, double-tap to set it straight; the buttons turn the layers, a row per axis, and
  write the turns down), scrambles it at random, solves it with a beam width from a slider and
  plays the solution.
- `tools/make_model.sh`: makes the Core ML models from a checkpoint.
- `tools/make_icon.swift`: draws the app icon (`swift ios/tools/make_icon.swift <out.png>`).

## How it solves

From the 3×3×3 on the network has more moves than the cube's quarter turns: a few sequences of
turns are one move each, in every way the cube can be turned and mirrored. The beam search
chooses among all of them as before, and the solution is written and played turn by turn.

| cube | sequences that are moves | moves in all |
|---|---|---|
| 2×2×2 | none | 6 |
| 3×3×3 | two cycles of three edges (10 and 8 turns) | 138 |
| 4×4×4 | two commutators of inner layers that cycle centres (4 turns each), one cycle of three edges (10 turns) | 168 |

A search also ends where it keeps a cube that one known commutator solves: a table of such
cubes (2,752 for the 3×3×3, 7,840 for the 4×4×4: cycles of three corners, edges or centres) is
looked up for every kept cube of every step, and the commutator's turns finish the solution.

A search that ends without a solution is run again on the cube seen from another side: the cube
turned as a whole and its colours renamed, which is another cube to the network. There are 24
such views, so a cube gets up to 24 tries; the app shows the try it is on beside Stop.

The search ranks by the network's policy over all moves. The default width and the limit of each
size, with what 100 full scrambles took on an M-series Mac (`testWidths`):

| cube | width (slider) | quarter-turn limit | solved | tries per cube | quarter turns | evaluations | seconds per cube |
|---|---|---|---|---|---|---|---|
| 2×2×2 | 16 (1 to 256) | 30 | 100 | 1.00 | 11.0 | 151 | 0.01 |
| 3×3×3 | 64 (8 to 1024) | 40 | 100 | 1.00 | 34.7 | 1,160 | 0.05 |
| 4×4×4 | 128 (16 to 2048) | 200 | 100 | 1.01 | 131.5 | 8,521 | 0.47 |

A wider beam finds shorter solutions and takes longer; a narrow one needs a second try now and
then. On the 4×4×4: width 16 solves all 100 in 1.17 tries with 158 quarter turns in 0.13 s,
width 1024 at the first try with 118 in 2.9 s, width 2048 with 111 in 5.6 s. On the 3×3×3: width 8 in 1.84 tries with 36
quarter turns, width 1024 with 33 in 0.5 s; width 4 left one cube of 100 unsolved after 24 tries,
so the slider starts at 8.

Against the network before (`scramble234`, single turns only): the 4×4×4 took 2.2M evaluations
and 13 to 16 s per cube on the Mac at width 4096 with about 3 tries, for about 120 quarter
turns. The 3×3×3's solutions were shorter then (31 quarter turns at width 64): sequences cost
turns, and that cube did not need them.

**On the phone none of this is measured yet.** An iPhone SE (A13) is estimated four to eight
times slower than the Mac: a few seconds for a 4×4×4 at the default width, under a second for
the smaller cubes. The status line under Solve shows the evaluations and seconds of each solve,
so the phone's own speed can be read there.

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
`chosen234_epoch012`. This needs `coremltools` once, which supports Python up to 3.13:

```bash
uv venv -p 3.13 ios/.venv && VIRTUAL_ENV=ios/.venv uv pip install coremltools numpy
```

```bash
ios/tools/make_model.sh
```

This writes `ios/CubeSolver/CubeSolver/CubeNet2.mlpackage`, `CubeNet3.mlpackage` and
`CubeNet4.mlpackage` (float16, 7 to 10 MB each: the same weights, with each size's geometry built
in). For the 3×3×3 and the 4×4×4 it writes `CubeMoves<size>.json` beside the model: the
sequences that are moves, each as its turns in the order of the network's outputs, and the table
of endings. The app refuses a network and a moves file of different makes. It also writes
`ios/generated/fixtures<size>.json`: the Rust solver's moves, views, network outputs and solves
of random cubes, for the tests. One size and another checkpoint go as arguments. A checkpoint
that records its sequences gets those, another the ones chosen by hand for `chosen234`; a
network of single turns needs `chosen=0`, as in `make_model.sh 4 scramble234 chosen=0`, and the
old search settings in `BeamSettings.recommended` to solve well.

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
