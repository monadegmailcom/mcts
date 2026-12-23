# Playbook: Rubik's cube

This playbook collects experience and recommendations for the 3×3×3 cube, from Nov 21 to Nov 28,
2026.

- How to supervise a run in general: [training-supervision.md](training-supervision.md). The cube
  has no opponents and no Elo; §5 says what replaces them.
- Engine tuning and hardware numbers: [engine-tuning.md](engine-tuning.md).
- Bigger cubes, one network for several sizes, and how a watcher guides long runs:
  [cube-ladder-plan.md](cube-ladder-plan.md).

## 1. The game as a training problem

- **Moves:** 12 quarter turns. Half turns count as two moves.
- **One player:** a cube is worth `1` when solved and `0` when the move budget runs out (not `-1`).
  - With the per-move discount γ, the network learns `γ^(moves to solved)`, i.e. how far a cube is
    from solved.
  - The search backs values up with the same discount, so a solve one move later is worth γ times
    as much.
- **Input:** 54 stickers × 6 colors, one-hot (324 values). Neither the last move nor the moves
  left are part of the input.
- **Symmetries:** none are used. The cube's 48 symmetries would need a color relabelling and are
  not implemented.
- **Scrambles:** round `n` is `n` random quarter turns. `X X'` and `X X X` are never drawn, and
  scrambles that cancel out are redrawn. Up to about round 10 the shortest solution is usually the
  scramble reversed, so it is `n` moves long.
- **Every solve passes the easy cubes:** solving a 12-move scramble visits cubes 11, 10, …, 1 moves
  from solved. That is why self-play can skip the rounds it has mastered without forgetting them.

### The round game

The cube is trained as a game of rounds of rising difficulty (`RoundGame` in
`src/games/rubiks_cube.rs`):

- Round `n` is a cube scrambled with `n` quarter turns, to be solved within
  `moves_per_turn × n + extra_moves` moves, at most `max_moves` (default `2n + 10`, at most 100).
- Solving it leads to round `n + 1`, up to `max_rounds` (26: every cube is at most 26 quarter turns
  from solved). Failing ends the game.
- A game scores `n + 1/r` for its last solved round `n`, solved in `r` moves.
- Self-play games start at `first_round`. The skipped rounds count as solved, so a game that fails
  its first round scores `first_round − 1`.
  - `first_round` 0 (the default) picks it automatically before each iteration: three rounds below
    the first depth the last evaluation solved in fewer than 95% of the cubes, at least 1.

### The evaluation benchmark

The evaluation does not play round games. It plays `eval_games` cubes (default 32) at every
scramble depth 1–`max_rounds`, each within its round's move budget, with `eval_sims` and no noise.

- **Score:** `Σₙ p₁⋯pₙ` over the solve rates `pₙ` per depth: the expected number of rounds a round
  game would solve in a row, without the `1/r` move bonus. Its standard error comes from the delta
  method over the per-depth rates.
- **Why not chained games:** a chained evaluation reaches depth 15 only in the few games that
  solved 1–14, so it says almost nothing about the deep rounds that matter. The benchmark measures
  every depth with the same number of cubes, and it doesn't depend on `first_round`.
- **Cost:** 26 × 32 = 832 cubes at 400 sims, about 140 s on the M4. Use `eval_every` 5.
- Each round is one episode: searched, labelled and learned on its own. The game only decides
  *which* cubes are played, moving on to deeper scrambles as the network improves.

**Why a budget that grows with the round:** with a fixed 100-move budget, failed rounds made up
about 95% of the positions: every failure adds 100 positions labelled 0. With `2n + 10` a failure
costs 12–60 moves.

## 2. Network

| Preset | Architecture | Verdict |
|---|---|---|
| ResMlp (default) | 1024 wide, 6 residual blocks, heads 256; about 13M parameters | Chosen to be able to learn a full solver when fully trained (DeepCubeA used a similar MLP). Solved rounds 1–9 every time after about 25 minutes on the M4 |

- Convolutions don't fit: neighbouring stickers lie on different faces.
- Smaller or larger nets have not been compared. `net_blocks` / `net_width` resize the default for
  the next **Reset** or experiment (0 = the default 6 × 1024).

## 3. Settings and hyperparameters

The cube's own settings (`RubiksSettings`, the lab's *Rubik's Cube* card, `train_rubiks` options)
sit next to the shared knobs.

| Setting | Default | Used Nov 25 | Note |
|---|---|---|---|
| `discount` γ | 0.9 | 0.9 | 20 moves from solved is worth 0.12, 25 moves 0.07. 0.95 was no better in a 30-minute test (§5) |
| `first_round` | 0 (auto) | 1 | Self-play only. Auto follows the evaluation (§1) |
| `max_rounds` | 26 | 26 | |
| `moves_per_turn` / `extra_moves` / `max_moves` | 2 / 10 / 100 | the same | Never the limit so far: solved rounds take about `n` moves |
| `games_per_iteration` | 512 | 512 | |
| `games_in_flight` | 0 (auto) | — | Continuous self-play (Nov 29, from UTTT): an iteration ends once `games_per_iteration` games have finished; the others pause and continue in the next iteration, in the same round. Not measured for the cube yet |
| `simulations_per_move` | 200 | 200 | 800 was no better per training minute (§5) |
| `opening_moves` | 0 | 0 | No temperature moves: a wrong move only costs moves |
| `dirichlet_alpha` / `_epsilon` | 0.5 / 0.25 | the same | Never varied |
| FPU | absolute 0 | the same | An untried move is assumed to lead nowhere |
| `value_q_weight` | 0 | 0 | 0.5 was no better in a 30-minute test (§5) |
| `train_steps` × `batch_size` | 500 × 512 | the same | Reuse ≈ 6 at 87 positions per game; 25 in the first iteration (§5) |
| `learning_rate` | 1e-3 | 1e-3 | Never varied |
| `buffer_capacity` | 500k | 500k | About 11 iterations at 44k positions each |
| `eval_games` / `eval_sims` / `eval_every` | 32 per depth / 400 / 1 | 128 chained games / 400 / 1 | The benchmark (§1) takes about 140 s; use `eval_every` 5 |

## 4. Networks and their scores

| Checkpoint | How it was trained | Benchmark score (32 cubes per depth, 400 sims) |
|---|---|---|
| `rubiks_run1_iter0030` in `mcts-rubiks/checkpoints/` | Live run Nov 25, 30 iterations from scratch, defaults (§3), 77 min on the M4 | **10.61 ± 0.19**. Solve rates by depth: 1–8 100%, 9 97%, 10 84%, 11 66%, 12 44%, 13 19%, 14–16 9–19%, 17–18 3%, 19–26 0%. The old chained evaluation gave 10.82 ± 0.09 |

Save the live checkpoint (`rubiks_alphazero`) under a run name before continuing: it is rewritten
after every iteration.

## 5. Run history and what it taught

1. **Nov 21 – design.**
   - Failure pays 0 instead of −1, so that with the discount an unsolved cube is simply worth
     nothing and the value is `γ^(moves to solved)`.
   - The fixed 100-move budget made 95% of the positions failures; the budget now grows with the
     round.
   - The discount is a cube setting, not a shared hyperparameter: two-player games don't have one.
2. **Nov 21 – first checks** (scratch lab, small settings): a one-iteration network solved a
   5-turn scramble in 9 moves; a short experiment went from score 2.5 to 5.1 in 80 s.
3. **Nov 25 – first live run**, 30 iterations from scratch with the defaults, M4 (tch MPS):

   | Iteration | Self-play score | Evaluation score | Rounds always solved | Policy loss |
   |---|---|---|---|---|
   | 1 | 2.62 | 5.62 ± 0.08 | 1–4 | 2.21 |
   | 10 | 9.03 | 9.91 ± 0.11 | 1–9 | 1.44 |
   | 20 | 9.92 | 10.43 ± 0.12 | 1–9 | 1.30 |
   | 30 | 10.12 | 10.82 ± 0.09 | 1–9 | 1.24 |

   - **Fast start, slow tail:** about +1 per iteration at first, only +0.4 over iterations 20–30.
     Not a plateau yet: the policy loss still falls and the policy KL per iteration is steady at
     0.15.
   - **Solutions are short:** rounds up to 13 are solved in about `n` moves. The network reverses
     the scramble; when it fails, it has lost the way, not run out of moves.
   - **Where self-play's positions went** (iteration 30, 44k positions, 87 per game):
     - rounds 1–8, solved almost always: 40%;
     - the failed last round, at its full budget of about 32 moves: 37%;
     - rounds 9 and up, where the learning happens: 23%.

     This led to `first_round` (Nov 26).
   - **Time per iteration:** about 155 s: self-play 65 s (110–140k sims/s), training 15 s,
     evaluation 60–95 s. Iteration 10 took twice as long; the cause is unknown (another process?).
   - **Sample reuse** falls as the games get longer: 25 in iteration 1 (20 positions per game),
     about 6 from iteration 10 on.
4. **Nov 28 – benchmark, automatic `first_round` and four lab experiments.** Each experiment
   continued `rubiks_run1_iter0030` for 30 training minutes on the M4, with `first_round` auto
   (it chose 7), `eval_every` 5 and the benchmark (§1). Only the named setting differs from the
   defaults:

   | Experiment | Iterations in 30 min | Score at start → peak → end |
   |---|---|---|
   | A defaults (γ 0.9, `value_q_weight` 0, 200 sims) | 21 | 10.61 → 10.95 → 10.35 |
   | B `value_q_weight` 0.5 | 22 | 10.43 → 10.91 → 10.59 |
   | C γ 0.95 | 21 | 10.50 → 10.78 → 10.23 |
   | D 800 sims | 6 | 10.50 → 10.50 → 10.48 |

   - **No setting stood out.** All scores lie within 10.2–11.0, while the same network scored
     10.43–10.61 in the four start evaluations: the noise between evaluations (about ± 0.2, and
     ± 8 points per depth with 32 cubes) is as large as anything the settings changed.
   - **No progress in 30 minutes either.** The live run gained only 0.4 over its last 10 iterations;
     20 more iterations are too few to show a difference, so 30-minute experiments cannot rank
     these settings at this stage.
   - **800 sims** costs four times as much per iteration and gave nothing in return.

## 6. Where to go next

1. **Longer runs before more tuning.** Changes of this size need runs of hours, not 30 minutes, or
   a benchmark with more cubes per depth (64 halves the variance; it costs 280 s at 400 sims).
2. **Learning rate:** progress is now below about 0.2 per 10 iterations; try 3e-4. As with UTTT,
   expect a one-time gain, not a new slope.
3. **Discount and `value_q_weight`:** keep 0.9 and 0 until a longer run shows the deep rounds
   stalling; γ 0.95 values cubes 20 and 25 moves from solved at 0.36 and 0.28 instead of 0.12 and
   0.07.
4. **Production:** a long run on the RunPod CUDA pod. Run the engine-tuning playbook for the cube
   first: its throughput on CUDA has not been measured.

**Ideas, not tried:**

- A smaller `extra_moves`: failed rounds are 37% of the positions, and solved rounds never needed
  the extra room so far.
- The cube's 48 symmetries (with color relabelling) as data augmentation.
