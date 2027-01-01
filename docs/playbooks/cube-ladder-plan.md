# Plan: training the cube ladder under watch

Status: **draft of Dec 23, 2026.** It says how a watcher on the Raspberry Pi guides long training
runs on a paid pod, from the 2×2×2 up, and when it stops them. **Changed on Dec 24:** the sizes 2, 3
and 4 are no longer stepped up one after the other. One network trains on all three at once, from
scratch (§13); what the text below says about the ladder holds for the sizes after them.

- General supervision rules, from the UTTT runs: [training-supervision.md](training-supervision.md).
- The 3×3×3 so far: [rubiks-cube.md](rubiks-cube.md). The network: [brick-network.html](../brick-network.html).

## 1. Goals, in order

1. **Regain the 2×2×2 and 3×3×3** with the brick network, at the strength of today's sticker networks.
2. **A valid 4×4×4 solver:** every random cube solved, with a narrow beam.
3. **5, 6, 7** with the same method, to see whether and where it hits a wall.
4. **The hope:** from some size on, the next size gets easier, not harder. The plan measures this
   (§10), so that we see it if it happens.

Two principles hold throughout:

- **A smart network, a narrow beam.** Strength is always measured at narrow beam widths (8 and 16).
  A wide beam may make a finished solver more reliable, but it never counts as progress in training.
- **No paid compute without the watcher.** The Mac is for building and for short tests.

## 2. Where we stand, honestly

| Question | Evidence | Verdict |
|---|---|---|
| Is the brick network a good network for one size? | 3×3×3: 72% of random cubes after 1 h, sticker network 43%. 4×4×4: level with stickers | Yes for the 3×3×3, open beyond |
| Does a smaller cube's network help the next size? | 2 → 3: no help. 3 → 4: worse than from scratch for the whole hour | **Not yet** |
| Does one network for several sizes work? | 2+3 together: 2×2×2 perfect, but 21% on the 3×3×3 against 72% alone. Two changes are mixed up in this test (§7) | **Not yet**, not settled |
| Does knowledge carry over without training? | 3 → 4: nothing. 4 → 5: 56 of 100 easy cubes against 21 untrained | Grows with the size |

So the step from one size to the next is **not solved**.

**Decided on Dec 23:** the ladder is the method all the same. One network learns the sizes 2 and 3
together and is the start for the 4×4×4; the network for 2, 3 and 4 is the start for the 5×5×5, and
so on. Training a size from scratch stays in the plan only as the mark to compare with (§7).

**Decided on Dec 24,** after the ladder test of Dec 23 (§7): for 2, 3 and 4 there are no steps. A
start from the 2+3 network learned the 4×4×4 slower than a fresh network, twice. One network now
trains on the three sizes at once, from scratch, on a pod, with shares that are adjusted as it
goes (§13). Whether the next size, the 5×5×5, starts from that network or joins the same way is
decided when we get there.

## 3. The yardstick

Each run has **one fixed yardstick**, measured after every epoch on the same cubes. Losses don't
serve: they change their meaning whenever the search settings change.

| Yardstick | What is measured | Used |
|---|---|---|
| **Random cubes** | 300 fixed random cubes, beam widths 8 and 16, ranking `mix0.4`: cubes solved of 600 (`bench_every`, `bench_rubiks`) | As soon as a network solves any random cube |
| **Reach** | 100 fixed cubes per scramble depth, beam width 16: the deepest depth with at least half solved | Before that, and for every new size |
| **Solution length** | Average moves of the solved cubes; on the 2×2×2 the share of shortest solutions (`optimal_cube2`) | For the finished solver |
| **Retention** | The random-cube yardstick of every smaller size the network still serves | Networks for several sizes |

**Where the networks stand on these yardsticks** (measured Dec 23):

| Network | Trained | Random 3×3×3 cubes, widths 8 + 16 (of 600) |
|---|---|---|
| Best sticker network (`rubiks_best_t2`) | many pod-hours, with beam search | **296** (98 + 198) |
| Brick network, 3×3×3 alone | 1 h on the Mac | 44 (8 + 36) |
| Brick network, 2+3 together, 3×3×3 with 18 turns, scrambled with all 18 | 1 h on the Mac | 5 (0 + 5) |
| Brick network, 2+3 together, 3×3×3 with 12 turns (`cube23`) | 1 h on the Mac | 35 (3 + 32) |

The 2×2×2 network `cube2_pilot` solves every cube and finds a shortest solution for 56% of 1,000
cubes at width 8 and for 89% at width 64.

**Noise.** Of 600 cubes, a difference below about 25 is noise; of 200, below about 15. The watcher
never acts on less. At widths 8 and 16 a weak network's count also jumps from epoch to epoch
(`cube23`: 40, 24, 35 of 600), so one low epoch is not a drop: it has to last two.

**Epoch.** A fixed training time, 30 minutes on a pod. It ends with a snapshot under a new name, the
yardstick, and a copy of both on the Pi. A pod without a volume loses everything that wasn't copied.

**Stall.** The yardstick gained less than the noise over the last 4 epochs. As long as a network
solves fewer than 5% of the random cubes at both ends of that stretch, the reach is judged in its
place. The reach moves little while the yardstick is already rising: in `cube23` it went from 8.9
to 9.2 while the cubes solved at width 64 doubled. So it is only the measure for a network that
solves no random cube yet.

**One game per mark.** A network is measured in the game it was trained in. The 296 of 600 is from
the 3×3×3 with its 12 face turns.

## 4. Who adjusts what

Not every setting can be tuned the same way. The bandit judges a setting within one iteration, by
how many cubes the search solves per thousand simulations. That works for the search. It can't work
for the learning rate, whose effect shows only many iterations later.

| Settings | How they are adjusted | Exists? |
|---|---|---|
| Search: `sims`, `c_init`, `eps`, `alpha` | **Bandit inside the run** (`tune=`), all the time | Yes |
| Learning rate | **Averaged weights:** if the average of the last weights is clearly better on held-out positions, the steps are too noisy: lower the rate 3×. No extra compute | Recorded; the rule has not fired in a real run yet |
| `q_weight`, `reuse`, beam share (`beam_secs`), training beam width | **Fork test:** from the same snapshot, 3–4 short runs with different values, the yardstick decides (`tune_train`). Only on a stall, costs 3–4 epochs | Yes |
| Shares of the smaller cubes (`mix`) | **By their state** (§8): a size that has reached its reference is kept there on the smallest share that holds it | Yes (Dec 24) |
| Value scale of a size (`discount`) | **A rule per size** (§6), not tuned: its effect shows only after the network has learned its values anew | Per size since Dec 24 |
| Network size: width, depth, mixtures | **Growth step** on a stall when the other levers are used up (§5) | No |
| Beam of the finished solver: width, `mix`, `mass`, `margin` | **Tuned once at the end** (`tune_beam`): the narrowest beam that solves every cube | Yes |

### Reuse and the buffer

**Reuse** is how often training sees each position on average:
`reuse = steps × batch / new positions per iteration`. The buffer size is not part of it. A bigger
buffer keeps positions longer and draws each of them less often per iteration, which cancels out.
What the buffer sets is the **window**: how many iterations old the training data may be.

| | Reuse | Window (iterations in the buffer) |
|---|---|---|
| 3×3×3, today's runs | 26 in the first iteration, about 8 later | about 16 |
| 4×4×4, today's runs | 30 at first, about 10 later | about 21 |
| 2×2×2 pilot | 20 in the first iteration, about 4 later | about 8 |

- **Default from now on: `reuse=8`,** in place of a fixed number of steps (built). In a run of
  several sizes every size gets its steps by its own new positions. The steady state stays as
  it was. What goes away is the very high reuse of the first iterations, where a young network was
  trained 26 times on its first few positions.
- **With beam search in training** the best 3×3×3 network ran at a reuse of about 1: the beam adds
  many positions per iteration. The reuse is therefore set per phase, and it is one of the settings
  the fork tests cover.
- **The buffer as a window** (the last 16 iterations, whatever their size) is a possible second
  setting. It would follow the cube size by itself. Not built.

## 5. A network that grows with the cube

Today every size has the same network: 32 mixtures of 64 numbers, a tower 512 wide and 4 blocks
deep. A 3×3×3 has 26 bricks, a 7×7×7 has 218. The same 2,048 numbers can't describe both equally well.

**Proposal:** the sizes become settings of the network, chosen per cube size and raised when
training stalls. As a starting rule, to be tested and not yet a finding:

| Cube | Bricks | Mixtures | Tower width |
|---|---|---|---|
| 2, 3 | 8, 26 | 32 | 512 |
| 4 | 56 | 32 to 64 | 512 |
| 5 | 98 | 64 | 768 |
| 6, 7 | 152, 218 | 96, 128 | 1024 |

- **Growing must not lose what was learned.** New mixtures and blocks can be added so that the
  network computes exactly the same as before, and then learns to use them. This tool isn't built.
- **New layer depths must not start blank.** A layer's depth is one separate input per depth today,
  so each bigger cube brings a layer the network knows nothing about. Depth should also be given as
  smoothly changing numbers. Filling a new depth from its neighbour raised the 5×5×5 head start
  from 56 to 72 of 100.
- **First test, 40 minutes on the Mac:** the 4×4×4 with 32 against 64 mixtures.

## 6. Game settings that must grow with the cube

The round game is set up for the 3×3×3. Three of its settings stop a bigger cube short:

| Setting | Today | Problem from the 4×4×4 on | Proposal |
|---|---|---|---|
| Deepest scramble (`rounds`) | 26, at most 100 (40 until Dec 24) | A random 4×4×4 is about 50 moves from solved, a 5×5×5 about 95 (best known solutions, every layer one move). The training never sees such cubes | The deepest round follows the reach: always a few rounds beyond what is solved, without an upper limit |
| Move budget per cube | at most 100 | Too few for the solutions of the 5×5×5 | Grows with the round, as now, without the limit of 100 |
| Value of a cube (`discount`) | 0.9 per move to solved | 50 moves from solved is worth 0.005: the network can't tell far cubes apart | A discount per size that leaves a typical random cube worth about 0.1, as 0.9 does on the 3×3×3: about 0.955 for the 4×4×4, 0.975 for the 5×5×5. **Built on Dec 24:** `discount=4:0.955` |

- **The linear value scale is not the way out for now.** On the 2×2×2 it lost: 59% to 73% shortest
  solutions at width 64, depending on the horizon, against 78% with the discount.
- **The discount per size is a rule, not a finding.** 0.955 for the 4×4×4 is computed, not
  measured. Its test is the joint run itself (§13): only there is the network past depth 12,
  where 0.9 stops telling cubes apart.
- **Why the scale matters at depth 12 already:** in the joint run the network's values were off by
  about 0.12 (value loss 0.014). At 0.9 per move that is three moves at depth 10, and the whole
  span from depth 12 to depth 20 is only 0.16 wide.
- **A network for several sizes has a scale per size** (`discount=2:0.9,3:0.9,4:0.955`; a size not
  named keeps 0.9). The brick network sees which size it is looking at, so its one value output
  can mean something else per size.
- **The bandit can't set the scale.** It compares two settings within one iteration on the same
  network. A network trained for 0.9 reads its values wrongly at any other scale, so the bandit
  would measure that mismatch; and two scales in one buffer are contradictory targets. The scale
  is changed in one step, and judged after the network has learned its values anew.
- **A change in a running run:** through the control file or at a restart. The size's replay buffer
  holds values on the old scale until it has turned over (about five iterations in the joint run).

### Which turns a cube offers (decided: all `6 n`)

One layer per axis is held still, so that the cube can't turn as a whole: the middle layer of an
odd cube, the D, L and B faces of an even one. Turning a held layer is the same as turning all
other layers of its axis the other way. A cube can offer that as one move (`6 n` turns) or leave
it out (`6 (n − 1)` turns). First measured on Dec 23, 20 minutes of training each, one run each:

| Cube | Turns offered | Solved |
|---|---|---|
| 3×3×3 | 12 (held layers left out) | **125** of 300 random cubes, width 64 |
| 3×3×3 | 18 (all) | 18 of 300 |
| 4×4×4 | 18 (held layers left out) | **104** of 200 cubes 12 turns from solved, width 32 |
| 4×4×4 | 24 (all) | 65 of 200 |

**These four numbers do not show what they seem to.** Each run scrambled its training cubes with
its own turns, so two things changed at once: the turns offered and the cubes trained on. A test on
Dec 23 took them apart on the 3×3×3. Four runs of 20 minutes from one binary, each measured on the
same 300 random cubes at width 64, searched with 12 turns:

| Run | Turns offered | Training cubes scrambled with | 10 min | 20 min | Positions |
|---|---|---|---|---|---|
| `ref12` | 12 | the 12 face turns | 26 | **114** | 1.43 M |
| `face18` (`free_scrambles=1`) | 18 | the 12 face turns | 56 | **99** | 1.44 M |
| `all18` | 18 | all 18 turns | 7 | 29 | 1.23 M |
| `sims18` (`sims=300`) | 18 | all 18 turns | 11 | 17 | 0.97 M |

- **The scrambles are the cause.** With 18 turns offered in both runs, changing only how the
  training cubes are scrambled moves 29 to 99 (7 to 56 after 10 minutes).
- **A cost of the six extra turns is not shown.** 114 against 99 is about the spread of one run
  against another (about 12 cubes), and after 10 minutes the 18-turn run is ahead.
- **More search does not rescue the 18-turn scrambles.** At the positions `sims18` reached,
  `all18` stood at about 20; `sims18` has 17.
- **Searching with 18 turns in place of 12 makes little difference** for an 18-turn network: 94
  against 99 for `face18`, 25 against 29 for `all18`. Both a little lower, as on the 4×4×4 below.
- Why a network trained on scrambles with all 18 turns does so much worse on random cubes is open.
  The test shows that it does, not why.
- One run per arm. The gap between 29 and 99 is far outside the noise; the order of `ref12` and
  `face18` is not settled.

**The same test on the 4×4×4** (Dec 23, three runs of 20 minutes from one binary, beam width 32,
300 cubes per number; random 4×4×4 cubes are out of reach this early, so the cubes are a fixed
number of turns from solved):

| Run | Turns offered | Training cubes scrambled with | 12 of the 18 turns | 16 of the 18 turns | 8 of all 24 turns | 10 of all 24 | 12 of all 24 |
|---|---|---|---|---|---|---|---|
| `free18` | 18 | those 18 turns | **148** | 23 | 171 | 109 | 57 |
| `face24` (`free_scrambles=1`) | 24 | those 18 turns | **142** | 28 | 230 | 148 | 66 |
| `all24` | 24 | all 24 turns | 93 | 15 | **271** | **177** | **79** |

(The first two columns are searched with 18 turns and are the same cubes for all three runs; the
last three are searched with 24 turns, which for `free18` includes three layers it never turned
in training. One run per arm; two runs of the same kind differ by about 12 of 300.)

- **Offering the six extra turns does not slow learning here either.** `free18` and `face24`
  train on the same cubes and solve the same number: 148 and 142, 23 and 28.
- **Searching with the extra turns costs a little at a fixed width.** Each 24-turn network solves
  fewer cubes searched with 24 turns than with 18, in all eight pairs measured (142 → 136,
  28 → 18, 93 → 83, 15 → 13 after 20 minutes). Each pair alone is within the spread; eight of
  eight is not. A 24-turn network can be searched with 18.
- **How the training cubes are scrambled decides which cubes a network is good at.** Each of the
  two 24-turn networks is ahead on the kind of cube it trained on. Away from home `face24` keeps
  about 85% of what the home network solves (230/271, 148/177, 66/79) and `all24` about 65%
  (93/142). A hint only: the two kinds of cube are not equally hard.
- **There is no neutral test on the 4×4×4 yet.** On the 3×3×3 the random cubes were neutral ground
  and the face-turn scrambles won there by far. On the 4×4×4 that question stays open until a
  network solves random cubes.

What follows:

- **Decided (Dec 23): training offers all `6 n` turns at every size.** The rule "every size
  offers `6 (n − 1)` turns" had lost its evidence, and one move set for all sizes is what the
  ladder wants. (On the 2×2×2 the six extra turns would be exact copies of the other six; it keeps
  its 6.) The code's defaults are not changed yet: the 3×3×3 alone still starts with 12 turns
  unless `slices=1` is given.
- **How the training cubes are scrambled is not decided.** The tests from here on scramble without
  the held layers (`free_scrambles=1`), which won on the 3×3×3's random cubes; on the 4×4×4 it is
  open (above).
- **Earlier results with the same two things mixed** are to be read with this in mind: the
  4×4×4 pair in the first table (its 24-turn run scrambled with 24 turns and was tested on
  18-turn scrambles, as `all24` here), the joint 2+3 run with
  an 18-turn 3×3×3 (5 against 35 of 600, §3 and §7), and the 18-turn rows of §3.

## 7. Stepping up a size: making the ladder work

The ladder is decided (§2). What is open is **how** to start from the smaller sizes' network so
that it helps. The mark: on the 4×4×4, a start from the 2+3 network should at least reach what
training from scratch reaches in the same time, and the smaller sizes must keep their strength.

The ways tried and to try, each a 20 to 60 minute test on the Mac:

| | Method | Result |
|---|---|---|
| A | From scratch | Baseline: 50 of 200 after 20 min, 68 after 60 |
| B | Start from one smaller size's network as it is | 26 after 20 min, 46 after 60: **worse**. From the 2+3 network (`start`, Dec 23): 109 of 300 against 142, worse again |
| C | **The ladder as decided:** start from a network trained on 2+3 together, which stay in practice | First try: 14, 28, 43 after 20, 40, 60 min, and the 3×3×3 fell from 63 to 24 of 300 (width 64) while in practice. Its 2+3 network was weak from the 18 turns (see below). **Repeated on Dec 23 from `cube23`: still behind scratch**, see "The ladder test of Dec 23" below |
| D | As C, but with the weights shrunk and slightly shaken first, which restores the ability to learn | Not tested |
| E | As C, but only the lower layers (bricks, positions, mixtures) are taken over and the tower starts fresh | Not tested |
| F | From scratch, with the smaller sizes in practice | Not tested; separates "start" from "practice" |

What these tests can and can't say:

- **They cover the first hour,** where only self-play trains. The strong 3×3×3 network came from
  many more hours with beam search in training. A method may behave differently there.
- **The mark rests on one run of A.** Two runs of the same kind differed by 12 (68 and 80, brick
  and sticker network). A is repeated once to see the spread from run to run.

What test C mixed up, and what the control run of Dec 23 settled:

- **Sharing or the 18 turns? The 18 turns, and of those the scrambles (§6).** The 3×3×3 after 20 minutes, 300 random cubes at width
  64: alone with 12 turns 125 solved, alone with 18 turns 18, together with the 2×2×2 (18 turns) 13.
  Both 18-turn networks are near zero, so this says little about sharing itself. See "Which turns
  a cube offers" in §6.
- **Sharing costs the 3×3×3 the time the 2×2×2 takes, and no more.** One network on the 12-turn
  3×3×3 (90% of the games) and the 2×2×2 (10%), `cube23`, against the 3×3×3 alone, both with 500
  steps per iteration and measured on the same cubes:

  | Training time | Random cubes, width 64 (of 300): together / alone | 14 moves, width 16 (of 300) | MCTS score |
  |---|---|---|---|
  | 20 min | 98 / 125 | 38 / 43 | 10.36 / 10.50 |
  | 40 min | 165 / 198 | 50 / 51 | 10.62 / 10.70 |
  | 60 min | **206 / 206** | 59 / 46 | 10.78 / 11.10 |

  In equal time the joint network is behind at 20 and 40 minutes (beyond the noise of about 18 of
  300) and level after an hour; its MCTS score is lower at every mark. The 2×2×2 took 14% of the
  time, so the joint network had seen 20% fewer 3×3×3 positions at 20 minutes and 16% fewer later
  (4.0 against 4.8 million at the end). At equal 3×3×3 positions, with the alone marks read off
  between their points, it is level throughout: 98 against 100, 165 against 175, 206 against 202.
  On the yardstick (widths 8 + 16) it has 35 of 600 against 44, within the noise. One run each,
  and the alone network was trained before the middle layer got its own input and was converted.
- **The 2×2×2 inside the joint network is behind.** It solves every cube, but finds a shortest
  solution for 39% of 1,000 cubes at width 8 and 80% at width 64. A brick network on the 2×2×2
  alone had 44% and 88% after the same number of 2×2×2 positions (about 510,000) and training
  steps. That is beyond the noise. For stage 1 it means: at a 10% share the 2×2×2 is far from its
  gate (56% and 89%) after an hour, and it may need a larger share at first.
- **Practice shares by time, not by games.** The mastered 2×2×2 took as long per iteration as the
  3×3×3, at a 30% share of the games. A mastered size should get a few percent, just enough to keep it.
- **Small shares may play stale games** (an estimate, not measured). To keep the GPU busy, every
  size has 512 games in play however few it finishes per iteration. At a 10% share a game then
  lasts about 10 iterations. The control shows this was not what cost the 3×3×3 its strength.

### The ladder test of Dec 23

The 4×4×4 from the 2+3 network `cube23` (one hour, 12-turn 3×3×3), with the binary, settings and
cubes of `face24` (§6), which is the from-scratch mark: 24 turns offered, training cubes scrambled
without the held layers. `start` trains the 4×4×4 alone, `ladder` keeps the 2×2×2 (10%) and the
3×3×3 (20%, 18 turns offered, face-turn scrambles) in practice. Cubes solved of 300, 12 turns
from solved, width 32, searched with 18 turns:

| Run | 4×4×4 positions | Solved | Searched with 24 turns | Self-play score |
|---|---|---|---|---|
| Before any 4×4×4 training | 0 | 0 | 0 | 2.7 (MCTS) |
| `face24`, from scratch, 10 min | 0.54 M | **118** | 101 | |
| `face24`, 20 min | 1.14 M | **142** | 136 | 9.4 |
| `start`, 10 min | 0.49 M | 53 | 42 | |
| `start`, 20 min | 1.05 M | 109 | 70 | 8.1 |
| `ladder`, 10 min | 0.21 M | 26 | 22 | |
| `ladder`, 20 min | 0.52 M | 70 | 48 | |
| `ladder`, 30 min | 0.85 M | 93 | 70 | |
| `ladder`, 40 min | 1.23 M | 117 | 86 | 8.6 |

- **The 2+3 start learns the 4×4×4 slower than a fresh network.** At equal positions it is
  behind at both marks (53 and 70 against 118 at half a million, 109 and 117 against 142 at about
  1.1 million), far beyond the spread of about 12. The self-play score shows how: `start` is
  ahead for the first minute (2.9 against 2.2), level after two, and from then on climbs less
  steeply (6.1 against 6.6 after 4 minutes, 8.1 against 9.4 after 20).
- **It brings no ready 4×4×4 skill:** 0 of 300 before any training.
- **Practice costs time, not learning.** At equal 4×4×4 positions `ladder` is level with `start`
  or a little ahead (70 against 53, 117 against 109). In equal time it is behind, since the small
  cubes took about half of the time.
- **The held-layer turns hurt the networks that come from `cube23`.** Searched with 24 turns in
  place of 18, `start` falls from 109 to 70 and `ladder` from 117 to 86; the fresh network from
  142 to 136. `cube23` trained the 3×3×3 with 12 turns and never used a held-layer turn.
- **The 3×3×3 was not kept at a 20% share.** Random cubes at width 64, of 300: 206 before, then
  140, 128, 108, 102 after 10 to 40 minutes (searched with all 18 turns: 168 before, 88 after).
  Its practice self-play score meanwhile rose from 8.5 to about 9.8.
- **The 2×2×2 was kept at a 10% share:** every cube solved, a shortest solution for 43% at
  width 8 and 82% at width 64 (before: 39% and 80%). Without practice (`start`) it fell to 84%
  solved at width 64, and the 3×3×3 to 0 of 300.

What it does not show: anything beyond 40 minutes, any step but 3 → 4, or a base that was trained
with all its turns. Next, cheapest first: `start` again with 18 turns against `free18` (148), which
tells the held-layer turns from a general slowness of a trained network; then D and E.

## 8. The watcher's rules

One change at a time. Every change is logged with its reason and the last good snapshot. A change
is held for at least 2 epochs before it is judged.

| What the watcher sees | What it does | Undo |
|---|---|---|
| Yardstick rising | Nothing | |
| Stall, averaged weights clearly better | Lower the learning rate 3× | Back if no gain in 2 epochs |
| Stall, self-play reach still rising | Twice the beam time in training (`beam_secs`, for all sizes together): self-play makes data the yardstick doesn't need | Back if no gain in 2 epochs |
| Stall, held-out loss rising while the training loss falls | Lower `reuse` | |
| Stall, none of the above | Fork test over `q_weight`, `reuse`, beam share; continue with the winner | The loser forks are dropped |
| Stall after a fork test without a winner | Growth step (§5): mixtures first from the 4×4×4 on, then width, then depth | Back to the snapshot if no gain in 3 epochs |
| Yardstick below its best by more than the noise for two epochs in a row, after a change | Undo the change. If it keeps dropping, go back to the last good snapshot | |
| Losses jump or are not numbers; game lengths collapse | Back to the last good snapshot, undo the last change | |
| Speed drops | Nothing to the training. Report: the machine or another process is the cause | |
| A smaller size that is still learning loses more than the noise | Proposal: raise its share | |
| A smaller size is at its reference, or was and fell below it | Its share follows its state (below) | |
| **Gate reached** | Final epoch at a tenth of the learning rate, then tune the solver's beam, then stop | |
| **Failed:** budget used up, or two growth steps in a row without gain | Stop the training, write the verdict with the curves | |

Run 8 showed why the snapshot rule matters: its settings slowly made the network worse, and the
best network was one from before.

### The shares follow the state

Training time is the one thing all sizes of a run share, so no size gets more than it needs. The
measure is each size's benchmark: random cubes solved at widths 8 and 16, of 600. A size's
**reference** is what the best network trained on that size alone solves there.

| Size | Reference | From |
|---|---|---|
| 2×2×2 | 600 of 600 | `cube2_pilot` |
| 3×3×3 | 296 of 600 | `rubiks_best_t2` |
| The run's own size (the 4×4×4) | none | it has what the others leave |

| State of a size | Seen by | Its share |
|---|---|---|
| **Learning** | Has never solved its reference | Stays; gets part of what the kept sizes give up |
| **Kept** | At its reference in the last two epochs | Falls by a third, every two epochs, down to 2% |
| **Slipping** | Reached its reference once, below it for two epochs | Rises by half at once, before any other change |
| **Slipped while learning** | Its self-play score more than 0.15 below its best epoch, for two epochs | Rises by half, once, if the share can be the cause (below) |
| **Set by hand** | Has no reference in the watcher | Untouched |

- **Who gets the rest:** what a size gives up, or takes, is shared by the other sizes still
  learning and the run's own size, in proportion to their shares. The own size keeps at least 10%.
- **The slip of a size that is still learning** (in the watcher since Dec 24, 17:46 CET) is read
  from its self-play score, the scramble depth the network solves by search alone, averaged over
  the epoch. It is far steadier than the solved cubes: in epochs 14–17 the 3×3×3's solved cubes
  went 30, 19, 31, 39 while its score rose 9.80, 9.87, 9.91, 9.96. Before, such a loss was only
  seen in the solved cubes and only proposed ("raise its share").
  - **The share rises only when it can be the cause:** one smaller cube slipped alone, and no
    setting other than the shares changed in the four epochs up to the slip. It rises once, when
    the slip begins; while the size stays below its best the watcher only says so.
  - **Sizes that slip together** have a cause they share (a setting, a restart): more share for
    one takes it from the other. The watcher reports it and changes nothing.
  - **After a change of the settings** it names the change and proposes to undo it. The watcher
    keeps the control file's settings with every verdict, so a change made by hand is seen too.
  - **The run's own size** has no share to raise: its slip is reported, with a proposal. With the
    bandit on, its score also moves with the search settings the bandit tries.
  - **It cannot see the 2×2×2:** that score is at its ceiling (14.07 of 14). It read 14.01–14.06
    while the shortest solutions fell from 53% to 50%.
  - **Replayed on Dec 24's epochs:** at epoch 20 it reports the slip of the 4×4×4 and the 3×3×3
    after the change of `beam_secs` and `beam_copies` (three epochs before the beam test was
    reverted by hand), changes no share, and is silent on the plateau of epochs 8–13 and at both
    restarts. With only the 3×3×3 made to slip, it writes `mix=2:0.05,3:0.561` once.
  - **A big step for a big share:** half of the 3×3×3's 37% is 19 points, taken from the 4×4×4
    (58% to 39%).
- **"At its reference"** allows for the benchmark's noise (1.5 standard errors of the difference).
- **One change at a time** holds here too: a share that has to rise goes first, one that may fall
  waits for the watcher's other changes.
- **The 2×2×2's benchmark is too easy for it:** 600 of 600 hides a loss of solution quality. Its
  sharp measure is the share of shortest solutions on 1,000 random positions (`optimal_cube2`,
  on the Mac with a snapshot): 56% at width 8 and 89% at width 64 for `cube2_pilot`. It is
  measured by hand whenever the 2×2×2's share was lowered, and at every change that is read.
  On Dec 24 it did slip, to 50% and 85% at a share of 2% during the beam test, with 600 of 600 on
  the benchmark (§13). Until the watcher has a measure that can see this, the 2×2×2 has no
  reference in it and its share is set by hand.
- **In the watcher:** `--references 2:600,3:296 --mix <start shares>`. `--act shares` lets it
  write the shares only, while a change made by hand is being measured.

## 9. The watcher on the Pi

- **Each epoch** it copies records and snapshots from the pod, computes the table of §3, applies
  the rules of §8 and writes one line to the run's log. The copy script from run 8 and the
  trainer's control file (`<save>.control`) already exist.
- **What it may do alone,** through the control file: learning rate, `reuse`, beam time, the
  shares of the smaller cubes (§8), search ranges, stop the training.
- **While a change made by hand is being measured** it writes the shares only (`--act shares`):
  on Dec 24 it doubled a beam time seconds after it had been set by hand.
- **What it only proposes,** with the numbers, and you decide: fork tests, growth steps, stepping up
  a size, the failure verdict, anything that costs extra money.
- **Money:** each stage has a cap in pod-hours. At the cap the watcher stops the training and tells
  you. It can't stop the pod itself without a RunPod key; whether it gets one is your decision.
- **Form:** a script does the measuring and the simple rules, so they are the same every time. The
  proposals go to you, with the Pi's Claude session to prepare them.

## 10. Stages and gates

| Stage | Where | Gate to pass | If it fails |
|---|---|---|---|
| 0. Build and test | Mac | Watcher works on a short Mac run; the tests of §5, §6 and §7 done; the 2+3 network is, after one hour, as strong on each size as a network trained on that size alone (**3×3×3: met**, 206 against 206 of 300; **2×2×2: not met**, 80% against 88% shortest solutions at width 64) | |
| 1. One network for 2 and 3 | Mac first, then pod | 2×2×2: a shortest solution for at least 56% of 1,000 fixed cubes at width 8 and 89% at width 64, as `cube2_pilot`. 3×3×3: see the next line | Network or settings are wrong: fix before going on |
| | Pod | At least 296 of 600 on the random-cube yardstick, as today's best network; then every cube solved at width 117 or less | Stop at the cap; the brick network is then not better than what we have |
| 2. 4×4×4 | Pod | First: reach still rising after the first 6 hours. Then: every one of 300 random cubes solved at width 128 or less | Reach flat after all levers: the method stalls at this size. Stop |
| 3. 5, 6, 7 | Pod | As stage 2 | The wall is found |

**Where a run starts.** Every run begins as today's brick runs did: 512 games of 200 simulations,
learning rate 0.001. Since Dec 24 the beam search is part of training from the first iteration,
for every size, at half the self-play's time (`beam_ratio=0.5`); before, the rule was self-play
only until its reach flattens. The rules of §8 now adjust the beam's share and no longer bring it in. Today's best 3×3×3 network went the same way: self-play first, then
training with beam search, at the end fine-tuning with a learning rate of 0.0001, a `q_weight` of
0.77 and 89 seconds of beam search per iteration.

**The ladder's own measurements,** at every size: the head start (the yardstick before any training
on the new size), and the pod-hours to the gate, with and without the smaller sizes' help. If the
hours per size stop growing or fall, that is the turning point we hope for.

## 11. What has to be built, in order

1. Epochs in the trainer (`epoch=<minutes>`): a snapshot, the reach and the yardstick of every
   size the run serves. **Built.**
2. Held-out loss and averaged-weight gain in `train_rubiks` records. **Built.**
3. The watcher script ([`experiments/cube_watch.py`](../../experiments/cube_watch.py)): table,
   rules, control file, log. **Built.** Tested on made-up runs, on two tiny real ones and on the
   one-hour run `cube23`. Replayed epoch by epoch, that run showed two false alarms, both now
   handled: a stall at epoch 6 (it compared the reach although the yardstick had started to rise)
   and a drop at epoch 5 (40 → 24 of 600, back to 35 an epoch later, while the cubes solved at
   width 64 rose all along). Its changes to a running training (learning rate, reuse, beam time)
   have not been used yet.
4. Game settings that grow with the cube (§6).
5. The tests of §7 (A again, C again from `cube23`, D, E, F), of §5 (mixtures) and of §6 (discount).
   The 18-turn control and the one-hour joint run are done.
6. Growth without loss, and smooth depth inputs.
7. Sizes 6 and 7.

## 12. Decisions

| Decision | Recommended |
|---|---|
| Budget caps per stage | **Decided:** 2+3: 24 pod-hours. 4×4×4: 72, with the first check after 6 |
| How much the watcher does alone | **Decided:** as in §9: small settings alone, everything else proposed |
| One network for 2 and 3, or one each | **Decided:** one network for both, the start of the ladder |
| May the watcher stop the pod | **Decided:** yes, with a key that can do only that, if RunPod offers one |
| Steps or all at once for 2, 3 and 4 | **Decided (Dec 24):** all at once, from scratch, one network (§13) |
| Which turns a cube offers | **Decided (Dec 23):** all `6 n` (§6) |

## 13. The joint run of 2, 3 and 4

One brick network learns the 2×2×2, the 3×3×3 and the 4×4×4 at once, from an untrained start, on
a pod. Nothing new had to be built for the training itself: it is a 4×4×4 run with the two smaller
sizes in practice (`mix`). What was built is what a long run needs to be steered.

### What it has to reach

Decided on Dec 24: the one network is to replace today's solvers and go into the iOS app, with a
switch between the three sizes.

| Size | Gate | Today's mark |
|---|---|---|
| 2×2×2 | Not worse than the best sticker network: a shortest solution for 56% of 1,000 cubes at width 8 and 89% at width 64 | `cube2_pilot` |
| 3×3×3 | Not worse than the best sticker network: 296 of 600 random cubes at widths 8 + 16, every cube solved at width 117 or less | `rubiks_best_t2`; it got there with beam search in training |
| 4×4×4 | A valid solver: every one of 300 random cubes solved, at width 128 or less | none |

Two things stand between this run and those gates, both known before the start:

- **Beam search in training existed for the run's own size only,** the 4×4×4. The best 3×3×3
  network needed it; self-play alone took it to a plateau far below. Built on Dec 24: every size
  of a run has its beam phase, on by default.
- **The brick network is not in the iOS app yet.** The app runs the sticker networks, converted
  to Core ML; the brick network needs its own conversion.

### The run

Started and continued with [`docker/cube-joint`](../../docker/cube-joint):

| Setting | Value | Why |
|---|---|---|
| Sizes and shares | 4×4×4 60%, 3×3×3 30%, 2×2×2 10% of the games | A first guess, to be adjusted by what each size's time and progress show |
| Turns | all `6 n`: 24, 18 and 6 | Decided on Dec 23 (§6) |
| Training cubes | scrambled without the held layers (`free_scrambles=1`) | Won on the 3×3×3's random cubes (§6) |
| Search | 512 games in play per size, 200 simulations per move | As all brick runs so far |
| Training steps | `reuse=8`: each new position is trained on 8 times | §4 |
| Deepest scramble | 26 turns; 14 on the 2×2×2 | Raised for the 4×4×4 when its reach gets near (`rounds`, up to 100) |
| Value of a cube | 0.9 per move to solved for all three sizes at the start; 0.955 for the 4×4×4 from the restart after epoch 22 (`discount=4:0.955`) | §6 |
| Epoch | 30 minutes: snapshot, reach of the 4×4×4, random cubes of every size, buffers saved | §3 |

Every size has its beam search in training, after its self-play, for half the time the self-play
took (`beam_ratio=0.5`, built on Dec 24; until then only the run's own size could have one). It
starts at the first round the size's search does not master and stops for a size that masters
all its rounds. Only the 4×4×4, the run's own size, has the evaluation (reach) and can get the
bandit. The 2×2×2 and the 3×3×3 are measured on their random cubes at every epoch.

### Steering it

| What | How | What it costs |
|---|---|---|
| Change the shares | `mix=2:0.05,3:0.25` in `<name>.control` | Nothing: the run goes on. A size whose share falls loses the oldest part of its buffer |
| Change another setting (learning rate, `reuse`, `rounds`, beam time, bandit) | The same file. It holds all changes at once: an option taken out is back at its start value | Nothing |
| Stop | `stop=1` in the same file | Ends after the current iteration; weights, records and every size's buffer are saved |
| Continue | `cube-joint <name>` again, with other options if wanted | The games in play are started anew (up to 512 per size), and the optimizer starts its running averages again |
| Add or drop a size, change the network or the code | Stop, then start again with the new command | As "Continue" |
| The pod is lost | Start again on a new pod with the files of the last epoch | At most one epoch: the buffers are saved at every epoch end, the weights after every iteration |

A change of `discount` in a running run is possible but not free: the size's buffer holds values
on the old scale until it has turned over, and the network has to learn that size's values anew.

### Open before the start

- **The value scale.** At 0.9 per move a cube 50 moves from solved is worth 0.005, and the
  network can't tell far cubes apart (§6). For the first hours this does not matter: the cubes are
  near. For a 4×4×4 that is to solve random cubes it does. A scale per size was built on Dec 24,
  after nine hours of the run.
- **The watcher was not running on the Pi** at the start; it has been since 00:49 UTC (see the run).
- **The cap.** The first 24 hours are a first look, not a deadline for usable solvers (decided
  Dec 24): if the run still makes progress then, it goes on with more pod time. They end on
  Dec 25 at about 01:00 CET by the clock, and at about 02:00 CET by training time (epoch 48).

### First steps on the pod

1. Clone or pull the branch `cube-brick-input` and build it: `mcts-build <checkout>`.
2. Two iterations as a check that the network runs on the pod's GPU:
   `cube-joint check iterations=2 epoch=0`.
3. A short look at the speed (simulations per second, seconds per iteration and per size), then
   the settings that depend on the machine: `games`, `in_flight`, `infer_workers`, `threads`.
4. The run itself, in tmux, in the folder the lab serves: `cd /workspace/mcts && cube-joint`.

### The run `cube234`

Started on Dec 24 at 00:02 UTC on an A40 with 96 cores, from scratch.

- **Machine settings:** `games=1024 in_flight=2048 infer_workers=3`, from six short tries: 647,000
  simulations per second against 240,000 with the defaults (one inference worker 380,000, two
  542,000). The GPU is the limit (88% busy), not the cores.
- **On the pod:** `/workspace/mcts/start-cube234.sh` starts or continues it in the tmux session
  `cube234`; the log is `/workspace/mcts/cube234.log`, the control file
  `/workspace/mcts/checkpoints/cube234.control`.
- **The pod has no volume:** `/workspace` is on the container's disk (30 GB). Whatever is not
  copied away is gone when the pod stops.
- **Beam search for every size** since iteration 69 (38.8 training minutes, 00:42 UTC), after a
  stop and a restart with the new trainer. At `beam_ratio=0.5` the beam is small on this machine:
  self-play makes about 50,000 positions of the 4×4×4 in 10 seconds, the beam about 20 solved
  cubes (200 positions) in 5. The best 3×3×3 network had 89 seconds of beam per iteration; the
  watcher doubles the time on a stall, and `beam_ratio` or `beam_secs` in the control file set it
  by hand.
- **Copies and supervision on the Pi:** cron runs `~/bin/sync_cube234.sh` every 15 minutes
  (weights, log, records, every epoch's snapshot; the replay buffers every 6 hours) into
  `~/source/mcts/checkpoints/pod_cube234/` and then the watcher with `--act`. The Claude session
  on the Pi checks the run once an hour by the brief `BRIEF.md` in that folder and keeps
  `STATUS.md` there; it acts on nothing the watcher only proposes.
- **The first two epochs:** reach of the 4×4×4 7.08 → 7.82, 2×2×2 600 of 600, 3×3×3 2 of 600.

**After 7.4 training hours** (epoch 14, iteration 502, Dec 24 about 09:00 CET):

| Size | Random cubes of 600 | Self-play depth, epochs 5 → 14 | Against its gate |
|---|---|---|---|
| 2×2×2 | 600 | at its limit of 14 | reached: 53% shortest solutions at width 8, 88% at width 64, against 56% and 89% for `cube2_pilot` (84% at width 64 at epoch 5) |
| 3×3×3 | 30 | 9.47 → 9.80 | a tenth of the 296 |
| 4×4×4 | 0 (reach 9.3) | 10.47 → 10.84 | far |

- **The learning rate** was cut three times by the watcher, 0.001 → 0.000037 (epochs 7, 9, 12),
  each time because the averaged weights were better. The cuts did no visible harm: the held-out
  loss fell throughout, and the self-play depth, flat for 3.5 hours, rose after the third cut.
- **The bandit was not on:** the start script passes no `tune=`.
- **Pace against trainings of one size** (self-play depth at equal positions of that size, against
  the short Mac runs): 2×2×2 14.06 against 14.08 at 0.5M; 3×3×3 9.32 against 9.15 at 1.2M; 4×4×4
  8.42 against 9.09 at 1.0M, where the Mac run trained far more steps per position. So the joint
  run costs about what three runs cost together: no bonus between the sizes, and no loss.
- **The beam was under 1.5% of the positions** while it solved 80% (4×4×4) and 88% (3×3×3) of the
  cubes at depths 9–16, where self-play solves half down to none.

**Changes by hand on Dec 24,** one at a time so that each can be read:

1. **Shares and beam** (iteration 578, 10:10 CET): `mix=2:0.03,3:0.37` and `beam_secs=60
   beam_copies=8`. About 1,500 beam positions per iteration for the 4×4×4 and 2,500 for the
   3×3×3, each trained as often as a self-play position; an iteration takes about 115 seconds
   instead of 57. Read on epochs 19–22 against 14–17, by gain per hour: the depths were already
   rising. If the beam gains nothing, it goes back to `beam_ratio=0.5`.

   **Result: it lost on every measure, and went back** after epoch 23 (iteration 667, 12:56 CET).

   | Epoch | Setting | 4×4×4 self-play | 3×3×3 self-play | 3×3×3 solved of 600 | 4×4×4 reach | Iterations |
   |---|---|---|---|---|---|---|
   | 14 | before | 10.84 | 9.80 | 30 | 9.29 | 31 |
   | 15 | before | 10.91 | 9.87 | 19 | 9.29 | 30 |
   | 16 | before | 10.97 | 9.91 | 31 | 9.52 | 30 |
   | 17 | before | 11.01 | 9.96 | 39 | 9.49 | 30 |
   | 18 | changed inside | 10.98 | 9.97 | 28 | 9.09 | 19 |
   | 19 | more beam | 10.84 | 9.80 | 15 | 9.06 | 17 |
   | 20 | more beam | 10.75 | 9.62 | 7 | 9.28 | 16 |
   | 21 | more beam | 10.66 | 9.54 | 10 | 9.11 | 17 |
   | 22 | more beam | 10.62 | 9.48 | 1 | 9.21 | 16 |

   Before, both self-play depths gained about 0.055 an epoch; with the beam they lost 0.07 (4×4×4)
   and 0.11 (3×3×3) an epoch, and the network ended below its level of epoch 13. What the test
   says is about this dose, not about beam search as such:
   - **Beam positions were 16% of the 4×4×4's new training positions and about 40% of the
     3×3×3's** (1,400 and 2,450 positions an iteration, eight copies each, against 59,000 and
     29,000 from self-play); before, 0.5% and 1.3%. Run 7 trained with about 8%.
   - Their targets differ from self-play's: one move of one found solution instead of the
     search's spread over moves (KL 1.2–1.7 against 0.23), and the 3×3×3's training loss rose
     from 0.22 to 0.6. That this is what hurt self-play is the likely reading, not a measured one.
   - The 60 seconds halved everything else: 16 iterations an epoch instead of 30, 1.9M instead of
     3.5M self-play positions of the 4×4×4 an hour.
   - The beam itself did not get better either: it solved 77% of its 4×4×4 cubes and 85% of its
     3×3×3 cubes, as before (80%, 88%), from the same depths.

   Not tested, and open: a small dose (one copy, 15–20 seconds), which costs little time.
   The shares changed at the same iteration, but they gave the 3×3×3 more games and the 4×4×4 as
   many, so they do not explain the loss.

   **The 2×2×2 slipped under its thresholds** in the same epochs (`optimal_cube2`, the same 1,000
   positions; solved at width 1 · shortest at width 8 · shortest at width 64): the sticker network
   97.8 · 56.1 · 88.7%; epoch 14: 98.1 · 53.3 · 88.4%; epoch 22: 94.9 · 49.9 · 85.2%. Its
   benchmark showed 600 of 600 throughout. With 2% of the games and half the iterations it had a
   tenth of its training of epoch 14 (33 steps an iteration). Its share is back at 5% by hand
   (`mix=2:0.05,3:0.374`), and the watcher has no reference for it for now, so it leaves the share
   alone.

   **The recovery took three epochs,** far quicker than the loss and than ordinary progress
   (+0.055 an epoch): the buffers turn over in about five iterations, and with them the beam
   positions leave.

   | Epoch | 4×4×4 self-play | 3×3×3 self-play | 3×3×3 solved of 600 | 4×4×4 reach |
   |---|---|---|---|---|
   | 23 (lowest) | 10.58 | 9.38 | 8 | 9.05 |
   | 24 | 10.67 | 9.54 | 28 | 9.47 |
   | 25 | 10.87 | 9.79 | 28 | 9.59 |
   | 26 | 10.96 | 9.86 | 32 | 9.54 |

   The 2×2×2 at epoch 25, with 5% and without the beam: 97.0 · 53.1 · 87.3%, above its
   thresholds again and close to epoch 14. Which of the two had made it slip, the share of 2% or
   the beam test, this cannot tell: both were undone within minutes of each other. A share of 2%
   is therefore untested, not refuted. The beam test cost about four hours of the run (epochs
   18–26), not counting what those epochs would have gained.
2. **The value scale of the 4×4×4,** 0.955 instead of 0.9, with a restart on the new trainer.
   It waited until both self-play depths were back at their level of epochs 14–17 (10.84 and
   9.80, mean of two epochs), so that its first dip is not mixed with the recovery from the beam
   test: met after epoch 26 (10.92 and 9.83). **In force since 14:32 CET** (restart at iteration
   761, `discount=4:0.955` in the control file; the 2×2×2 and 3×3×3 stay at 0.9). The state
   before is on the pod in `/workspace/mcts/backup-scale/`. To read it against: reach 9.47, 9.59,
   9.54 and self-play 10.67, 10.87, 10.96 in epochs 24–26. Expected: some epochs in which the
   4×4×4 learns its values anew, then a reach that is no longer held at depth 12. Every epoch's
   snapshot is the way back.

   **Read at 18:05 CET, after six epochs: not settled, so the bandit stays off.**

   | Epoch | 4×4×4 self-play | Reach | 3×3×3 self-play | 3×3×3 solved of 600 | 4×4×4 value loss, held out | 4×4×4 policy KL, held out |
   |---|---|---|---|---|---|---|
   | 24–26 (0.9) | 10.67, 10.87, 10.96 | 9.47, 9.59, 9.54 | 9.54, 9.79, 9.86 | 28, 28, 32 | 0.016 | 0.22 |
   | 27 | 11.13 | 9.36 | 9.87 | 29 | 0.039 | 0.262 |
   | 28 | 11.21 | 9.30 | 9.94 | 34 | 0.043 | 0.277 |
   | 29 | 11.26 | 9.11 | 9.97 | 21 | 0.044 | 0.283 |
   | 30 | 11.25 | 9.13 | 9.99 | 42 | 0.045 | 0.287 |
   | 31 | 11.26 | 9.29 | 9.99 | 34 | 0.044 | 0.286 |
   | 32 | 11.30 | 9.35 | 10.06 | 38 | 0.044 | 0.290 |

   - **Self-play of the 4×4×4 is up at once and stays up:** 11.3 against 10.96, with the gain at
     the edge (depth 13 solved in 53% of games against 40%, depth 15 in 25% against 15%). It came
     within the first ten iterations, so it is likely the search valuing long solutions more
     (a reading, not measured) and not something the network learned; since epoch 28 it gains
     0.02 an epoch.
   - **The reach is lower:** 9.11–9.36 against 9.47–9.59, back up from its low of epoch 29 but not
     at its old level (the gate was a mean of 9.5 over two epochs; it is 9.32). The reach ranks by
     the network's values alone, which are being relearned.
   - **The losses of the 4×4×4 are on a new level and flat,** not falling: value 0.040 in training
     and 0.044 held out, policy KL 0.25 in training. The held-out KL creeps up (0.262 to 0.290),
     which widens its gap to training from 0.03 to 0.04; the watcher proposes `reuse=5.3` for it
     (not taken: one change at a time).
   - **The smaller cubes did not lose:** the 3×3×3's self-play is at a new best (10.06) and its
     solved cubes are at 21–42; the 2×2×2 at epoch 32 solves 97.0% at width 1 and finds 53.3%
     and 86.9% shortest solutions at widths 8 and 64.
   - **Next read at about 20:05 CET** with the same gate. The options if the reach stays below
     9.5: go on at 0.955 regardless (self-play and the 3×3×3 are fine), back to 0.9 (a line in
     the control file and a restart), or the state from before (`backup-scale`).

   **Read at 20:10 CET, after eleven epochs: settled, with a lower reach; the bandit stays off.**

   | Epoch | 4×4×4 self-play | Reach | 3×3×3 self-play | 3×3×3 solved of 600 | 4×4×4 value loss, held out | 4×4×4 policy KL, held out |
   |---|---|---|---|---|---|---|
   | 33 | 11.31 | 9.26 | 10.04 | 37 | 0.043 | 0.284 |
   | 34 | 11.31 | 9.30 | 10.08 | 25 | 0.044 | 0.285 |
   | 35 | 11.32 | 9.35 | 10.07 | 36 | 0.044 | 0.283 |
   | 36 | 11.31 | 9.04 | 10.07 | 43 | 0.043 | 0.281 |
   | 37 | 11.30 | 9.32 | 10.11 | 34 | 0.044 | 0.288 |

   - **Nothing moves any more.** The 4×4×4's self-play is at 11.30–11.32 since epoch 32 (from
     epoch 28 it gained 0.01 an epoch, against 0.055 in the baseline epochs 14–17); its losses
     are flat (value 0.039 in training, 0.044 held out; policy KL 0.25 and 0.28–0.29, no longer
     creeping). Per depth the self-play of epoch 37 solves what epoch 32 solved.
   - **The reach is steady and about 0.2 to 0.3 lower:** 9.25 on average over the eleven epochs
     at 0.955, against 9.53 in epochs 24–26 and 9.46 over all seven clean epochs at 0.9 (14–17
     and 24–26), on the same cubes; 9.04 in epoch 36 was one low reading (9.32 after it). The gate (9.5 over two epochs) is not met and, with no trend, will not be met by
     waiting. The relearning expected within one or two epochs did not show.
   - **The beam phase of training says the same with more cubes** (width 512, by value, 219 to
     1,168 cubes per cell; solved per scramble depth):

     | Depth | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 |
     |---|---|---|---|---|---|---|---|---|
     | 0.9 (epochs 14–17, 24–26) | 98% | 96% | 92% | 83% | 74% | 59% | 50% | 39% |
     | 0.955 (epochs 27–37) | 98% | 94% | 86% | 80% | 70% | 57% | 43% | 33% |

     Lower at every depth from 11 on, by 2 to 7 points (at depth 12: 6.6 ± 1.5). So the lower
     reach is not the narrow evaluation: the values at 0.955 rank a little worse at the depths
     the run is at.
   - **What the scale did, read on its own:** self-play of the 4×4×4 +0.35 at once (within ten
     iterations of the restart, so the search and not the network), reach about −0.2 to −0.3,
     beam solve rates a few points lower, no gain in learning pace in 5.5 hours. Whether the run at 0.9 would have gone on rising is not known:
     its last epochs there (24–26) were still the recovery from the beam test.
   - **The smaller cubes did not lose:** the 3×3×3's self-play is at a new best (10.11, +0.02 an
     epoch); the 2×2×2 at epoch 36 solves 96.5% at width 1 and finds 53.6% and 87.7% shortest
     solutions at widths 8 and 64 (thresholds 51% and 86%), so its share stays at 5%.
   - **The watcher's first live judgements** (epochs 33–36) carry the settings and left the mix
     alone. It calls the run stalled and proposes a fork test over `q_weight`, reuse and beam
     share (`tune_train`) from the last snapshot; its `reuse=5.3` proposal is gone since
     epoch 34. Neither is decided.
   - **Nothing was changed on the pod.** Open for the user: (1) keep 0.955 and switch on the
     bandit from this flat level; (2) back to 0.9 by a line in the control file and a restart,
     which keeps the 3×3×3's gain, lets the 4×4×4's self-play drop at once for the same reason
     it rose, and has to be judged on the reach; (3) the state of `backup-scale`, which throws
     away 5.5 hours. Not measured yet: whether the network of epoch 37 solves scrambled 4×4×4
     cubes better or worse than that of epoch 26 with the solver's own ranking (policy and
     value), which is what tells a weaker network from values that only rank differently.
   - **Recommended: (2), back to 0.9,** then the bandit after two settling epochs. Both
     value-only measures are lower at 0.955 and nothing was gained in learning. Against it: a
     restart, and a larger scale will be needed once solutions get longer than 0.9 can tell
     apart (about 20 moves and more); the run is not there. Either way the scale is not what
     holds the 4×4×4: taking the jump at the restart as the search, it stands about where it
     stood at epoch 17 (11.01).
3. **The bandit** (`tune=sims,c_init,eps`, the 4×4×4's search only), once the value scale has
   settled.

The watcher writes only the shares meanwhile (`--act shares`), by the rule of §8.

**Where the solvers stood, and the stop (Dec 24–25).** The joint network of epoch 42 (21 hours)
against the sticker networks, 100 cubes each, the same cubes for both (`bench_rubiks seed=2`;
3×3×3 scrambled with face turns, 4×4×4 with the 18 turns every network knows):

| | Sticker network | Joint network |
|---|---|---|
| 2×2×2 random, tuned settings, width 8 to 1024 | 100 solved, 12.0 → 10.8 moves | 100 solved, 12.2 → 10.8 moves |
| 3×3×3 random, "thorough" settings, width 16 · 64 · 117 · 512 · 2048 | 56 · 98 · 100 · 100 · 100 | 13 · 57 · 79 · 100 · 100 |
| 3×3×3 moves at width 512 · 2048 | 43.1 · 38.6 | 41.9 · 33.8 with middle turns; 47.3 · 36.9 with face turns only |
| 4×4×4, 12 turns, width 32 · 256 | 48 · 77 (`cube4_stickers`); 33 · 67 (`cube4_base`) | 76 · 96 |
| 4×4×4, 16 turns, width 32 · 256 · 1024 | 8 · 27 · –; 2 · 23 · – | 27 · 63 · 80 |
| 4×4×4, 20 turns, width 32 · 256 | 1 · 5; 0 · 1 | 6 · 18 |
| 4×4×4 random, width 256 | not run | 0 |

The 2×2×2 has reached its goal. The 3×3×3 is a solver from width 512 on and behind the sticker
network below that (its settings were tuned for the sticker network). The 4×4×4 beats both
sticker networks (Mac runs of one and four hours; there never was a finished one) and solves no
random cube.

The same cubes on the run's snapshots show that the solver stopped improving at hour 7:

| Epoch (hours) | 5 (2.5) | 14 (7) | 25 (12.5) | 32 (16) | 36 (18) | 42 (21) |
|---|---|---|---|---|---|---|
| 4×4×4, 16 turns, width 256, mix 0.4 | 40 | 57 | 55 | 57 | – | 63 |
| 3×3×3 random, width 117 | 48 | 80 | 83 | 81 | 82 | 79 |
| 3×3×3 random, width 512 (moves) | 97 (58) | 100 (45) | 99 (43) | 100 (43) | 100 (43) | 100 (42) |

On these cubes the value scale made no difference to solving (16 turns, width 256: epoch 25 at
0.9 solves 55 by mix 0.4 and 35 by value alone, epoch 42 at 0.955 solves 63 and 36), so the
recommendation of 20:10 to go back to 0.9 rested on differences too small to matter.

On this the user stopped the run: the trainer ended on Dec 25 at 00:33 CET after iteration 1309
(epoch 45, 22.6 training hours) with `stop=1`; weights, records, log, 45 snapshots and the three
buffers are on the Pi (checksums equal to the pod's), whose quarter-hour sync is switched off. A
later run can continue from that state. Open: why the 4×4×4 stays at a score of about 11.

**The same configuration on the Mac** (`cube234_mac`, 40 minutes, a tenth of the pod's speed), as
a check of the trainer and the first measurement of joint training from scratch. Shares changed
through the control file, a stop after epoch 2 and a restart all worked: the run continued at
iteration 32 with its three buffers. The 4×4×4 on the cubes of §7 (12 of 18 turns, width 32):

| | Positions of the 4×4×4 | Solved of 300 |
|---|---|---|
| Joint, from scratch | 0.24M · 0.50M · 0.56M · 0.68M | 112 · 115 · 134 · 136 |
| 4×4×4 alone, from scratch | 0.54M · 1.14M | 118 · 142 |
| 4×4×4 alone, from the 2+3 network | 0.49M · 1.05M | 53 · 109 |
| Ladder (from the 2+3 network, with practice) | 0.21M · 0.52M · 0.85M · 1.23M | 26 · 70 · 93 · 117 |

Per position of the 4×4×4 the joint run learns it as fast as a run of the 4×4×4 alone, and far
faster than both starts from the 2+3 network. By time it is behind, because 40% of its self-play
goes to the smaller cubes. The 2×2×2 was solved from epoch 2 on (100 of 100 at width 16; 45% of
the solutions shortest at width 64). The 3×3×3 had only 290,000 positions and solved 4 of 300.
One run; after epoch 2 a test and the benchmarks ran beside it, so its times from there are not
comparable, its positions are.

## 14. Why the 4×4×4 stays at a score of 11 (night of Dec 25)

Status: **findings of one night on the Mac**, after the joint run was stopped (§13). Code of this
section is not committed.

### What the run trained on

From the last 60 iterations of `cube234` (35,400 games of the 4×4×4, 3.76M positions):

| Where the 4×4×4's positions came from | Share |
|---|---|
| Solved rounds 1–10, which the network solves in 90–100% of the games | 49.5% |
| Failed rounds: every game ends with one, at its full budget of `2n + 10` moves, each position with the value label 0 | 32.4% |
| Solved rounds 11 and deeper | 18.1% (round 14 and deeper: 1.8%) |
| Beam solutions (not in the 100% above) | 0.4% more: about 260 positions per iteration beside 62,700 |

- **A game climbs from round 1** (`first_round=1` in `cube-joint`), so half the data repeats what
  is known, and a deep round is reached only by the games that solved all before it: round 13
  by 46%, round 16 by 2.5%, round 19 by 2 games of 35,400.
- **From round 12 on the label 0 outnumbers the solved positions** (round 13: 278,000 against
  122,000; round 15: 100,000 against 14,000). The run had `fail_values=1`; run 7, the 3×3×3 that
  worked, had `fail_values=0` and 8% beam positions (`vertex/cube-train-beam.yaml`), because the
  label 0 and the beam's positive labels for the same kind of cube fight (`docs/vertex-ai.md`).
  Both were left out of `cube-joint` when it was written.
- **Nothing is ever labelled beyond depth 17:** the beam phase works the 8 depths from 9 or 10.
- **The beam cannot carry it:** 15–30 solved cubes per iteration. When the test of Dec 24 raised
  it to 15–39% by copies, with the label 0 still in force, every measure fell.
- **The score is a chained product:** solve rates of 81%, 68% and 53% at rounds 11–13 already
  give 11.3. It is no wall at depth 11; the solve rate falls off steadily from round 9 to 16.

### What the network learned from it

`fit_scrambles cube=4 model=cube234_final.safetensors minutes=0` on fresh scrambles (512 per
depth): how often the likeliest move undoes the last turn, and the mean value in moves.

| Scramble turns | 4 | 8 | 12 | 16 | 20 | 30 | 40 | 60 |
|---|---|---|---|---|---|---|---|---|
| Undoes the last turn (chance: 4%) | 81% | 66% | 37% | 19% | 18% | 8% | 5% | 5% |
| Mean value, in moves at γ 0.955 | 4 | 20 | 39 | 57 | 74 | 100 | 120 | 140 |

The value is not a distance: it is the distance times the chance that the run's own search
solves the cube, so it collapses right behind the frontier (12 turns are valued like 39 moves).
The policy knows the way back for about 8 turns. (The undo move is not a fair yardstick for this
network: it was never trained on it, and another good move counts as a miss. The beam tests below
are the comparison.)

### What published solvers do (search of Dec 25, sources in the session's report)

- **None needs a solved game to make a label.** DeepCubeA: one-step Bellman targets on cubes
  scrambled 1–30 times, 10 billion examples. EfficientCube: the policy predicts the last scramble
  move, scrambles of 26 (the 3×3×3's diameter). CayleyPy (the only one with results on the
  4×4×4 and 5×5×5 besides a 2026 flow-network paper): the network regresses the number of steps
  of a random walk from solved, up to 45 on the 4×4×4.
- **The beam is the lever on big cubes:** CayleyPy calls the beam width its most important
  parameter and solves the 4×4×4 with widths of 2^18 to 2^24 (ranking by value); the flow-network
  paper, ranking by policy, reports 74% at 2^9 and all from 2^12. Our tests used 32 to 1024.
- **A wall near 11 is reported for the 3×3×3 too** (FrugalCube, Dec 2026): the top move is right
  for 98% of scrambles up to 9 turns, 72% at 12, 45% at 16, and more data, a bigger network and
  exact labels did not move it; the wide beam crosses the gap. The same paper reports that
  search labels (expert iteration) lose to scramble labels at equal time, a search label
  costing about a thousand times as much.
- A random 4×4×4 is estimated at about 48 quarter turns from solved in our 18 free turns (not
  proven); best known solutions are 46–49 moves. The 3×3×3: 26 at most, 21 typically.

So the 3×3×3 worked with our recipe because a network good for 10 turns and a beam of a few
hundred cover its 21; the 4×4×4 needs labels out to about 45 turns and a far wider beam, and our
training gives labels only where its own search succeeds.

### The test: the 4×4×4 trained on scrambles alone

`examples/fit_scrambles.rs` trains the same brick network without any search: every position is a
fresh scramble of 1–50 of the 18 free turns (length drawn evenly), the policy target is the move
that undoes the last turn, the value target `γ^length` (γ 0.955). Learning rate 0.001, batch 512,
on the Mac 40,000 positions per second (144M an hour; the pod's self-play made 3.4M an hour).

Solved of 100, on the cubes of §13 (`bench_rubiks seed=2`, free turns, the solver with 24 turns):

| Test | Pod network (22.6 h) | Scrambles, 15 min | 30 min | 75 min (181M positions) | Pod network + 30 min of scrambles |
|---|---|---|---|---|---|
| 16 turns, width 256, mix 0.4 | 61 | 38 | 45 | 68 | 66 |
| 16 turns, width 2048, policy | 57 | 50 | 63 | 86 | 79 |
| 20 turns, width 256, mix 0.4 | 18 | 17 | 24 | 47 | 39 |
| 20 turns, width 2048, policy | 17 | 24 | 36 | 59 | 61 |
| 30 turns, width 2048, policy | 0 | 0 | 0 | 12 | 6 |
| Random (100 turns), width 2048, policy | 0 | – | – | 16 | 0 |
| Random, width 4096, policy | – | – | – | 24 | – |

- **75 minutes on the Mac beat the pod run** from 20 turns on (16 turns at width 256 is a tie),
  and solved the first random 4×4×4 cubes of this project; the gain had not levelled off
  (15 → 30 → 75 minutes).
- **The data was the limit for getting off zero:** it is the same BrickNet of 3.3M weights.
  Whether this network reaches all random cubes at a width a phone can run (24 of 100 at 4096)
  is open; the single move did not get much better (see the MCTS score below), the beam did.
- **The pod network is a head start of roughly half an hour of this training,** not more: with 30
  minutes on top it lies between the 30- and 75-minute networks, and solves no random cube.
- **How often the top move undoes the last turn** (pod network → 75 minutes of scrambles): 8
  turns 66 → 76%, 12 turns 37 → 62%, 16 turns 19 → 45%, 20 turns 18 → 37%, 30 turns 8 → 17%.
  The value is now a distance (16 turns valued as 17.9 moves, 30 as 30.9, 50 as 36.9).
- **The MCTS score does not show it:** MCTS with 200 simulations on 32 cubes per depth scores
  9.02 ± 0.30 with the pod network and 8.45 ± 0.24 with the scramble network. The narrow search
  is limited by the single move; the beam is what turns the network into a solver.
- One run per column, 100 cubes per cell (± 5 to 10). A beam of width 16,384 by policy did not
  finish in four hours and width 4096 took 5.5 times as long as 2048 for twice the evaluations.
  The cause was memory, not the search (see "The beam's width and its memory" below).

### More scramble training, and the 2×2×2 against exact distances

Three more hours on the Mac from the 75-minute network (141M positions an hour), solved of 100
at width 2048 by policy:

| Scramble training in all | 20 turns | 30 turns | Random cubes |
|---|---|---|---|
| 75 min (181M positions) | 59 | 12 | 16 |
| 135 min (323M) | 68 | 18 | 18 |
| 195 min (463M) | 75 | 17 | 20 |
| 255 min (605M) | 76 | 26 | 22 |

Still rising, but slowly: about 2 random cubes per hour, each step within the noise. The share
of top moves that undo the last turn has stopped (16 turns 45 → 48%, 30 turns 17 → 21%). More of
the same data will not make this network a solver at width 2048; the next tests are the
network's size and the beam's width.

**Is it more than a guesser of scramble moves?** The 2×2×2, brick network from scratch, 10
minutes of scrambles of 1–14 turns (30M positions, γ 0.9), on the 1000 positions of the 2×2×2
guard (`optimal_cube2`, mix 0.4):

| Network | Trained | Width 1: solved, moves | Width 8: shortest | Width 64: shortest | Value: mean error, pairs ordered right |
|---|---|---|---|---|---|
| `cube2_pilot` (stickers, MCTS) | 60 min self-play | 97.8%, 18.7 | 56.1% | 88.7% | 1.26 moves, 56.3% |
| `cube234_final` (bricks, MCTS, joint) | 22.6 h on the pod | 97.4%, 19.3 | 53.4% | 86.9% | 1.24 moves, 52.8% |
| Scrambles only (bricks) | 10 min on the Mac | **100%, 13.9** | **83.5%** | **98.3%** | 0.99 moves, 63.9% |

(The shortest solution has 10.65 moves on average.) With no beam to repair a wrong step, the
scramble network solves every position and in 5 moves fewer; its values order the true
distances better. So it learns distances, not the scramble. The 2×2×2 is the easy case: its
scrambles cover the whole puzzle (diameter 14).

### The beam's width and its memory (Dec 25, afternoon)

**Why the wide beam hung.** A search kept every cube it had seen with all 96 stickers, to drop
a cube it reaches again. `bench_rubiks` runs 10 searches at once; at width 16,384 each sees up
to 28 million cubes in 100 steps, together far more than the Mac's 16 GB. `rubiks_beam.rs` now
keeps a 64-bit hash per cube (`SeenCubes`), and the old results came back exactly (26 at 30
turns, 22 on random cubes, the same evaluations). Afterwards the hash itself was made stronger
as a precaution (it folds a 128-bit product per 8 stickers, so that every sticker reaches every
bit); with it every row with all cubes remembered came back once more with the same numbers
(26 at 30 turns; 22, 64 and 85 on random cubes at widths 2048, 8192 and 16,384). Only the
`parent` rows below ran with the first hash alone.

**Width**, `s4_long3` (the small network after 255 minutes of scrambles), random cubes, ranking
by policy, 100 cubes, 10 at a time:

| Width | Solved of 100 | Evaluations per cube | Moves of a solution | Seconds per cube | Peak memory |
|---|---|---|---|---|---|
| 2048 | 22 | 195k | 87.8 | 1.1 | 1.8 GB |
| 4096 | 36 | 382k | 87.2 | 2.1 | 2.9 GB |
| 8192 | 64 | 725k | 86.1 | 4.0 | 5.4 GB |
| 16,384 | 85 | 1.35M | 83.0 | 7.5 | 6.3 GB |

(Seconds: the run's wall time over its 100 cubes, 10 searched at once on the Mac.) Each
doubling of the width adds 14 to 28 cubes at twice the evaluations, and the curve has not bent
yet at 16,384. This is what the published solvers report too (beams of 2^12 to 2^24): the
network that looked stuck at 22 solves 85 of 100 random 4×4×4 cubes with 1.35M evaluations each.

The solutions are long: 83 to 88 moves where a random cube is estimated at about 48, and 60
moves for scrambles of 30 turns (limit 70). The search stops after 100 steps, and this limit is
what many unsolved cubes ran into. The same cubes with a limit of 200 (`budget_max=200`):

| Width | Limit 100 | Limit 200 | Evaluations per cube | Moves of a solution | Peak memory |
|---|---|---|---|---|---|
| 2048 | 22 | 51 | 315k | 113.8 | 2.4 GB |
| 4096 | 36 | 69 | 547k | 107.3 | 4.4 GB |
| 8192, 16 steps remembered | 64 (61 with 8 steps) | 89 | 869k | 97.7 | 2.7 GB |

So part of the width curve above was "wide enough to finish within 100 moves": a wider beam
finds shorter solutions. With room for 200 moves, width 4096 (the phone app's cap) solves 69 of
100 and width 8192 solves 89 for 869k evaluations, fewer than the 1.35M of width 16,384 at
limit 100 (85). The solutions are about twice as long as the estimated shortest ones. The
tables of scrambles of 30 turns (limit 70) were under the same kind of limit; not rerun.

**How long to remember** (`memory<n>`: the cubes of the latest n steps), width 2048, random
cubes:

| Steps remembered | Solved of 100 | Peak memory |
|---|---|---|
| all | 22 | 1.8 GB |
| 8 | 22 | 0.63 GB |
| 5 | 18 | 0.51 GB |
| 2 | 2 | 0.53 GB |
| 1 (only the same step) | 2 | 0.42 GB |

The expectation "a path back to an old cube ranks last anyway" was wrong for short loops:
without memory the beam fills with cubes from a few steps back. Eight steps are close to all:

| Width | All remembered | 16 steps | 8 steps |
|---|---|---|---|
| 2048 | 22, 1.8 GB | – | 22, 0.63 GB |
| 8192 | 64, 5.4 GB | – | 61, 1.8 GB |
| 16,384 | 85, 6.3 GB | 84, 4.7 GB | 81, 3.0 GB |

Three and four cubes fewer at the wide beams are each inside the noise of 100 cubes, but both
point the same way, and 16 steps lie between (84), so a short memory seems to cost a few cubes
at wide beams: half the memory for about four cubes of 100. The memory then no longer grows
with the length of the search, which is what bigger cubes need. The default stays "all". (All
of these are the whole process with 10 searches at once.) Ranked by value at 16 turns and width
256 the memory made no difference (80, 80 and 78 of 100 for all, 8 and 1 steps); that is
one easy case, not a test of the value ranking on long searches.

**The parent's value in the ranking** (`parent<w>`: `ln value(parent) + w × Σ ln p`, no extra
evaluations), width 2048:

| Ranking | 30 turns | Random cubes |
|---|---|---|
| policy | 26 | 22 |
| parent 0.3 | 28 | 21 |
| parent 0.1 | 33 | 21 |
| parent 0.03 | 26 | 7 |

No gain on random cubes; a heavy value weight hurts, since the value flattens beyond 30 turns.

### A bigger network (Dec 25, afternoon)

BrickNet with 6 blocks of 1024 and 64 mixtures (`blocks=6 width=1024 filters=64`; the small one
has 4 blocks of 512 and 32 mixtures), from scratch on scrambles of 1–50, 75 minutes on the Mac.
It trains at 0.70M positions a minute against 2.4M. Solved of 100 at width 2048 by policy:

| Training time | Small: positions | 20 turns | 30 turns | Random | Big: positions | 20 turns | 30 turns | Random |
|---|---|---|---|---|---|---|---|---|
| 15 min | 36M | 24 | 0 | – | 10M | 18 | 0 | 0 |
| 30 min | 72M | 36 | 0 | – | 21M | 22 | 1 | 0 |
| 75 min | 181M | 59 | 12 | 16 | 52M | 47 | 3 | 7 |

- **At equal time the big network is behind, at equal positions ahead:** its 52M positions are
  the small network's 22 minutes, which lie between 24 and 36 at 20 turns.
- **It had not levelled off:** the policy loss and the share of top moves undoing the last turn
  were still rising at the end (16 turns 44%, 20 turns 38%, 30 turns 18–20%: the small
  network's level after 75 minutes, on 3.5 times fewer positions).
- So whether the network's size is the limit was open; the run went on for three more hours.

Continued to 255 minutes (`s4_big2`, snapshots every hour), against the small network's rows
from above:

| Training time | Small: positions | 20 turns | 30 turns | Random | Big: positions | 20 turns | 30 turns | Random |
|---|---|---|---|---|---|---|---|---|
| 135 min | 323M | 68 | 18 | 18 | 95M | 74 | 7 | 11 |
| 195 min | 463M | 75 | 17 | 20 | 138M | 76 | 14 | 24 |
| 255 min | 605M | 76 | 26 | 22 | 181M | 76 | 18 | 29 |
| 255 min, width 8192 | | | | 64 | | | | 60 |

- **At equal time the two are level** (76 against 76, 18 against 26, 29 against 22, 60 against
  64 at width 8192: the differences go both ways and are inside the noise).
- **At equal positions (181M) the big one is clearly ahead:** 76 / 18 / 29 against 59 / 12 / 16.
  It learns more from each position and pays for it with 3.4 times the time per position.
- **It was still rising faster at the end** (random cubes 11 → 24 → 29 over the last two hours,
  the small one 18 → 20 → 22), so it may overtake with more time; not shown yet.
- **A search costs three times as long** with it: 1202 s against 396 s for the 100 random cubes at
  width 8192, the same evaluations.
- **The share of top moves that undo the last turn ends at the same level in both** (16 turns
  45–47%, 30 turns 19–20%). A guess, not tested: that is a ceiling of the label, since at 16
  turns and more several last turns are equally plausible for the same cube. The share is not
  what the beam lives on either: at equal positions the big network has the same share and
  solves more.

So after 255 minutes on the Mac the bigger network bought nothing; its trend is the better one,
and beyond that it is undecided. What moved the result today were the beam's width and its move
limit (22 → 89 with the same small network). For a phone, the small network is the better
choice so far: the big one needs three times as long per search for the same cubes.

### MCTS training against scramble training, on the same beams (read on Dec 26)

No new runs: the rows of this section and of §13 side by side, with the cost of a search. 100
cubes per cell, the same cubes for both networks.

**4×4×4**, the pod network (`cube234_final`: MCTS with beam labels, 22.6 hours on the pod) against
scramble networks (`s4_scratch`: 75 minutes on the Mac; `s4_long3`: 255 minutes). Solved of 100,
evaluations per cube, moves of a solution:

| Test | Pod network (MCTS) | Scrambles, 75 min | Scrambles, 255 min |
|---|---|---|---|
| 16 turns, width 256, policy | 26 · 9k · 22.7 | 58 · 7k · 19.7 | – |
| 16 turns, width 256, mix 0.4 | 61 · 136k · 18.8 | 68 · 134k · 19.6 | – |
| 16 turns, width 2048, policy | 57 · 60k · 24.0 | 86 · 43k · 20.7 | – |
| 20 turns, width 256, policy | 5 · 12k · 25.6 | 43 · 10k · 29.7 | – |
| 20 turns, width 256, mix 0.4 | 18 · 235k · 23.3 | 47 · 213k · 29.8 | – |
| 20 turns, width 2048, policy | 17 · 92k · 31.1 | 59 · 72k · 28.7 | 76 · 67k · 30.3 |
| 30 turns, width 2048, policy | 0 | 12 · 137k · 59.2 | 26 · 134k · 59.8 |
| Random, width 2048, policy | 0 | 16 · 198k · 91.8 | 22 · 195k · 87.8 |
| MCTS alone, 200 simulations: score | 9.02 ± 0.30 | 8.45 ± 0.24 | – |

**2×2×2**: the table under "More scramble training" above (10 minutes of scrambles: 100% solved
at width 1 in 13.9 moves, 83.5% shortest at width 8; both MCTS networks: 97–98% in 19 moves,
53–56% shortest).

- **On every beam the scramble network is the stronger one**, most clearly where the beam ranks
  by policy alone; where the ranking leans on the value (mix 0.4 at 16 turns) the two are
  close. Each at its best ranking: the pod network's mix 0.4 at width 256 (61 at 136k
  evaluations, 18 at 235k) against the scramble network's policy at width 2048 (86 at 43k, 59 at
  72k). In MCTS itself the two are level within the noise (0.57 apart, 1.5 standard errors).
- **This does not show that MCTS training cannot learn the 4×4×4.** The pod run was the one
  configuration of §13, with `first_round=1`, `fail_values=1` and 0.4% beam positions, all three
  mistakes of its setup (see "What the run trained on"). What holds without them: a position
  from self-play cost about 40 times as much as a scramble (3.4M an hour on the pod against
  144M on the Mac), and a search labels only the cubes it solves.
- **The 3×3×3 was never trained on scrambles.** Its two networks are both from MCTS
  (`rubiks_best_t2` with stickers: 100 of 100 random cubes from width 117 with the tuned
  settings, 14k evaluations per cube; the joint brick network: from width 512). Whether a
  scramble network needs a wider beam than these on the 3×3×3 is open; it is the one size where
  MCTS training reached a narrow-beam solver, so it is the size that can decide it.
- **One network for all three sizes from scrambles is not shown either:** every scramble
  network so far had one size.

### What of the beam is tuned and what is not (Dec 26)

Beam work is paused here by decision, and so is the bigger network (three times the time per
search and no gain at equal training time).

Measured on the scramble network of the 4×4×4 (`s4_long3`, ranking by policy):

| Setting | What was measured | Result |
|---|---|---|
| Width | 2048 to 16,384 on random cubes, limit 100 | Each doubling adds 14–28 cubes of 100; no bend up to 16,384 |
| Move limit (`budget_max`) | 100 and 200 | 200 more than doubles the solved cubes at width 2048 (22 → 51) |
| Memory window (`memory<n>`) | 1, 2, 5, 8, 16 steps and all | 8 steps: a third to half the memory, about 4 cubes of 100 fewer at wide beams; 1–2 steps: collapse |
| Fingerprint in place of the cube | 64 bits against 96 stickers | Same results; a hash of 8 bytes in place of 96 stickers (with the table an estimated 20–40 bytes a cube) |
| `parent<w>` | 0.03, 0.1, 0.3 at width 2048 | No gain |
| Ranking `mix 0.4` | Width 256 at 16 and 20 turns, on the 75-minute network | Fewer solved than policy at width 2048, for three times the evaluations |
| Ranking by value | One point (16 turns, width 256) | Not a test |

Not measured on a scramble network:

- **`mass` and `margin`.** Both were off in every run above. They were tuned (`tune_beam`) for
  the sticker networks only: the 3×3×3's phone presets (width 117, mix 0.01, mass 0.58, margin
  17.29) and the 2×2×2's (width 155, mix 0.053, mass 0.998, margin 4.77). With ranking by policy
  a `margin` would narrow the beam where one cube stands out and save evaluations; `mass` would
  cut the children per cube and with them the cubes to remember.
- **A sweep of `mix`, `top<k>`, and the value ranking** on long searches.
- **Move limits** other than 100 and 200, and the 30-turn tables with a longer limit (theirs was
  70).
- **A smaller fingerprint.** 32 bits, or a table of fixed size with a few bits per cube (a
  Bloom filter), in place of a growing set of 64-bit hashes. A collision only drops a new cube
  wrongly; it cannot give a wrong solution, since a solution is a list of turns. Estimate, not
  measured: the set costs 20–40 bytes per cube today (8 for the hash, the rest the table's
  slack and its growth), so 32 bits save less than half and a fixed bit table up to ten times.
  With a window of 8 steps the set is small anyway (about 20 MB per search at width 2048).
- **The memory of one search.** Every figure above is the whole process with 10 searches at
  once, of which about 0.4 GB is there before any search. The phone runs one search.
- **Look-ahead per candidate** (a short MCTS in place of the one-step prior); only its one-step
  stand-in `mix` ran.
- **The length of the solutions** (about twice the estimated shortest).
- **The phone's solver** is its own code (`ios/CubeCore/Sources/CubeCore/BeamSearch.swift`): it
  keeps whole cubes in a set, has no window and a limit of 100 moves, and knows no 4×4×4.

## 15. Focus from Dec 26, and tidy-up training

Status: **built and compared once** (one hour per arm on the Mac, Dec 27): scrambles win, tidy-up
beats MCTS on full scrambles with a wide beam under a 40-move limit, nothing clears the bar. See the last subsection.

### Focus

- **An n-cube solver means one network that solves every size up to n.** The working case is
  the 3-cube solver: 2×2×2 and 3×3×3 trained together, each with a share of the data, so that
  the smaller size is not unlearned while the bigger one still improves. The 2×2×2 alone is too
  easy to decide anything, the 4×4×4 too slow.
- **Pending comparison:** the same 2+3 network trained three ways: by MCTS, by scrambles alone
  (the move that undoes the last turn), and by tidy-up training. Measured by the solve score and
  by the share of 100 random 3×3×3 cubes a beam solves at the same widths, and by probes of what
  each network knows. The scramble arm needs `fit_scrambles` to mix sizes.
- Beam tuning and the bigger network are paused (§14).

### The matching points

Two bricks are neighbours when they touch along an edge of the surface grid. A pair of
neighbours has a matching point when the stickers on both sides of their border show the same
colour, on every face where they meet (a corner and an edge meet on two faces, an edge and a
centre on one). The cube's tidiness is its number of matching pairs. It depends only on what
lies next to what, not on where on the cube it lies, and it is defined alike for every size.

| Size | Pairs | Which |
|---|---|---|
| 2×2×2 | 12 | corner–corner |
| 3×3×3 | 48 | 24 corner–edge, 24 edge–centre |
| 4×4×4 | 108 | 36 meeting on two faces, 72 on one |
| 5×5×5 | 192 | 48 and 144 |

All pairs match exactly when every face is of one colour. On the 3×3×3 a corner has 3 edges as
neighbours, an edge 2 corners and 2 centres, a centre 4 edges; edges next to edges and centres
next to centres come from the 4×4×4 on.

### What the raw metric does on its own (probe of Dec 26, no network, no training)

A stand-alone program (the 3×3×3 with its 12 face turns unless said otherwise; its own random
cubes, not those of `bench_rubiks`; every solution replayed).

**Tidiness against distance.** One face turn from solved: 40 of 48. Two corners twisted in
place, which takes a long sequence to repair: 42. Every edge flipped in place (24 quarter turns
from solved): 0. By scramble depth, mean of 5000 cubes:

| Turns | 1 | 2 | 3 | 4 | 6 | 8 | 10 | 12 | 15 | 20 | 30 | random |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Matching pairs of 48 | 40.0 | 32.7 | 27.3 | 23.0 | 17.1 | 13.2 | 10.6 | 8.8 | 7.2 | 5.9 | 5.2 | 5.0 ± 2.2 |

**Climbing by look-ahead.** From a random cube, take the sequence of at most k turns that ends
tidiest, repeat until none gains (200 cubes; 100 for 6 turns, 40 for 7):

| Look-ahead in turns | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|
| Stalls at, of 48 | 13.0 | 16.7 | 21.1 | 26.7 | 30.0 | 34.2 | 36.3 |
| Turns made | 5 | 8 | 13 | 20 | 24 | 29 | 32 |
| Solved | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

**A beam ranked by tidiness alone**, 100 random cubes, at most 100 turns (4×4×4: 200):

| Cube, turns allowed | Width 64 | Width 256 | Width 2048 | Width 16,384 |
|---|---|---|---|---|
| 3×3×3, 12 face turns | 28 (63 turns) | 74 (54) | 100 (35.1) | 100 (27.9) |
| 3×3×3, all 18 turns | – | – | 68 (50.6) | – |
| 2×2×2, all 12 turns | 7 | – | 100 (29.2) | – |
| 4×4×4, all 24 turns, of 50 | – | – | 0; peaks at 82 of 108 | – |

(Width 2048 on the 3×3×3 scores 650,000 cubes per solve; scoring a cube takes no network.) The
4×4×4 scrambled by 16 turns: 8 of 50 at width 2048.

- **The metric is a real guide.** Every further turn of look-ahead ends tidier, which is the
  user's point about sequences of turns; and a beam of width 2048 on it alone solves every
  random 3×3×3 with face turns, 68 of 100 with the 18 turns our 2+3 networks use (the floor
  that counts for them). The 2×2×2 row has 12 turns where ours has 6.
- **It stalls short of solved.** The cubes a beam does not solve peak at 41–42 of 48: the last
  defects, whose repair first untidies most of the cube. A single path never got past 42 here.
- **The 4×4×4 is out of its reach** at this width: about three quarters tidy, none solved.
- **This is the floor for a tidy-up network:** it has to solve with a narrower beam than the
  raw metric needs. Our MCTS sticker network solves 100 of 100 at width 117.

### Can the metric be freed of false peaks? (second probe of Dec 26)

The user's two conditions for a better metric: no false local maxima, and no knowledge about
the cube put in from outside, only what a person sees (chaos or islands of order). Also
settled: the best tidiness along a path is the value, not the sum; and the 3×3×3 is from now on
reported with all 18 turns only (6·n turns for every size, one rule), the face-turn rows above
are not continued.

**Four ways to count visible order** were tried, all independent of the cube's size:
`pairs` (the matching points above), `planes` (the same pairs, squared per cut between two
layers, so that disorder along one cut costs less than the same disorder spread out),
`islands` (bricks joined by matching pairs form blocks; sum of the squared block sizes) and
`stickers` (same-colour neighbour stickers on a face, no bricks at all).

**Against exact distances: the complete 2×2×2** (6 turns, 3,674,160 cubes, farthest 14 turns).
A turn picked at random brings a cube closer in 50.0% of cases.

| Count | Cubes with no better neighbour | Every neighbour worse | Best-scored turn brings closer |
|---|---|---|---|
| pairs | 34.8% | 0.4% | 51.8% |
| planes | 33.1% | 1.0% | 51.7% |
| islands | 34.1% | 0.4% | 51.9% |
| stickers | 8.6% | 1.2% | 49.9% |

Mean pairs score in percent of solved, by distance 0 to 14: 100, 67, 37, 23, 17, 13, 9, 8, 6,
5, 5, 4, 4, 5, 7. The count tells cubes apart within about 5 turns of solved; beyond that it is
flat (and rises again for the farthest cubes), and most cubes are 9 to 12 turns away. From a
cube with no better neighbour a better-scored cube is usually 2 turns away (88%; 4 or more
turns: 1.3%), so these are mostly plateaus, but a better-scored cube is not a closer cube.

**As stepping stones for a search** the count does help. A tidy-up game here: look h turns
ahead for the cube worth most (tidiness, solved = 1, each turn a factor γ), take one turn
towards it, repeat; the game rests where nothing within reach is worth more. Share of all
cubes whose game ends solved (pairs):

| Look-ahead | Cubes within that distance of solved | Tidiness is the value, γ 0.9 | γ 0.95 | Way home first, γ 0.9 |
|---|---|---|---|---|
| 4 | 0.02% | 2.1% | 2.3% | 2.1% |
| 6 | 0.3% | 8.3% | 12.6% | 8.3% |
| 8 | 4.3% | 21.9% | 26.2% | 23.0% |
| 10 | 39.5% | 64.4% | 83.2% | 82.1% |
| 12 | 97.5% | 85.6% | 99.9% | 100% |
| 14 (everything) | 100% | 85.6% | 99.9% | 100% |

- With a short look-ahead the stepping stones multiply the reach (8.3% against 0.3% at 6 turns).
- With tidiness as the value, games rest at tidy unsolved cubes even when the whole puzzle is
  in view: 14.4% of all cubes at γ 0.9 (planes 1.0%, islands 31.4%, stickers 49.6%).
- **Way home first** = a way to solved within the look-ahead always beats a tidy unsolved
  cube; tidiness decides only where no way home is in view. (Computed as: an unsolved cube is
  worth its tidiness times γ^14.) Then no game rests unsolved once the look-ahead covers the
  puzzle, and the short look-aheads keep their gain.
- Not a measurement of usefulness: with the count as a bonus on top of the distance reward (a
  difference of potentials, zero at solved; Ng, Harada and Russell 1999) 0 of 3,674,159 cubes
  have a best turn that does not bring closer, for all four counts. That holds by construction
  for any bonus of this form: once the way home is known, tidiness cannot mislead.
- All of this is exact look-ahead on the 2×2×2, without a network. That the stepping stones
  help a trained network, and on the 3×3×3, is not measured.

**The last defects on the 3×3×3** (18 turns; a middle turn moves the centres, so solved means
uniform faces in any of the 24 orientations, which is the same distance as in the repo's
`SliceCube3` with its fixed centres; distances exact, by a search from both ends that covers
every way of up to 13 turns):

| Cube | Turns to solved | Pairs of 48 | Every turn makes it worse | Nearest better-scored cube |
|---|---|---|---|---|
| one face turn | 1 | 40 | no | 1 turn |
| one middle turn | 1 | 32 | no | 1 turn |
| two face turns | 2 | 32 | no | 1 turn |
| three face turns | 3 | 24 | no | 1 turn |
| 3 edges cycled | 6 | 38 | yes | 4 turns |
| 3 corners cycled | 8 | 39 | yes | 7 turns |
| 2 edges flipped | 12 | 40 | yes | more than 7 |
| 2 neighbouring corners twisted | 14 | 42 | yes | more than 7 |
| 2 corners across a face twisted | 14 | 42 | yes | more than 7 |

The last five are peaks under all four counts. The twisted corners: no way of up to 13 turns
exists, one of 14 was found. (One corner twisted alone cannot occur; the 42 of the first probe
was two. These cubes are built by turns, so they are certainly reachable.)
With "tidiest cube reachable" as the value, the twisted corners are worth 42/48 = 0.875 and so
outrank every cube 2 or more turns from solved at γ 0.9 (0.81), 3 or more at γ 0.95 (0.857).

**Where the beams stall.** Beam ranked by the raw count, 100 random 3×3×3 cubes, 18 turns,
limit 100:

| Width | pairs | planes | stickers | islands |
|---|---|---|---|---|
| 64 | 3 | – | – | – |
| 117 | 10 | – | – | – |
| 256 | 23 | 11 | 11 | 0 |
| 2048 | 68 | 52 | 58 | – |

The user's pair count is the best of the four. The bar at width 117, on other cubes: the joint
brick network (18 turns) 79, the sticker network (12 face turns) 100. For the 32 cubes the
pairs beam did not solve at width 2048, its tidiest cube was examined: 13 are at 42 of 48 and
differ from a solved cube in two corners (the twisted pair), 19 are at 41 of 48 and differ in
two corners and two edges, all bricks still hanging together. All 32 are peaks under pairs,
planes and stickers, have no better-scored cube within 6 turns, and are more than 12 turns
from solved in any orientation.

**Reading.**

- Far from solved the count says almost nothing about the next turn (51.8% against 50.0%), and
  it is flat beyond about 5 turns. It is a guide for a search, not a compass.
- False peaks: shown for four counts, argued for the rest. The twisted corners look almost
  solved, so a count of visible order rates them high; that they are 14 turns away is not
  visible, it follows from what the turns can and cannot do. A score in which every unsolved
  cube has a better neighbour amounts to knowing a way home from every cube, which is what the
  network's value has to learn and what no formula on the stickers gives.
- So the change is in the metric's role, not in its formula: a known way home counts first,
  tidiness only where none is known.
- That a tidy cube is a dead end is only known from positions with a way home. Games from
  fully scrambled cubes that never solve fall back on tidiness and rest at the defects; the
  14 turns of the twisted corners must come from games that end solved, which means a share
  of starts near solved or solutions found by a wide search.
- Correction: the value proposed after the first probe ("tidiest cube reachable", solved = 1)
  has exactly this flaw, 0.875 for the twisted corners against 0.81 for a cube two turns from
  solved.

### Open before building

- **What a search backs up.** Settled with the user: the best tidiness along a path, not a
  sum. Proposed after the second probe, as two bands on one output: a cube with a known way
  home is worth `γ^turns` (0 to 1, today's target); a cube without one is worth the tidiest
  cube reachable minus 1 (−1 to 0). Any way home then beats any tidy dead end, at every size
  and without a number about the cube (the γ^14 above is only how the probe computed it).
  Units: tidiness as 0 to 1 instead of 0 to 48 only so that the per-turn factor and the sizes
  (48, 108, 192 pairs) share one scale.
- **The measure of progress** is the tidiness the training games reach, against the look-ahead
  table above (13 for one turn, 21 for three, 36 for seven) and the wall at 42, and where the
  games rest.
- **Where games start.** From random cubes only, the cubes tidier than the games reach are
  never labelled: the mirror of the pod run, which never labelled the far cubes. After the
  second probe: a share of starts near solved is needed so that the defects get their
  distance. Open: how large.
- **Cost.** Tidy-up positions come from searches, like MCTS positions. On the 4×4×4 a self-play
  position on the pod cost about 40 times a scramble position on the Mac (§14); for a 2+3 run on
  the Mac the ratio is not measured.
- **The MCTS arm** has two candidates: `cube234_final` (22.6 pod-hours, with a 4×4×4 share) and
  `cube23` (a Mac run of 2+3).
- **The probe** is `experiments/tidy_probe.rs` (stand-alone, its modes in its header).

### What was built (night of Dec 26)

`train_rubiks tidy=<share>` (default 0, off; `tidy=0.5` in the comparison below; on the 3×3×3
with all 18 turns, and on the other sizes).

| Part | What it does | Where |
|---|---|---|
| Pair count | The pairs of neighbouring bricks, from the cube's geometry: 12, 48, 108, 192 for sizes 2 to 5. Tidiness = share of pairs that fit, 1 only when solved | `CubeTables::tidiness` in `src/games/ncube.rs` |
| Tidy-up game | Starts 100 turns from solved; a budget drawn from half to all of the last round's moves (equal budgets made all games end together); ends solved (1) or at its budget (tidiness − 1) | `StickerCube::tidy_game`, `RoundGame::tidy_up` |
| Standing | What a cube is worth whatever follows: its own tidiness − 1. A network value in the search never falls below it, and a value target is at least the best standing from that cube on | `GameRules::standing`, `NnEvaluator`, `finish_episode` in `src/alphazero.rs` |
| Two bands | Above 0: `γ^moves` to solved. Below 0: a value `v` stands for the worth `v + 1`, which shrinks by γ per move. Any way home beats any tidy dead end | `Distance::Bands` in `src/mcts.rs` |
| Starts near solved | The existing round games keep the share `1 − tidy` of the games | `Settings::games` |
| Rest cubes | The tidiest cube of each tidy-up game that did not solve goes to the beam phase, tidiest first, one at a time, for the share `tidy` of the beam's time | `TidyStats`, `beam_phase` |
| Beam ranking | The lower band continues below the least value of the upper band | `BeamSearch::value_score` |
| Measuring | `bench_rubiks tidy=1` scores with two bands (no effect on a beam ranked by value alone, which orders by the raw value); `bench_rubiks values=<moves>,…` prints the network's value of given cubes; `fit_scrambles mix=2:0.1` trains scrambles on several sizes | `examples/` |

Deviations from the proposal, on purpose: inside the search tree the mean of the values is
backed up as before (not the best), and the search's first-play value is −1 (0 would call
every unvisited turn better than every cube without a way home).

**What went wrong on the way** (each a 4 to 10 minute run on the Mac, 3×3×3 with 10% 2×2×2):

| Check | Change | Round-game score | Tidy-up reaches (of 48) | Network afterwards |
|---|---|---|---|---|
| 2 | first build, `tidy=0.5`, 10 min | 2.3–2.7, stuck | 15.5, flat | constant: policy uniform, every cube in the lower band |
| 3 | `tidy` off, 3 min (does the old path still learn?) | 5.2 | – | undoes 39% of last turns at depth 4 |
| 4 | learning rate a fifth | 2.4 | 15.6 | constant |
| 5 | start value −0.9; failed rounds without value labels; rest cubes get the share `tidy` of the beam time | 3.2 | 14.7 | 20% at depth 4; the rest cubes ran side by side past their time, 0 beam positions |
| 6 | rest cubes one at a time | 4.1 after 6 min | 18.9, rising | 32% at depth 4, value 11.7 moves |
| 7 | as 6 without the start value | 2.8 | 15.5 | constant |

The cause of the dead network is the start: a new network values every cube at 0, almost all
tidy-up targets lie near −0.9, and the first steps push all weights one way until nothing
depends on the input. Starting the value head's bias at −0.9 (`AlphaZeroTrainer::set_value_bias`)
was needed in these short checks (check 6 against 7) but is not sufficient: one of the two
one-hour starts below had it and kept a uniform policy for 45 minutes. The other two changes of check 5 are kept for their own
reasons: a failed round's cube is a few turns from solved and does not belong in the lower
band; and rest cubes that the beam cannot solve run their whole budget.

**Seen in these short checks: no 3×3×3 rest cube was solved by the beam** (width 512, 0 of 3 to
10 per iteration), while on the 2×2×2 nearly all are (24 of 24). This holds for the first
minutes only: in the one-hour runs below the beam solved more than half of the rest cubes.

### The comparison: MCTS, scrambles, tidy-up (night of Dec 26 to 27)

One run per arm, each 60 minutes of training on the Mac from a new network: the brick network
(3.3M parameters), the 3×3×3 with all 18 turns, 10% 2×2×2, γ 0.9. A one-hour snapshot, not
trained-out networks; the MCTS arm's score was still rising at the end.

| Arm | Command | Positions trained on |
|---|---|---|
| MCTS | `train_rubiks cube=3 slices=1 net=bricks mix=2:0.1 minutes=60 eval_every=0` | 2.39M from round games, 27k from the beam |
| Scrambles | `fit_scrambles cube=3 slices=1 net=bricks mix=2:0.1 free_scrambles=0 depth=30 discount=0.9 minutes=60` | 168.5M |
| Tidy-up | the MCTS command with `tidy=0.5` | 0.87M round games, 0.90M tidy-up games, 33k beam |

Files: `checkpoints/cmp_mcts`, `cmp_scramble`, `cmp_tidy2` (the tidy-up arm), `cmp_tidy` (its
first start, see below); bench records `cmp_*_ladder`, `_d12`, `_full`, `_c2`, `_full_flip`.

**Two mistakes on the way.** (1) The scramble arm first ran with `fit_scrambles`' old scrambles
of the 12 face turns, while the other arms and `bench_rubiks` scramble with all 18. It was
stopped after 2 minutes; `free_scrambles=0` was added and the arm run again. (2) The first
tidy-up start (`cmp_tidy`) kept an exactly uniform policy for 45 of its 60 minutes (KL of the
beam positions 2.890 = ln 18 until iteration 60) and ended with a round score of 3.1. The same
settings learned from the second iteration on in check 6 and in the second start. So one of
two one-hour starts was dead for most of its time; the cause is not proven (at iteration 2
the value loss of the round games was 1.66 in the dead start against 0.60 in check 6). The
second start was watched with a rule (give it up if the beam positions' KL is above 2.85 after
3 iterations); it passed at 2.841 and was back at 2.890 one iteration later, so that rule does
not tell the starts apart. `cmp_tidy` is kept in the tables as a second, weaker tidy-up network.

**During training.**

| | MCTS | Tidy-up (`cmp_tidy2`) | Tidy-up, first start |
|---|---|---|---|
| Round-game score after 10 / 30 / 60 min | 8.0 / 9.1 / 9.69 | 3.9 / 6.5 / 7.31 | 2.3 / 1.9 / 3.1 |
| Best round | 14 | 12 | 7 |
| Tidy-up games: tidiest cube, of 48 | – | 14.9 → 19.9 | 14.9 → 17.3 |
| Tidy-up games solved (3×3×3) | – | 0 of 19,404 | 0 of 20,559 |
| Rest cubes solved by the beam (width 512) | – | 202 of 350 | 256 of 357 |
| 2×2×2 tidy-up games solved | – | 1514 of 2184 | 800 of 2314 |

A tidy-up game of 200 simulations per move reaches what an exact look-ahead of 2 to 3 turns
reaches on the raw count (16.7 and 21.1 in the table above, which is for the 12 face turns;
the games here have 18), far below the wall at 41–42. The
last defects were never visited by a tidy-up game; ways home from tidy cubes can only have
come from the rest cubes the beam solved.

**Search on the same cubes** (beam ranked by value, the default, no other beam option; the
first row is the solve score by MCTS with 200 simulations, measured afterwards on the ladder's
cubes, without the noise of training games):

| Measure | Width | MCTS | Scrambles | Tidy-up | Tidy-up, first start |
|---|---|---|---|---|---|
| Ladder by MCTS, 200 simulations, score | – | 10.18 | **10.81** | 7.38 | 3.08 |
| Ladder: 10 cubes at each depth 1–20, score | 1 | 5.26 | **7.85** | 4.82 | 3.42 |
| | 16 | 9.64 | **11.60** | 8.68 | 7.14 |
| | 117 | 11.13 | **15.16** | 10.83 | 10.01 |
| | 1024 | 15.27 | **19.80** | 17.96 | 17.90 |
| 100 cubes of 12 turns, solved | 16 | 25 | **77** | 29 | 20 |
| | 117 | 64 | **97** | 67 | 50 |
| | 1024 | 96 | **100** | 97 | 96 |
| 100 full scrambles, at most 40 moves, solved | 117 | 2 | **34** | 6 | 3 |
| | 1024 | 37 | **90** | 64 | 61 |
| … mean moves of the solutions | 1024 | 33.8 | 23.8 | 31.6 | 32.9 |
| 2×2×2, 100 full scrambles, solved | 1 | 63 | **99** | 68 | 35 |
| | 16 | 100 | 100 | 100 | 100 |

(Ladder scores ± 0.2 to 0.8. The 40-move limit binds for the MCTS and tidy-up networks, whose
solutions average 32 to 35 moves, so their counts depend on it. These numbers are not
comparable with the 79 and 100 at width 117 quoted above: other cubes, other limits, many
hours of training.)

**Controls for the full-scramble row.** `bench_rubiks tidy=` changes nothing for a beam ranked
by value alone (it orders by the raw value; the bands only enter with a margin or a mix): the
MCTS network with `tidy=1` again solves 2 and 37, the tidy-up network with `tidy=0` again 6 and
64, the scramble network 34 and 90. The raw pair count without a network under the same limit
(`tidy_probe beam`, 18 turns, its own 100 cubes): 3 of 100 at width 117 and 18 at width 1024
with at most 40 moves; 10 and 50 with at most 100 moves.

**What each network knows.** By scramble depth, share of cubes whose top-rated turn undoes the
last turn, and the value read as moves to solved. (This is the scramble arm's own training
target on its own kind of cubes, so it favours that arm. For the tidy-up networks a value at
or below 0 is the lower band, "no way home known", not a distance.)

| Depth | 4 | 8 | 12 | 16 | 20 | 30 |
|---|---|---|---|---|---|---|
| MCTS: undoes | 78% | 34% | 15% | 10% | 7% | 6% |
| MCTS: value in moves | 3.7 | 13.9 | 25.0 | 31.1 | 37.2 | 42.2 |
| Scrambles: undoes | 78% | 60% | 36% | 20% | 13% | 6% |
| Scrambles: value in moves | 4.3 | 8.8 | 13.8 | 16.9 | 18.8 | 21.2 |
| Tidy-up: undoes | 73% | 28% | 14% | 9% | 7% | 6% |
| Tidy-up: value | 3.7 moves | lower band | lower band | lower band | lower band | lower band |
| Tidy-up, first start: undoes | 16% | 11% | 6% | 8% | 5% | 5% |

Values of single cubes (true value `0.9^moves`; one cube each, so an illustration only):

| Cube | Moves to solved | True | MCTS | Scrambles | Tidy-up | Tidy-up, first start |
|---|---|---|---|---|---|---|
| `R` | 1 | 0.90 | 0.90 | 0.88 | 0.90 | 0.88 |
| `R U` | 2 | 0.81 | 0.78 | 0.79 | 0.85 | 0.77 |
| `R U R' U'` | 4 | 0.66 | 0.70 | 0.65 | 0.65 | 0.16 |
| six turns | at most 6 | at least 0.53 | 0.36 | 0.51 | −0.06 | −0.51 |
| two corners twisted (tidiness 42 of 48) | 14 | 0.23 | 0.01 | **0.53** | 0.07 | 0.17 |
| a scramble of 14 turns | at most 14 | at least 0.23 | 0.00 | 0.10 | −0.78 | −0.87 |

**Reading.**

- **Scrambles win every measure at equal time on the Mac**, by a wide margin, and give the
  shortest solutions. The arm trains on 70 times as many positions per hour as MCTS, and its
  positions reach to depth 30.
- **Nothing here clears the bar** of the sticker network at width 117. Best after one hour: 34
  of 100 full scrambles at width 117, 90 at width 1024.
- **Tidy-up against MCTS:** level near solved (12 turns: 67 against 64 at width 117; ladder
  10.8 against 11.1) although half of its games went elsewhere and its round score is lower
  (7.3 against 9.7); clearly better on full scrambles with a wide beam (64 against 37), nothing
  to speak of with a narrow one (6 against 2). The gain is in the value of far cubes: the first
  start has almost no policy (16% at depth 4) and still solves 61. The tidy-up games label
  fully scrambled cubes, which round games never see; that is the likely cause, not a shown
  one (the arm also drops the value labels of failed rounds and adds the solved rest cubes).
  The learnt value is worth more than the raw count (64 against 18 at width 1024 under the same
  limit). The 40-move limit binds for both sides, so the gap can be reach or solution length;
  the tidy-up side has two runs that agree (61 and 64), the MCTS side one.
- **It is not shown that the tidy-up games taught ways home.** None of about 20,000 games per
  arm solved, and they rest at 17–20 of 48. What is shown: a value learnt from them guides a
  wide beam from far away better than an MCTS network's does.
- **The false peak.** The scramble network rates the twisted corners at 0.53, as a cube of six
  turns, above its own six-turn cube (0.51): a cube that looks almost solved looks like a short
  scramble to it. The MCTS network and `cmp_tidy2` rate them far away (0.01 and 0.07). In
  `cmp_tidy2` the peak of the 6-minute check (0.48 for the twisted corners against 0.10 for a
  4-turn cube) is gone; the first start still has it (0.17 against 0.16). The MCTS network has
  none either, and it is one cube.
- **Open weaknesses of the tidy-up build:** the start (one of two dead for 45 minutes); the
  six-turn cube in the lower band (−0.06), i.e. the bands are not yet clean a few turns from
  solved; mean backup in the tree instead of the best along the path; tidy-up positions are
  half of the arm's positions and carry almost uniform policy targets (KL about 0.14).
- **MCTS solve score.** With 200 simulations the scramble network (which never saw a search)
  scores 10.81 against 10.18 for the MCTS network: level within the error, on 200 cubes.

## 16. The scramble run: one network for the 2×2×2, 3×3×3 and 4×4×4 (from Dec 27)

The comparison of section 15 left one method standing: training on scrambles alone. This
section is its long run: one brick network for all three sizes, about 24 hours on a rented GPU,
then a beam search tuned for that network, then the comparison with the sticker networks and
with what others publish.

### What the trainer does now

`fit_scrambles` (`examples/fit_scrambles.rs`, removed on Dec 27 when its training moved into
`train_rubiks`, see "Into the main trainer" below) was a tool for short experiments. For a long
run it got:

- **Several sizes in one run.** `mix=2:0.05,3:0.3` gives the 2×2×2 and the 3×3×3 their shares of
  the training steps; the size named by `cube=` has the rest. Every size has its own scramble
  depth and value scale (below), its own held-out cubes and its own line in every report.
- **Positions by walks.** Each of the batch's cubes walks one turn per step away from solved and
  starts again after `depth` turns, so a position costs one turn instead of a whole scramble.
  Depths stay evenly spread. Checked against fresh scrambles below.
- **A run that can stop and go on.** Weights and a record per report
  (`<save>.scrambles.jsonl`, written whole, since a bucket cannot append) are saved at every
  report; a start with the same `save` goes on from them with its steps and training minutes.
  Snapshots `<save>_mNNNN.safetensors` every `snapshot` minutes.
- **A control file** `<save>.control`, read at the start and at every report: `mix=` changes the
  shares, `lr=` holds the learning rate, `stop=1` ends the run after that report. It holds all
  overrides at once.
- **A learning rate that falls** from `lr` to `lr_end` by the same factor every minute over the
  run's `minutes`.

[docker/cube-scramble](../../docker/cube-scramble) starts the run with the settings below, and
runs [docker/cube-scramble-bench](../../docker/cube-scramble-bench) beside it: every snapshot
solves the same cubes of every size with a beam search, into `<save>.bench.log`. The losses and
the "undoes the last turn" figures of a report do not show what the network is worth to a
search; the benchmark does.

### Settings

| Setting | Value | Why |
|---|---|---|
| Network | brick network, 3.3M weights (as before) | the bigger one cost 3.4× per position and was level at equal Mac time (section 14); the speed test on the rented GPU may reopen this |
| Shares of the steps | 2×2×2: 5%, 3×3×3: 30%, 4×4×4: 65% | the 2×2×2 learns in minutes, the 4×4×4 is the open problem; changeable in the control file |
| Scramble depth | 14 / 30 / 50 turns at most | beyond the longest shortest solutions (14, 26, unknown but under 50 for most cubes) |
| Value scale γ | 0.9 / 0.9 / 0.955 | as in sections 13 and 14 |
| Turns | all 6·n of each size (6, 18, 24) | the rule of section 7; see the check below for the 4×4×4 |
| Learning rate | 0.001 falling to 0.0001 over the 24 hours, 1000 steps of warm-up | the short runs used 0.001; EfficientCube and CayleyPy keep 0.001 with far larger batches |
| Batch | 2048 | the speed test on the L4 below (512 on the Mac) |
| Reports, snapshots | every 20,000 steps; every 60 minutes | a report is where the control file is read |

### Checks on the Mac before the run (Dec 27)

**The three sizes in one run.** Four minutes from scratch with the run's settings: every size
learns from the first report on (after 3.8M positions the network undoes the last turn of a
4-turn scramble in 65%, 91% and 67% of the 4×4×4, 2×2×2 and 3×3×3 cubes). Stopped by `stop=1`
and started again it went on at its step with its learning rate; a control file with `lr=` and
`mix=` took effect at the next report and, left in place, at the next start.
`docker/cube-scramble` ran end to end with its benchmark: options after the name override its
settings, an old `stop` is taken out, and a signal ends the trainer and the benchmark.

**Walks against fresh scrambles** (3×3×3 with 10% 2×2×2, batch 512, the settings of section
15's scramble arm; the network undoes the last turn at depths 4 / 8 / 12, in % of 512 cubes):

| | Positions per second | After 3 min | After 6 min |
|---|---|---|---|
| Fresh scrambles (night before) | 46,000 | 74 / 41 / 22 | 76 / 47 / 27 |
| Walks | 46,000 | 77 / 39 / 23 | 77 / 48 / 27 |
| Walks, batch 4096 | 65,000 | 75 / 36 / 19 | 77 / 44 / 26 |

Walks train as fresh scrambles do, and no faster on the Mac: the turns were never what took
the time. They stay because they spread the depths exactly. A batch of 4096 trains 1.4 times
the positions and is level at best at equal time, so the batch stays 512 unless the rented GPU
gains far more from a bigger one.

**All 24 turns or the 18 free ones for the 4×4×4's scrambles.** Two networks, 15 minutes each
on the 4×4×4 alone, on test cubes of both kinds (solved of 100, ranking by policy at width
2048 · mix 0.4 at width 256):

| Trained on scrambles of | 16 free turns | 20 free turns | 16 of all 24 | 20 of all 24 |
|---|---|---|---|---|
| the 18 free turns | 50 · 35 | 25 · 17 | 9 · 6 | 2 · 0 |
| all 24 turns | 38 · 21 | 14 · 10 | 37 · 26 | 2 · 3 |

(The first row repeats section 14's 15-minute column, 50 · 38 and 24 · 17.) Each network is
ahead on its own kind of cubes, so neither column decides. A scramble of 16 of all 24 turns
is the harder one: a turn of the fourth layer of an axis is the other three turned back, so it
is worth up to three free turns. The network of all 24 turns loses little away from home (38
against its 37), the other one nearly everything (9 against 50). One seed, 100 cubes, about
±5 per figure. **The run scrambles with all 24 turns**, the rule of section 7. Which of the two
solves more random cubes after long training is not measured.

### Where it runs, and the speed test (Dec 27)

On Vertex AI, on one L4 ([vertex-ai.md](../vertex-ai.md), "The scramble run"): the job runner
on a folder of its own, the run's files in the bucket, the control file as the only way in.
The machine came 13 minutes after the job was created (image `1a803c2`). Its first entries
were the run in small (3 minutes with its benchmark, to see CUDA, the three sizes and the
benchmark's log) and 3-minute speed tests, each from scratch with the run's settings:

| Batch | Positions per second | 4×4×4 undoes the last turn at depth 4 / 8 / 12 / 16 | 3×3×3 at 4 / 8 / 12 |
|---|---|---|---|
| 512 | 44,000 (the Mac: 42,000) | 66 / 48 / 29 / 18% | 72 / 33 / 15% |
| **2048** | **146,000** | **76 / 59 / 37 / 24%** | **76 / 43 / 26%** |
| 8192 | 170,000 | 70 / 54 / 35 / 19% | 72 / 32 / 20% |

- **The run uses batch 2048:** 3.3 times the positions of batch 512 and the best network after
  the same 3 minutes. At 512 the L4 is no faster than the Mac, so there the GPU is not what
  takes the time; 8192 adds little speed and learns less per position.
- 146,000 a second are 12.6 billion positions in 24 hours, of which 8.2 billion for the
  4×4×4. CayleyPy trains its 4×4×4 network on 8 billion.
- The bigger network (6 blocks of 1024, 64 filters) trained 58,000 positions a second at batch
  2048, 0.4 times the small one. Its policy fell to guessing (policy loss 3.178 = ln 24, 2.890
  = ln 18, 1.792 = ln 6) and stayed there for the 3 minutes: this start had the full learning
  rate 0.001 from the first step, without warm-up. That says nothing about the network (on
  the Mac it learned the 4×4×4 alone at batch 512), only that its speed is the one figure this
  test gives. **The same three losses are the sign to watch for in the long run.**
- At batch 8192 a step takes 48 ms for 8192 positions, and making the positions (one thread:
  a turn and the encoding per cube) is likely most of it, with seven of the machine's eight
  cores idle. Not measured. If so, making positions on several threads is the lever for more
  than 170,000 a second, for a later run.
- The benchmark of one snapshot takes about 2.5 minutes on the L4 (320,000 evaluations a
  second), 4% of an hour.

**The run `scramble234` started on Dec 27 at 13:09 CET** (12:09 UTC), from scratch, with the
settings above and batch 2048. Its 24 training hours end on Dec 28 at about 13:30 CET; the
job's own limit is Dec 28, 18:49 CET.

**After its first hour** (492 million positions; snapshot `scramble234_m0060`, cubes solved by
beam search on the L4):

| Size | Cubes | Search | Solved |
|---|---|---|---|
| 2×2×2 | 100 full scrambles | width 1 · width 16 | 97 · 100 |
| 3×3×3 | 100 full scrambles, at most 40 moves | width 117 by mix 0.4 · width 117 by policy · width 1024 by policy | 30 · 65 · 100 |
| 4×4×4 | 100 cubes of 20 turns | width 2048 by policy | 41 |
| 4×4×4 | 40 full scrambles, at most 200 moves | width 4096 by policy | 4 |

The same network in `train_rubiks`' own measures (on the Mac): the MCTS evaluation of the
4×4×4 reaches 11.38 ± 0.40 (the 24-hour MCTS run `cube234` ended at 11.3), and the benchmark at
widths 8 and 16 solves 143 of 600 3×3×3 cubes (the sticker network: 296), all 600 2×2×2 cubes
and no 4×4×4 cube.

### Into the main trainer (Dec 27)

The run above showed 63% GPU and 20% CPU use on its machine: `fit_scrambles` made a batch of
positions on one thread and then trained on it, so each side waited for the other. That was
never decided, it was a short experiment's loop grown into a trainer, measured for speed on the
Mac only, where the GPU is what takes the time. It also stood beside the framework: its own
records, control file, snapshots and benchmark script. **Scramble training is now a data
source of `train_rubiks`**, and `fit_scrambles` is gone.

| Part | Where | What it is |
|---|---|---|
| Scramble walks | `ScrambleWalks` in [src/games/ncube.rs](../../src/games/ncube.rs) | the walks of the long run: a batch of cubes, one turn per batch, labelled with the move that undoes the last turn and the value of the depth; tested against the cube's turns |
| Batch feed | `BatchFeed` in [src/training.rs](../../src/training.rs) | threads that make batches into a lock-free queue per cube size while the trainer trains on the ones before; a batch trained on goes back to be filled again |
| The steps | `scramble=<steps>` in [examples/train_rubiks.rs](../../examples/train_rubiks.rs) | that many SGD steps per iteration on fresh scrambles, split among the run's sizes by `mix`, in random order with the steps on the replay buffers; `scramble_depth` per size |
| Learning rate | `lr_end`, `warmup` | the fall over the run's minutes and the rise after every start, which the trial trainer had and `train_rubiks` did not |

Everything else is `train_rubiks`' own: the control file, the records
(`<save>.iterations.jsonl`, with a `scramble` entry per size), stop and resume, `init=`, the
value scale per size, epochs with a snapshot, the MCTS evaluation and the benchmark of every
size. `games=0 beam_ratio=0` leaves the scrambles as the only source; with games a run has
both.

**What goes around a proven part, on purpose:**

- **The replay buffer.** A scramble position is new, costs one turn and is trained on once. A
  buffer would only copy it.
- **The inference queue.** The batch feed is a second queue beside it, not a use of it: the
  inference service answers network calls of searches, and making a scramble position needs
  none. Same construction: a lock-free queue, threads that keep it full, a sleeping thread
  woken by the other side.
- **One GPU trains.** As everywhere in the framework so far; more GPUs serve the searches only.

**What stays outside:** [docker/cube-scramble-bench](../../docker/cube-scramble-bench), the
wide beams per epoch snapshot. It is `bench_rubiks` in a loop, and its rows continue the table
above. The trainer's own benchmark uses widths 8 and 16 for every size, which says something
about the 3×3×3 (the 296 of the sticker network) and nothing about the 4×4×4. Widths per size in
the trainer's benchmark would replace the script; not built.

**Checks on the Mac** (the run's settings, batch 2048):

| Check | Result |
|---|---|
| Equal time, 5 minutes from scratch, trial trainer against `train_rubiks` | 16.4M positions each; policy loss 4×4×4 2.629 · 2.629, 3×3×3 2.358 · 2.348; solved of 100: 2×2×2 width 1: 43 · 46, 3×3×3 at 8 and 12 turns (width 64 by policy): 94, 36 · 95, 35, 4×4×4: 87, 32 · 87, 34 |
| Start from the run's network (`init=scramble234_m0060.safetensors`) | first iteration's policy losses 2.374 / 2.096 / 0.996 for the 4×4×4 / 3×3×3 / 2×2×2; the run's own record says 2.384 / 2.100 / 0.996 |
| Control file, stop, start again | `lr=` and `mix=` applied at the next iteration (shares 50 / 10 / 40%), `stop=1` ended the run, the next start went on at iteration 18 with its training time and the control file's settings |
| An epoch without games | snapshot, evaluation 116 s, benchmark 141 s (93 s of them the 4×4×4 at widths 8 and 16) |
| Games and scrambles in one run (2×2×2) | both sources train: 121 steps for the games' positions and 100 on scrambles per iteration |
| `docker/cube-scramble` end to end, from the run's network | an old `stop` taken out, the epoch's snapshot, evaluation (reach 11.66 ± 0.36) and benchmark, the wide-beam block for the snapshot in `<name>.bench.log`; a signal ends the trainer and the benchmark |

On the Mac the feed changes no speed (54,000 positions a second either way): there the GPU is
what takes the time. Whether it fills the L4 is measured on the L4, before the long run goes on
there: 146,000 a second is the figure to beat.

**The switch on Vertex** (image `a5a29d3`). Learning per position is the same, so the new
trainer is better exactly if it trains more positions a second on the L4. The way that never
pauses the run:

1. A second job on the new image with a runner folder of its own
   (`gs://rosi-487402-mcts/runner-cube234s`), while `scramble234` trains on. The old folder
   holds the entry `scramble234: cube-scramble batch=2048`, which the new start script would
   read as a new run from scratch, so the new image must never read it.
2. There: the run in small, then 3-minute speed entries from the newest snapshot of
   `scramble234`, at batch 2048 with 4 and with 7 threads.
3. Clearly faster: `stop=1` for `scramble234`; when it has ended, read its training minutes T
   and learning rate from its last record and add
   `cube-scramble cube234s init=scramble234.safetensors lr=<that rate> minutes=<1440 − T>`,
   which goes on along the same fall of the learning rate. Its epochs count from 1 again.
4. Not faster: cancel the new job. The old run never paused.

The thread count is free to choose, it changes no learning. A bigger batch is a second change
(batch 8192 learned less per position in the speed test above) and three minutes from a
trained network cannot judge it. An epoch's own evaluation and benchmark stop the training for
about 4 minutes on the Mac, 93 seconds of them a 4×4×4 benchmark at widths 8 and 16 that
solves nothing.

**The speed test on the L4 (Dec 27, 19:19 CET).** The second job needed a second L4: the quota
for custom training was 1 and the running job held it, so the first second job waited 107
minutes without a machine. The quota was raised to 2 (granted in three minutes); after that
two tries found no free L4, one got a machine and failed to pull the image, and the fourth
ran. Both trainers at batch 2048, the new one from the network of `scramble234` at 147 minutes:

| Trainer | Positions per second | GPU use |
|---|---|---|
| `scramble234` (the trial tool, one thread makes the positions) | 139,000 to 141,000 (median of its 5-minute records 139,000) | 63% (read from Google's chart) |
| `train_rubiks`, 4 threads | 161,000 | 70% |
| `train_rubiks`, 7 threads | 155,000 | 72% |

- **About 15% faster, not the 1.3 to 1.6 times estimated.** Making the positions was only a
  small part of the GPU's idle time: with 4 or 7 threads the machine's load is 1.5 to 2.0, so
  the makers mostly wait, and the GPU still idles for 30%. What limits the speed is the one
  thread that does the SGD steps. Not investigated yet.
- **First policy losses** 2.348 / 2.069 / 0.965 (4×4×4 / 3×3×3 / 2×2×2), the old run's 2.350 /
  2.069 / 0.966: the network was taken over as it was.
- **An epoch's pause on the L4:** evaluation 97 s, benchmark 90 s (64 s of it the 4×4×4 at
  widths 8 and 16, 0 of 600 solved), together 5% of an hour. With it the gain over the old
  run is about 8 to 10%.
- **The network at 147 minutes by the trainer's own measures:** MCTS reach on the 4×4×4
  12.40 ± 0.34 (the trainer with games stood at about 11.3); 3×3×3 at widths 8 + 16: 194 of
  600 (the sticker network 296); 2×2×2 600 of 600.
- **Recommendation: no switch.** The gain is not clear enough to move a run that works.

### The joint network against the 4×4×4-only network (Dec 28, 01:00)

The snapshot after 11 hours (`scramble234_m0660`, about 3.5 billion 4×4×4 positions) on the 100
random cubes of section 14 (`bench_rubiks cube=4 slices=1 seed=2 scramble=100 cubes=100`, free
turns, at most 100 moves, ranking by policy, on the Mac), beside `s4_long3` (4×4×4 only, 605M
positions). Control: `s4_long3` at width 4096 returned its Dec 25 numbers exactly (36 solved,
38,156,684 evaluations, 3140 moves), so the rows stand side by side.

| Width | `s4_long3` solved of 100 | Joint network solved of 100 | Joint: evaluations per cube | Joint: moves of a solution |
|---|---|---|---|---|
| 4096 | 36 | 6 | 398k | 84.0 |
| 8192 | 64 | 9 | 791k | 84.0 |
| 16,384 | 85 | 17 | 1.56M | 86.2 |

The joint network is far weaker on these cubes, with about six times the 4×4×4 positions. What
differs between the two, none of it separated yet:

- **The scrambles.** `s4_long3` was trained on scrambles of the 18 free turns, and the test
  cubes are scrambled with those same turns: its home. The joint network trains on all 24
  turns (the rule of section 7). In the 15-minute test above each network was ahead on its own
  kind of cubes. The hourly benchmark of the run uses the same free-turn cubes, so its 4×4×4
  columns measure the joint network away from home.
- **Three sizes in one network:** 35% of the steps go to the smaller cubes, in the same weights.
- **Batch 2048 against 512:** a quarter of the steps per position.

**The scrambles are not the cause (measured Dec 28, final weights).** At width 4096 by policy
on 100 cubes scrambled with all 24 turns, at most 100 moves: joint network 7 solved, `s4_long3`
43. On the free-turn cubes it was 6 and 36. `s4_long3` is ahead on both kinds of cubes, so the
"home and away" reading above is refuted; three sizes in one network and the batch size remain.

### The run stopped (Dec 28, 10:04 CET)

Stopped on request by `stop=1` in the control file, after 1251.5 of 1440 training minutes:
step 5,240,000, 10.73 billion positions, learning rate 1.35e-4. Policy losses 2.296 (4×4×4),
2.014 (3×3×3), 0.906 (2×2×2). The runner was ended with `vertex/runner exit`; the job closed
as succeeded at 10:05.

| Hours | 2×2×2 width 1 | 3×3×3 width 117, by value | 3×3×3 width 117, by policy | 4×4×4 20 turns, width 2048 (of 100) | 4×4×4 full scrambles, width 4096 (of 40) |
|---|---|---|---|---|---|
| 1 | 97 | 30 | 65 | 41 | 4 |
| 2 to 8 | 100 | 29 to 47 | 82 to 94 | 59 to 63 | 2 to 9 |
| 9 to 14 | 100 | 42 to 52 | 88 to 93 | 56 to 65 | 3 to 10 |
| 15 to 20 | 100 | 52 to 62 | 92 to 96 | 64 to 70 | 4 to 8 |

The 3×3×3 at width 1024 by policy: 100 of 100 in every block. The 4×4×4 columns are on
free-turn cubes (see above). The final weights (1251 minutes) have no block of their own; the
last one is `scramble234_m1200`.

**Files**, in `gs://rosi-487402-mcts/checkpoints/` and copied to `checkpoints/` on the Mac:
`scramble234.safetensors` (final weights), `scramble234_m0060` to `_m1200` (20 hourly
snapshots), `scramble234.scrambles.jsonl`, `scramble234.bench.log`. Scramble training keeps no
replay buffer: the weights and the records are the run's whole state (the optimizer starts
anew at a restart, so it needs a `warmup`). The control file in the bucket still holds
`stop=1`; a later start takes it out itself.

**Going on:** a new job from `vertex/cube-scramble.yaml` as it was at commit 680b42d (image
`1a803c2`, runner folder `runner-scramble`) with `vertex/runner add scramble234b cube-scramble
batch=2048`; or, in the main trainer (image `a5a29d3`, folder `runner-cube234s`), a
new run with `init=scramble234.safetensors lr=0.000135` and the minutes that are left.

### The beam of the final network (Dec 28)

All on fully scrambled cubes (100 random turns of the size's full turn set) with
`scramble234.safetensors`, on the Mac. Counted are solved cubes and network evaluations per
cube; several runs shared the GPU, so seconds are not reported.

**Move limits** (ranking by policy). A limit is a setting of its own per size, taken where a
longer search solves nothing more:

| Size | Limit | Measured |
|---|---|---|
| 2×2×2 | 30 | width 1 on 1000 cubes: 543 / 856 / 954 / 999 / 1000 solved at limits 12 / 16 / 20 / 30 / 50 |
| 3×3×3 | 100 | width 117 on 300 cubes: 234 / 269 / 285 / 298 / 300 at limits 30 / 40 / 60 / 80 / 100 |
| 4×4×4 | 200 | width 4096 on 100 cubes: 7 at limit 100, 20 at limit 200 |

The hourly benchmark of the run used 40 moves on the 3×3×3 and so undercounted it (269 of 300
where 100 moves give 300).

**Tuner.** `tune_beam` now takes this network (`slices=1` for the 18-turn 3×3×3, `cube=4` with
all 24 turns), a `priors` share between 0 (value only) and 1 (policy only) in place of the raw
mix weight, `value=cube|parent` (evaluate every new cube, or rank by the parent's value so only
kept cubes are evaluated) and `discount`. It prints each setting as a `bench_rubiks` plan step
and the evaluations per step. Fronts of 60 trials on 200 cubes, then the candidates on fresh
cubes:

**3×3×3, 3000 fresh cubes, limit 100:**

| Beam | Solved | Evaluations per cube | Moves |
|---|---|---|---|
| `beam:48:policy` | 84.4% | 2159 | 36.5 |
| `beam:64:policy` | 93.7% | 2418 | 35.3 |
| `beam:77:parent0.6528:mass0.477:margin14.13` | 98.5% | 2140 | 29.7 |
| `beam:96:policy` | 98.9% | 2816 | 30.4 |
| `beam:117:policy` | 99.4% | 3129 | 28.2 |
| `beam:187:parent0.0249:mass0.632:margin1.4` | 99.93% | 4479 | 26.5 |
| `beam:160:policy` | 3000 of 3000 | 3816 | 25.7 |
| `beam:256:policy` | 3000 of 3000 | 5653 | 24.1 |
| `beam:512:policy` | 3000 of 3000 | 10,382 | 22.8 |
| Sticker network `rubiks_best_t2`, phone preset `beam:117:mix0.01:mass0.58:margin17.29` | 3000 of 3000 | 14,327 | 54.7 face turns |

The tuned settings win only below 99% (width 77: 98.5% for 2140 evaluations, where the plain
cap needs 2816). From 99% on the plain policy ranking is the cheapest. The best settings held a
priors share of 0.3 to 0.5 and a per-cube mass of 0.5 to 0.6; the measured width stayed at 90%
of the cap or more, so mass and margin did not make the width follow the difficulty. The
joint network solves all 3000 with about a quarter of the sticker network's evaluations (an
evaluation of the two networks does not cost the same) and in fewer face turns even if every
one of its turns were a middle turn (25.7 × 2 = 51.4).

**2×2×2, 10,000 fresh cubes, limit 30:**

| Beam | Solved | Evaluations per cube | Moves |
|---|---|---|---|
| `beam:1:policy` | 99.79% | 13 | 13.5 |
| `beam:2:policy` | 99.99% | 23 | 12.2 |
| `beam:4:policy` | 10,000 of 10,000 | 43 | 11.4 |
| `beam:37:parent0.1584:mass0.957:margin0.55` | 10,000 of 10,000 | 144 | 10.77 |
| `beam:58:mix0.0457:mass0.984:margin3.88` | 10,000 of 10,000 | 1588 | 10.71 |
| Sticker `cube2_pilot`, `beam:1:mix0.4` | 87.72% | 87 | 16.6 |
| Sticker `cube2_pilot`, `beam:4:mix0.4` | 99.90% | 221 | 13.2 |
| Sticker `cube2_pilot`, phone preset `beam:155:mix0.053:mass0.998:margin4.77` | 10,000 of 10,000 | 4560 | 10.74 |

Shortest solutions (`optimal_cube2`, optimal mean 10.65): joint network by policy 39.6% / 83.4%
/ 98.5% optimal at widths 1 / 8 / 64 (13 / 79 / 526 evaluations); with `mix0.0457` 47.6% /
91.3% / 99.9% (60 / 324 / 2058); sticker network 21.5% / 56.1% / 88.7% (92 / 376 / 2184), and
it solves 97.8% at width 1 where the joint network solves all.

**4×4×4, all 24 turns, by policy, limit 200:**

| Width | Solved | Evaluations per cube | Peak memory |
|---|---|---|---|
| 4096 | 20 of 100 | 0.75M | |
| 16,384 | 26 of 40 | 2.2M | 5.7 GB (5 searches at once) |
| 65,536 | 19 of 20 | 6.0M | 5.5 GB (2 searches at once) |

The solve rate climbs with the width as in the published solvers (55% / 85% / 100% at 65,536 /
262,144 / 1M for CayleyPy's 4M-weight network): the beam was too narrow, the network is not
stuck at these rates.

**A width that follows the network's certainty (`tail<ε>`).** The idea: no fixed width; keep the
cubes that hold a given share of the step's probability, so the beam is narrow where the
network is sure and wide where it is not. Built as a cut of the beam and a setting of the
tuner, measured, and removed again (see the result below): the cubes the cap leaves are weighed, and the worst-ranked are dropped while the dropped
ones hold at most ε of the weight (mass kept = 1 − ε). A cube's weight is the probability of
its path; under `mix<w>` and `parent<w>` it is that probability times `value^(1/w)`, so one
distribution ranks and cuts. Three versions on the 3×3×3 (200 cubes, limit 100; the plain width
124 solves 200 with 3325 evaluations per cube and 28.7 moves):

| Version | Setting | Solved of 200 | Evaluations per cube | Kept per step | Moves |
|---|---|---|---|---|---|
| Path probability, cap 4096, mass of all candidates | keep 50% | 134 | 24,602 | 498 | 24.4 |
| | keep 20% or less | 14 to 21 | 98 to 141 | 1 | |
| Last turn's prior times `value^k` (no path), cap 1024 | k = 1, keep 50 to 99% | 200 | 15,807 to 19,457 | 722 to 895 | 21.8 |
| | k = 15, keep 80% | 200 | 6224 | 157 | 39.7 |
| | k = 15, keep 50% | 40 | 378 | 4 | |
| Path probability, mass of what the cap leaves, cap 1024 | by policy, keep 80% | 200 | 10,100 | 444 | 22.8 |
| | by policy, keep 50% | 43 | 2336 | 27 | |
| | `parent0.1842`, keep 80% | 180 | 6197 | 150 | 34.7 |

Every version has a cliff: a little less mass and the beam falls to a handful of cubes and
solves a fifth; a little more and it runs near the cap. The tuner over cap, mix-in and mass
(80 trials, `tune234_c3_capmass`) against the plain cap (`tune234_c3_plain`), same cubes:

| Tuned cap + mix-in + mass | Solved | Evaluations | Plain cap | Solved | Evaluations |
|---|---|---|---|---|---|
| `beam:151:parent1.6091:tail3.89e-2` (122 a step) | 200 | 3.53k | width 122 | 199 | 3.32k |
| `beam:99:parent1.6744:tail2.37e-2` (86 a step) | 193 | 2.97k | width 97 | 196 | 2.92k |
| `beam:77:parent0.5824:tail2.46e-2` (66 a step) | 185 | 2.58k | width 62 | 185 | 2.47k |
| `beam:40:parent0.6315:tail2.52e-2` (36 a step) | 146 | 2.02k | width 39 | 154 | 2.07k |

The two fronts coincide, and the tuner chose to drop only 2 to 8% of the mass under a tight
cap. On the 3×3×3 the number of cubes kept per step decides; choosing it by mass instead of by
a fixed count gains nothing, because where this network is sure it is not reliably right. The
ranking by the last turn's prior alone (`weighted<k>`) and the per-step cut (`tail<ε>`) were
both removed from the code again; the per-cube mass (`mass<p>`) stays.

**4×4×4 tuned** (`tune234_c4_parent`, 40 trials on 40 cubes, at most 1M evaluations per cube,
parent's value mixed in, per-cube mass, margin):

| Beam | Solved of the 40 tuning cubes | Evaluations per cube | Solved of 40 fresh cubes | Evaluations per cube |
|---|---|---|---|---|
| `beam:6554:parent0.0351:mass0.436:margin1.69` | 20 | 795k | 10 | 906k |
| `beam:4501:parent0.0290:mass0.339:margin2.32` | 19 | 718k | 14 | 754k |
| `beam:2579:parent0.0277:mass0.440:margin1.12` | 14 | 414k | 3 | 490k |
| Plain: `beam:4096:policy` (100 other cubes) | 20% | 746k | | |

The front is the best of 40 trials on 40 cubes, and most of its lead is that choice: on fresh
cubes the three settings solve 10, 14 and 3 of 40. The plain ranking on those same fresh cubes
(seed 3): 5 of 40 at width 4096 (759k evaluations), 8 at width 4501 (812k), 10 at width 6554
(1182k). So the tuned ranking keeps a lead, 14 against 8 at width 4501 and the same 10 for a
quarter fewer evaluations at width 6554, but not the doubling of the tuning cubes.

Width 16,384 on the 40 cubes of the plain probe (seed 2, the tuning cubes; 5 searches at once):

| Beam | Solved of 40 | Evaluations per cube | Peak memory |
|---|---|---|---|
| `beam:16384:policy` | 26 | 2.22M | 5.7 GB |
| `beam:16384:parent0.0351:mass0.436:margin1.69` | 35 | 1.75M | 1.2 GB |
| `beam:16384:parent0.0290:mass0.339:margin2.32` | 32 | 2.06M | 1.2 GB |
| `beam:16384:parent0.0351:tail0.05` (per-step mass) | 1 | 1.28M | 3.0 GB |
| `beam:16384:policy:tail0.05` (per-step mass) | 8 | 2.36M | 5.7 GB |

The same on 40 fresh cubes (seed 3): plain 24 of 40 (2.40M evaluations, 116.2 moves, 6.5 GB),
first tuned setting 27 (2.10M, 100.4 moves, 1.8 GB), second 29 (2.27M, 122.4 moves, 1.8 GB). On
fresh cubes the tuned ranking is ahead by 3 to 5 cubes of 40, inside the noise, for 6 to 12%
fewer evaluations; the 35 against 26 above was mostly the choice of the settings on those
cubes. What holds on both sets is the memory: less than a third of the plain beam's.

The per-cube mass (only a cube's likely turns are expanded) is what cuts the memory to a fifth:
the set of seen cubes holds every candidate of every step, and there are five times fewer. The
per-step mass loses most of the cubes here too, although it keeps about 80% of the cap on
average: one step in which a single path holds nearly all the weight empties the beam, and what
was dropped does not come back.

**Per-cube mass, mix-in of the parent's value, cap; only the kept cubes remembered (Dec 28,
evening).** The three settings that remain: the cap (most cubes per step), the per-cube mass
(each cube expands only its most likely turns until their priors reach the mass, at least one)
and the weight of the path's probability against the parent's value (`parent<w>`; `policy` is
priors only). No margin. New in the search: `kept` remembers only the cubes the beam kept
instead of every new cube of every step (a duplicate within one step is still dropped); the old
way stays selectable until the comparison is complete. Solved with every new cube remembered
against only the kept ones:

| Cubes | Beam | Every new cube | Only kept | Memory |
|---|---|---|---|---|
| 2×2×2, 10,000 | width 1 / width 2, by policy | 9979 / 9999 | 9972 / 10,000 | |
| 3×3×3, 3000 | width 96 / 117, by policy | 2968 / 2983 | 2922 / 2971 | |
| 4×4×4, 100 | width 4096, by policy | 20 | 18 | |
| 4×4×4, 200 (seed 2) | width 4096, by policy | 48 | 44 | |
| 4×4×4, 40 fresh | width 16,384, by policy | 24 | 23 | 6.5 → 1.0 GB (5 searches) |
| | `parent0.0351:mass0.436:margin1.69` | 27 | 27 | 1.8 → 0.9 GB |
| | `parent0.0290:mass0.339:margin2.32` | 29 | 29 | 1.8 → 1.2 GB |

With all turns expanded, remembering less costs a few cubes (the beam walks back into cubes it
had dropped); with the per-cube mass on it costs nothing measurable. The measurements from here
on remember only the kept cubes.

3×3×3 at cap 64, 1000 cubes (seed 2), limit 100; solved with every new cube remembered / only
the kept ones. `parent<w>` is given as the priors' share at discount 0.955:

| Priors' share | mass 1 | 0.7 | 0.5 | 0.35 | 0.25 |
|---|---|---|---|---|---|
| 1 (`policy`) | 922 / 895 | 914 / 907 | 959 / 970 | 975 / **978** | 960 / 961 |
| 0.7 (`parent0.1074`) | 842 / 767 | 852 / 847 | 923 / 908 | 933 / 930 | 936 / 935 |
| 0.55 (`parent0.0563`) | 833 / 680 | 829 / 819 | 878 / 878 | 903 / 903 | 911 / 916 |
| 0.4 (`parent0.0307`) | 706 / 544 | 821 / 808 | 854 / 867 | 887 / 889 | 903 / 910 |
| 0.25 (`parent0.0153`) | 535 / 392 | 825 / 806 | 835 / 826 | 869 / 866 | 880 / 880 |

Finer, only kept cubes, mass 0.45 / 0.4 / 0.35 / 0.3 / 0.25 / 0.2: by policy 971, 958, 978, 964,
961, 936; share 0.95 (`parent0.8748`) 964, 961, 968, 958, 959, 934; share 0.85 (`parent0.2609`)
957, 954, 953, 942, 948, 933. All near 1880 evaluations per cube. On the 3×3×3 the per-cube
mass of 0.35 to 0.45 with priors only is best (97.8% against 92.2% for the plain beam at the
same cap, for fewer evaluations); mixing the parent's value in loses at every mass.

4×4×4 at cap 4096, 200 cubes (seed 2), limit 200, only kept cubes; solved of 200 (evaluations
per cube, moves of the solved):

| Ranking | mass 1 | 0.5 | 0.35 | 0.25 |
|---|---|---|---|---|
| `policy` | 44 (734k, 115) | 48 (723k, 115) | 56 (733k, 139) | 19 (785k, 167) |
| priors' share 0.7 (`parent0.1074`) | 43 (721k, 98) | 52 (708k, 107) | 70 (709k, 135) | 17 (782k, 155) |
| priors' share 0.4 (`parent0.0307`) | 23 (756k, 84) | 45 (720k, 106) | **72** (690k, 124) | 28 (769k, 151) |

Reference, the plain beam with every new cube remembered: 48 of 200 (724k). On the 4×4×4 the
mass of 0.35 with the parent's value mixed in solves half as many cubes again as the plain beam
at the same cap and the same evaluations (36% against 24%); below 0.35 it falls off sharply,
and the solutions grow longer as the mass shrinks (the limit of 200 moves comes into reach).
Between the grid's points, at priors' share 0.4: mass 0.3 solves 67, 0.35 solves 72, 0.4 solves
74 (674k evaluations, 114 moves), 0.45 solves 61; share 0.7 at mass 0.4 solves 66. The cells from
66 to 74 are inside the noise of 200 cubes; the plateau is mass 0.3 to 0.4.
One step below the grid's lowest weight, priors' share 0.25 (`parent0.0153`) at mass 0.35: 76
(672k evaluations, 116 moves). So along the weight the rate is flat from share 0.7 down to 0.25
(70, 72, 76) and well above priors only (56). Lower still: share 0.14 (`parent0.0077`) solves 72
(676k, 114 moves), share 0.08 (`parent0.0038`) solves 69 (688k, 119 moves). Over a factor of 30
in the weight the rate stays at 69 to 76 of 200: on the 4×4×4 it matters that the parent's value
is in the ranking, hardly how much. `parent0.0307` stays the setting.

**3×3×3: the cap for 95% and 99%** (3000 fresh cubes, seed 7, limit 100, by policy, only kept
cubes remembered; the plain beam with every new cube remembered beside it):

| Cap | mass 0.35 | Evaluations per cube | Moves | mass 0.45 | Plain beam | Evaluations per cube |
|---|---|---|---|---|---|---|
| 48 | 91.1% | 1536 | 32.9 | 91.4% | 84.4% | 2159 |
| 64 | 97.0% | 1874 | 31.4 | 97.4% | 93.7% | 2418 |
| 77 | 98.8% | 2127 | 30.4 | 98.9% | | |
| 96 | 99.8% | 2493 | 29.1 | 99.6% | 98.9% | 2816 |
| 117 | 3000 of 3000 | 2900 | 28.1 | 99.9% | 99.4% | 3129 |
| 160 | 3000 of 3000 | 3738 | 26.9 | 2999 of 3000 | 3000 of 3000 | 3816 |

95% needs a cap of 64 (1874 evaluations), 99% a cap of 96 (2493), every one of 3000 a cap of
117 (2900). The plain beam needs 77 or so, 117 and 160 for the same rates.

**4×4×4 on fresh cubes** (seed 3, not used for choosing; limit 200; 5 searches at once):

| Beam | Cap 4096, solved of 200 | Evaluations per cube | Cap 16,384, solved of 100 | Evaluations per cube |
|---|---|---|---|---|
| `parent0.0307:mass0.35:kept` | **66** | 698k | | |
| `parent0.0307:mass0.4:kept` | 54 | 706k | 72 | 2.04M |
| `policy:mass0.35:kept` (no mix-in) | 47 | 746k | 61 | 2.53M |
| `policy:kept` (plain, only kept cubes remembered) | 38 | 742k | 56 | 2.44M |
| `policy` (plain, every new cube remembered) | 38 | 744k | | |

The lead holds on fresh cubes: 33% against 19% at cap 4096, 72 against 56 of 100 at cap 16,384
for a sixth fewer evaluations. Both parts carry it, the mass (38 → 47) and the parent's value on
top (47 → 66). Mass 0.4 was the best cell on the choosing cubes (74) and is behind here (54):
the two masses are not told apart by 200 cubes; over both sets 0.35 solves 138 of 400, 0.4
solves 128, the plain beam 86. Mass 0.35 is the setting from here on. On the 3×3×3 the mix-in
loses, so the setting is per size: priors only there, priors' share 0.4 on the 4×4×4.

A limit of 255 moves (the most the search stores) instead of 200, on the choosing cubes at cap
4096: 73 solved against 72. The limit of 200 does not hold the search back.

**Memory of one search at a time.** The process's peak memory (RSS) is the program and the
network (0.17 GB on the CPU, 0.20 GB on the GPU), the network's working memory for one batch,
and the search's own bookkeeping. On the GPU the first two blur the picture: the 3×3×3 at cap 64
to 117 shows 0.49 to 0.61 GB, which is the GPU backend's cache for the many batch sizes the
per-cube mass produces; on the CPU the same searches take 0.18 GB, 0.01 GB above the bare
program. So the bookkeeping is measured on the CPU with a small batch (512 cubes per network
call), 4×4×4, limit 200:

| Search | Steps run | Peak memory | Above the bare program |
|---|---|---|---|
| Plain, cap 4096, every new cube remembered | 200 | 0.83 GB | 0.66 GB |
| `parent0.0307:mass0.35:kept`, cap 4096 | 200 | 0.24 GB | 0.07 GB |
| `parent0.0307:mass0.35:kept`, cap 65,536 | 92 (solved) | 0.42 GB | 0.25 GB |

Remembering only the kept cubes and building only the likely turns takes a tenth of the plain
search's memory at the same cap. It grows with cap times steps, about 40 to 80 bytes per kept
cube and step, so cap 65,536 run to the limit of 200 steps is about 0.5 GB. The network's batch
is the other part and is a free choice: with 8192 cubes per call on the CPU the same searches
peak at 0.55 GB (cap 4096) and 1.3 GB (cap 16,384 and 65,536). On the GPU with batches of 8192
one search peaks at 0.30 GB (cap 4096), 0.44 GB (16,384), 0.60 GB (65,536, solved in 70 steps)
and 0.79 GB (131,072, solved in 62 steps); the plain search with every new cube remembered at
0.86 GB (4096) and 1.75 GB (16,384).

**4×4×4: the cap for 95% and beyond** (`parent0.0307:mass0.35:kept`, fresh cubes of seed 3,
limit 200, 5 searches at once on the Mac's GPU, 4 at cap 131,072; cap 24,576 is from the views
test below, same cubes):

| Cap | Solved | Evaluations per cube | Moves | Seconds per cube | Peak memory, all searches |
|---|---|---|---|---|---|
| 4096 | 66 of 200 | 0.70M | 123.0 | 4.0 | |
| 16,384 | 77 of 100 | 2.14M | 117.0 | 11.7 | 1.8 GB |
| 24,576 | 87 of 100 | 2.88M | 111.4 | 15.9 | |
| 32,768 | 90 of 100 | 3.58M | 105.8 | 19.6 | 1.8 GB |
| 65,536 | 100 of 100 | 5.88M | 96.2 | 32.1 | 2.2 GB |
| 131,072 | 100 of 100 | 10.65M | 88.2 | 57.9 | 2.6 GB |

95% lies between cap 32,768 and 65,536; at 65,536 and at 131,072 every one of the 100 cubes is
solved (the same 100 cubes at both caps). A hundred cubes without a failure bound the rate at
about 97% and up, so 99% is not shown by this, only not contradicted. Then cap 65,536 on 200
cubes of a seed no run had used (seed 11): 200 of 200 solved, 5.88M evaluations and 96.2 moves
per cube, 32.2 s per cube. With the 100 above that is 300 of 300, which bounds the rate at about
99% and up. (The two runs' mean moves agree to the digit, 9620 moves for 100 cubes and 19,240
for 200; the cubes are different, checked at cap 1024: 9 of 100 solved on seed 3, 15 of 100 on
seed 11.) The plain beam at cap 65,536 solved 19 of
20 for 6.0M evaluations with 5.5 GB for two searches.

Beside the published solver (CayleyPy, arXiv 2502.13266v1, Table 3 as read through a web
fetch, not checked against the figures: ResMLP of 4M weights and 10 layers for the 4×4×4 alone,
8 billion training cubes, 20 scrambles of the Santa 2023 set, at most 200 steps, three
networks). Solved / mean moves per width: 2^16: 0.80 / 61.9, 0.55 / 60.2, 0.85 / 64.1; 2^18:
1.00 / 58.1, 0.85 / 56.7, 0.95 / 58.5; 2^20: 1.00 / about 55; 2^22: about 52; 2^24: about 50. The
widths beyond 2^18 shorten the solutions, they are not needed to solve. Here one
network of 3.3M weights for three sizes solves 100 of 100 at 65,536, with longer solutions (96
moves). The evaluations differ by more than the widths say: CayleyPy ranks by value and
evaluates every candidate (width × 24 a step), this beam evaluates only the kept cubes (width a
step).

**The settings per size, in one table** (final network, fully scrambled cubes, only kept cubes
remembered):

| Cube | Setting | Cap | Solved | Evaluations per cube | Moves | Search memory |
|---|---|---|---|---|---|---|
| 2×2×2 | priors only | 1 | 99.72% of 10,000 | 13 | | none measurable |
| | | 2 | 10,000 of 10,000 | 23 | | |
| 3×3×3 | priors only, mass 0.35 | 64 | 97.0% of 3000 | 1874 | 31.4 | 0.01 GB |
| | | 96 | 99.8% | 2493 | 29.1 | 0.01 GB |
| | | 117 | 3000 of 3000 | 2900 | 28.1 | 0.01 GB |
| 4×4×4 | priors' share 0.4, mass 0.35 | 32,768 | 90 of 100 | 3.58M | 105.8 | about 0.25 GB (scaled) |
| | | 65,536 | 100 of 100 | 5.88M | 96.2 | 0.25 GB measured at 92 steps, about 0.5 GB at 200 (scaled) |
| | | 131,072 | 100 of 100 | 10.65M | 88.2 | 0.5 to 1 GB (scaled) |

The search memory is the bookkeeping of one search above the bare program, measured for the
3×3×3 and for the 4×4×4 at cap 65,536 (0.25 GB for a search solved in 92 steps), scaled with cap
and steps for the rest.

The networks' sizes: the joint brick network has 3,322,209 weights (4 blocks of two 512×512
layers, 2.1M; the layer from the bricks into the trunk, 1.05M); the 3×3×3 sticker network
`rubiks_best_t2` 13,482,765 (hidden 1024, 6 blocks); the 2×2×2 sticker network `cube2_pilot`
2,316,935.

**The history in the code (Dec 29).** Remembering only the kept cubes is now the search's only
history; the switch `kept_only`, the benchmark's option `kept` and the old way (every new cube
remembered) are removed. A plan step without `:kept` now means what `:kept` meant in the tables
above: `beam:96:policy:mass0.35` and `beam:96:policy` on the 3000 cubes of seed 7 give 2994 and
2922 again. It holds for every user of the search, the beam phase of `train_rubiks` included.
`memory<n>` stays as it was (a window over the kept cubes). The phone's Swift solver is separate
code and has neither the parent's value in the ranking nor this history.

### Several views of one cube instead of several networks (Dec 28, evening)

The CayleyPy paper searches every cube with several separately trained networks and takes the
shortest solution. The question here: do such tries fail independently, so that `k` tries
solve `1 − (1 − p)^k` of the cubes, and is that cheaper than one wider beam? Tested without a
second network: the same network on the same cube **seen from another side** (the whole cube
turned, the colours renamed so that solved stays solved; `views<k>` in a `bench_rubiks` plan
step, built from the sticker geometry and checked at start: a view keeps the solved cube and a
turn of the cube is one turn of the view). The network is not symmetric, so every view is
another search.

3×3×3, 1000 fully scrambled cubes (seed 2), 100 moves, `policy:mass0.35:kept`:

| width | one view solves | by any of 2 / 3 / 4 / 6 views | formula for 2 / 3 / 4 / 6 | a view solves of another's failures |
|---|---|---|---|---|
| 16 | 45–49% | 72.2 / 84.8 / 91.7 / 97.0% | 73.0 / 85.6 / 92.5 / 97.8% | 46.5% |
| 32 | 76–79% | 93.7 / 98.1 / 99.7 / 100% | 94.8 / 98.8 / 99.8 / 100% | 76.2% |

**The views fail almost independently**: a view solves a cube another view failed on nearly as
often as it solves any cube. Against one wider beam on the same cubes (evaluations per cube):

| | solved | evaluations | moves |
|---|---|---|---|
| width 32, one view | 76.2% | 1128 | |
| width 64 | 97.8% | 1881 | 31.8 |
| width 96 | 99.7% | 2469 | 28.8 |
| width 128 | 99.9% | 3086 | 27.5 |
| width 192 | 100% | 4316 | 26.2 |
| width 32, all 6 views run | 100% | 6769 | 26.1 |
| width 16, all 6 views run | 97.0% | 3736 | 29.0 |

Read with care, because the two rows with 6 views let every view run to its end:

- **Independent for the bulk, less so in the tail**: the cubes left unsolved are 1.4 to 1.6
  times the formula's (19 against 12 after 3 views at width 32, 30 against 22 after 6 views at
  width 16), so some cubes are hard from every side. That matters for 99% and 99.9%.
- **Views side by side, the rest stopped when the first solves**: not measured. Estimated from
  the figures above (a solved search about 550 evaluations, a failed one up to 3200): 3 views
  at width 32 about 1800 evaluations for 98.1%, against 1881 for 97.8% at width 64; 4 views
  about 2200 for 99.7%, against 2469 at width 96. About a tie with the wider beam. Twice the
  width is better than an independent second try (76% → 98% against 94%), but a view that is
  stopped early is cheaper than its share.
- **A second try only after a failure is the cheap way to a high rate**: a second view is
  needed for 24% of the cubes, a third for 6%. Computed from the measured figures, not run:
  about 1500 evaluations per cube for 100% at width 32, against 4316 at width 192 and 3086 for
  99.9% at width 128. Most of that gain is the retry and not the view: a retry with a wider
  beam (32, then 64) comes to about 1700 by the same estimate, and the two are not compared by
  a run. The price is the worst case: a failed try runs to the move limit.
- The shortest solution of 6 views at width 32 is as short as that of width 192.
- Nothing here carries over to the 4×4×4, which is measured below.

**The 4×4×4 (Dec 29, night).** 100 fresh full scrambles (seed 3, the first 100 of the 200 of
the fresh-cube check), at most 200 moves, `parent0.0307:mass0.35:kept`. Six views at cap 4096
(`views4_six.jsonl`, all six run to their end) against one view at six times the cap
(`views4_wide.jsonl`). Counted in evaluations. As run, the six views cost 45% more than the wide
beam for a solve rate that 100 cubes cannot tell apart; only the schemes computed further down
are cheaper.

| | solved of 100 | evaluations per cube | moves |
|---|---|---|---|
| one view, cap 4096 (mean of the six) | 34 | 696k | 123 |
| six views, cap 4096, all run to the end | **93** | 4175k | 110.6 (shortest) |
| one view, cap 24,576 | **87** | 2879k | 111.4 |
| one view, cap 16,384, mass 0.4 (`fresh4_16384_first.jsonl`, same cubes) | 72 | 2035k | 101.5 |

Per view 39, 27, 31, 31, 39, 37 solved. Any of k views, averaged over every choice of k:

| views | 1 | 2 | 3 | 4 | 5 | 6 |
|---|---|---|---|---|---|---|
| solved by any | 34.0 | 55.7 | 70.2 | 80.2 | 87.5 | 93 |
| 1 − (1 − 0.34)^k | 34.0 | 56.4 | 71.3 | 81.0 | 87.5 | 91.7 |

- **The views are independent here, as far as 100 cubes show**: the union follows the formula,
  a view solves 33% of another view's failures (its own rate is 34%), and the cubes solved by
  0, 1, … 6 views number 7, 33, 27, 19, 11, 2, 1 against 8, 26, 33, 23, 9, 2, 0 for independent
  tries. No heavier tail is visible, unlike on the 3×3×3, but 7 unsolved cubes say little.
- **So separately trained networks could at best equal this in solve rate**: the formula for
  independent tries is already met by one network and its views, without any training (100
  cubes, one seed). What other networks might still add is shorter solutions.
- **Six views against six times the cap: 93 against 87, not a secured difference.** 81 cubes
  are solved by both, 12 only by the views, 6 only by the wide beam, 1 by neither (p ≈ 0.24).
  The solutions are equally long. The wide beam solves every cube the first view solves.
- **The cost depends on how the views are run.** A step costs about 4000 evaluations at cap
  4096 and 23,400 at cap 24,576 (5.9 times). Computed with that from each cube's solution
  lengths, not run:

  | | solved | evaluations per cube | worst case | moves |
  |---|---|---|---|---|
  | six views side by side, all stopped when the first solves | 93 | about 2800k | 4800k | 110.6 |
  | one view after the other, the next only after a failure | 93 | about 1950k | 4800k | 125.3 |
  | cap 4096, then cap 24,576 after a failure | 87 | about 2590k | 5490k | |
  | one view at cap 24,576 (measured) | 87 | 2879k | 4690k | 111.4 |

  Side by side the views cost what the wide beam costs and find the shortest of the six. One
  after the other they cost a third less, because 39% of the cubes need one view and a solved
  search stops at about 120 of 200 moves; the solution is then the first one found.
- **Memory**: not measured for views. One after the other they need what one search at cap
  4096 needs (0.30 GB), the wide beam between 0.44 GB (cap 16,384) and 0.60 GB (cap 65,536).
  Side by side they hold six searches at once and lose that advantage.
- **Open**: more than six views (the formula gives 96% for 8 and 99% for 12; there are 24),
  views on a second set of cubes, and a run of the retry scheme itself.

### The comparison when the run is done

1. **Tune the beam** for the final network, per size (`tune_beam`: width, ranking, margin, mass),
   at a width a phone can hold.
2. **Against our sticker networks, on the same cubes with the same limits:**
   - 2×2×2 against `cube2_pilot` (`optimal_cube2`, its 1000 positions): solved at width 1,
     shortest solutions at widths 8 and 64. Reference: 97.8%, 56.1%, 88.7%.
   - 3×3×3 against `rubiks_best_t2`: 100 random cubes at width 117 with each network's tuned
     settings (the sticker network solves 100 of 100), and the 600 cubes at widths 8 + 16
     (296). The sticker network counts 12 face turns, the brick network 18 turns: solution
     lengths are compared in face turns, a middle turn counted as two.
   - Per row: cubes solved, moves, network evaluations per cube, and the network's size.
3. **Against the published solvers** (below): the network's size, the positions it was trained
   on, and the beam width and evaluations a solved cube costs. Their test cubes and move counts
   differ from ours, so this is a frame, not a ranking.

### What other implementations report (read on Dec 27)

Collected from the papers' PDF text by a search agent. Read a second time in that text: the
result columns of DeepCubeA and EfficientCube, the flow network's table with its widths,
EfficientCube's training amount, and CayleyPy's 4×4×4 rows (49.0, the beam-width row, the tiny network) and one-layer
row. As reported by the agent only: DeepCube 2018, the hardware and hours, the long run, the
5×5×5 and 6×6×6. Different move counts, test cubes, hardware and limits: a frame for our
numbers, not a ranking. Every system below trains **one network per cube size** (or an ensemble per size); no
published solver was found that serves several sizes with one network.

Sources: DeepCube 2018 (arxiv.org/abs/1805.07470); DeepCubeA 2019 (Nature Machine
Intelligence, Table 5 and Methods); EfficientCube (arxiv.org/abs/2106.03157, Sec. 4 and Table
1); CayleyPy (arxiv.org/abs/2502.13266 Tables I–III, and its NeurIPS 2025 version, Table 4 and
App. B); Morozov et al. 2026, flow networks (arxiv.org/abs/2603.01786, Table 1).

**3×3×3** (12 face quarter turns, longest shortest solution 26; DeepCubeA's 1000 test cubes
except for DeepCube):

| System | Network | Trained on | Search | Result |
|---|---|---|---|---|
| DeepCube 2018 | about 12.5M weights (computed from its layers) | about 8 billion cubes, 44 h, 3 GPUs | MCTS, median 10 min a cube | 100% within 60 min, median 30 moves |
| DeepCubeA 2019 | about 14.7M | 10 billion states, 36 h, 2 + 6 GPUs | weighted A*, 6.6M nodes, 24 s on 4 GPUs | 100%, mean 21.5 moves, 60% shortest |
| EfficientCube 2023 (scrambles only, as ours) | about 14.7M | 2M steps of 26,000 = 52 billion states | beam; 100% solved from width 128; at width 262,144: 4.2M nodes | mean 21.3, 70% shortest |
| CayleyPy 2025 | 4M | 8 billion states, about 3 h on one H100 | beam 262,144, 9 s on an H100 | mean 21.1, 75% shortest |
| CayleyPy, one layer | 0.34M | 8 billion | beam 16.8M | mean 20.8, 90% shortest |
| Flow network 2026 | about 25M | 1M steps of 2048 | beam 64 / 4096 / 262,144 | 100% from width 64; mean 25.3 / 22.4 / 21.2 |

**4×4×4** (all 24 single-layer quarter turns, as our `Cube4`; 43 test scrambles of a Kaggle
contest whose best hand-made entry averaged 53.5 moves):

| System | Network | Trained on | Search | Result |
|---|---|---|---|---|
| CayleyPy | 4M | 8 billion states, about 3 h on one H100 | beam 16.8M, at most 200 steps | 43 of 43, mean 49.0 moves |
| CayleyPy, by beam width (the first 20 scrambles) | 4M | 8 billion | 65,536 / 262,144 / 1M / 4M / 16.8M | solved 55% / 85% / 100% / 100% / 100%; mean 60 / 57 / 55 / 53 / 51 |
| CayleyPy, long run | 4M | 524 billion, 7.7 days on one H100 | beam 16.8M | 48.6 (43 of 43) |
| CayleyPy, tiny | about 1M | 128M states, 1.5 min on an H100 | beam 1M | 94% solved, mean 65 |
| Flow network | 6 blocks of 2048 | 1M steps of 2048 | beam 4096 / 262,144 / 2M, at most 100 steps | 100% solved; mean 64.1 / 57.3 / 53.9; 51 s at 2M on an H200 |

**2×2×2:** CayleyPy 0.15M weights, 8 billion states, beam 262,144: every solution shortest
(mean 10.67 of 14 at most). Flow network: 100% solved at width 1, mean 11.6; shortest at
width 64. **5×5×5:** CayleyPy only (an ensemble of 69 networks: mean 92.2; the tiny network
solves 22% at beam 1M). **6×6×6:** 2 of 6 solved.

What this says for our run:

- **The amounts of data are within reach of a pod day.** 8 billion states are 93,000 a second
  over 24 hours; the Mac trains 47,000 a second. CayleyPy's own throughput is 0.8 to 1.4
  million a second on an H100, with a plain network and very large batches.
- **Our network size is in the published range** (3.3M against 4M for CayleyPy's 4×4×4), while
  it has to hold three sizes.
- **The published 4×4×4 results rest on beams of 65,000 to 16.8 million cubes.** Ours so far:
  85 of 100 at width 16,384 after 605M positions (§14). A solver for a phone needs the same
  cubes at a width of a few thousand, which nobody reports; the flow network's 100% at width
  4096 (mean 64 moves) is the nearest.
- **Solution lengths** near 49–51 moves on the 4×4×4 need the widest beams; at narrow widths 60
  to 65 moves are the published level.

### The phone app on the joint network: tries and default widths (Dec 29)

The iPhone app (`ios/`) now runs `scramble234` for the 2×2×2, 3×3×3 and 4×4×4, with a menu for
the size. Decisions that replace something that worked before:

- **The app and its tools use the joint network only.** `cube_fixtures`, `convert_coreml.py` and
  `make_model.sh` were rewritten for the brick network; the path for the sticker networks
  (`rubiks_best_t2`, `cube2_pilot`) is gone from them. The checkpoints stay.
- **Views and tries are part of the library**, not of the benchmark: `CubeViews` in
  `src/games/ncube.rs` (the 24 views of a cube, and a view's solution mapped back to the cube
  move by move) and `beam_solve_views` in `src/games/rubiks_beam.rs` (a cube's next view only
  while it is unsolved). `bench_rubiks` has `tries<k>` for it beside `views<k>`. Not for
  `FreeCube4`: a view may turn a layer that cube has no move for.
- **The phone's solver is the lab's beam** (per-cube mass, ranking by the parent, only kept
  cubes evaluated and remembered) and tries up to 24 views. Its own cube is the cube in the
  hand, where every layer turns; `NetCube` turns it into the network's cube and a solution back.
  With "middle turns" off, a 3×3×3 solution turns the two faces beside a middle layer instead.

**The retry scheme run, not computed** (`tries<k>`; evaluations of all tries, per cube):

2×2×2, 10,000 cubes (seed 7), 30 moves, `policy`: width 1 solves 9972 at the first try and all
with a second (13.5 evaluations, 13.5 moves); width 2 solves all at once (23.4, 12.2 moves).

3×3×3, 1000 cubes (seed 7), 100 moves, `policy:mass0.35` (`tries3_100.jsonl`):

| width | first try | within 24 tries | tries, mean | tries, most | evaluations | moves |
|---|---|---|---|---|---|---|
| 4 | 115 | 942 | 7.45 | 24 | 1317 | 35.2 |
| 8 | 264 | 997 | 4.07 | 24 | 1299 | 35.0 |
| 12 | 386 | 1000 | 2.75 | 21 | 1289 | 34.4 |
| 16 | 492 | 1000 | 2.13 | 13 | 1323 | 35.1 |
| 24 | 642 | 1000 | 1.56 | 10 | 1401 | 34.2 |
| 32 | 771 | 1000 | 1.30 | 5 | 1468 | 34.2 |
| 48 | 908 | 1000 | 1.10 | 3 | 1701 | 33.0 |
| 64 | 970 | 1000 | 1.03 | 3 | 1943 | 31.5 |
| 96 | 997 | 1000 | 1.00 | 2 | 2481 | 28.8 |

Counted in evaluations the cost is flat from width 8 to 16 (about 1300) and grows above. A
limit of 60 or 45 moves instead of 100 changes it by 2 to 6% (width 16: 1343 and 1403) for
solutions 1 to 3 moves shorter; the limit stays at 100.

4×4×4, 100 cubes (seed 3), 200 moves, `parent0.0307:mass0.35` (`tries4_<width>.jsonl`):

| width | first try | within 24 tries | tries, mean | evaluations | moves |
|---|---|---|---|---|---|
| 512 | 4 | 75 | 10.31 | 1359k | 125.8 |
| 1024 | 9 | 87 | 8.44 | 2037k | 117.1 |
| 2048 | 20 | 99 | 6.13 | 2377k | 119.3 |
| 4096 | 39 | 100 | 3.07 | 2156k | 124.9 |
| 8192 | 55 | 100 | 1.97 | 2538k | 124.9 |
| 16,384 | 77 | 100 | 1.31 | 2838k | 118.2 |

Tries are the mean over the solved cubes; an unsolved cube costs all 24. Computed from
`views4_all` beforehand, width 4096 came to 2374k with 100 solved: the run is the same result
within the order of the views. The most tries a cube needed: 21 at 4096, 9 at 8192, 3 at
16,384.

**A narrow beam is paid per call of the network, not per evaluation.** The phone's network
takes batches of 16 cubes at least, so a step of a beam of 4 costs what a step of 16 costs.
The Swift solver on the Mac, one cube after the other as the app runs it, Core ML on the GPU
as on the phone (`testWidths`, the fixtures' cubes: 100, for the 4×4×4 10; nothing else on the
GPU):

| 2×2×2 width | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| ms per cube | 9 | 8 | 8 | 7 | 7 | 8 |
| turns | 13.7 | 12.2 | 11.7 | 11.3 | 11.0 | 10.9 |

| 3×3×3 width | 8 | 16 | 24 | 32 | 48 | 64 | 96 | 128 | 192 | 256 |
|---|---|---|---|---|---|---|---|---|---|---|
| tries | 4.08 | 2.21 | 1.57 | 1.24 | 1.07 | 1.02 | 1.00 | 1.00 | 1.00 | 1.00 |
| evaluations | 1290 | 1425 | 1451 | 1392 | 1609 | 1826 | 2374 | 2988 | 4189 | 5447 |
| ms per cube | 171 | 74 | 51 | 35 | 28 | 24 | 26 | 25 | 34 | 35 |
| turns | 34.4 | 35.5 | 35.4 | 34.8 | 32.4 | 30.7 | 27.8 | 26.7 | 25.5 | 25.2 |

| 4×4×4 width | 1024 | 4096 | 16,384 |
|---|---|---|---|
| solved of 10 | 8 | 10 | 10 |
| tries | 11.4 | 4.2 | 1.2 |
| evaluations | 2233k | 3028k | 2561k |
| s per cube | 13.2 | 16.4 | 14.3 |
| evaluations per second | 169k | 184k | 179k |
| peak memory of the process | 0.29 GB | 0.32 GB | 0.41 GB |

- On the 3×3×3 the least evaluations (width 8 to 16) take three to seven times the least time
  (width 64 to 128): few steps count for more than few evaluations. The Swift tries agree with
  the lab's (width 16: 2.21 against 2.13; 64: 1.02 against 1.03), so float16 on the GPU costs
  no solves that 100 cubes could show.
- On the 2×2×2 every width up to 32 takes the same time, and a wider beam gives shorter
  solutions for nothing.
- On the 4×4×4 the network runs as fast at every width, so there evaluations are time; ten
  cubes say nothing about which width is cheapest, the lab's 100 do.

**The app's defaults and slider ends:**

| cube | default width | slider | why |
|---|---|---|---|
| 2×2×2 | 16 | 1 to 256 | as fast as width 1, 11.0 turns instead of 13.7, no second try |
| 3×3×3 | 64 | 4 to 1024 | least time; 97% at the first try, all 1000 within 3 |
| 4×4×4 | 4096 | 1024 to 16,384 | the least evaluations of the widths that solve all 100 (2156k; 8192: 2538k, 16,384: 2838k); narrower leaves cubes unsolved (2048: one, 1024: 13, 512: 25) |

One cube of 100 between widths 2048 and 4096 is within chance, and so is 2156k against
2377k; what the table shows is a cost that grows slowly above 4096 and cubes left unsolved
below it.

The upper end of the 4×4×4: a try at 16,384 takes up to 3.3M evaluations, 18 s on the Mac at
0.41 GB. An iPhone SE (A13) is estimated four to eight times slower: one to three minutes for
such a try, one to two minutes for a 4×4×4 on average at the default (2.2M evaluations), and
two to four minutes for a cube that width 1024 leaves unsolved (24 tries, 4.9M). **Not
measured on the phone**, neither speed nor memory: the app was built for the phone but could
not be installed while it was locked. The app's status line shows the evaluations and seconds
of every solve, which gives the speed at the first solve there.

**Core ML answers wrongly on some compute units.** With `.all` (the Neural Engine in play)
the Mac computes batch size 64 wrongly for every cube of every size, without an error: the
3×3×3 at width 64 solved 0 of 100 there, and 100 of 100 on the GPU and on the CPU. With the
Neural Engine alone batch 16 fails with an exception. The app uses the GPU, where all nine
batch sizes match the Rust network (`testNetworkMatchesRust`, now over every batch size; the
tests default to the GPU). The phone's GPU is another one and unchecked, so loading a network
now compares the answers of all batch sizes and reports a difference instead of solving.

**A second fault found by the tests:** Core ML's outputs of a prediction were freed only when
the whole search returned. A 3×3×3 test run of 100 cubes ended in "Failed to allocate memory",
on a Mac short of memory, and a long 4×4×4 search could have done the same on a phone. Each
prediction now frees its outputs at once (`CoreMLEvaluator`); the test passes on all three
sizes under the same load.

## 17. Structure for bigger cubes: piece groups, and what the solutions do (Dec 29 to 30)

Branch `cube-solution-analyzer`, from main. The question: the published learned solvers stop at
the 5×5×5 (an ensemble of 69 networks at a beam of 16.8 million; the 6×6×6 at 2 of 6, §16), and
our 4×4×4 already costs a phone about 2 million evaluations. Is there structure between the human
recipe and a wide beam on a weak next-turn signal that a solver could use?

### What is published (search of Dec 29)

Read in the sources: Korf's macro table (AAAI-82: 238 macros found by search, no search at solve
time, about 90 moves on the 3×3×3, an order of the pieces chosen by a rule); CayleyPy's NeurIPS
version (6×6×6: 2 of 6, over 200 moves, "may require a larger size of the model and beam
width"); the Kaggle Santa 2023 winners (hand-designed stages, three-piece sequences found by
bidirectional search, the longest 14 moves; 454 moves on the 10×10×10, 4719 on the 33×33×33).
Summarised from the papers' text: macros chosen for changing few variables (Allen et al. 2021,
3×3×3, 378 moves), learned subgoals a few moves ahead (kSubS, AdaSubS; 3×3×3, trained on
reversed scrambles), Demaine et al. 2011 (n²/log n moves by fixing many groups with one shared
sequence). **No published learned solver was found that handles the 5×5×5 or larger by stages,
subgoals or sub-puzzles.**

Added Jan 1 (read in full by a fetch of both pages): the CayleyPy paper on big cubes
(arXiv 2502.13266v1) never names commutators and says nothing on cubes beyond the 5×5×5. Its
companion (CayleyPy RL, arXiv 2502.18663v2, section 1.5) does, once: it files the Santa 2023
winners' methods under moves of "small support" (sequences that change few pieces, known to
cubers as commutators), used in a beam search ranked by the count of pieces out of place, and
marks them as not general across puzzles. Our sequences as moves are that idea with a learned
policy in place of the count. From a search summary only, not read: the first-place write-up
says a cycle of three pieces costs at least 8 moves, so the puzzle is first brought near solved
with single moves and short sequences and the cycles finish it. The rules' text was not read.

### Piece groups (`src/games/cube_groups.rs`, `bench_rubiks groups=2-15`)

Computed from the cube's bricks and moves alone. Two bricks are in one group when moves and
turns of the whole cube take one to the other's place; no move mixes two groups. Decision: the
whole cube's turns are counted in, because our cubes hold one layer per axis still and the
corner that never moves on an even cube would otherwise be a group of its own.

| Type | Where | Bricks | Ways to sit | Look-alikes | Odd under a turn of | First at n |
|---|---|---|---|---|---|---|
| corner | three faces | 8 | 3, sum kept | 1 | a face | 2 |
| middle edge | two faces, middle layer | 12 | 2, sum kept | 1 | a face | 3 |
| middle centre | one face, dead centre | 6 | 1 | 1 | nothing | 3 |
| edge | two faces, off the middle | 24 | 1 | 1 | its own layer | 4 |
| diagonal centre | one face, one layer both ways | 24 | 1 | 4 | a face | 4 |
| cross centre | one face, one layer and the middle | 24 | 1 | 4 | a face, its layer | 5 |
| oblique centre | one face, two layers | 24, two mirror groups | 1 | 4 | a face, both layers | 6 |

Groups per size: 1, 3, 3, 6, 7, 11 for n = 2 to 7; 21 at n = 10; 51 at n = 15. Tested: the
7×7×7 has all seven types, even cubes from 6 on have four, no size up to 15 has another; a type
has the same bricks, ways to sit, twist sum and look-alikes at every size (2 to 11). Parities
that go together: corners with the (middle) edges on odd cubes, none on even cubes.

### The analyzer (`src/games/cube_paths.rs`, `bench_rubiks analyze=<results>`)

Beam steps of `bench_rubiks` now record each cube's shortest solution (`paths`). The analysis
needs no network: a solution undone gives the cube it solves. Decisions:

- **Bricks count in place however the whole cube is held** (the best of the 24 ways). In the
  cube's own frame a move of a held layer (`D`, `L`, `B` on the 4×4×4, a quarter of its moves)
  shows as three layers out of place.
- **Two yardsticks.** The bricks in place stand beside random walks back to the solved cube of
  the same lengths, made like the scrambles of training (8 per solution): every path that ends
  solved has all bricks in place at the end. The stretches of moves stand beside each solution's
  own moves in a shuffled order (8 orders): the 4×4×4 solutions turn inner layers in 67.5% of
  their moves (evenly drawn: 50%), so short patterns of inner turns come by chance more often
  than in evenly drawn walks.
- **A stretch of moves is known by what it changes**: played on the solved cube, the bricks out
  of place; "few" is at most half of what one turn moves. Stretches are compared as layer turns
  (a held layer's move leaves the whole cube turned, `Words`), and turned, mirrored or undone
  count as one kind.

### What the joint network's solutions do (`scramble234`, fully scrambled cubes)

Files `paths3.jsonl`, `paths3_narrow.jsonl` (1000 cubes, seed 11), `paths4_4096.jsonl` (100
cubes, seed 3) in `checkpoints/`. "Few-brick stretch": 2 to 16 moves that change at most 4
bricks (3×3×3) or 6 (4×4×4).

| Cube, beam | Moves | Solutions with a few-brick stretch | Shuffled | Moves that lie in one | Shuffled | Moves after one |
|---|---|---|---|---|---|---|
| 3×3×3, 16 with tries | 34.8 | 17.3% | 0.3% | 5.5% | 0.1% | 6.3 |
| 3×3×3, 48 with tries | 33.1 | 15.2% | 0.2% | 5.2% | 0.0% | 7.7 |
| 3×3×3, 160 | 25.9 | 6.4% | 0.1% | 2.6% | 0.0% | 3.5 |
| 3×3×3, 2048 | 21.3 | 0.2% | 0.1% | 0.1% | 0.1% | 0 |
| 4×4×4, 4096 with tries | 124.9 | 95% | 15.4% | 16.3% | 0.7% | 27.5 |

- **The network finishes with commutators when the beam is narrow.** On the 3×3×3 almost all
  such stretches cycle three edges (`U L 2F' L' U' L 2F L'`, 8 moves). A wide beam finds
  shorter direct ways and they vanish.
- **On the 4×4×4 a sixth of all moves lies in such stretches, late in the solution.** The most
  frequent is `2U 2L 2U' 2L'` and its twin with one layer turned the other way: four moves of
  two inner layers that change six centres and nothing else, 233 times in 100 solutions
  against 15.6 in the shuffled orders. There are 206 kinds in all, up to 16 moves long; the
  twelve most frequent change centres only. The first hundred moves of a solution are not
  explained by them.
- **"Set up, act, undo" recurs far above chance** on both sizes: the ten most frequent kinds of
  four-move stretches are 7 to 10% of all, against 1.2 to 1.5% in the shuffled orders.
- **No clean stages, but an early rough order on the 4×4×4.** 96 moves before the end 51% of
  the corners, 32% of the edges and 44% of the centres are in place (random walks: 24, 14,
  33), 32 moves before the end 71, 51 and 53%. On the 3×3×3 the lead over random walks is
  smaller and later (8 moves before the end: corners 52% against 33).
- **"In order for good" says little on these sizes.** Every move of the 4×4×4 moves edge
  bricks, so edges can only come into order with the last move, and which of corners and
  centres is earlier only tells a last face turn from a last inner turn. The corners are in
  order 5.0 moves before the end (random walks 1.0). The measure is built for cubes with more
  groups.
- **The network does not know a stretch as a unit** (`analyze=paths4_4096 model=scramble234`).
  Of the 4×4×4 solutions' moves, the ones inside a few-brick stretch are the policy's first
  choice as often as the others (61.7% against 61.9%, mean probability 0.47 against 0.37), and
  the move that begins a stretch less often (41.5%, 0.25). The stretches carry 16.4% of the
  paths' `-ln p` for 16.3% of the moves: a ranking by policy pays for them like for any other
  move. The value rises with 57% of the solutions' moves (3×3×3 at width 16: 67%), inside and
  outside the stretches alike; a solution of 125 moves for a cube perhaps 50 from solved gets
  nearer with about 70% of its moves at best, so this is a mediocre value, not a blind one.
- **Consequence for stretches as beam moves.** A stretch has no prior, and its path costs the
  policy as much move by move, so a stretch offered as one move can only gain from skipping
  three rankings (estimated at most 5 cubes of 100 at width 4096) or from being ranked by the
  value of its result, which is the network's weak side and costs an evaluation per stretch.
  Not built; open whether to train the network to choose stretches (stretches as steps of the
  scrambles, with outputs of their own).
- **Limits of the sample**: 100 solutions of the 4×4×4 (12,488 moves) carry the group curves
  and the four-move kinds; kinds of five moves and more come 10 to 33 times and are not
  counted reliably. One network, one beam setting per row.

## 18. k-sequences: which exist, and which a search finds (Dec 30)

The idea under test (the user's): make the unit of scramble training and of the beam a
*k-sequence*, `k` turns as one move, where a turn is the 1-sequence. A sequence has two numbers:
`k`, its turns, and `D`, the bricks it takes out of place on a solved cube, however the cube is
held after it. Low `D` is what lets a late solution fix a few bricks without undoing the rest.
The sequences must come from a computation, not from a tutorial.

`bench_rubiks cube=3 slices=1 sequences=8 parts=3 longest=16
known=experiments/cube3_known_sequences.txt` ([`cube_sequences.rs`](../../src/games/cube_sequences.rs)),
no network, 3 minutes. The kinds are in `checkpoints/sequences3.tsv`.

### How the survey works, and its decisions

- **A sequence is known by its effect**, what it does to the solved cube. Effects that are images
  of one another (the cube turned or mirrored, the sequence undone) are one *kind*. The number of
  effects of a kind is the number of moves it would add to a move set.
- **What can exist is computed, not typed in.** Every arrangement of up to four bricks out of
  place is tried and kept if the moves can reach it. That is decided by a stabilizer chain of the
  group the moves generate (Schreier–Sims), which needs nothing but the moves. Its check: it counts
  3,674,160 cubes for the 2×2×2 and 43,252,003,274,489,856,000 for the 3×3×3.
- **Three searches are compared with it:** every sequence up to 8 turns (2.4 billion, one per
  effect where same-axis turns and undoings tell); commutators `A B A' B'` of parts up to 3 turns
  between setups, up to 16 turns in all; and two of those in a row.
- **Commutators are built from the layers that turn**, not from the cube's own moves. A move of a
  held layer leaves the whole cube turned, so the undoing would turn another layer and the bricks
  would not return.
- **`k` counts quarter turns of the 18 moves**: a half turn is 2, a middle-layer turn is 1. A
  tutorial that turns faces only counts a middle-layer turn as 2.
- **"Few" is `D ≤ 4`**, half of the 8 bricks one turn changes.

### What exists on the 3×3×3

| D | Kinds | Effects | What they are |
|---|---|---|---|
| 1 | 0 | 0 | No brick changes alone |
| 2 | 7 | 122 | Two edges flipped (4 kinds), two corners twisted against each other (3) |
| 3 | 45 | 2,880 | Three edges in a cycle (27), three corners in a cycle (15), three corners twisted (3) |
| 4 | 1,040 | 59,172 | Two swaps, a swap of corners with a swap of edges, cycles with a twist, four flipped or twisted, four centres |

### What the searches find

| D | What changes | Kinds | Up to 8 turns: kinds, shortest | Commutators with setups: kinds, at most | Two in a row: kinds, at most | None |
|---|---|---|---|---|---|---|
| 2 | two corners twisted | 3 | 0 | 0 | 3 · 14 | 0 |
| 2 | two edges flipped | 4 | 0 | 0 | 4 · 14 | 0 |
| 3 | three corners twisted | 3 | 0 | 0 | 3 · 18 | 0 |
| 3 | three corners in a cycle | 15 | 3 · 8 | 15 · 8 | 15 · 8 | 0 |
| 3 | three edges in a cycle | 27 | 14 · 6 | 27 · 6 | 27 · 6 | 0 |
| 4 | four centres, two swaps | 1 | 1 · 6 | 1 · 6 | 1 · 12 | 0 |
| 4 | corners: a cycle with a twist, one twisted | 123 | 0 | 0 | 123 · 14 | 0 |
| 4 | two corners twisted and two edges flipped | 52 | 0 | 0 | 0 | 52 |
| 4 | corners: two swaps | 62 | 0 | 0 | 62 · 14 | 0 |
| 4 | corners: two swaps with a twist | 62 | 2 · 8 | 51 · 8 | 62 · 12 | 0 |
| 4 | four corners twisted | 12 | 0 | 0 | 12 · 16 | 0 |
| 4 | a swap of corners and a swap of edges | 276 | 0 | 0 | 0 | 276 |
| 4 | edges: a cycle with a flip, one flipped | 177 | 0 | 171 · 12 | 177 · 12 | 0 |
| 4 | edges: two swaps | 170 | 12 · 6 | 170 · 8 | 170 · 8 | 0 |
| 4 | edges: two swaps with a flip | 87 | 10 · 8 | 87 · 8 | 87 · 8 | 0 |
| 4 | four edges flipped | 18 | 1 · 8 | 0 | 18 · 12 | 0 |

- **Three levels of knowing.** What exists is exact for `D ≤ 4`. The shortest sequence is exact
  for the 43 kinds that have one of up to 8 turns. For the others a length in the table is one
  that was found, an upper bound: two edges flipped take 9 to 14 turns, not 14.
- **Up to 8 turns the list is complete: 43 kinds, 2,550 effects.** No sequence of up to 8 turns
  changes one or two bricks. The shortest are 6 turns: `U U 2R U U 2R'` (three edges),
  `2U 2U 2R' 2U 2U 2R` (four centres), `2U 2U 2R' 2U 2U 2R'` (two swaps of edges).
- **Commutators are nearly all of the short ones:** 42 of the 43 kinds. The one they miss is
  `U 2R U 2R U 2R U 2R` (four edges flipped, 8 turns), which is one step four times, not a
  commutator. In 8 kinds the full search has a shorter sequence than the commutator (7 or 8 turns
  against 8 to 12).
- **With setups the commutators are complete for the three-cycles** (all 42 kinds of three edges
  or three corners) and reach 480 of the 1,040 kinds of four bricks.
- **Flips and twists in place were found as two commutators in a row**, in at most 14 turns. No
  single commutator of parts up to 3 turns makes one; with a longer part one does (the tutorial's
  two twisted corners is `A U A' U'` with an `A` of 8 turns), so this is a limit of the bounds.
- **One family no commutator makes, at any length:** a swap of two corners with a swap of two
  edges (276 kinds). It is an odd rearrangement of each group and a commutator is even, so it is
  a single turn together with an even effect.
- **One family is not reached within these bounds:** two corners twisted with two edges flipped
  (52 kinds). It is even, so longer parts or more than two in a row would make it.
- **`D` of 5 to 7 is not surveyed.** Such sequences exist and are short: `R U R' U'` is (4, 7).

### Tutorial sequences looked up

Typed in from memory, so a sequence may differ from a given tutorial's by a closing turn of the
top layer (J and Z got one, without it they change 6 bricks). The survey computes `k`, `D` and what
changes, and the last column is the length the survey has for the same kind.

| Sequence | Turns (faces only) | D | What changes | In the survey |
|---|---|---|---|---|
| Right-hand moves `R U R' U'` | 4 | 7 | two corner swaps, three edges | no: not few bricks |
| Edge into the middle layer | 8 | 8 | three corners, five edges | no: not few bricks |
| Yellow cross `F R U R' U' F'` | 6 | 7 | two corner swaps, three edges | no: not few bricks |
| Turn yellow corners (Sune) | 8 | 7 | two corner swaps, three edges | no: not few bricks |
| Place yellow corners, Niklas | 8 | 3 | three corners | yes, 8 (also among all short ones) |
| Yellow edges `F2 U L R' F2 L' R U F2` | 10 (12) | 3 | three edges | yes, 10 |
| Three corners (A) | 12 | 3 | three corners | yes, 12 |
| Edges across (H) | 12 (20) | 4 | two swaps of edges | yes, 12 |
| Edges side by side (Z) | 14 (22) | 4 | two swaps of edges | yes, 12 |
| Two corners twisted | 18 | 2 | two corners twisted | as two in a row, 16 |
| Two edges flipped | 14 (20) | 2 | two edges flipped | as two in a row, 14 |
| T, J, Y | 15 to 17 | 4 | a swap of corners and one of edges | no: odd |
| Four centres swapped (a pattern) | 12 | 4 | four centres | yes, 6 |

- **Every tutorial sequence that changes few bricks evenly is recovered**, at the tutorial's
  length or shorter: the three-cycles and double swaps as one commutator with a setup, the flips
  and twists as two in a row.
- **The early steps of a beginner's method are not low-`D` sequences.** They change 7 or 8
  bricks, as many as a turn. What they keep is the part already solved, not the whole cube. `D`
  on a solved cube does not see that, so the survey says nothing about the first phases of a
  solution, where the 4×4×4 solutions of §17 spend most of their moves.

### What it means for a move set

- **Size.** Every kind with a sequence of up to 8 turns: 43 kinds, 2,550 moves beside the 18
  turns. The 6-turn kinds alone: 4 kinds, 78 moves. Three-cycles only, up to 8 turns: 17 kinds,
  1,224 moves.
- **"Complete" depends on the question.** As single moves the set is complete up to a length and
  open above it. As a set to build from it is complete for everything even: the three-cycles
  make every even rearrangement in two or more steps, and the single turns supply the odd ones.
- **Not measured:** whether a network learns to choose among such moves. The larger cubes are
  in §19.

## 19. k-sequences on the 4×4×4 and larger: how the set grows (Dec 30)

The question (the user's): can the choice "every effect on up to three bricks" (`D ≤ 3`) go on
for `n ≥ 4`, or does the set explode? And which other rule could choose sequences without
knowledge of the cube?

`bench_rubiks cube=4 sequences=8 parts=3 longest=18 bricks=3`, 16 minutes, kinds in
`checkpoints/sequences4.tsv`; the same with `cube=5` and `cube=6` (`sequences=5`, `longest=14`),
and the count alone for the 7×7×7. The survey command now takes sizes up to 15.

### What changed in the survey for cubes with look-alike centres

- **An effect is what one sees**, the colours of the solved cube after the sequence. Which of
  four centres of a colour sits where does not count.
- **What exists** is decided with the moves together with the swaps of two look-alike bricks,
  which nobody sees. The check: the chain counts 7.07e53 for the 4×4×4, its known number of
  sticker arrangements with one corner held, and twice that with the unseen swaps.
- **Setups are tried on sticker effects**, look-alikes counted: a setup keeps the number of
  bricks moved but may change how many of them one sees. Three centres in a cycle show as three
  out of place, as a swap of two (two of the three have one colour), or as nothing.
- **Two fixes from this work**, both without effect on §18, whose table the rerun reproduces
  line by line: two sequences in a row are now joined as the cube's own moves (joined as layer
  turns, the second was wrong where the first moves the corner the cube holds still), and the
  shortest pair is kept every time (it depended on the order of the threads).
- **Kinds are counted up to the way the cube is held** too, and the two mirror groups of
  oblique centres go by one name, since a kind holds the mirror images.

### The set grows with the square of the size

| Size | Effects on ≤ 3 bricks | Kinds | With a sequence | Without | Mean turns |
|---|---|---|---|---|---|
| 3×3×3 | 3,002 | 52 | 3,002 | 0 | 10.0 |
| 4×4×4 | 9,392 | 220 | 8,024 | 1,368 | 10.2 |
| 5×5×5 | 12,926 | 308 | 12,650 | 276 | 9.9 |
| 6×6×6 | 22,116 | 510 | 20,472 | 1,644 | 9.8 |
| 7×7×7 | 28,450 | 668 | not searched | | |

- **Every group of 24 bricks brings the same list**, whatever the size:

  | Group | Effects on ≤ 3 bricks | Of them |
  |---|---|---|
  | 24 centres (4 of each colour) | 2,800 | 2,560 cycles of three, 240 swaps seen |
  | 24 outer edges | 4,324 | 4,048 cycles of three, 276 swaps |
  | 12 middle edges (odd sizes) | 1,826 | 1,760 cycles of three, 66 two flipped |
  | 8 corners, odd sizes | 1,176 | 1,008 cycles, 168 twists in place |
  | 8 corners, even sizes | 2,268 | the same and 1,092 with a swap |

  The number of groups grows: `⌊(n−2)/2⌋` of outer edges and `⌊(n−2)²/4⌋` of centres. That gives
  the table above exactly, about 64,000 for the 10×10×10 and 147,000 for the 15×15×15
  (computed from the list, not counted).
- **The sequences are the same with other layer numbers.** `U 2L U' 2R' U 2L' U' 2R` swaps two
  centres on the 4×4×4; on the 5×5×5 `U 2L U' 3R' U 2L' U' 3R` does it in the next ring, on the
  6×6×6 `U 3L U' 3R' U 3L' U' 3R` in the inner one. The same holds for the edges
  (`U L 2D L' U' L 2D' L'`, then `3D`).
- **The shortest sequence for three or fewer bricks is 8 turns on the 4×4×4** (6 on the
  3×3×3). That is exact: all 23.7 billion sequences of 8 turns were tried, and the 2,256 effects
  they have are the ones the commutators find at 8. On the 5×5×5 and 6×6×6 the shortest *found*
  is 8 as well, 6 for the middle edges of the 5×5×5; all sequences were not tried there.
- **Lengths:** 8 turns for a quarter of the effects, 10 for nearly half, 12 to 18 for the rest.
  Above 8 they are lengths that were found, upper bounds.

### What has no sequence here: the single swaps

A swap of two outer edges alone, a swap of two corners alone (even sizes, where the centres
hide the other half of it), and a corner swap with a third corner twisted: 1,368 effects on the
4×4×4. Each is an odd rearrangement of its group. A commutator is even on every group, and so
are any number of them in a row: no search here can find them, at any bound. They are one
quarter turn of an inner layer (or of a face) together with an even effect. As single moves
they would have to come from elsewhere, for example from solving that one position with the
solver we have.

### Short sequences that change more than three bricks

`bench_rubiks cube=4 sequences=7 bricks=6 exist=0`: every sequence of up to 7 turns on the
4×4×4 that changes up to six bricks.

| Bricks changed | 4 turns | 6 turns |
|---|---|---|
| 4 | 0 | 48 |
| 6 | 96 | 1,488 |

- **All 1,632 are two cycles of three centres**, like `2U 2L 2U' 2L'`. Nothing of up to 7 turns
  changes few bricks of any other group.
- **These are the stretches the solver's own solutions use most** (§17: 233 of 546 uses were two
  such four-turn kinds). They move six centres in 4 turns; a `D ≤ 3` sequence moves three in 8.
  A rule that stops at three bricks leaves out the cheapest tool for the group that holds most
  bricks of a large cube.

### What it means for choosing the set

- **`D ≤ 3` does not explode, but it is no list for a network's outputs from the 4×4×4 on:**
  9,392 beside 24 turns, about `700·n²` in general. It can stay a *rule*: any three bricks of
  one group. An output for it would be computed from the three places, as a turn's output is
  computed from its layer today.
- **The rule needs the parity turns beside it.** On even sizes the single swaps stay with the
  single turns.
- **Other rules that use no knowledge of the cube, for comparison:**
  1. *Shortest only*: the effects with a sequence of the least length (8 turns: 2,256 on the
     4×4×4). The search supplies the setup turns.
  2. *One group*: every sequence that changes bricks of one group only, whatever their number:
     the cycles of three as a rule, and the short ones a full search finds. Of the three it is
     the one that keeps both the cycles of three and the four-turn centre sequences above. It
     needs a limit on the turns (next table): without one it is far larger than `D ≤ 3`.
  3. *By use*: the stretches that the solver's own solutions contain (§17), most used first.
- **A rule "put a brick home with a cycle of three" does not solve every cube alone.** Half of
  all positions are odd (on the 3×3×3 too) and need one single turn first, which a search or a
  network has to choose. The claim made before this survey left that out.
- **One group, counted** (`sequences=8 bricks=7 exist=0` on the 3×3×3, `sequences=7` on the
  4×4×4; every sequence tried, effects on up to seven bricks, by the piece groups they change):

  | Effects that change one group only | 3×3×3 | 4×4×4 |
  |---|---|---|
  | up to 4 turns | 104 | 96 |
  | up to 6 turns | 2,198 | 1,632 |
  | up to 7 turns | 6,626 | 1,632 |
  | up to 8 turns | 48,710 | not counted |
  | for comparison, `D ≤ 3` at any length | 3,002 | 9,392 |

  On the 3×3×3 every effect on up to three bricks lies in one group anyway, so the rule only
  adds: effects on 4 to 7 bricks of one group (1,326 / 13,584 / 10,352 / 22,224 up to 8 turns).
  The four-turn ones are the commutators of two single turns that stay in one group:
  `U 2R U' 2R'` (five edges in a cycle, 96 effects) and `2U 2F 2U' 2F'` (six centres, 8) on the
  3×3×3, `2U 2L 2U' 2L'` (six centres, 96) on the 4×4×4. Effects that change two groups: 19,272
  up to 8 turns on the 3×3×3, 2,496 up to 7 turns on the 4×4×4.
- **Four bricks are no option for a list:** 322,676 effects in 7,185 kinds on the 4×4×4
  (counted, not searched), 34 times the set for three.
- **Not measured:** any of these in training or in the beam.

## 20. Sequences as moves: the four-turn set in training and search (Dec 30)

The first test of §19's sets in the network: the four-turn one-group set as extra moves, trained
like `scramble234` and compared with it. Option `sequence_moves=1` in `train_rubiks`,
`bench_rubiks` and `docker/cube-scramble`.

### What is built

| Cube | Turns | Sequences as moves | What they do |
|---|---|---|---|
| 2×2×2 | 6 | none | it has one piece group, so the rule selects nothing there |
| 3×3×3 (`SequenceCube3`) | 18 | 104 | `U 2R U' 2R'`: five edges in a cycle (96); `2U 2F 2U' 2F'`: two cycles of three centres (8) |
| 4×4×4 (`SequenceCube4`) | 24 | 96 | `2U 2L 2U' 2L'`: two cycles of three centres |

- **The set is computed, not listed:** every commutator `A B A' B'` of two layer turns whose
  effect changes bricks of one piece group only, one per effect on the stickers
  (`one_group_commutators`). A test checks it against the full search of §19: on the 4×4×4 these
  are all 96 one-group effects of up to four turns; on the 3×3×3 104 of 116 (the other 12 change
  eight edges and are no commutators of two turns; §19's 104 counted up to seven bricks).
- **A sequence is one move of the cube**, after the turns in the move list, in pairs like the
  turns (`A B A' B'` and `B A B' A'` undo each other). So the scramble walks, the beam search,
  the games and the views use it through the code they already had.
- **A sequence counts as its four turns wherever turns are counted:** a scramble's depth and its
  value label, a game's and a beam's budget, a solution's length. So budgets and lengths compare
  with a network that has turns only.
- **Scrambles:** a share of a walk's steps is a sequence in place of a turn
  (`sequence_share=0.15`); its label is the sequence that undoes it. The benchmark's cubes are
  scrambled with single turns only, the same cubes as before.
- **Network:** the brick network gets a second set of output weights, computed from the
  positions and directions of the two layers a sequence turns (`sequence_fc1`, `sequence_fc2`,
  the last one starting at zero), as a turn's weights are computed from its layer's. The same
  small network serves every size, so nothing is a list per size.
- **In the benchmark** a solution is reported turn by turn, without a turn beside its undoing,
  with the share of its moves that were sequences.

### Decisions to know about

| Decision | Why | What it costs |
|---|---|---|
| No sequence outputs in the candle network (libtorch only) | the iOS app is not part of this test | such a network cannot run in the app until that is built |
| `sequence_share=0.15`, not tuned | a walk of 50 turns then holds about 5 sequences among 29 turns | another share may teach them better or worse |
| The value counts a sequence as 4 turns | it is the length of the way back the label gives, as before | a cube after two sequences looks nearly solved and is labelled 8 turns: on scrambles of single turns the value's error is larger (below) |
| The 2×2×2 has no sequences | one piece group | none |
| The reference was trained by the trial trainer | it is the network in the app, with its snapshots per hour | equal learning per position was checked (§16); its speed was 140,000 against 161,000 positions a second, so the comparison is by positions and by minutes |
| MCTS with sequences only at an epoch's end, on few cubes (`eval_games=8`) | the run plays no games, and with 120 moves per cube the evaluation is slow (Mac: 207 s for 32 cubes per depth, 188 s for 8) | the MCTS score is a rough figure in this run |
| The trainer's own benchmark ranks by policy (`bench_ranking=policy`) | ranked by value mixed with policy it evaluates every child: 15 minutes per epoch on the Mac in place of 1 | its widths 8 and 16 do not compare with earlier runs' `mix0.4` |

### One measure for both kinds of network

A policy loss over 122 outputs does not compare with one over 18. `bench_rubiks walks=<n>`
measures any network on the same scrambles of single turns: the value's squared error, how often
the turn that undoes the last one is the first choice among the turns, and that turn's
cross-entropy among the turns; `walk_sequences=0.15` adds how often a sequence is undone. On
`scramble234` it gives what the run recorded at its end: 3×3×3 2.015 (recorded 2.014), 4×4×4
2.295 (2.296), value error 0.0049 (0.0048).

### Check on the Mac: 5 minutes from scratch, 16.4M positions each

| | Turns only | Sequences as moves, share 0 | Sequences, share 0.15 |
|---|---|---|---|
| 3×3×3 cross-entropy among turns | 2.348 | 2.347 | 2.360 |
| 4×4×4 cross-entropy among turns | 2.617 | 2.617 | 2.626 |
| 3×3×3 / 4×4×4 value error² | 0.0087 / 0.0082 | 0.0084 / 0.0082 | 0.0105 / 0.0156 |
| Policy given to sequences | – | 0% | 13% / 14% |
| A sequence within the first 5 turns is undone: first choice of all moves, 3×3×3 / 4×4×4 | – | – | 80% / 60% |
| The same, first choice among the sequences | – | – | 91% / 78% |
| A sequence at 6 to 10 turns, first choice among the sequences | – | – | 19% / 9% |
| A sequence later than 10 turns, among the sequences (by chance 1%) | – | – | 1 to 3% |
| 3×3×3, 8 and 12 turns, width 64 by policy: solved of 100 | 95, 43 | 96, 42 | 95, 45 |
| 4×4×4, 8 and 12 turns: solved of 100 | 92, 27 | 92, 34 | 90, 35 |
| Mean solution, 3×3×3 at 12 turns | 12.4 turns | 11.8 | 12.1 (7% of the moves sequences) |
| Seconds for the 3×3×3 at 12 turns (equal evaluations, 2,000 a cube) | 1 | 4 | 4 |
| Positions per second | 55,000 | 50,000 | 52,000 |

- The turns-only column repeats §16's reference (2.348 and 2.629 there), and share 0 equals it:
  the new moves change nothing by being there.
- With share 0.15 the turns are learned about as well in the same time, and the sequences near
  the solved cube are learned; deeper ones not yet, after 5 minutes. Solve rates are level. This
  check says the machinery works, nothing about what sequences are worth: that is the long run.
- **Equal width is not equal solving time.** A beam by policy evaluates the cubes it keeps, so
  the evaluations are equal; but every kept cube now has 121 or 119 children to turn and look
  up in place of 17 or 23, which is the 4 seconds against 1. A beam by value evaluates every
  child: 5 to 7 times the evaluations. The comparison therefore gives evaluations and seconds.
- Also checked: the new benchmark gives the reference's recorded result on its last snapshot
  (3×3×3, width 1024 by policy: 100 of 100, 22.1 turns, 20,000 evaluations a cube), so counting
  the budget in turns changed nothing for a cube with turns only; at width 117 by policy the
  mean is 25.7 turns where 25.9 was recorded, because lengths are now counted without a turn
  beside its undoing. An epoch's end with its evaluation, snapshot and a restart run through.

### The run on Vertex: `seq234` (from Dec 30)

| | |
|---|---|
| Settings | those of §16 (`docker/cube-scramble`), from scratch, plus `sequence_moves=1 bench_ranking=policy eval_games=8`; `sequence_share` 0.15 |
| Image | commit `8c63e68`, named by its digest `sha256:5c75d5e2…` (Google's registry answered "unknown" for the tag) |
| Job | `cube-sequences`, 822656317888921600, runner folder `gs://rosi-487402-mcts/runner-seq234` |
| Reference | `scramble234`: its hourly snapshots, their recorded benchmark and the `walks` measure of each (`checkpoints/scramble234.walks.txt`) |
| Comparison | `python3 -I experiments/cube_compare.py seq234 sequence_moves=1`: per hour both runs' positions, losses on the same scrambles of single turns, and the wide beams' solves, lengths in turns, evaluations and seconds |

The reference's hours hold fewer positions than a `train_rubiks` run's, so the table gives the
positions beside the hours (the smoke entry trained 136,000 to 145,000 positions a second with
sequences, where the turns-only run made 161,000 on the same machine).

**How to read it:**

- The reference alone moves from hour to hour between 83 and 96 of 100 on the 3×3×3 at width
  117 by policy, and between 2 and 10 of 40 on full 4×4×4 scrambles. Differences inside that
  scatter are level.
- Lengths compare on the width-1024 row of the 3×3×3, where both solve nearly every cube; means
  over different sets of solved cubes do not.
- Equal width is not equal solving time. At hours 1, 6, 12 and the end both snapshots are solved
  again on the idle Mac, the sequence network at the width whose seconds match the reference's.

**Smoke entry** (4 training minutes, image and machine as the run): `tch CUDA`, a line per size,
both epochs with their evaluation (62 s) and the trainer's benchmark (about 60 s), and
`seqsmoke.bench.log` with "% of the moves sequences" on the 3×3×3 and 4×4×4 rows. The wide
benchmark of one snapshot took 8 minutes (reference: 2.5), 341 s of them the 40 full 4×4×4
scrambles and 39 s the 3×3×3 at width 117 by value (21.9M evaluations, reference 5.9M).

**Hour 1** (`seq234_epoch001` against `scramble234_m0060`; 0.53 and 0.49 billion positions):

| | Turns only | With sequences |
|---|---|---|
| 3×3×3 cross-entropy among turns · last turn undone · value error² | 2.098 · 34.9% · 0.0057 | 2.133 · 34.2% · 0.0074 |
| 4×4×4 the same | 2.382 · 29.2% · 0.0060 | 2.403 · 28.9% · 0.0134 |
| Policy given to sequences, 3×3×3 / 4×4×4 | | 11% / 11% |
| 3×3×3 width 117 by value: solved, turns, evaluations per cube, L4 seconds | 30 · 31.3 · 59k · 17 | 5 · 36.8 · 218k · 51 |
| 3×3×3 width 117 by policy | 65 · 29.1 · 4k · 1 | 82 · 31.4 · 3k · 3 |
| 3×3×3 width 1024 by policy | 100 · 24.2 · 22k · 6 | 100 · 28.3 · 18k · 18 |
| 4×4×4 of 20 turns, width 2048 | 41 · 26.1 · 78k · 32 | 69 · 29.9 · 58k · 74 |
| 4×4×4 full, width 4096 (of 40) | 4 · 108.5 · 774k · 133 | 17 · 148.2 · 694k · 401 |
| Moves that are sequences: 3×3×3 at 1024 / 4×4×4 of 20 turns / full | | 16% / 15% / 4% |

- **By policy the sequence network solves more cubes with fewer evaluations**, most on the
  4×4×4: 17 of 40 full scrambles where the reference had 4 at hour 1 and never more than 10 in
  20 hours. On the L4 it takes three times the seconds for them: there the 120 children of a
  kept cube, not the network, set the time.
- **Its solutions are longer**: 4 turns on the 3×3×3 where both solve all cubes, 40 on the
  4×4×4 (over different cubes).
- **Its value is worse**, twice the error on the 4×4×4, and the beam by value falls from 30 to 5.
  Scrambles with sequences in them are further from "turns since solved" than scrambles of turns.
- **The turns are learned a little worse** (cross-entropy 0.02 to 0.035 higher), with 11% of the
  policy on sequences in positions where a turn was the last move.

The 3×3×3 again on the idle Mac, same 100 cubes, by policy (`checkpoints/eq_h01_{ref,seq}_c3.jsonl`).
The Mac's seconds follow the evaluations (5 µs each for both networks), unlike the L4's:

| Width | Turns only: solved · turns · evaluations per cube · s | With sequences |
|---|---|---|
| 32 | | 47 · 32.6 · 1k · 2 |
| 64 | | 71 · 31.0 · 2k · 4 |
| 117 | 71 · 29.7 · 4k · 2 | 83 · 31.3 · 3k · 9 |
| 256 | | 97 · 30.0 · 5k · 7 |
| 512 | | 98 · 29.1 · 9k · 6 |
| 1024 | 100 · 24.4 · 22k · 12 | 100 · 28.5 · 18k · 10 |
| 2048 | 100 · 23.2 · 41k · 20 | |
| 4096 | 100 · 22.1 · 77k · 36 | |

- **Solving at all:** with sequences 97 of 100 at 5,000 evaluations a cube; turns only 71 at
  4,000 and all at 22,000. The Mac's seconds below width 1024 are not steady enough to rank them
  (width 117 took longer than width 512).
- **Length, on the cubes both solve:** at width 1024 the sequence network's solution is longer
  on 78 of 100 cubes and shorter on 18 (28.5 against 24.4 turns). The reference at twice the
  evaluations gains another turn; the sequence network at half of them loses less than one.
- **Not separated yet:** whether the sequences as moves do this, or the scrambles with sequences
  in training. A beam that ranks by the policy's product also charges a sequence one step where
  four turns cost four, which lets longer solutions stay in the beam.

The 40 full 4×4×4 scrambles on the idle Mac, by policy, at most 200 turns
(`checkpoints/eq_h01_{ref,seq}_c4_<width>.jsonl`):

| Hour-1 network | Width | Solved of 40 | Turns | Evaluations per cube | Seconds |
|---|---|---|---|---|---|
| Turns only | 4096 | 4 | 136.0 | 785k | 179 |
| Turns only | 12,288 | 9 | 101.1 | 2,156k | 478 |
| With sequences | 1024 | 5 | 139.6 | 186k | 48 |
| With sequences | 4096 | 19 | 153.6 | 676k | 170 |

- **At equal time on the Mac the sequence network solves 19 where the reference solves 4**, and
  more than the reference at three times the evaluations (9). A quarter of the width gives it the
  reference's count (5 against 4) in a quarter of the time.
- **The solved cubes differ:** of the reference's 9 at width 12,288 the sequence network solves
  2 at width 4096, and 17 others. On those 2 its solutions are 17 turns longer (120 against 103).
- 19 here and 17 on the L4 for the same cubes and width: the two machines batch differently.

**Hour 3** (1.52 billion positions each; `seq234` · `scramble234`): 3×3×3 width 117 by policy
96 · 83 of 100, width 1024 100 · 100 with 27.1 · 23.2 turns; 4×4×4 of 20 turns 72 · 61 of 100;
full 4×4×4 25 · 8 of 40 (26 · 9 at hour 2) with 124.9 · 94.5 turns, 552k · 724k evaluations
and 320 · 130 seconds on the L4. Cross-entropy among turns 2.112 · 2.064 and 2.370 · 2.342,
value error² 0.0077 · 0.0053 and 0.0125 · 0.0056. The lead on the 4×4×4 holds over three
hours, the losses on single turns and the value stay behind by the same amount.

**Hour 5** (2.54 · 2.46 billion positions; `seq234` · `scramble234`): 3×3×3 width 117 by policy
98 · 93 of 100, width 1024 100 · 100 with 27.5 · 22.8 turns; 4×4×4 of 20 turns 74 · 60 of 100;
full 4×4×4 30 · 4 of 40 (28 · 2 at hour 4) with 505k · 779k evaluations and 287 · 135 seconds
on the L4. Cross-entropy among turns 2.096 · 2.052 and 2.352 · 2.327, value error² 0.0075 ·
0.0051 and 0.0125 · 0.0055. The same picture as at hour 3. With the known endings of §22 the
lead on the 4×4×4 stays (39 · 26 of 40), on the 3×3×3 both solve all.

## 21. Where failed searches end, and what the sequences add (Dec 30)

Two questions (the user's second choice in the discussion of §20: look at what the solver fails
in, then choose sequences for exactly that):

1. Do the searches that find no solution end near the solved cube, or far from it?
2. Is the sequence network of §20 better because of its moves, or because of its training?

Both are options of a beam step in `bench_rubiks` (`src/games/rubiks_beam.rs`: `BeamSearch::nearest`,
`BeamMoves`, `beam_search`), off by default:

- **`nearest`**: each search notes the cubes it kept with the fewest stickers unlike the solved
  cube's, and the report counts the bricks amiss in them per piece group (`PieceGroups::amiss`),
  the turns that led to them and why the search ended. Beside it, the bricks amiss in the solved
  searches' cubes 3 to 40 turns before their end.
- **`turns`**: the beam takes single turns only, the policy taken among them. **`turnsasgiven`**:
  the same with the probabilities the policy gives the turns beside the sequences.

**One nearest cube per search is not enough, and the first tally was wrong for it.** A turn
changes parities of the cube (`PieceGroups::seen_odd`: on the 4×4×4 a face turn the corners',
an inner turn the outer edges'), so only the paths of one class of parities can end at the
solved cube. Among the others the nearest possible cube is a swap of two bricks, which shows
fewer stickers amiss than anything the solved cube's class holds. The first tally took the
fewest stickers over all paths and named "two outer edges swapped" the commonest failure of the
4×4×4: those were cubes no turn count could have solved from. The search now notes a nearest
cube per class of path, and the report tells a cube's parities from its stickers
(`PieceGroups::parities`, tested against the moves on the 3×3×3, 4×4×4 and 5×5×5; the report
asserts it for every noted cube) and judges a search by the class that holds the solved cube.

Cubes and beams as in §20: 100 full 3×3×3 scrambles (width 117 by policy, 40 turns), 40 full
4×4×4 scrambles (width 4096 by policy, 200 turns). Results in `checkpoints/near_*.jsonl`.

### Failed searches end a few bricks from solved

The nearest cube among the paths that can end solved:

| Network | Cube | No solution | Bricks amiss (of all) | At the start | After turns (median) | What is amiss |
|---|---|---|---|---|---|---|
| `scramble234`, hour 1 | 3×3×3 | 29 of 100 | 3 to 6, median 3 (of 26) | 20 | 27 of 40 | 18 × 3 edges · 5 × 4 edges · 4 × 3 corners and 3 edges · 2 × 5 edges |
| `scramble234`, hour 20 (the app's) | 3×3×3 | 6 of 100 | 3 | 19 | 24 of 40 | 6 × 3 edges |
| `seq234`, hour 1 | 3×3×3 | 17 of 100 | 3 to 6, median 3 | 19 | 32 of 40 | 9 × 3 edges · 5 × 3 corners and 3 edges · 1 × 3 corners · 1 × 4 edges · 1 × 5 edges |
| `scramble234`, hour 1 | 4×4×4 | 36 of 40 | 2 to 7, median 4 (of 56) | 49 | 100 of 200 | 16 × 4 edges · 7 × 3 edges · 6 × edges with centres · 7 × 2 to 5 centres |
| `scramble234`, hour 20 (the app's) | 4×4×4 | 33 of 40 | 2 to 5, median 3 | 49 | 106 of 200 | 21 × 3 edges · 3 × 4 edges · 2 × 3 edges and 2 centres · 6 × 2 to 4 centres · 1 other |
| `seq234`, hour 1 | 4×4×4 | 21 of 40 | 2 to 4, median 3 | 49 | 128 of 200 | 13 × 3 edges · 5 × 4 edges · 3 × 2 or 3 centres |

- **Every failed search of every network came within a few bricks of solved**, with a third to a
  half of its turns left, and ended when the turns were used up. None ended for lack of new cubes.
- **Few bricks amiss is not few turns from solved.** A solved search's cube three turns before
  its end has 18 bricks amiss on the 3×3×3 and 30 on the 4×4×4: single turns always pass through
  cubes that look far. The cubes above have 2 to 4 bricks amiss and are at least 6 turns away
  (8 on the 4×4×4, §19), through cubes that look worse at every turn.
- **The app's network kept a cube one cycle of three edges from solved** in all 6 of its
  failures on the 3×3×3 and in 21 of its 33 on the 4×4×4 (there the outer edges). Next come four
  edges (two swaps; the commonest case of the hour-1 reference on the 4×4×4, 16 of 36) and, on
  the 4×4×4, two to four centres.
- **The measure favours edges, so it does not rule the rest out.** Three edges in a cycle show 3
  to 6 stickers unlike, three corners or two twisted corners 6 or more: where a search kept
  both, the report names the edges. Corners were named in 10 cubes of 142 (9 of them beside
  three edges), a brick turned in place in 1. What the table supports is that cycles of three
  edges alone would cover those searches, not that corners and twists never block one.
- **Among the other paths** the nearest cube is the swap: two corners and two edges on the
  3×3×3 (41 of 52 searches), two outer edges on the 4×4×4 (60 of 90). These are not what a
  search fails in: every search has such paths, one turn beside the others.
- **Not measured:** how many turns each nearest cube is from solved, whether the search stays
  near it or leaves again, and the same for the solved searches.

### What makes the sequence network better: its moves

Hour-1 networks, solved and mean turns:

| | Turns only network | Sequence network, all moves | Single turns, policy among them | Single turns, probabilities as given |
|---|---|---|---|---|
| 3×3×3, width 117 (of 100) | 71 · 29.7 | 83 · 31.3 | 64 · 29.1 | 45 · 31.4 |
| 3×3×3, width 1024 | 100 · 24.4 | 100 · 28.5 | 100 · 25.2 | 99 · 27.0 |
| 4×4×4, width 4096 (of 40) | 4 · 136.0 | 19 · 153.6 | 11 · 112.2 | 4 · 139.0 |

- **3×3×3: the moves do it.** Without its sequences the sequence network is no better than
  the reference (64 against 71, inside the scatter; a beam of single turns also handicaps a
  network trained to answer a sequence with a sequence). The longer solutions come from the
  moves as well: with single turns they are within a turn of the reference's.
- **4×4×4: the moves account for at least half** (19 with them, 11 without, the same network on
  the same cubes). Whether the rest (11 against the reference's 4) is the training is open: it
  crosses two trainers (`scramble234` was trained by `fit_scrambles`, `seq234` by
  `train_rubiks`) on 40 cubes of one seed, just outside the reference's own scatter of 2 to 10.
  No turns-only run of `train_rubiks` from scratch with these settings exists to tell them apart.
- **Two things stay joined in "the moves":** the sequences themselves, and the ranking, which
  charges a sequence one step's probability where four turns pay four.
- **What the four-turn sequences do not change:** the sequence network fails in the same
  situation as the reference, three or four edges, a few bricks from solved.

### What it means for choosing sequences

- **The choice can come from the failures, not from a rule.** The situations are few and the
  same on both sizes: three edges in a cycle first, then four edges, then (4×4×4) a few centres.
- **Sequences for the cycles exist in the surveys:** three edges of the 3×3×3 in 6 to 10 turns
  (§18, 27 kinds), three outer edges of the 4×4×4 from 8 turns (§19, 4,048 effects), three
  centres from 8. Four edges in two swaps change four bricks and are outside §19's list; two
  cycles of three make them.
- **Whether the turns suffice is shown for the app's network only**, whose nearest cube comes
  at turn 24 of 40 and 106 of 200. The sequence network's comes at turn 32 of 40 on the 3×3×3,
  where a cycle costs 6 to 10 turns.
- **Not shown:** that a search with such sequences as moves finishes these cubes. The four-turn
  set did not help by repairing an end like this (it has no cycle of three), and still helped.
- **The next count needs no network outputs and no training.** A search ends as soon as a new
  cube is solved, before any ranking. So a failed search that kept a cube one sequence from
  solved, with the turns left for it, would be finished by that sequence as a move, whatever
  the policy says. Counting those per failed search, for the sequences on up to three bricks of
  §18 and §19, turns "not shown" into a number.

## 22. Known endings: the sequences the failures need, without training (Dec 30)

The question (the user's): `seq234` trains with a set chosen beforehand; should the deployed
network not be re-trained with the sequences that finish the situations it fails in (§21)?

**What was built.** `BeamSearch::endings`: a table of cubes with a known rest of the way. A
search ends as soon as it keeps one of them and the task's turns suffice for the rest. The
table is `Sequences::endings`: every cube that a commutator between setups makes of the
solved cube and that shows up to three bricks out of place (§18, §19), with that sequence
undone. It is computed from the moves alone, in 2 s for the 3×3×3 (2,752 cubes, 6 to 14 turns)
and 17 s for the 4×4×4 (7,856 cubes, 8 to 16 turns). In the benchmark: the beam option
`endings` (`beam:4096:policy:endings`, with `longest=18` for the 4×4×4).

**Why this answers the question about moves.** A search ends on a solved new cube before any
ranking (§21). A sequence that solves a kept cube therefore finishes the search as a move
whatever the policy says of it, and the table does the same without the move: no output of
the network, no training, no more children per kept cube. What the table cannot show is a
sequence used in the middle of a solution.

**Result, the deployed network `scramble234` (hour 20), beam by policy:**

| Cubes | Width | Without | With known endings | Evaluations per cube | Seconds, all cubes |
|---|---|---|---|---|---|
| 3×3×3, the 100 of §20 | 117 | 94 · 25.7 turns | 100 · 27.9 | 3k → 2k | 2 → 4 |
| 3×3×3, the 100 of §20 | 32 | 51 · 27.5 | 97 · 30.1 | 1k → 1k | 1 → 1 |
| 3×3×3, 100 others (`seed=7`) | 117 | 90 · 26.5 | 100 · 27.9 | 3k → 2k | 2 → 4 |
| 3×3×3, 100 others (`seed=7`) | 32 | 42 · 27.4 | 95 · 30.6 | 1k → 1k | 1 → 1 |
| 4×4×4 full, the 40 of §20 | 4096 | 7 · 90.9 | 35 · 105.0 | 733k → 440k | 167 → 101 |
| 4×4×4 full, the 40 of §20 | 1024 | 1 · 162.0 | 14 · 116.6 | 202k → 170k | 51 → 59 |
| 4×4×4 full, 100 others (`seed=5`) | 4096 | 12 · 97.5 | 73 · 100.7 | 761k → 489k | 447 → 304 |

- **The endings finish what §21 found, and they are cycles of three edges.** On the 3×3×3 all
  96 endings used at width 117 (84 at width 32) are three edges in a cycle, of 6 to 10 turns. On
  the 4×4×4 at width 4096, 28 of the 34 are three outer edges in a cycle and 6 are three
  centres, of 8 to 10 turns (up to 12 on the other cubes). No corner cycle was used. The table
  was not chosen from the test cubes: it is the rule "up to three bricks", and other cubes give
  the same.
- **Solutions get longer on the 3×3×3:** on the 94 cubes both solve at width 117, 25.7 turns
  without and 28.1 with (longer on 69, shorter on 15). Nearly every search now ends at a kept
  cube with a known rest before it finds its own way. The means on the 4×4×4 are over
  different cubes.
- **Fewer evaluations**, because the searches end earlier; the 3×3×3's seconds include the
  2 s for the table.
- **Not in the table:** what takes two commutators in a row (two edges flipped, three corners
  twisted) and everything on four bricks (two swaps of edges, the second commonest case of
  §21).

**Both networks at hour 5 with the known endings** (Mac, beam by policy; `seq234` with its
sequences as moves and the endings of single turns · `scramble234`):

| Cubes | Width | `seq234` hour 5 | `scramble234` hour 5 |
|---|---|---|---|
| 3×3×3, the 100 of §20 | 117 | 99 · 31.4 turns · 10 s | 100 · 29.9 · 4 s |
| 3×3×3, the 100 of §20 | 32 | 81 · 33.1 (76 without) | 83 · 31.1 (40 without) |
| 4×4×4 full, the 40 of §20 | 4096 | 39 · 106.6 · 335k evaluations · 102 s | 26 · 102.6 · 526k · 134 s |
| 4×4×4 full, the 40 of §20 | 1024 | 27 · 129.9 · 130k · 34 s (5 without) | 8 · 114.2 · 184k · 44 s |

- **3×3×3: level.** The endings give the reference what the sequences as moves gave `seq234`.
- **4×4×4: the two add up.** `seq234` keeps its lead with the endings (39 against 26 at width
  4096, 27 against 8 at width 1024), in less time. Its four-turn centre sequences and the
  endings repair different things: 30 of its 37 endings are three outer edges, 7 three centres.
- **The reference at hour 5 gains less than at hour 20** (26 against 35 of 40): the endings
  need a network that brings the cube near enough.

**What it means for the re-training.** For finishing, the deployed network needs no
re-training: the endings do it as they are. A re-training with these sequences as moves
would add 1,760 to 2,752 moves on the 3×3×3 and 4,048 to 7,856 on the 4×4×4 beside 18 and 24
turns, with outputs to learn and as many more children per kept cube, to reach what the table
reaches. It would pay only where a sequence helps in the middle of a solution, which nothing
here shows. Not checked: whether `init=scramble234` loads into a network with outputs for
sequences. The table is knowledge in the search, computed from the moves, not learned by the
network. Open: the 5 of 40 and 27 of 100 the 4×4×4 still fails (wider tables: four bricks,
two sequences in a row), a search that goes on for a shorter way, and the memory of the table
on the phone (7,856 cubes of 96 stickers with their turns, under 2 MB).

### Which kinds the failures need: the curated set (Dec 31)

The user's decision: no endings in the solver. The table stays a measuring tool; the
sequences it names go into the move set, and the network learns to use them (as `seq234`
does with its set). The tally below is that choice: the deployed network on fresh cubes
(`seed=11`), the endings its searches used by kind (a kind is one sequence with all its images
under turning and mirroring the cube).

- **3×3×3** (300 cubes at width 32 and at width 117, 263 and 281 endings, 23 kinds of the
  table's 41): the commonest kind is 71 and 50 of them: **three edges of one middle layer in
  a cycle, two of them flipped**, 10 turns (`U L F L' 2F' L F' L' 2F U'`; 24 copies under
  turning and mirroring the cube). It is not the 6-turn cycle of the same three edges
  (`U U 2R U U 2R'`), which the searches find themselves. Then come cycles of three edges
  that leave a middle layer, 8 turns, 96 copies each: `L' U L 2U L' U' L 2U'` (33 and 46),
  `L' U 2F U' L U 2F' U'` (31 and 42), `2F' R F R' 2F R F' R'` (30 and 26),
  `F' D F 2U F' D' F 2U'` (16 and 20). Corners: 2 of 263.
- **4×4×4** (100 cubes, width 4096, 85 endings, 32 kinds of 176): one kind is 34 of them
  (40%): the same sequence as the 3×3×3's commonest, on **three outer edges**
  (`U F L F' 2L' F L' F' 2L U'`, 10 turns, 48 copies). The rest is thin: no other kind above
  5, centres 18 in all over 15 kinds.

**The chosen set** (`chosen_sequences`, `sequence_moves=2`), counted as originally different
sequences: on the 3×3×3 two, the commonest and `L' U L 2U L' U' L 2U'` (the second and third
are level, one was taken to keep the move count at that of `seq234`); on the 4×4×4 the
commonest, beside the four-turn centre sequence of `seq234`, which helps there. As moves with
their copies: 18 + 120 and 24 + 144.

**Built (Dec 31):** a sequence as a move is any word of up to 10 turns, costs its turns, and
the network sees it turn by turn (`SEQUENCE_TURNS`; files of `seq234` no longer load, the
binary `target/release/examples/bench_rubiks_seq234` reads them). A network of single turns
starts one with sequences (`init=`): the outputs for the sequences are new, at zero.

**Kickstart check on the Mac** (deployed network, `init=scramble234.safetensors
sequence_moves=2 lr=0.0005`, batch 1024; beam by policy, the cubes of §20):

| | 3×3×3 width 117 | 3×3×3 width 32 | 4×4×4 full, width 4096 |
|---|---|---|---|
| Deployed network, single turns | 94 of 100 · 25.7 turns | 51 · 27.5 | 7 of 40 · 90.9 |
| With the chosen moves, no training | 18 · 35.6 | 18 · 35.1 | 0 |
| After 4 minutes of training | 100 · 32.5 | 87 · 33.3 | 35 · 141.9 |
| The same, its sequences switched off | 93 · 26.4 | | |

Untrained, the new outputs take the policy's weight from the turns and the searches fail; a
few minutes of training make them useful, and the turns stay as good as they were. Solutions
are longer (32.5 against 25.7 turns on the 3×3×3).

What the move set needs in code for these: a sequence as any word of turns (today a
commutator of two layer turns, four turns), its cost as its turns, network inputs for a
word, and the move count of the cube types. Kickstart from `scramble234`: the loader is
strict (`vs.load`), so the outputs for sequences have to be allowed to be missing
(`load_partial`); they start at zero.

**The run `chosen234`** (Dec 31, 00:50): on the machine of `seq234`, which was stopped after 7
hours (420 training minutes; its files stay). The machine built the pushed branch itself
(docs/vertex-ai.md, "New code on a running machine"), no new image. Entry: `cube-scramble
chosen234 sequence_moves=2 init=scramble234.safetensors lr=0.0005 minutes=720
bench_ranking=policy eval_games=8`, 147k positions per second. Settings that are choices:
the learning rate falls from 0.0005 to 0.0001 over 12 hours (the reference ended at 0.0001);
15% of a scramble's steps are sequences (`sequence_share`), drawn evenly over the copies, so
the sequence with fewer copies is drawn less. To compare with: the deployed network itself
and `seq234` at equal hours.

**Watched from the Pi (Dec 31, from 01:20):** the Pi's Claude session checks in hourly, from
the bucket alone (`experiments/vertex_report.py`, no build and no GPU). Its guide is
`~/chosen234/GUIDE.md` on the Pi, its log `~/chosen234/checkins.md`, copied to
`gs://rosi-487402-mcts/runner-seq234/pi-checkins.md`. It may halve the learning rate on
rising losses, shift the sizes' shares if a small size falls, and once raise `sequence_share`
to 0.25 if the 4×4×4 does not take up its sequences; it creates no job and proposes the rest.
The measurements that need the Mac (losses on equal scrambles, equal solving time) are still
to do.

### `chosen234` on full 4×4×4 scrambles at narrow widths (Dec 31, hour 8)

On Vertex the run solves 40 of 40 full scrambles at width 4096 from its first hour on (the
deployed network: 5 of 40), in about 230 thousand evaluations per cube against 761 thousand.
The row "4×4×4 of 20 turns, width 2048" stays at about 76 of 100 for another reason: those
cubes have a limit of 50 turns, and all 24 failures are searches that used them up. The row
says nothing about a width, so the benchmark now solves full scrambles at widths 4096, 1024
and 256 in its place (`docker/cube-scramble-bench`, for runs from now on).

Hour-8 network on the Mac, beam by policy, full scrambles, at most 200 turns:

| Width | The usual 40 cubes | 100 other cubes (seed 5) | Mean turns | Thousand evaluations per cube | Seconds per cube (Mac) |
|---|---|---|---|---|---|
| 4096 | 40 | | 108.2 | 228 | 1.6 |
| 2048 | 40 | 100 | 109.6 | 118 | 0.8 |
| 1024 | 40 | | 117.1 | 63 | 0.5 |
| 512 | 39 | 99 | 122.0 | 34 | 0.3 |
| 256 | 39 | | 128.7 | 18 | 0.2 |
| 128 | | 82 | 132.9 | 10 | 0.2 |
| 32 | | 56 | 143.0 | 3 | 0.07 |
| 8 | | 34 | 171.5 | 1 | 0.03 |

So nothing fails at width 2048 (140 of 140); failures begin below 512. Every search that
fails at width 128 ends by its 200 turns, and in all 18 the nearest kept cube has two centres
amiss and nothing else. With the table of known endings as a measure (section 22's start),
width 128 solves 99 of 100 and width 32 solves 89; the endings taken are one kind in 31 of 68
and 32 of 46: **a cycle of three centres**, 10 to 12 turns (for example `F 2L D' 2L' 2D 2D 2L
D 2L' 2D' 2D' F'`), which the move set does not have; its four-turn centre sequence moves six
centres. The edge cycle that was added is now rare among the endings (12 of 68, 2 of 46).
Next candidate for the 4×4×4 move set: this centre cycle.


## 23. Sequences a run finds itself (Dec 31)

Sections 20 to 22 chose the sequences by hand, after training. Here the run chooses them: the
same analysis (which known ending would have finished a failed search) runs at every epoch's
end, a rule decides, and a sequence that passes becomes a move of the cube for the rest of the
run. Training and beam search are unchanged: they get more moves to choose from.

### What is built

- **One cube type per size with room for sequences** (`SequenceCube3/4/5`, 512 outputs each;
  the 2×2×2 has none). Its moves are its `6n` turns and, after them, the images of a list of
  sequences in notation. The list is set once per process (`set_sequences`) and recorded in the
  checkpoint (`sequences` in the safetensors metadata), so a network always comes with its
  moves. The outputs without a move get no probability.
- **No weights per move.** A sequence's output is computed from its turns by shared weights
  (`sequence_fc`), so a new sequence costs no new weights and a network trained with one list
  loads with a longer one.
- **The endings table** (`src/games/cube_growth.rs`): every cube that one commutator `A B A' B'`
  (parts of up to 3 turns) between setups makes of the solved cube, up to 14 turns, where it
  changes up to 3 bricks. Made forwards from the solved cube, the same code for every size,
  kept as `checkpoints/endings<n>.bin`.

  | Cube | Endings | Kinds | What they reach | Made in (Mac) |
  |---|---|---|---|---|
  | 3×3×3 | 2,752 | 41 | cycles of three corners, of three edges | 3 s |
  | 4×4×4 | 7,840 | 175 | cycles of three corners, edges, centres | 18 s |
  | 5×5×5 | 12,400 | 285 | cycles of three corners, of both kinds of edges, of both kinds of centres | 90 s |

- **The probe** (`cube_growth::probe`): fresh full scrambles solved by the beam with the
  table: a search ends where it keeps a cube that one known commutator solves. The paths of all
  searches are then read turn by turn, a failed search's path being the way to the cube it kept
  last that the policy finds likeliest. Counted are the stretches of single turns that change
  few bricks (up to half of what one turn changes, up to 10 turns) and hold no shorter such
  stretch, so a commutator counts without its setup turns; by kind (a sequence with all its
  images and its undoing is one kind); per kind the searches that hold it, each once, and of
  them the solutions; beside the same count with every path's turns in 8 other orders
  (chance). A sequence that is a move stands for the stretch inside its setup turns. (The first
  version, until the evening of Dec 31, counted only which table entry would have finished a
  failed search: it could never name the four-turn commutators, which are no entries.)
- **The rule** (`cube_growth::Rule`): nothing is added while at most 5% of the searches fail
  (`grow_fail`). Otherwise the kind that is no move yet becomes one if, beyond chance, at
  least 10 solutions hold it (`grow_hits`) and it has at least a fifth of what all such kinds
  have together (`grow_share`), or if more than half of all searches hold it, solved or not
  (`grow_most`). It must fit the room.
- **The share of a sequence in the scramble walks follows its use.** A sequence a run adds
  starts with 5% of the walks' steps; the others start with `sequence_share` split by images.
  At each epoch's end a share moves half-way to the sequence's share of the moves of the
  probe's solutions, never below 1%; with fewer than 10 solutions (`grow_hits`) the shares
  stay. Recorded with the probe (`shares`), restored on resume.
- **In the trainer** (`train_rubiks grow=1`): at each epoch's end every size with room probes
  300 cubes at width 128 by policy (`grow_cubes`, `grow_width`, turn limits 120, 200 and 400
  for the 3×3×3, 4×4×4 and 5×5×5). At most one sequence per size and epoch. A process's cubes
  keep their moves, so the run saves its weights with the new list and ends with exit status
  75; `docker/cube-scramble` starts the same command again. Recorded as `growth` in the
  iteration records; `experiments/vertex_report.py` shows it.
- **In the benchmark**: `bench_rubiks grow=<width>` asks the same question of any network;
  `turn_limit=` for limits beyond 255 (the 5×5×5).

### Decisions to know about

- **A move's number takes two bytes** (`CubeMove = u16`) and a cube has room for 512 moves.
  One byte capped a cube at 250 moves, and the 4×4×4's cycle of three centres alone has 96
  images. Scrambles and searches are unchanged by this (a greedy search gives the same 300 of
  300 results as before). The room can be raised without retraining.
- **Images are moves, not rotations of the cube.** Each placement of a sequence is its own
  output; the alternative (core sequences plus whole-cube rotations as moves) saves outputs
  and costs search depth, which is what a beam fails by.
- **A new move must be trained before it is used.** The hour-8 network of `chosen234` with the
  centre cycle added and no training solves 0 of 100 at width 128 (76 before): the shared
  weights give an unseen sequence arbitrary outputs. So a probe counts a full epoch after an
  add, and the hour after an add may dip.
- **The four-turn commutators** (`2U 2L 2U' 2L'`) move six centres and are no ending of the
  table. The first rule could not add them; the rule on whole paths names them first (below).
- **Probe width decides who gets sequences.** By the first rule the 3×3×3 got none at width
  128 and would have got one at width 32; with the table in the search it fails 0 of 300 at
  both and gets none. The 4×4×4 of `chosen234` is good enough at 128 and not at 32 (below).
- **Noise.** The order of a cube's moves alone shifts a narrow beam: the same weights and the
  same sequences solve 82 or 76 of 100 at width 128 (99 both at width 512). Hence 300 cubes.
- **Not changed, and visible in the lengths:** the wide beams rank by policy alone and count
  steps, not turns, so a ten-turn sequence is one step. What keeps sequences rare is their
  share of a training scramble's steps: 15% in all (`sequence_share`) until a run with `grow=1`
  lets each share follow the sequence's use in solutions.
- **Unmeasured choices for the 5×5×5:** scramble depth 60, discount 0.96, turn limit 400.

### Calibration of the first rule (endings of failed searches)

300 fresh full scrambles (seed 11), beam by policy. Superseded by "The rule on whole paths"
at the section's end.

| Network | Cube | Width | Failed | One known sequence from solved | Commonest kind | Rule |
|---|---|---|---|---|---|---|
| `scramble234` (single turns) | 3×3×3 | 128 | 0 | 0 | | good enough |
| `scramble234` | 3×3×3 | 32 | 84 | 84 | cycle of three edges, 10 turns (22) | would add it |
| `scramble234` | 4×4×4 | 128 | 300 | 21 | cycle of three edges, 10 turns (12) | adds it |
| `scramble234` | 4×4×4 | 1024 (60 cubes) | 56 | 22 | the same (15) | adds it |
| `chosen234` hour 8 | 3×3×3 | 128 and 32 | 0 | 0 | | good enough |
| `chosen234` hour 8 | 4×4×4 | 128 | 63 | 61 | cycle of three centres, 10 turns (56) | adds it |
| `chosen234` hour 8 | 4×4×4 | 512 | 0 | 0 | | good enough |

The edge cycle found for the 4×4×4 (`U L F L' 2F' L F' L' 2F U'`) is the one chosen by hand in
section 22, in another placement; the centre cycle (`2U F 2R' 2F' 2R F' 2R' 2F 2R 2U'`) is the
candidate section 22 ends with. So from failures alone the rule gives the 4×4×4 the edge cycle
first, then the centre cycle, and the 3×3×3 nothing at width 128.

### The loop on the Mac

`chosen234`'s hour-8 network, the 5×5×5 added (shares 5% / 15% / 30% / 50%), epochs of one
minute, 40 cubes at width 32: the 4×4×4 got the centre cycle at the first epoch's end (12 of
13 explained failures), the process ended with status 75 and the next one went on with 264
moves for the 4×4×4; one epoch later the rule said "learning" (the kind is a move now), then
nothing more. The 5×5×5 fails every search far from solved (0 explained), as a network new to
it must. Failures of the 4×4×4 did not fall within these four minutes; whether an added move
pays is for the hour after it in a real run.

### The table in the search, against sequences in training (Dec 31)

The user's doubt: if a commutator is taken once, to finish, a table lookup in the search does
the same without any training. Three solvers on the same 100 full scrambles (Mac, beam by
policy; 3×3×3 at most 40 turns, 4×4×4 seed 5 at most 200): the deployed network of single
turns, the same with the table of known endings (`beam:<w>:policy:endings`, section 22), and
`chosen234`'s final network (hour 12) with its sequences as moves. Solved · mean turns ·
thousand evaluations per cube.

| Cube | Width | Deployed | Deployed + table | `chosen234` | `chosen234` + table |
|---|---|---|---|---|---|
| 3×3×3 | 117 | 97 · 25.7 · 3 | 100 · 27.9 · 2 | 100 · 34.9 · 2 | 100 · 33.4 · 2 |
| 3×3×3 | 32 | 38 · 27.4 · 1 | 97 · 31.0 · 1 | 94 · 35.5 · 1 | 99 · 35.0 · 1 |
| 3×3×3 | 8 | 15 · 28.2 | 56 · 33.2 | 60 · 36.4 | 66 · 35.9 |
| 4×4×4 | 2048 | 6 · 105.7 · 394 | 52 · 111.5 · 302 | 100 · 109.4 · 119 | 100 · 110.4 · 112 |
| 4×4×4 | 512 | 2 · · 101 | 22 · 128.0 · 93 | 99 · 121.0 · 34 | 100 · 116.7 · 31 |
| 4×4×4 | 128 | 1 · · 25 | 8 · 124.2 · 25 | 87 · 129.5 · 10 | 100 · 128.9 · 9 |
| 4×4×4 | 32 | 1 · · 6 | 2 · · 6 | 52 · 134.1 · 3 | 92 · 143.2 · 2 |

- **3×3×3: the table does what the training did, with shorter solutions** (27.9 against 34.9
  turns at width 117). For this cube sequences in training bought nothing a lookup does not.
- **4×4×4: the table alone is far behind** (52 against 100 at width 2048, 8 against 87 at
  width 128). `chosen234` does not take a sequence once: its solutions hold 3 to 14 sequence
  moves, 8 in the median (4 to 24, median 10, at width 128). They work in the middle of a
  solution, where a table of cubes next to solved cannot.
- **Both together are the best**: all 100 at width 128 with 9 thousand evaluations per cube
  (the app's solver today: 761 thousand at width 4096). The table finishes what the trained
  network leaves, which is the centre cycle the rule above would add.
- **So the rule adds what the table gives for free.** A sequence the rule finds is by
  construction one that finishes a search in one application; the lookup does that without
  training, without more children per kept cube and without longer solutions. What training
  must supply is the sequences that work mid-solution, and the rule does not see those.
- **The gain is the sequences taken on the way, not the network's turns.** `chosen234`'s
  network with the table, its search held to single turns (`:turns:endings`): 6, 22 and 57 of
  100 at widths 32, 128 and 512, against 92, 100 and 100 with its sequences and 2, 8 and 22
  for the deployed network with the table. Twelve more hours of training made its turns a
  little better; nearly all of the gain needs the sequences as moves in the search.
- **Where on the way the sequences are taken** (`chosen234`, 4×4×4, by the turns left after
  the sequence, widths 2048 · 128 · 32): the last move 5% · 4% · 3%, 1 to 10 turns left 21% ·
  19% · 18%, 11 to 40 left 41% · 35% · 34%, more than 40 left 32% · 41% · 45%. Along a
  solution of about 110 to 130 turns they are nearly absent in the first three tenths and half
  of all moves in the last (0, 1, 3, 6, 17, 22, 33, 40, 41, 51% of the moves per tenth at
  width 128). The two kinds differ: the four-turn centre commutators gather at the end (38% of
  them in the last tenth), the ten-turn edge cycle lies in the middle (6% in the last tenth).
  On the 3×3×3 (2.2 sequences per solution of 35 turns) 26% are the last move and 68% have at
  most 10 turns left: there they are an ending, which is why the table replaces them. So
  sequence steps only at the start of a training walk would fit the 3×3×3 and miss three
  quarters of their use on the 4×4×4.
- **The shape is the network's own, not the beam's** (`bench_rubiks along=<width>`: the
  policy asked on every cube of the solutions' ways). 4×4×4 at width 128, per tenth of a
  solution: the policy's share on sequences 13, 13, 16, 20, 25, 28, 34, 38, 38, 49%; its first
  choice a sequence in 0, 1, 1, 5, 13, 17, 29, 36, 38, 49%; the beam's move a sequence in 0, 1,
  3, 6, 17, 22, 33, 40, 41, 51%. The beam's move is the policy's first choice in 67 to 79% of
  the steps. Width 2048 shows the same. On the 3×3×3 the rise is the same up to the seventh
  tenth; then a sequence comes second to last (first choice in 97% of the ninth tenth) and
  single turns end the solution (4% in the last). Far from solved the share on sequences is
  the 13% of the training share, spread thin and never a first choice. On training walks the
  network tells after a turn that no sequence was last up to depth 5 (0.7% given to sequences)
  and falls back to 15% from depth 11 on; the sequence that undoes the last one is its first
  choice in 93% up to depth 5, 56% at 6 to 10, under 15% beyond 15. An even share in training
  does not keep the network from learning where sequences belong.
- **The value in the ranking does not help with sequences.** All rows above rank by policy:
  a move adds one `ln p` to its path, a sequence of ten turns like a single turn, and the search
  ends at the first step with a solved cube, so nothing in the search itself prefers fewer
  turns. `chosen234`, 100 full 4×4×4 scrambles, solved at widths 128 · 32: policy 87 · 52;
  `parent0.0307` (the app's weight, tuned without sequences) 27 · 5; `parent0.3` 84 · 56. On 30
  of the cubes at width 32: policy 12, `parent1` 16, `mix1` 14 (132 turns against 137), `mix3`
  15, the mixes at 150 times the evaluations. All inside the scatter but the app's weight,
  which is wrong for this network.
- **Uses per solution by kind** (width 128 · 2048): the ten-turn edge cycle 4.7 · 4.4, the
  four-turn centre commutator 3.3 · 2.3, its mirror form 2.0 · 1.6, single turns 63 · 52. The
  automatic rule credits only endings of failed searches; the four-turn commutators are no
  endings, so it can never propose them.
- **Looking up every new cube of a step** in place of the kept ones (`endingsahead`, the
  user's variant) changes little: 54 against 52 at width 2048 for the deployed network, 60
  against 56 on the 3×3×3 at width 8, equal elsewhere.

On Vertex: the smoke entry on the running machine added the centre cycle by itself (65 of 78
failed searches of 300, width 128) and went on after exit status 75. Probing 300 cubes of the
5×5×5 took 755 s there, so a run should probe 100. The run's entry itself failed at once:
`init=chosen234.safetensors` finds that run's buffer files beside it, written for another cube
type; an epoch snapshot as `init=` has none.

### The rule on whole paths (Dec 31, evening)

Why: the four-turn centre commutators came from section 20's survey of all short sequences,
not from any search. They are taken in the middle of solutions (above), where the table never
looks, and a cube four turns from solved is solved by the beam before the table is asked. A
wider table does not find them; reading what the searches' paths hold does.

300 fresh full scrambles (seed 11), beam by policy with the table. Per kind: solutions that
hold it · searches that hold it (in brackets: by chance, where not 0).

| Network | Cube | Width | Failed | Kinds on top | Rule |
|---|---|---|---|---|---|
| `scramble234` (single turns) | 4×4×4 | 128 | 284 | `2U 2L 2U' 2L'` 9 · 268 (47); `2U 2L' 2U' 2L` 5 · 249 (48); variants of six turns up to 47 searches | adds `2U 2L 2U' 2L'` (most searches) |
| `scramble234` | 4×4×4 | 2048 | 130 | `2U 2L 2U' 2L'` 73 · 195 (27); `2U 2L' 2U' 2L` 62 · 180 (27); edge cycles `U L U' 2R U L' U' 2R'` 53 and `U L U' 2L' U L' U' 2L` 46; next 8 | adds `2U 2L 2U' 2L'` (most searches) |
| `scramble234` | 3×3×3 | 128 · 32 · 8 | 0 · 0 · 12 | edge cycle `U L U' 2R U L' U' 2R'` about 100 of 300 | good enough |
| `chosen234` hour 12 | 3×3×3 | 8 | 10 | the same, a move already (the hand-chosen one without its setup turn) | good enough |
| `chosen234` hour 12 | 4×4×4 | 128 | 3 | pure centre cycles `U 2L' 2U' 2L U' 2L' 2U 2L` 64, `2U 2U 2L U' 2L' 2U' 2U' 2L U 2L'` 45 | good enough |
| `chosen234` hour 12 | 4×4×4 | 32 | 18 | the same two, 62 and 56 | adds the first |
| `chosen234` hour 12 (never trained on it) | 5×5×5 | 128 (40 cubes) | 40 | one stretch in 15 searches (1), no solution | nothing |

- **It names what was chosen by hand.** With solutions to read (width 2048) the deployed
  network's four commonest kinds are the two centre commutators and two edge cycles, one of
  them the core of section 22's `U F L F' 2L' F L' F' 2L U'`; the fifth kind is held by 8
  solutions. With hardly a solution (width 128) the two centre commutators are in 89% and 83%
  of all searches. The rule on the width-2048 count (152 kinds), each kind it adds then taken
  as a move: the first centre commutator (in 168 searches beyond chance, 150 needed; by
  solutions 68.5 against 73.8 needed, just not), its mirror form (153.5 searches), the edge
  cycle `U L U' 2R U L' U' 2R'` (53 solutions, 48.6 needed), the edge cycle
  `U L U' 2L' U L' U' 2L` (46, 38 needed), then nothing (8 against 28.8). That is the count of
  one probe replayed, not a run: after an add the network changes, and a run has shown only
  the first add so far.
- **What each number decides here.** `grow_fail` 5%: the 3×3×3 (0 to 4% failed) gets nothing
  although a third of its solutions hold the edge cycle, and `chosen234`'s 4×4×4 gets nothing
  at width 128 (1%). `grow_most` a half: the centre commutators at width 128 (74% and 67%
  beyond chance) pass, the six-turn variants a lost network produces (up to 16%) and the
  5×5×5's stretch (35%) do not. `grow_hits` 10 and `grow_share` a fifth decide nothing above
  that `grow_most` or the gate does not: they are for a cube whose searches partly solve.
- **The same on other cubes**: 5 seeds of 100 cubes at width 128, the trainer's probe. 3×3×3,
  both networks: 0 failed, nothing added, 10 of 10. `scramble234` 4×4×4: a centre commutator
  added, 5 of 5 (the first form four times, the mirror form once). `chosen234` 4×4×4: 0 to 2
  failed, nothing added, 5 of 5. `chosen234` 5×5×5 (3 seeds): all fail, the commonest stretch
  in 21 to 28 of 100 searches, nothing added.
- **Width still decides** (as before): `chosen234`'s 4×4×4 is good enough at width 128 and
  would get a pure centre cycle at width 32. The trainer probes at 128.
- **The loop on the Mac** (`scramble234` as start, `sequence_moves=1 grow=1 grow_cubes=100`,
  epochs of 2 minutes): epoch 1 adds `2U 2L 2U' 2L'` to the 4×4×4 (78 of 100 searches), the
  process ends with status 75 and resumes with 72 moves; epoch 2 reads it as a move already
  (87 of the paths' 19,645 moves). The mirror form was in 38 of 100 searches after the add
  (74 before): two minutes with a new move unsettle the network, so it did not pass; an epoch
  of an hour is the test. The 3×3×3: nothing, every epoch.
- **Shares follow solutions, not all paths.** In that first run the share followed all paths,
  96 of 100 of them lost ones, and the new move's share fell 5% → 2.7% → 1.7% before the
  network could have learned it. Now only solutions count, and with fewer than 10 the shares
  stay: the same run again keeps the new move at 5% (2 solutions of 100).
- **Open.** The 5×5×5 gets nothing while no search solves and no stretch is in most searches
  (the commonest is in 21 to 28 of 100); whether that changes with training is the run's
  question. The descriptions of 5×5×5 stretches are unreliable where bricks look alike. No
  run has added a second sequence yet (the replayed count above says which would follow).
- **The benchmark beside a run** (`docker/cube-scramble-bench`) solves with the table from
  now on where the cubes have sequences (steps `…:endings`): `chosen234`'s rows without it are
  the comparison for the table's gain, e.g. 40 of 40 against 36 of 40 at width 256 on the
  benchmark's 4×4×4 cubes.

### What the network of single turns plays by itself (Jan 1)

Question: were the sequences that became moves in `scramble234` already, or put in from outside?
The probe without the table (`bench_rubiks grow=<width> grow_table=0`), so that every turn of a
path is the network's own: 300 full 4×4×4 scrambles (seed 11), beam by policy, every kind of
stretch counted (up to 10 turns, up to 6 bricks changed), beside the same turns shuffled.

| Width | Table | Failed | `2U 2L 2U' 2L'`: solutions · searches (by chance) | Mirror form | Commonest cycle of three edges |
|---|---|---|---|---|---|
| 128 | no | 297 | 1 · 273 (50) | 0 · 256 (49) | 0 · 4 |
| 4096 | no | 230 | 37 · 258 (45) | 29 · 242 (41) | 1 · 1 |
| 2048 | yes (Dec 31) | 130 | 73 · 195 (27) | 62 · 180 (27) | 53 · 53 and 46 · 46 |

- **The centre commutators are the network's own**: in 86% and 81% of all searches at width
  4096, failed or not, and in 37 and 29 of the 70 solutions.
- **It plays nothing else.** Of 117 kinds at width 4096, 62 are that commutator's family
  (the third, `2U 2L 2U' 2U' 2L' 2U`, in 39 searches, is the same with a half turn); no other
  kind is in more than 4 searches beyond chance.
- **The cycles of three edges are not in it**: 10 kinds, each in 1 search of 300. Where the
  Dec 31 count had them in 53 and 46 solutions, every one was the table's ending (solutions =
  searches). That sequence came from where the searches end, not from what the network does.
- So the two kinds have different reasons: one the network knows and the beam pays four steps
  for; the other the scramble walks never show (a cube one ten-turn cycle from solved).

**What the table holds, counted** (test `the_endings_are_the_cycles_of_three_bricks`): of all
cubes that can exist with up to three bricks out of place (`Sequences::possible`),

| What is out of place | 3×3×3: exist · in the table | 4×4×4: exist · in the table |
|---|---|---|
| three edges in a cycle | 1,760 · 1,760 | 4,048 · 4,048 |
| three centres in a cycle (some look like a swap) | | 2,800 · 2,800 |
| three corners in a cycle | 1,008 · 992 | 1,008 · 992 |
| two edges flipped / two edges swapped | 66 · 0 | 276 · 0 |
| corners twisted in place (two or three) | 168 · 0 | 168 · 0 |
| two corners swapped, with or without a twist | | 1,092 · 0 |

The 16 corner cycles need more than 14 turns. Flips and twists are no commutator between
setups: two in a row make them (section 18). Swaps are not made by any number of them: a
commutator undoes every turn it makes, and two edges of the 4×4×4 swapped need an odd number of
turns of an inner layer, two corners swapped an odd number of face turns (section 17, "odd
under a turn of"). Those need single turns in the solution. The solver has no lookup for two endings
in a row; applying every ending to a kept cube and looking the result up in the same table
would be one (7,840 cube turns per kept cube on the 4×4×4), not built.

### One family of sequences for every size (Jan 1)

The user's idea: not the same sequences for every size, but sequences from the same templates,
a minimal set per piece group of section 17, empty where a size has no such group. Two
templates with layer numbers do it (`cube_sequences::family_words`, test
`the_family_has_a_sequence_for_every_piece_group_with_inner_layers`), counted on sizes 3 to 7:

- **Centres where layers i ≤ j cross:** `jU iL jU' iL'`, two cycles of three such centres (6
  bricks, 4 turns), with its mirror form `jU iL' jU' iL` where that is another kind.
- **Edges of layer i:** `U F L F' iL' F L' F' iL U'`, a cycle of three (3 bricks, 10 turns).
- Corners none (turns place them; 2 of 263 endings on the 3×3×3 were corners), and none where
  two middle layers cross (the centres that never move).

| Size | Originally different sequences | Piece groups they change | Moves with all copies | Room today (512 − turns) |
|---|---|---|---|---|
| 3×3×3 | 1 | middle edges | 24 | 494 |
| 4×4×4 | 3 | edges, centres | 144 | 488 |
| 5×5×5 | 5 | 2 of edges, 2 of centres | 264 | 482 |
| 6×6×6 | 8 | 2 of edges, 4 of centres | 480 | 476 |
| 7×7×7 | 11 | 3 of edges, 6 of centres | 696 | 470 |

- **Every template does the same at every size**: each word changes 3 edges or 6 centres of
  exactly the group its layer numbers name, on all five sizes.
- **It gives back what was found by search.** The 4×4×4's family is `chosen234`'s move set,
  word for word. The 3×3×3's is the ten-turn edge cycle chosen from the endings (the same kind,
  in another placement). Not in it: the 3×3×3's second word (`L' U L 2U L' U' L 2U'`, a cycle
  that leaves the middle layer) and the pure cycle of three centres, which the table holds.
- **So the 4×4×4 loses nothing by construction**, and nothing is to measure there.
- **The count of moves grows with the count of groups**, about 96 per group of centres: the
  6×6×6 is 4 over today's room (`SLOTTED_MOVES`, a constant the weights do not depend on), and
  a kept cube of the 5×5×5 has 294 children against the 4×4×4's 168.
- **Not tested: whether the family carries a network to the 5×5×5.** That needs training: on
  the Mac a network new to the 5×5×5 fails every search far from solved after minutes (above),
  with or without sequences, so a short run there shows 0 against 0. No cube type for the
  6×6×6 with sequences exists (`SequenceCube5` is the largest).

The run that would test it needs no new code: `cube-scramble <name> cube=5
mix=2:0.05,3:0.15,4:0.3 sequence_moves=2 init=chosen234_epoch012.safetensors` with the five
words of the 5×5×5 as `add_sequences=5:…`, beside the same without them.

**Moves and table, side by side (Jan 1).** The moves are few and chosen, the network has an
output for each and uses them anywhere in a solution. The table is made by one rule (every
cube one commutator of parts up to 3 turns makes between setups, up to 14 turns, up to 3 bricks
changed), costs no training and is asked only whether a kept cube is one entry from solved.
What the table holds, as originally different sequences · entries with every placement:

| Cycle of three | 3×3×3 | 4×4×4 | 5×5×5 |
|---|---|---|---|
| corners | 14 · 992 | 23 · 992 | 23 · 992 |
| edges off the middle | | 88 · 4,048 | 88 · 4,048 |
| middle edges | 27 · 1,760 | | 44 · 1,760 |
| centres, one layer both ways | | 64 · 2,800 | 66 · 2,800 |
| centres, one layer and the middle | | | 70 · 2,800 |
| all | 41 · 2,752 | 175 · 7,840 | 291 · 12,400 |

The ten-turn edge cycle is in both; the four-turn centre commutators are moves only (6
bricks). Adding by the run itself (`grow=1`) is still in the trainer, off by default; a run
with the family does not use it.

**Looking for what a new size lacks, without the run adding anything** (at a check-in, on the
hour's snapshot, 100 full scrambles with the table; we decide, and a new move is a kickstart of
minutes, as on Dec 31):

1. Where failed searches end: the bricks amiss per piece group at the nearest kept cube. Up to
   three in a cycle the table lacks is a gap of the table; a swap is a parity, for turns; four
   or more means the network does not get near, which no sequence repairs.
2. What the paths hold beyond chance (`bench_rubiks grow=<width> grow_table=0`): a stretch in
   most searches that is no move yet is a candidate, as the centre commutators were.
3. Which table entries finish searches, by kind: one kind with a large share and at most 10
   turns is a candidate, as the edge cycle was.
4. How often and where each move is taken (`along=<width>`): one never taken goes at the next
   start, one taken only as the last move is the table's job.

Early in a run only the second gives anything: the others need searches that come near.

### The run `family2345`: the family on the 5×5×5 (Jan 1)

The test of the family: one network for the 2×2×2 to the 5×5×5, from `chosen234`'s hour-12
network, the 5×5×5 with its five family words as moves (294 moves), a constant move set and
table, nothing added by the run (`grow=0`). Vertex job `8397037990009896960` (an L4, time limit
36 hours; the first two, `5512271322446561280` and `3954236957608902656`, each ended after half
an hour without a free GPU; the project has GPU quota in europe-west4 only: 2 L4 and 1 T4), runner folder `gs://rosi-487402-mcts/runner-family2345`, image `8c63e68`; the machine
builds the branch as it is on GitHub. Entries: three build entries, `smoke` (`familysmoke`, 6
minutes) and

```bash
vertex/runner add family2345 cube-scramble family2345 cube=5 mix=2:0.05,3:0.15,4:0.3 sequence_moves=2 init=chosen234_epoch012.safetensors lr=0.0005 minutes=1440 bench_ranking=policy eval_games=2 "add_sequences=5:2U.2L.2U'.2L'/5:2U.2L'.2U'.2L/5:3U.2L.3U'.2L'/5:U.F.L.F'.2L'.F.L'.F'.2L.U'/5:U.F.L.F'.3R.F.L'.F'.3R'.U'"
```

Checked on the Mac for two minutes with the same options: 138, 168 and 294 moves, and the
5×5×5's loss among moves falls from 3.56 to 2.95 within 12 iterations of 150 steps.

Choices to know about:

- **The code on the machine is `099eb5f`**, the branch on GitHub; `f53c40a` is not pushed. For
  a run without `grow` the training is the same (a sequence's copies are drawn evenly either
  way). The benchmark beside the run is the older one: without the table, the 4×4×4 at width
  4096 only. So its rows for the 2×2×2 to 4×4×4 compare directly with `chosen234`'s stored
  ones; rows with the table and narrow widths come from the Mac.
- **Learning rate 0.0005 falling to 0.0001 over the 24 hours**, although `chosen234` had ended
  at 0.0001: the 5×5×5 is new to the network, and `chosen234` itself started so from a
  finished network without harm to the smaller cubes. With the 4×4×4's share down from 65% to
  30% this is the main risk for them, hence the guard below.
- **Shares of the positions**: 5% · 15% · 30% · 50% for the 2×2×2 to the 5×5×5.
- **The 3×3×3 keeps its two words chosen by hand**, not the family's one; the 4×4×4's are the
  family's anyway.
- **15% of a walk's steps are sequences, even over the copies**: the middle-edge cycle of the
  5×5×5 (24 of 264 copies) is 1.4% of its steps.
- **No run beside it with the 5×5×5's single turns alone**: one machine. What the moves are
  worth in the search shows by the same snapshot searched with single turns and the table
  (`:turns:endings`); whether a network trained without them would do as well stays open.

What counts: full scrambles of the 5×5×5 solved, at which width, with how many evaluations and
seconds per cube (the phone's 4×4×4: width 128, 9 thousand evaluations). And the smaller
cubes no worse than `chosen234` at hour 12: on Vertex 100 of 100 on the 2×2×2 and 3×3×3 (35.1
turns at width 117) and 40 of 40 on full 4×4×4 scrambles at width 4096 (112.7 turns); on the
Mac with the table 99 and 66 of 100 on the 3×3×3 at widths 32 and 8, and 100 and 92 of 100 on
the 4×4×4 at widths 128 and 32. **Guard:** a smaller cube clearly below these (more than 10 of
100 at a narrow width, or its loss rising from hour to hour) is told to the user with the
control file's remedy: `lr=0.0002 lr_end=0`, then `mix=2:0.05,3:0.2,4:0.4`.

### In the iOS app (Dec 31, night)

`chosen234` (hour 12) with its sequences as moves and the table looked up for every kept cube is
the app's solver now, for all three sizes (`ios/README.md`). The Swift beam is the Rust one:
moves with their quarter turns as cost, the limit in quarter turns, the table at the start of
each step. The lab writes what the app needs beside the network (`ios/tools/make_model.sh`): the
sequences as turns in the order of the network's outputs, and the table's rests.

On the same 100 full scrambles per size, Swift with Core ML on the Mac's GPU against Rust:

| cube | width | solved (Rust) | quarter turns (Rust) | evaluations per cube (Rust) | seconds per cube |
|---|---|---|---|---|---|
| 2×2×2 | 16 | 100 (100) | 11.0 (11.0) | 151 (151) | 0.01 |
| 3×3×3 | 64 | 100 (100) | 34.7 (34.4) | 1,160 (1,185) | 0.05 |
| 4×4×4 | 128 | 100 (100) | 131.5 (134.5) | 8,520 (8,719) | 0.47 |

The small differences come from Core ML's half-precision numbers. With tries over the cube's
views every width of the slider solved all 100: the 4×4×4 at width 16 in 1.17 tries (158 quarter
turns, 0.13 s), at 1024 at the first try (118, 2.9 s), at 2048 (111, 5.6 s); the 3×3×3 at width 8
in 1.84 tries (width 4 left one of 100 unsolved after 24 tries, so its slider starts at 8).
Before, the app's 4×4×4 took 2.2M evaluations and 13 to 16 s per cube on the Mac (`scramble234`,
width 4096, about 3 tries). The price is on the 3×3×3: about 35 quarter turns where
`scramble234` took 31. The phone's own speed is not measured.
