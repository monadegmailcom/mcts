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
