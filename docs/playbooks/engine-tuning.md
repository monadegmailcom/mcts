# Playbook: tuning the engine on new hardware

Run this playbook on every new machine before training: a new pod type, GPU or Mac. Also run it
after changes to the backend, the network preset, or the self-play and inference pipeline.

The goal is the most training per wall-clock minute. Do it before any training-parameter
experiment. Otherwise those experiments compare the engine instead of the hyperparameters.

Tools:

- [`experiments/engine_sweep.py`](../../experiments/engine_sweep.py): sweeps the settings as lab
  experiments. It never uses live training, so the live network and its charts stay clean for the
  training that follows.
- `examples/bench_nn.rs`: measures network latency per batch size.

The measured results are in [Reference results](#5-reference-results).

## 1. Speed settings and learning settings

| Setting | Where | Changes what the network learns? |
|---|---|---|
| `backend` (`tch` / `candle`), `device` | System panel, `--backend`, `MCTS_BACKEND` | No. Only after a backend bug, see [§6](#6-pitfalls) |
| `infer_batch` (positions per network call) | System panel | No |
| `infer_workers` (model replicas, spread over the GPUs) | System panel | No |
| `self_play_threads`, `eval_threads` (`0` = all cores but two) | Knobs | No |
| `OMP_NUM_THREADS` | Environment (`mcts-lab` sets `1`) | No |
| `eval_every`, `eval_games` | Knobs | No, but they cost time |
| `games_per_iteration` | Knobs | Yes: how fresh the data is, and samples per iteration |
| `games_in_flight` (`0` = auto) | Knobs | A little: above `games_per_iteration`, a game spans more weight updates |
| `train_steps` × `batch_size` | Knobs | Yes: samples per iteration, and the number of updates |
| `train_during_self_play` (tch only) | Knobs | A little: the games play with weights one iteration older |
| Network preset | Experiments tab, or the checkpoint | Yes |

**Rules:**

- Tune the speed-only settings freely, by throughput.
- For the coupled settings, keep the **sample reuse** fixed:
  `train_steps × batch_size / positions per iteration`.
  - Twice the games per iteration need twice the train steps.
  - The SGD split (`train_steps` vs `batch_size`) is free at a constant product.
- `batch_size` × `train_steps` at the same product is *not* the same learning: fewer, larger steps
  are fewer updates. 200 × 1024 trained UTTT well at lr 6e-4 to 2e-3. Confirm with a short strength
  comparison when you change it a lot.

## 2. How the pipeline works

You need this to read the numbers.

- **Closed loop.**
  - Each self-play game has exactly one network request in flight; there is no virtual loss.
  - Games in flight = the `games_in_flight` knob, or with `0` (auto)
    `min(games_per_iteration, infer_batch × infer_workers × 2)`, at most the request queue
    (`4 × infer_batch × infer_workers`).
  - Throughput = games in flight / round-trip time of one request.
  - The queues never "fill up". A game's next request exists only after its last answer has come
    back.
- **Continuous self-play.** Games run on across iterations (`SelfPlayPool`).
  - An iteration ends once `games_per_iteration` games have finished. The other games pause
    after their current move and continue in the next iteration, with a fresh search tree, so
    their next moves are searched with the new weights.
  - So the batches stay full to the end of the phase. Only the paused games' last move runs with
    shrinking batches.
  - More games in flight than `games_per_iteration` is possible: each game then spans
    `games_in_flight / games_per_iteration` iterations on average. How that affects learning is
    not measured yet; stay at 2 or below until it is.
  - Reset and Load → Live drop the paused games. After that, and after a lab start, the first
    iteration returns the shortest games and the next ones the longest: game length and self-play
    W/D/L wobble for two or three iterations.
  - A run's games still in flight at its end are dropped, and they are the longer ones. Over a
    long run that doesn't matter; a short experiment sees slightly shorter games.
- **Inference worker.** Each worker is a serial loop, with its own model replica:
  1. collect a batch from the queue;
  2. copy it to the GPU;
  3. run the forward pass (many small kernels);
  4. read the results back;
  5. wake the games.

  The GPU idles during the host-side steps. A second worker per GPU overlaps them.
- **Fixed cost per network call.** One call costs about the same for 16 and for 512 positions
  (MPS: 1.2–1.6 ms). So batches should be as large as the games in flight allow.
- **Batch tail.** Before continuous self-play, every game of an iteration started together and
  the phase lasted until the longest one ended, with ever smaller batches. Now only the last move
  of the paused games shrinks the batches.
- **SGD** runs on GPU 0 in one thread and is bound by kernel launches. On the A4000 a step of the
  `block_deep` net costs about 20 ms for batch sizes 256 to 1024. So few large steps are faster
  than many small ones.
- **SGD during self-play** (`train_during_self_play`, libtorch only). With libtorch every
  inference replica is a copy of the trainer's weights, so the trainer can update its own weights
  while the replicas serve self-play.
  - With the knob on, an iteration's SGD runs on a second thread while its games are played. It
    trains on the buffer without this iteration's games; they are added afterwards. Then the new
    weights are copied into the replicas, with no request in flight.
  - So the games play with the weights published one iteration earlier than in sequence, as in
    the original AlphaZero, where self-play and training run independently. How that affects
    learning is not measured yet.
  - While the replay buffer is empty (the first iteration, after Reset, every experiment's start)
    the iteration runs in sequence.
  - candle shares the weights between trainer and replica 0, so the knob has no effect there; the
    knob panel says so.
  - Both threads launch their kernels on the GPU's default stream: they queue behind each other
    rather than run side by side, but the SGD fills the gaps self-play leaves. Separate CUDA
    streams would need a small C++ shim (tch has no stream API); try that only if the pod shows a
    gain worth extending.
  - An inference call's copy back to the host waits for the SGD kernels queued before it, so
    self-play gets slower. What counts is games per training minute.
  - The iteration time chart and the sweep's SGD column then show only the SGD time that
    self-play does not cover.
  - Measurable only on CUDA: on Apple GPUs libtorch serializes all MPS calls behind one lock.
- **Evaluation** has few games in flight (2 × `eval_games` per opponent), so GPU use is low.
  Amortize it with `eval_every`.

**Consequence:** 30–40% GPU and about 25% CPU utilization are normal for this design.

- `nvidia-smi` "utilization" is the share of time a kernel runs, not how much of the GPU's compute
  it uses.
- Don't chase 100%. Chase simulations/s and seconds per iteration.
- Run4 on the A4000, by phase:

  | Phase | Share of wall time | CPU | GPU |
  |---|---|---|---|
  | Self-play | 80% | 27% | 39% |
  | SGD | 9% | 7% | 23% |
  | Evaluation | 8% | 18% | 30% |

## 3. What to measure

`/api/state` → `history`, per iteration:

| Field | Meaning |
|---|---|
| `simulations_per_sec` | Self-play throughput |
| `self_play_ms`, `train_ms`, `eval_ms` | Phase times |
| `batch_size_mean` / `_std` / `_max` vs `max_batch_size` | How full the network calls are |
| `inference_us_mean` | Time per network call |

`/api/state` → `utilization` gives CPU and GPU per phase.

- **Target:** seconds per iteration at fixed learning settings, `self_play + train + eval / eval_every`.
- **Secondary:** simulations/s.
- `sims/s` depends only weakly on `simulations_per_move`. Still, sweep at the sims you will train
  with.

## 4. Procedure

### Step 0: check the machine (5 min)

- **GPU:** `nvidia-smi` shows the GPU, and the driver supports CUDA ≥ 12.8.
- **CPU count:**
  - On pods, `nproc` shows the *host's* cores (128 on the A4000 pod). The usable count is the
    cgroup quota: `cat /sys/fs/cgroup/cpu.max`, quota / period. On the A4000 pod that was 15, while
    RunPod advertised 18.
  - The lab's `system.cpu_cores` shows what the lab uses.
- **Lab log:** the first lines of `lab.log` name the device. libtorch must report CUDA.
  - GPU at 2–4% while the process uses about 1600% CPU means libtorch runs on the CPU.
    `libtorch_cuda` was not linked; `build.rs` forces it.
  - All cores busy and self-play 6–7× slow means libtorch's OpenMP pool spins one thread per host
    core. `OMP_NUM_THREADS=1` fixes it; `mcts-lab` sets it.
- **Quiet machine:** nothing else runs during measurements (no `cargo build`, no second lab).

### Step 1: network micro-benchmark (5 min, optional)

```bash
cargo run --release --features tch,cuda --example bench_nn nets=block,block_deep backends=tch,candle
```

- On the Mac, use `--features tch,metal`.
- It shows the latency per batch size (the fixed overhead) and the time per training step, per
  backend.
- Expect libtorch to beat candle: 2–4× for the block nets, about 17× for the ResNet on MPS.

### Step 2: sweep as experiments (20–40 min)

**Never sweep with live training.** Its iterations would end up in the training history and the
charts of the run that follows.

1. Upload the network to train and pause live training. Queued experiments run only while live
   training is paused.
2. Set the knobs the run will use, at least `simulations_per_move`.
3. Run the sweep, through the SSH tunnel to the pod (Python is not installed there):

   ```bash
   python3 experiments/engine_sweep.py --api http://localhost:18080 --gpus 1 \
       --init uttt_run4_iter4703.safetensors --net block_deep --set simulations_per_move=200
   ```

**What the script does:**

- It queues one experiment per configuration, each starting from the `--init` checkpoint.
  Experiments have their own network, replay buffer and inference service.
- Each experiment runs 4 iterations (`--iters`) with a token evaluation: 2 games against random, at
  1 sim.
- It drops the first iteration as warm-up.
- It prints self-play and SGD time per iteration, **games per training minute** (the target),
  sims/s, the mean batch (positions per network call), and a NaN check of the losses.
- The records stay in the Experiments tab; their weight files are deleted.
- The base hyperparameters are the lab's current knobs, plus `--set`. The system settings
  (backend, batch, workers) come from the System panel.

**The standard sweep** changes one variable at a time from that base. Pass a JSON file for other
configurations, e.g. the winners combined:

1. Inference workers per GPU: 1, 2 (baseline), 3.
2. Inference batch: 256, 512, 1024. Keep games in flight ≥ 2 × batch × workers.
3. Twice the games per iteration with twice the train steps, which keeps the reuse. On the A40 at
   200 sims this gave +37% games per minute; on the A4000 at 64 sims it didn't help.
4. SGD split: twice the steps at half the batch.
5. Self-play threads: all cores vs auto (all but two). The difference is small; it gave +3–8% on
   the A40 with 7 cores.
6. SGD during self-play (`train_during_self_play`). Not measured on CUDA yet.

**Then:**

- Compare `tch` vs `candle` once per new hardware, with the `system.backend` of a JSON
  configuration.
- Check `eval_every` and `eval_games` in the real run: evaluation should take ≤ 10% of the wall
  time.
- **Multi-GPU:** check the NaN column first. On a 2 × A40 pod, every inference replica on GPU 1
  returned NaN; see [§6](#6-pitfalls).

### Step 3: apply and record

- Set the winners in the System panel and the knobs. Add the hardware's row to
  [Reference results](#5-reference-results).
- Load the network into Live and start the run. Its history starts empty.
- **When to change system settings:** a change rebuilds the trainer and the inference service.
  - It keeps the weights but restarts the AdamW moments and the EWA weights.
  - Make the change before a run, not in the middle of an experiment.

## 5. Reference results

All numbers are for UTTT at 64 sims/move with 1024 games per iteration unless stated.

| Hardware | Setup | sims/s |
|---|---|---|
| Mac M4 (10 cores), tch on MPS | `block`, batch 512, 1 worker | 245–265k |
| Mac M4, candle on Metal | `block`, after the LayerNorm fix | 62k |
| RunPod RTX A4000, 15 vCPU (cgroup), EPYC 7702 | tch `block`, 1 worker | 259k |
| same | tch `block_deep`, 1 worker | 223k |
| same | candle `block` / `block_deep` | 194k / 144k |
| same | tch `block_deep`, 2 workers, SGD 200 × 1024 | 274–291k (300k at 200 sims) |
| RunPod 1 × A40, 7.65 vCPU (cgroup) | tch `block_deep`, 200 sims, 2 workers, batch 512 | 321k |
| same | as above with 2048 games, SGD 400 × 1024, 7 threads | 469k; 36 games/s instead of 26.6 |

**A40 sweep** (Nov 26, `block_deep`, 200 sims, 1024 games, SGD 200 × 1024; run through live
training, before the switch to experiments):

| Setup | sims/s | Mean batch |
|---|---|---|
| 2 workers, batch 512 (baseline) | 321k | 285 |
| 1 worker | 280k | 433 |
| 3 workers | 330k | 190 |
| Batch 256 / 1024 | 302k / 303k | 217 / 278 |
| 2048 games | 445k | 442 |
| 7 self-play threads (auto: 5) | 348k | 323 |
| 2048 games, SGD 400 × 1024, 7 threads | 469k | 428 |

During self-play the CPU was 53% busy (3.7 of 7 cores) and the GPU 40%.

**Continuous self-play on the Mac M4** (Nov 28, tch on MPS, 1 worker, `block_deep` from deep27h,
200 sims, 1024 games, SGD 200 × 1024; 5 iterations, the first left out). Old and new build
alternated, back to back:

| Setup | Self-play per iteration | Games per training minute | sims/s | Mean batch |
|---|---|---|---|---|
| Before: all games start and end within the iteration (2 runs) | 49.9 / 50.0 s | 1182 / 1178 | 217k / 216k | — |
| Continuous, auto in flight (1024) | 46.1 s | 1273 (+8%) | 241k (+11%) | 510 of 512 |
| Continuous, 2048 in flight, batch 1024 (earlier session) | 42.0 s | 1391 (+18%) | 257k | 1015 of 1024 |

- The batches now stay full to the end of the phase.
- 2048 in flight at batch 512 tied with 1024 (1264 games per minute): more games than the
  pipeline holds (2 × batch × workers) add nothing.
- A larger batch needs the games to fill it. At 1024 games per iteration that means 2048 in
  flight, so each game spans two iterations; the effect on learning is not measured.
- A first baseline run, right after several builds, warmed up from 164k to 226k sims/s. Alternate
  the builds and compare only stable runs.

**A4000 sweep** (Nov 23, `block_deep`, SGD 800 × 256 unless stated):

| Setup | sims/s | Mean batch |
|---|---|---|
| Batch 256 | 121k | 232 |
| Batch 512 | 197k | 459 |
| Batch 1024 | 208k | 669 |
| Batch 512, 2048 games | 190k | |
| Batch 1024, 2048 games | 169k | |
| 1 worker | 152k | 433 |
| **2 workers** | **217k** | 359 |
| 4 workers | 162k | 181 |
| 8 workers (old default) | 82k | 94 |

**SGD on the A4000.** About the same 205k samples per iteration, split differently:

| Split | Time per iteration |
|---|---|
| 800 × 256 | 15.6 s |
| 400 × 512 | 7.9 s |
| 200 × 1024 | 4.2 s |

**Iteration time on the A4000**, before and after tuning (Nov 23):

| Phase | Before | After |
|---|---|---|
| Self-play | 17–27 s | 12 s |
| SGD | 15.6 s | 4.3 s |
| Evaluation | 25–32 s every iteration | 31 s every 10th iteration |
| **Iteration** | **57 s** | **19 s** |

**Mac M4, network call cost** (block net, tch on MPS):

| Positions per call | 16 | 256 | 512 | 1024 |
|---|---|---|---|---|
| ms per call | 1.16 | 1.19 | 1.56 | 2.39 |
| positions/s | 14k | 215k | 328k | 429k |

**Lessons:**

- **Batch size:**
  - Inference batch 64 gave 22–28k sims/s on the Mac; 256 gave 97k. The default is now 512.
  - At 256 games per iteration the batches averaged about 180, because of the tail. That is why
    the UTTT default is 1024 games.
- **Pod vs Mac:** the A4000 pod was only as fast as the M4 with one worker.
  - The pod is not CPU-limited (`top` showed about 240%).
  - The bottleneck is the serial inference loop, so more vCPUs alone won't help.
- **Network preset:** `block_deep` costs only 14% sims/s on CUDA, against 1.7× the inference
  latency on MPS.

## 6. Pitfalls

**What did not help:**

- 2048 games per iteration on the A4000 at 64 sims. On the A40 at 200 sims, with twice the train
  steps, it gave +37%: this depends on the hardware, so sweep it.
- Inference batch 1024 (a tie on CUDA, slower on MPS), with at most 1024 games in flight. With
  2048 in flight it was faster on MPS; see the continuous self-play table in §5.
- 3 or more workers per GPU: slower on the A4000, a tie on the A40.
- Two batches in flight per worker on MPS: libtorch serializes MPS calls behind a global lock.
- More self-play threads on the Mac. On the 7-core A40 pod, all cores instead of auto gave +3–8%.
- Updating the EWA weights only every 8 SGD steps.

**Multi-GPU returned NaN** (Nov 26, 2 × A40, unresolved):

- Every inference replica on GPU 1 returned NaN from the first self-play phase on, with tch and
  candle alike. GPU 0 alone ran clean.
- The NaN search results then poisoned the training targets. Before the losses turned NaN, the
  held-out loss had already tripled.
- No ECC errors, and `nvidia-smi` showed peer-to-peer as OK. The cause is either the host's
  GPU-to-GPU copy or the lab's replica sync across GPUs.
- On a multi-GPU pod, check the sweep's NaN column and the first iterations' losses before a long
  run. Otherwise run on one GPU.

**Bugs that looked like slow hardware or a network that doesn't learn:**

- **Linker:** it dropped `libtorch_cuda`, so libtorch ran on the CPU.
- **OpenMP threads:** see Step 0.
- **candle on Metal:**
  - It segfaulted with two networks at once; fixed by a global lock.
  - It is slower than candle on the CPU for convolutions.
- **candle LayerNorm:** it had no backward pass, so every layer in front of it never learned.
  - Since then, a test checks that every parameter changes after a step.
  - Another test checks that both backends follow the same loss curve from identical weights.
  - After a backend change, check that both still hold.

**Measurement mistakes:**

- **Warm-up:** the first iteration after a start or a system change is slower. Discard it.
- **Sweeping with live training** puts the sweep's iterations into the next run's history and
  charts. Use experiments.
- **Utilization is not a bottleneck diagnosis.** "CPU-bound" was claimed once without a
  measurement, and it was wrong. Measure phase times and batch sizes.
- **Hardware faults:** a `CUDA error: unknown error` on a GPU that looks healthy can be a host
  fault. Check the provider's notices before debugging code.

## 7. Ideas not tried yet for more throughput

| Idea | Expected effect |
|---|---|
| Virtual loss, several requests per game | More games in flight from the same games |
| CUDA graphs for the forward pass | Fewer kernel launches per call |
| Pinned host memory | Faster copies to and from the GPU |
| Timing instrumentation of the inference workers | Shows where a batch's 2.3 ms go (about 0.45 ms is GPU compute) |
