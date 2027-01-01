# Training the cube on Vertex AI

The RunPod image ([Dockerfile](../Dockerfile)) also runs as a Vertex AI custom job. A job
replaces the image's start command (SSH server + Browser Lab) with a headless command and ends
when it does. There is no lab UI and no SSH: progress goes to the job's log, and everything a run
keeps goes to a bucket.

| | |
|---|---|
| Project | `rosi-487402`, region `europe-west4` |
| GPU quota | 1 × NVIDIA L4 and 1 × NVIDIA T4 for custom training (see [GPU](#gpu)) |
| Machine | `g2-standard-8` (8 vCPUs, 32 GB) + 1 L4 |
| Bucket | `gs://rosi-487402-mcts`, mounted in the job at `/gcs/rosi-487402-mcts` |
| Image | `europe-west4-docker.pkg.dev/rosi-487402/ghcr/monadegmailcom/mcts-runpod:<commit>` |
| Job configs | [cube-test](../vertex/cube-test.yaml), [cube-sweep](../vertex/cube-sweep.yaml), [cube-train](../vertex/cube-train.yaml), [cube-bench](../vertex/cube-bench.yaml), [cube-train-beam](../vertex/cube-train-beam.yaml), [cube-runner](../vertex/cube-runner.yaml), [cube-scramble](../vertex/cube-scramble.yaml) |

The plan has three stages:

1. **Test** (10 minutes): does the image run on the L4, and how fast?
2. **Engine sweep** (1–2 hours): which inference batch, workers, games in flight and threads suit
   this machine.
3. **Training**: a long run with the chosen settings, steered through the control file.

## Setup (done once, Nov 29, 2026)

- APIs: Vertex AI, Cloud Storage and Artifact Registry are enabled.
- **Bucket** `gs://rosi-487402-mcts` in `europe-west4`: uniform bucket-level access, public access
  prevented, the default 7-day soft delete (see [Cost](#cost-unverified)).
- **Artifact Registry** repository `ghcr` in `europe-west4`: a *remote* repository with upstream
  `https://ghcr.io`. Vertex pulls `…/ghcr/monadegmailcom/mcts-runpod:<tag>` through it. On the
  first pull it fetches the image from GitHub and keeps a copy (about 12 GB stored), so there is
  nothing to copy or push from here. This works because the GitHub package is public.
- **Permissions:** none added. Jobs run as the Vertex AI Custom Code Service Agent
  (`service-712444180505@gcp-sa-aiplatform-cc.iam.gserviceaccount.com`), whose project role can
  already download from Artifact Registry and read and write objects in the project's buckets.

## GPU

- **T4** (`n1-standard-8` + `NVIDIA_TESLA_T4`): quota 1 in `europe-west4`. The first test job
  waited 36 minutes and then failed with "Resources are insufficient in region: europe-west4":
  Google had no T4 free. No machine was allocated.
- **L4** (`g2-standard-8` + `NVIDIA_L4`): quota granted on Nov 29, 2026 within about an hour of
  the request (Cloud Quotas preference `vertex-l4-europe-west4`, quota
  `CustomModelTrainingL4GPUsPerProjectPerRegion`). The job configs use it; to go back to the T4,
  change `machineType` and `acceleratorType`.
- **An L4 is not always free:** on Dec 1 and 2, 2026 four jobs in a row failed after 30 to 50
  minutes of waiting with "Resources are insufficient in region: europe-west4"; the fifth got its
  machine. A job that waits costs nothing.
- **Other regions as a fallback:** on Jan 1, 2027 two jobs in a row found no L4 in
  `europe-west4` and the third got one. The project has GPU quota there only (2 L4, 1 T4), so
  one L4 each was requested for `europe-west1` and `europe-west3` and granted within the hour
  (Cloud Quotas preferences `vertex-l4-europe-west1` and `vertex-l4-europe-west3`; an increase
  needs a contact address in the request). A job there is the same config with
  `--region=<region>`: the image still comes from the repository in `europe-west4` and the
  bucket stays where it is. Untested.
- **Test result** (L4, image `ceb088f`, the defaults of `train_rubiks`): 313k sims/s, 23 s of
  self-play + 5 s of SGD per iteration, mean inference batch 387. The M4 does 110–140k sims/s and
  about 80 s per iteration. The machine came within a minute; the first job's image pull took
  about 7 minutes, the next job started 30 seconds after it was created.
- **The driver path:** Vertex mounts the NVIDIA driver at `/usr/local/nvidia` (driver 580, CUDA
  13.0 on the test machine). The image's `LD_LIBRARY_PATH` lists only `/usr/local/cuda/lib64`, so
  the configs add `/usr/local/nvidia/lib64`; without it `train_rubiks` stops with "error while
  loading shared libraries: libcuda.so.1" (exit status 127).
- The configs use backend `tch`. On the L4 (compute capability 8.9) candle's kernels, compiled
  for 8.0, should run too (untested); on the T4 (7.5) they don't.
- `g2-standard-12` or `-16` give the L4 more CPU cores for self-play threads, at a higher price.

## Before a job

1. **Build the image** from `main` once the commit is pushed:

   ```bash
   gh workflow run docker.yml
   ```

   The image tag is the commit's short hash (`git rev-parse --short=7 HEAD`).
2. **Make the new tag known to the remote repository.** Vertex checks that the image exists before
   it starts a job, and the repository only knows tags it has fetched. Fetching the manifest (a few
   KB) is enough; the layers follow on the job's first pull:

   ```bash
   curl -s -o /dev/null -w "%{http_code}\n" -H "Authorization: Bearer $(gcloud auth print-access-token)" -H "Accept: application/vnd.oci.image.index.v1+json, application/vnd.docker.distribution.manifest.v2+json" https://europe-west4-docker.pkg.dev/v2/rosi-487402/ghcr/monadegmailcom/mcts-runpod/manifests/<tag>
   ```

3. **Upload the starting checkpoint** (once):

   ```bash
   gcloud storage cp checkpoints/rubiks_run1_iter0030.safetensors gs://rosi-487402-mcts/checkpoints/
   ```

4. **Put the tag into the job config:** replace `IMAGE_TAG` in the YAML file.

## Running a job

```bash
gcloud ai custom-jobs create --region=europe-west4 --display-name=cube-test --config=vertex/cube-test.yaml
```

```bash
gcloud ai custom-jobs stream-logs <job-id> --region=europe-west4
```

```bash
gcloud ai custom-jobs cancel <job-id> --region=europe-west4
```

- **Billing starts** when the machine is provisioned, image pull included, and ends with the job.
  `scheduling.timeout` in each config caps a job that hangs.
- **Every job starts on a fresh machine** and pulls the image again, from the repository in the
  same region. Only the bucket persists between jobs.
- **The device line** at the start of the log must name CUDA: `train_rubiks` falls back to the
  CPU silently when it sees no GPU.

## A training run

`train_rubiks save=<name>` keeps its run in the checkpoint folder, here
`gs://rosi-487402-mcts/checkpoints/`:

| File | Written |
|---|---|
| `<name>.safetensors` | the weights, after every iteration |
| `<name>_iter<NNNN>.safetensors` | a snapshot every `snapshot_every` iterations |
| `<name>.iterations.jsonl` | one JSON record per iteration: self-play rounds, losses, throughput, the evaluation when there was one |
| `<name>.buffer` | the replay buffer, every `buffer_every` iterations and at the end (about 0.7 GB at 500k positions) |
| `<name>.control` | by you, see below |

**Restarting continues the run.** A job started again with the same `save` loads the weights, the
iteration count, the training time and the replay buffer, and ignores `init`. `minutes` is the
run's total. A cancelled job loses the iterations since the last buffer save from the buffer, and
at most one iteration of training.

**The control file** steers a running job without a restart. `train_rubiks` reads
`<name>.control` before every iteration: `key=value` options that override the job's arguments,
`#` starts a comment.

```bash
echo "lr=0.0003 eval_every=10" | gcloud storage cp - gs://rosi-487402-mcts/checkpoints/rubiks_vertex_run1.control
```

- Every option except `backend`, `device`, `infer_batch`, `infer_workers`, `save` and `init` can
  change: learning rate, sims, games, train steps, evaluation, `first_round`, `discount`,
  `minutes`, `snapshot_every`, `buffer_every`.
- `stop=1` ends the job cleanly after the current iteration, buffer saved. Remove it before
  starting the run again.
- A file that doesn't parse is ignored with a warning in the log; the job keeps its settings.

**Analysing:** download the records and snapshots, e.g.

```bash
gcloud storage cp gs://rosi-487402-mcts/checkpoints/rubiks_vertex_run1.iterations.jsonl .
```

A snapshot loads into the local lab with **Load → Live** after copying it to `checkpoints/`.

## The engine sweep

[vertex/cube-sweep.yaml](../vertex/cube-sweep.yaml) runs [docker/rubiks-sweep](../docker/rubiks-sweep):
4 iterations of `train_rubiks` per configuration (the first is warm-up), all from the same
checkpoint, with the runs' files kept on the machine. It writes one line per configuration to
`gs://rosi-487402-mcts/sweeps/<time>.txt`: seconds of self-play and SGD per iteration, games per
training minute, sims/s and the mean inference batch. The standard list varies inference workers,
inference batch, games in flight, self-play threads and games per iteration; arguments after the
checkpoint replace it.

The lab's sweep (`experiments/engine_sweep.py`) needs the lab's HTTP API, which a Vertex job
doesn't expose, and Python, which the image doesn't have. `train_during_self_play` exists only in
the lab, so the cube sweep doesn't cover it.

## The solver benchmark

[vertex/cube-bench.yaml](../vertex/cube-bench.yaml) runs `bench_rubiks`
([examples/bench_rubiks.rs](../examples/bench_rubiks.rs)) on a trained network: it solves the same
number of cubes at every scramble depth with more search than training uses, to tell whether the
search or the network limits the solver.

- `mcts:<sims>` steps: the evaluation benchmark (MCTS, one move at a time) at that many
  simulations per move.
- `beam:<width>` steps: beam search over the network's value
  ([src/games/rubiks_beam.rs](../src/games/rubiks_beam.rs)): it keeps the `width` best cubes per
  move and can leave a wrong path, which the move-by-move MCTS can't.
- Every step scores like the evaluation (`Σₙ p₁⋯pₙ`) within the same move budgets, and appends
  its record to `gs://rosi-487402-mcts/checkpoints/<out>.jsonl` (per depth: cubes, solves, moves;
  beam steps also count network evaluations).
- **Reading it:** if the solve rates at depths 11–13 rise clearly with more simulations or a wider
  beam, the search is the limit and a stronger solver pays off without new training. If they stay
  flat, the network is the limit and training needs a better signal.

## Training with beam search

The solver benchmark showed that the run1 network guides a beam search much further than its own
MCTS: at width 2048 the beam solved about 80% of the cubes at every depth from 15 to 26 (MCTS at
25,600 simulations per move: 20–40%), with solutions of 30–40 moves. Self-play MCTS only learns
from what it solves itself, so cubes past its edge only ever get the label 0.

[vertex/cube-train-beam.yaml](../vertex/cube-train-beam.yaml) therefore adds a beam search phase
to every iteration of `train_rubiks` (`beam_secs`, `beam_width`, `beam_ranking`, `beam_min`,
`beam_span`, `beam_copies`, `beam_threads`; see the options in
[examples/train_rubiks.rs](../examples/train_rubiks.rs)). The beam solves cubes from the first
depth the last evaluation solved less than 95% of, and every solution becomes training positions:
the policy target is the solution's move, the value target `γ^(moves to go)`, the label a solved
self-play round gets. The run uses `γ = 0.98`, so long solutions keep a clear value.

`beam_ranking` decides which cubes the beam keeps per step: `value` (the default), `policy` (the
path's probability), `top<k>` (by value, expanding only the `k` most likely moves) or
`mix<weight>` (`ln value + weight × Σ ln p`). On 100 random cubes with the run5 network
(iteration 1650), every ranking that uses the policy solved all of them, the value 96: `mix0.2`
at width 2048 gave the shortest solutions (median 34, longest 52, against 36 and 86) with fewer
evaluations, `top4` at width 4096 matched it at half the value's cost.

Each iteration record has a `beam` field (per depth: cubes searched, solved, moves; positions,
network evaluations, seconds), and the log prints a `beam w<width> <ranking> depths …` line per iteration.
`fail_values=0` keeps failed MCTS rounds out of the value training (their positions still train
the policy): their label 0 says "can't be solved" about cubes the beam solves, and with both labels
in the buffer run2 (γ 0.98, `fail_values=1`) got worse at beam search instead of better.
All beam options and `fail_values` can be changed with the control file. The evaluation in the run is still MCTS
at 400 simulations; to measure the beam itself, run `bench_rubiks` on a snapshot.

## The job runner: several runs on one machine

A Vertex job is one machine for one program: when the program ends, the machine goes, and the
next run waits for a GPU again (on Nov 30, 2026 that took two tries and up to an hour). The job
runner ([docker/mcts-runner](../docker/mcts-runner)) keeps the machine instead. It works through
a queue in the bucket, one entry after the other, and reports back next to it. Inside a run, the
control file (`<save>.control`) still steers training as before.

| File in `gs://rosi-487402-mcts/runner/` | Written by | Holds |
|---|---|---|
| `queue` | you | entries `<id>: <command> <args...>` (run once each, in order), `cancel <id>`, `idle <minutes>`, `poll <seconds>` |
| `status` | the runner, every poll | what runs and for how long, what waits, the last finished entries |
| `done` | the runner | one line per finished entry: id, exit code (or `cancelled`), minutes, end time |
| `logs/<id>.log` | the runner, every poll | the entry's output so far |

- **Start** [vertex/cube-runner.yaml](../vertex/cube-runner.yaml) like any job. The queue may be
  filled before or after; the runner reads it every `RUNNER_POLL` seconds (60).
- **From the Pi or the Mac**, [vertex/runner](../vertex/runner) does the bucket work:

  ```bash
  vertex/runner add run4 train_rubiks backend=tch init=rubiks_vertex_run1.safetensors save=rubiks_vertex_run4 minutes=600
  vertex/runner status
  vertex/runner log run4
  vertex/runner cancel run4      # hard stop; for a clean end of a training run write stop=1 to its control file
  vertex/runner exit             # end the job after the entries before this one
  ```

- **Arguments** are plain words (no quotes), as on the command line of the job configs.
- **Cost guard:** the runner ends the job after `RUNNER_IDLE_MINUTES` (30) with nothing to do, so
  an empty queue doesn't keep a GPU paid. `idle 0` in the queue keeps it waiting.
- **Restarts:** a new runner job on the same folder skips the entries in `done` and starts the
  first unfinished one again (a training run then resumes from its files). A runner refuses to
  start while another machine's status is fresh (updated within three polls).
- **On RunPod** the same runner works on a local folder, see [RUNPOD.md](../RUNPOD.md); there SSH
  is the direct way to steer, the runner only queues runs.

## The scramble run

One brick network for the 2×2×2, 3×3×3 and 4×4×4, trained on scrambles alone
([cube-ladder-plan.md](playbooks/cube-ladder-plan.md), section 16).
[vertex/cube-scramble.yaml](../vertex/cube-scramble.yaml) is the job runner on a folder of its
own, `gs://rosi-487402-mcts/runner-cube234s`, so a speed test, the long run and whatever
follows share one machine and one wait for a GPU. The run is `train_rubiks` with scramble steps
and no games, started by [docker/cube-scramble](../docker/cube-scramble).

**Start** (after [Before a job](#before-a-job), steps 1, 2 and 4; build the image from the
run's branch with `gh workflow run docker.yml --ref <branch>`):

```bash
export RUNNER_URL=gs://rosi-487402-mcts/runner-cube234s
```

```bash
vertex/runner add smoke cube-scramble smoke234 minutes=4 epoch=2 scramble=3000 warmup=300
```

```bash
gcloud ai custom-jobs create --region=europe-west4 --display-name=cube-scramble --config=vertex/cube-scramble.yaml
```

The smoke entry is the whole run in small: its log must name `tch CUDA`, show a line per size
in every iteration with the positions per second, an epoch with its evaluation and benchmark,
and end with `smoke234.bench.log` in the checkpoint folder. Then the long run:

```bash
vertex/runner add cube234s cube-scramble
```

Options after `cube-scramble` override its settings (`minutes=2880`, `batch=512`).

**Reading it** (all in `gs://rosi-487402-mcts/checkpoints/`):

| File | Holds |
|---|---|
| `cube234s.iterations.jsonl` | a record per iteration (20,000 steps): training minutes, learning rate and per size its scramble steps and losses (`scramble`, and `practice[].scramble`); at an epoch's end the evaluation by MCTS (`eval`) and the benchmark at widths 8 and 16 (`bench`) |
| `cube234s.bench.log` | per epoch snapshot: cubes solved by wide beam searches, for every size |
| `cube234s_epochNNN.safetensors` | the snapshot at the end of epoch NNN (every 60 training minutes) |
| `cube234s.safetensors` | the weights after the last iteration |

```bash
vertex/runner log cube234s
```

```bash
gcloud storage cat gs://rosi-487402-mcts/checkpoints/cube234s.bench.log | tail -n 20
```

**Steering it:** the control file is read before every iteration and holds all overrides at
once; an option taken out of it is back at the run's setting.

```bash
echo "mix=2:0.03,3:0.3" | gcloud storage cp - gs://rosi-487402-mcts/checkpoints/cube234s.control
```

- `mix=2:<share>,3:<share>`: the shares of the 2×2×2 and the 3×3×3; the 4×4×4 has the rest.
- `lr=<rate> lr_end=0`: holds the learning rate there, in place of its fall from `lr` to
  `lr_end` over the run's minutes.
- `stop=1`: ends the run after the iteration, the weights saved. The runner then goes on with
  the queue, or ends the job after 45 idle minutes. A later start takes the `stop` out itself.

**Going on after a stop or beyond its minutes:** a queue entry runs once, so add the run again
under a new id with the same options (`vertex/runner add cube234s-b cube-scramble cube234s`);
it goes on from the run's files. For more minutes add `minutes=<total>` and put
`lr=0.0001 lr_end=0` into the control file: the learning rate's fall is spread over the run's
minutes, so a longer total alone would raise it again.

**A new run from another run's network:** `vertex/runner add <id> cube-scramble <name>
init=<other>.safetensors lr=<rate> minutes=<minutes>`. The new run's clock starts at 0, so give
it the learning rate the other run had reached and the minutes that are left.

**After a lost machine or the job's time limit** (30 hours): create the job again. The runner
starts the unfinished entry again and the run goes on from its weights and records; it loses
the steps since the last iteration.

**The run of Dec 27** started as `scramble234` with the trial trainer `fit_scrambles` (image
`1a803c2`, since removed), whose files are `scramble234.scrambles.jsonl`,
`scramble234_mNNNN.safetensors` and `scramble234.bench.log`. Its job runner's folder is
`gs://rosi-487402-mcts/runner-scramble`, with the entry `scramble234: cube-scramble batch=2048`.
A job that reads that folder must run image `1a803c2`: a later image has another
`cube-scramble`, which would take `batch=2048` for an option of a new run named `cube234s` and
start that from scratch. So later images have a runner folder of their own.

**The run with sequences as moves** (`seq234`, Dec 30;
[cube-ladder-plan.md](playbooks/cube-ladder-plan.md), section 20) is the same job on a runner
folder of its own, `gs://rosi-487402-mcts/runner-seq234`. The job's config is
`vertex/cube-scramble.yaml` with the image tag and that folder put in:

```bash
sed -e "s/IMAGE_TAG/<short commit>/" -e "s/runner-cube234s/runner-seq234/" vertex/cube-scramble.yaml > seq234.yaml
```

```bash
export RUNNER_URL=gs://rosi-487402-mcts/runner-seq234
```

```bash
vertex/runner add smoke cube-scramble seqsmoke sequence_moves=1 bench_ranking=policy eval_games=8 minutes=4 epoch=2 scramble=3000 warmup=300
```

```bash
gcloud ai custom-jobs create --region=europe-west4 --display-name=cube-sequences --config=seq234.yaml
```

```bash
vertex/runner add seq234 cube-scramble seq234 sequence_moves=1 bench_ranking=policy eval_games=8
```

These three options must stand in every later entry of the run too (`vertex/runner add seq234-b
cube-scramble seq234 sequence_moves=1 bench_ranking=policy eval_games=8`): the first decides
the network's outputs, the other two keep an epoch's end short (with 120 moves per cube the
trainer's own evaluation otherwise takes several times as long). In the smoke entry's
`seqsmoke.bench.log` the 3×3×3 and 4×4×4 rows must say "% of the moves sequences": without it
the benchmark solved with turns only. Its cubes are those of `cube234s` and `scramble234`, with
limits and lengths in quarter turns.

If the registry answers 404 for a new tag while GitHub has it (step 2 of
[Before a job](#before-a-job)), fetch the manifest by the digest the build printed
(`…/manifests/sha256:<digest>`) and name the image so in the config: `mcts-runpod@sha256:<digest>`.

```bash
python3 -I experiments/cube_compare.py seq234 sequence_moves=1
```

prints the run beside `scramble234` per hour of training.

### New code on a running machine, without a new image

The image holds git, the Rust toolchain and its own build (`/src/target`), and the runner
takes any program of the image. A machine that is already running can therefore build a pushed
branch itself in a few minutes (only this crate compiles), in place of an image build and a new
job:

```bash
export RUNNER_URL=gs://rosi-487402-mcts/runner-seq234
vertex/runner add build1 git clone --depth 1 --branch <branch> https://github.com/monadegmailcom/mcts /tmp/mcts-src
vertex/runner add build2 mcts-build /tmp/mcts-src
vertex/runner add build3 install /tmp/mcts-src/docker/cube-scramble /tmp/mcts-src/docker/cube-scramble-bench /usr/local/bin/
```

Add the run's entry when `done` shows exit code 0 for all three. `mcts-build` installs the
programs only, so the third entry installs the scripts that changed. This holds for the
machine, not for the job: a job started again after a lost machine has the image's programs
and skips the build entries as done, so add them again under new ids before the run's entry
goes on.

The run with the sequences chosen from where searches end (`chosen234`, plan section 22)
started so, from the network of `scramble234`:

```bash
vertex/runner add chosen234 cube-scramble chosen234 sequence_moves=2 init=scramble234.safetensors lr=0.0005 minutes=720 bench_ranking=policy eval_games=8
```

### A run that finds its sequences, with the 5x5x5 (`paths2345`, Dec 31)

[cube-ladder-plan.md](playbooks/cube-ladder-plan.md), section 23. The job is
`vertex/cube-scramble.yaml` with the image `8c63e68`, a runner folder of its own
(`runner-paths2345`) and a time limit of 36 hours (24 of training, an epoch's end of several
minutes each hour, the build and the smoke entry before). The image is older than the code, so
the three build entries above come first, then a short entry that forces a new move, to see the
run go on by itself and to read what an epoch's end costs:

```bash
export RUNNER_URL=gs://rosi-487402-mcts/runner-paths2345
```

```bash
vertex/runner add smoke cube-scramble pathsmoke cube=5 mix=2:0.05,3:0.15,4:0.3 sequence_moves=2 init=chosen234_epoch012.safetensors lr=0.0005 minutes=6 epoch=2 scramble=3000 warmup=300 bench_ranking=policy eval_games=2 grow=1 grow_cubes=100 grow_fail=0 grow_hits=1 grow_share=0
```

```bash
vertex/runner add paths2345 cube-scramble paths2345 cube=5 mix=2:0.05,3:0.15,4:0.3 sequence_moves=2 init=chosen234_epoch012.safetensors lr=0.0005 bench_ranking=policy eval_games=2 grow=1 grow_cubes=100
```

`cube=5` with `mix=` makes the 5x5x5 the run's own cube with half of the positions;
`sequence_moves=2` gives `chosen234`'s network, which is from before the lists were recorded,
its sequences chosen by hand on the 3x3x3 and the 4x4x4, and the 5x5x5 starts with single turns
alone; `grow=1` lets the run add what the paths of its searches hold, and each sequence's share
of the scramble walks then follows how often the searches take it. `init=` names an epoch's
snapshot: beside `chosen234.safetensors` lie its run's buffers, of another kind of cube, and the
start fails on them. `grow_cubes=100`: on the L4 the 5x5x5's 300 searches of an epoch's end
took 755 s. In the log a line `🧩 New moves: the same command goes on with them (exit status
75)` is no failure: `cube-scramble` starts the trainer again, which lists each cube's moves in
its first lines. The benchmark beside the run solves with the table of known commutators too
(steps `…:endings`), so its rows compare with `chosen234`'s only by the table's gain (plan
section 23).

New names on purpose: a first attempt (`runner-grow2345`, entries `growsmoke` and `grow2345`,
before the rule read whole paths) left its queue and `growsmoke`'s files in the bucket. Its
records of what a probe found have another shape, and a run of the same name would resume into
them.

```bash
python3 -I experiments/vertex_report.py paths2345
```

prints the run per hour: losses by cube size, what the run looked for and added, and the
benchmark's rows.

## Cost (unverified)

List prices were not checked. As a rough guide: a T4 plus `n1-standard-8` for Vertex training is
in the order of $1 per hour, an L4 plus `g2-standard-8` somewhat more; each job adds its startup (provisioning and image pull, several
minutes). The cached image in Artifact Registry costs about $1 per month.

**Soft delete** keeps every overwritten or deleted object for 7 days, billed as storage. A long
run overwrites the weights (54 MB) every iteration and the buffer (0.7 GB) every `buffer_every`
iterations, so it can keep a few hundred GB in soft delete, a few dollars per month. Turning soft
delete off for this bucket avoids that:

```bash
gcloud storage buckets update gs://rosi-487402-mcts --clear-soft-delete
```

## Open questions

- The `latest` tag: the workflow tags every build `latest`, whichever branch it builds. Vertex
  jobs use commit tags and are not affected, but a RunPod pod started from `latest` would run
  whatever branch was built last.
