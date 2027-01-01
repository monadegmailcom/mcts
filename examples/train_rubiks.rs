//! Trains an AlphaZero network to solve a cube (the 3x3x3 Rubik's cube, or with `cube=n` the
//! n×n×n cube of [`mcts::games::ncube`]) by playing the round game
//! ([`RoundGame`]): round `n` is a cube scrambled with `n` quarter turns; solving it within
//! `2n + 10` moves (at most 100) leads to round `n + 1`, failing ends the game.
//!
//! Every iteration plays self-play games (with root noise) and trains on the new positions; every
//! `eval_every` iterations it evaluates the network on a fixed number of cubes at every scramble
//! depth without noise ([`RubiksSettings::evaluate`]). Headless, for long runs on a server (see
//! `docs/vertex-ai.md`): a run is named by `save` and keeps its files in the checkpoint folder
//! (`checkpoints/`, or `$MCTS_CHECKPOINT_DIR`):
//!
//! - `<save>.safetensors`: the weights, after every iteration;
//! - `<save>_iter<NNNN>.safetensors`: a snapshot every `snapshot_every` iterations;
//!   `<save>_epoch<NNN>.safetensors`: a snapshot at the end of every epoch;
//! - `<save>.iterations.jsonl`: one JSON record per iteration (self-play, losses, throughput, the
//!   evaluation when there was one), rewritten whole after every iteration;
//! - `<save>.buffer`: the replay buffer, every `buffer_every` iterations, at the end of every epoch
//!   and at the end of a run that has either;
//! - `<save>.control` (written by you): `key=value` options that override the command line from
//!   the next iteration on, e.g. `lr=0.0003 eval_every=10` or `stop=1`. Read before every
//!   iteration; `#` starts a comment.
//!
//! Every iteration also measures the learning signal of each data source: the current network's
//! policy KL divergence and value loss on the source's new positions before training on them, and
//! that loss times positions per second (`self_play_signal`, `beam.signal` in the records).
//!
//! The beam search solves cubes beyond what the MCTS of self-play solves, with the same network,
//! and its solutions become training positions (policy: the solution's move; value: `γ^moves to
//! go`): expert iteration, so the network learns from the cubes its own search fails. Every cube
//! size of a run has its beam phase after its self-play, on by default (`beam_ratio`).
//!
//! With `tune=...` the run tunes its own self-play search while it trains ([`Spsa`]): every
//! iteration splits the self-play games among pairs of perturbed settings around a centre, played
//! side by side, each with its own games; it measures each setting's yield, the scramble depths of
//! the rounds it solved per thousand simulations, and moves the centre where the yields differ
//! consistently. Each setting stays within its range, because the yield is greedy: it pays for
//! solves now, not for what the network learns from them. The centre and the settings tried are
//! recorded (`tuning`), and a resumed run continues from the last centre. The beam phase reports
//! its yield in the same unit, but its share of the time is not tuned: its solutions train the
//! policy on one move each, the search's on visit counts, so equal yields need not teach alike.
//!
//! With `mix=...` the network practises cubes of other sizes besides the run's own, so that it keeps
//! what it learned on them and learns what the sizes have in common ([`Practice`]). Each size gets
//! its share of the self-play games, the SGD steps (which size a step trains is drawn at random) and
//! the replay buffer (`<save>.cube<n>.buffer`), and its own beam phase; evaluation and tuning are
//! for the run's own size only. The shares may change while the run goes on (a `mix=` in the control
//! file, for the sizes the run started with); a size joins or leaves on the command line. Each size
//! has its own value scale (`discount=2:0.9,4:0.955`): the bigger the cube, the more moves its
//! values have to tell apart, and the network sees which size it is looking at.
//!
//! With `tidy=<share>` the run trains by tidying up (see [`mcts::games::ncube`] on tidiness). That
//! share of every size's self-play games start from fully scrambled cubes, which the search
//! tidies up as far as it can within the move budget of the last round, and values have two bands
//! ([`Distance::Bands`]): a cube with a known way to solved is worth `γ^moves` as before, any
//! other the tidiest cube reached from it, minus 1. So the cubes far from solved are trained on
//! from the first iteration, long before a search solves one. A round that fails trains the
//! policy alone: its cube lies a few turns from solved, not in the lower band. The tidiest cube
//! that each tidy-up game moved on from goes to the size's beam phase, tidiest first, for the
//! tidy-up games' share of its time: where the search rests, only a stronger search finds the way
//! to solved that tells such a cube from a dead end. A new network starts with every cube at
//! the worth of a fully scrambled one, where most of its value targets lie.
//!
//! With `scramble=<steps>` the run also trains on scrambles alone, without any search
//! ([`ScrambleWalks`]): cubes walk away from solved turn by turn, and each is a position whose
//! policy target is the move that undoes its last turn and whose value target is that of its
//! depth. Every iteration takes that many SGD steps on such batches, split among the run's sizes
//! by their shares, in random order with the steps on the replay buffers. The positions cost a
//! turn each and exist at every depth up to `scramble_depth` from the first step on, far beyond
//! what the searches solve; a depth is an upper bound of the distance, so the values are too low
//! where a walk took a detour. Three things differ from the rest of the run on purpose. The
//! scramble batches do not go through the replay buffer: each position is new and trained on
//! once. Threads of their own make them while the GPU trains on the ones before
//! ([`BatchFeed`]), which is not the inference service, because no network call is needed to
//! make them. And the weights' time on them counts as SGD time. `games=0 beam_ratio=0` leaves the
//! scrambles as the only source: then set `eval_every=0` and an `epoch`, for an evaluation and a
//! benchmark at fixed marks instead of after every iteration.
//!
//! Started again with the same `save`, a run continues where it stopped: its weights, iteration
//! count, training time and replay buffers (`init` is then ignored). `minutes` is the run's total.
//! What a stop does not keep: the games in play (each size starts its games anew), the optimizer's
//! moment estimates and the weight average.
//!
//! Run (Apple GPU via libtorch, see `start_lab.sh` for the libtorch setup):
//! `cargo run --release --features metal,tch --example train_rubiks -- minutes=60`
//!
//! Options (`key=value`, defaults from [`RubiksCube::hyperparams`] and [`RubiksSettings`]):
//! - cube (command line only): `cube=3` (`2` to `5`), saved as `cube<n>_rounds` by default, the
//!   3x3x3 as `rubiks_rounds`; the 2x2x2's rounds stop at 14 (its longest optimal solution).
//!   `slices`: whether the layers that never turn are moves too, as all others turning the other
//!   way (see [`mcts::games::ncube`]). `0` on the 3x3x3 by default, the 12 face turns (`1`: 18
//!   turns, saved as `cube3_rounds`, as always in a `mix`); `1` on the 4x4x4, 24 turns (`0`: 18
//!   turns, without those of `D`, `L` and `B`)
//! - network (command line only): `net=default` (the residual MLP) or `net=bricks` (one over the
//!   cube's bricks, one set of weights for all sizes: `init=` may name a network of another size)
//! - mix: `mix=2:0.15,3:0.15`: cubes of these sizes too, each with this share of games, SGD steps
//!   and buffer; the run's own size has the rest. Needs `net=bricks` and libtorch. Which sizes is
//!   set on the command line only, their shares also by the control file; a practice size's rounds
//!   end at its own last round (14 on the 2x2x2, 26 on the 3x3x3)
//! - run: `minutes=60` (training time, evaluation excluded), `iterations=0` (`0` = no cap),
//!   `eval_every=1` (`0` = never), `snapshot_every=0`, `buffer_every=0` (`0` = never), `stop=0`,
//!   `epoch=0` (`> 0`: every this many minutes of training time an epoch ends, with a snapshot, an
//!   evaluation and a benchmark of every cube size of the run: the fixed marks a watcher follows a
//!   long run by, see `experiments/cube_watch.py`),
//!   `save=rubiks_rounds`, `init=` (checkpoint to start a new run from, with the replay buffer saved
//!   beside it for each of the run's sizes if there is one: `name.buffer` next to `name.safetensors`)
//! - game: `rounds=26` (at most 100); round `n` allows `budget_per_turn × n + budget_extra` moves, at most
//!   `budget_max` (`2`, `10`, `100`); `first_round=0`: self-play starts there (`0`: automatic,
//!   from the last evaluation); `free_scrambles=0` (`1`: a cube that turns every layer is
//!   scrambled without the turns of the layers that otherwise never turn, see `slices`)
//! - tidy-up (command line only): `tidy=0` (`> 0`: this share of the games are tidy-up games and
//!   values have two bands; not with `horizon`, nor on the 3x3x3 without `slices`)
//! - self-play: `games=512` (`0`: no self-play, the beam search or the scrambles make the training data),
//!   `sims=200`, `discount=0.9` (values `γ^(moves to solved)`; `discount=3:0.9,4:0.955`: per cube
//!   size of the run, the sizes not named keep `0.9`; after a change a size's replay buffer holds
//!   values on the old scale until it has turned over), `horizon=0` (`> 0`: values fall
//!   linearly instead, `1 − (moves to solved) / horizon`, see [`RubiksSettings::horizon`]; fixed
//!   for a run), `min_max=0` (`1`: PUCT normalises `Q` by the tree's values), `alpha=0.5`, `eps=0.25`, `c_init=1.25`
//!   (PUCT exploration, also of the evaluation), `q_weight=0` (value targets blend in the search's
//!   own value estimate by this weight, see `value_q_weight`), `threads=0`,
//!   `in_flight=0` (`0` = auto), `fail_values=1` (`0`: the positions of failed rounds train the
//!   policy only, without their value label 0, see [`forget_failed_values`]), `solve=0` (`1`: each
//!   round is solved in one search of `sims`, which plays nothing until its tree reaches the
//!   solved cube, see [`RubiksSettings::solve`]; the evaluation then searches each cube with
//!   `eval_sims`; lower `in_flight` for large `sims`, a game's tree holds `16 × sims` nodes)
//! - scrambles: `scramble=0` (`> 0`: SGD steps per iteration on fresh scrambles, for all sizes
//!   together; needs libtorch), `scramble_depth=2:14,3:30,4:50` (the deepest scramble by cube size,
//!   these by default, or one number for every size); they take the batch size of `batch`, the
//!   value scales of `discount` and the turns of `free_scrambles`; `scramble_threads=0` (command
//!   line only; `0`: up to 4, a core left free); `step_times=0` (command line only; `1`: every
//!   iteration says where the time of its SGD steps went, phase by phase, see
//!   [`AlphaZeroTrainer::time_steps`])
//! - sequences: `sequence_moves=0` (`1`: the cubes from the 3x3x3 on, the 3x3x3 with its middle
//!   layers, have room for sequences of turns as moves too, see [`mcts::games::ncube`]: those
//!   recorded in the weights the run starts from, none in a new network; `2`: the same, and
//!   weights from before they were recorded have those of
//!   [`mcts::games::cube_sequences::chosen_words`]; needs libtorch; `init=` may name a network of
//!   single turns, whose outputs for the sequences then start at zero),
//!   `add_sequences=` (command line only: more of them, `<cube size>:<turns separated by dots>`,
//!   several separated by `/`, e.g. `4:2U.2L.2U'.2L'`), `sequence_share=0.15` (the share of a
//!   scramble's steps that are such a move in place of a turn, each of them as likely as another)
//! - sequences found by the run (see [`mcts::games::cube_growth`]): `grow=0` (`1`: at every
//!   epoch's end each cube with room for sequences solves fresh full scrambles by beam search,
//!   which ends where it keeps a cube that one known commutator solves, and the paths of those
//!   searches, of the failed ones too, tell which sequences they hold turn by turn; if one
//!   passes the rule below it becomes a move, at most one per size and epoch, and the run ends
//!   with exit status 75: the same command then goes on with the new moves, as
//!   `docker/cube-scramble` does by itself. Each sequence's share of a scramble's steps then
//!   follows its share of the moves of the searches' solutions: half-way at every epoch's end,
//!   from the 5% a new one starts with or what `sequence_share` gives the others, never below
//!   1%, and unchanged while fewer than `grow_hits` searches find a solution. Not counted
//!   as training time, recorded as `growth`), `grow_width=128` (the searches' beam width, ranked
//!   as `bench_ranking`), `grow_cubes=300` (per size), `grow_turns=3:120,4:200,5:400` (their
//!   turn limit by cube size, these by default); the rule: `grow_fail=0.05` (up to this share of
//!   failed searches a cube's moves are good enough); a sequence that is no move yet must be
//!   held, beyond what the paths' turns hold in other orders, by `grow_hits=10` solutions at
//!   least and stand out among such sequences with `grow_share=0.2` of what all of them have,
//!   or by `grow_most=0.5` of all searches, solved or not (searches that fail far from solved
//!   hold many kinds in a few paths each, and none of them counts)
//! - training: `reuse=8` (an iteration takes as many SGD steps as train each new position of its
//!   self-play this many times on average and each position of its beam search once per copy, so
//!   runs and cube sizes that make data at different rates train on it alike), or `steps=` for a fixed number of steps per iteration (`reuse` is then `0`
//!   unless given too); `batch=512`, `lr=0.001`, `wd=0.0001`, `buffer=500000`; `lr_end=0` (`> 0`:
//!   the learning rate falls from `lr` to this by the end of `minutes`, by the same factor every
//!   minute; an `lr=` in the control file then moves where it falls from), `warmup=0` (in a run
//!   with `scramble` or `mix`: after every start the learning rate rises over this many SGD
//!   steps, because the optimizer starts without its moment estimates)
//! - evaluation: `eval_games=32` (cubes per depth), `eval_sims=400`, `eval_beam=0` (`> 0`: the
//!   evaluation solves its cubes by beam search of this width and `beam_ranking`, not by MCTS; it
//!   then also sets the depths of self-play and beam phase), `eval_seed=0` (`> 0`: every
//!   evaluation solves the same cubes, from this seed; `0`: new cubes each time)
//! - beam search ([`mcts::games::rubiks_beam`]), after each size's self-play: `beam_ratio=0.5` (its
//!   time as a multiple of the time that self-play took, so it follows the machine and the size;
//!   `0` = off), `beam_secs=0` (`> 0`: a fixed time per iteration instead, split among the run's
//!   sizes by their shares), `beam_width=512`, `beam_min=0` (shallowest scramble; `0`: automatic,
//!   the first depth that neither the last evaluation nor the size's self-play of the iteration
//!   solved 95% of; no beam phase once that is past the last round),
//!   `beam_span=8` (depths
//!   `beam_min..beam_min + beam_span`, at most `rounds`), `beam_copies=1` (times each of its
//!   positions goes into the buffer), `beam_ranking=value` (`policy`, `top<k>` or `mix<weight>`,
//!   see [`BeamRanking`]), `beam_mass=1` (`< 1`: expand each cube's most likely moves up to this
//!   prior mass), `beam_margin=inf` (keep only cubes within this of the step's best score, in log
//!   units; see [`BeamSearch`]), `beam_threads=0` (`0` = all cores), `beam_batch=8192`
//! - benchmark: `bench_every=0` (`> 0`: after every this many iterations, the network solves the
//!   same random cubes by beam search, as `bench_rubiks scramble=100` and `tune_train` do; not
//!   counted as training time, recorded as `bench`); command line only: `bench_widths=8,16` (one
//!   beam search per width), `bench_ranking=mix0.4`, `bench_cubes=300`, `bench_scramble=100`
//!   (quarter turns per cube), `bench_seed=2`
//! - tuning (off by default): `tune=sims,c_init,eps` (from `sims`, `c_init`, `eps` and `alpha`,
//!   each `name` or `name=low..high[:log][:int]`; default ranges `32..800:log:int`, `0.5..4:log`,
//!   `0.05..0.5`, `0.1..2:log`; their values in the options above are the start), `tune_pairs=2`
//!   (pairs of settings per iteration, each setting plays `games / (2 × pairs)` games),
//!   `tune_sigma=0.1` (the perturbation, as a share of each range), `tune_rate=0.2` (see
//!   [`Spsa`]). A value a control file sets for a tuned setting moves its centre there.
//! - compute (command line only): `backend=tch|candle`, `device=gpu|cpu`, `infer_batch=512`,
//!   `infer_workers=1`
//!
//! At the end it prints a `summary:` line with the throughput averaged over the iterations after
//! the first (warm-up), for engine sweeps (`vertex/sweep.sh`).

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::prelude::{SeedableRng, SliceRandom, SmallRng};
use serde::{Deserialize, Serialize};

use mcts::alphazero::{AlphaZeroGame, SelfPlayPool, SelfPlayResult, TrainingPosition};
use mcts::backend::{Backend, NetEvaluator, NnDevice};
use mcts::checkpoints;
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, Solution, beam_solve_many, solution_positions};
use mcts::games::cube_growth::{self, Growth, Probe, Rule, SequenceShares, Verdict};
use mcts::games::ncube::{
    Cube2, Cube4, Cube5, CubeMove, CubeTables, FreeCube4, SLOTTED_MOVES, ScrambleWalks, SequenceCube3, SequenceCube4, SequenceCube5,
    SliceCube3, StickerCube, sequence_moves, sequences,
};
use mcts::games::rubiks_cube::{RoundGame, RoundStats, RubiksCube, RubiksSettings, TidyStats, forget_failed_values};
use mcts::hyperparams::{AlphaZeroHyperparams, resolve_threads};
use mcts::inference::{BatchEvaluator, InferenceService};
use mcts::mcts::Distance;
use mcts::nn::AlphaZeroNetConfig;
use mcts::training::{AlphaZeroTrainer, BatchFeed, BatchSource, ReplayBuffer, StepLosses, TrainMetrics};
use mcts::tuning::{Param, Spsa};

/// The inference service of a cube's network.
type Service<const I: usize, const P: usize> = InferenceService<NetEvaluator<I, P, 1>, I, P, 1>;

/// `key=value` options: the control file's first, then the command line's (the first one wins).
#[derive(Clone, Default)]
struct Args(Vec<String>);

impl Args {
    fn get<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        let prefix = format!("{key}=");
        match self.0.iter().find_map(|a| a.strip_prefix(&prefix)) {
            Some(v) => v.parse().map_err(|_| format!("invalid value for {key}: {v}")),
            None => Ok(default),
        }
    }

    /// The options in control file `text`: whitespace-separated `key=value`, `#` to the end of
    /// the line is a comment.
    fn parse_control(text: &str) -> Result<Self, String> {
        let words: Vec<String> =
            text.lines().flat_map(|l| l.split('#').next().unwrap_or("").split_whitespace()).map(str::to_string).collect();
        match words.iter().find(|w| !w.contains('=')) {
            Some(w) => Err(format!("'{w}' is not key=value")),
            None => Ok(Self(words)),
        }
    }

    fn describe(&self) -> String {
        self.0.join(" ")
    }

    fn keys(&self) -> impl Iterator<Item = &str> {
        self.0.iter().filter_map(|w| w.split('=').next())
    }

    fn overridden_by(&self, control: &Self) -> Self {
        Self(control.0.iter().chain(&self.0).cloned().collect())
    }
}

/// Options only the command line sets: they decide the network, its devices and the run's files.
const FIXED: [&str; 20] = [
    "cube",
    "slices",
    "sequence_moves",
    "add_sequences",
    "net",
    "horizon",
    "tidy",
    "backend",
    "device",
    "infer_batch",
    "infer_workers",
    "scramble_threads",
    "step_times",
    "save",
    "init",
    "bench_widths",
    "bench_ranking",
    "bench_cubes",
    "bench_scramble",
    "bench_seed",
];

/// The options that may change between iterations (command line, overridden by the control file).
#[derive(Clone, Copy, Debug, PartialEq)]
struct Settings {
    hp: AlphaZeroHyperparams,
    game: RubiksSettings,
    minutes: f64,
    iterations: usize,
    eval_every: usize,
    snapshot_every: usize,
    buffer_every: usize,
    /// Minutes of training time per epoch (`0`: no epochs, see [`Self::epoch_ended`]).
    epoch: f64,
    stop: bool,
    /// Whether failed rounds' positions keep their value label 0 (see `fail_values`).
    fail_values: bool,
    /// Times each new position is trained on, setting the SGD steps of an iteration (`0`: `steps`).
    reuse: f64,
    /// Width of the evaluation's beam search (`0`: the evaluation searches by MCTS).
    eval_beam: usize,
    /// Seed of the evaluation's cubes (`0`: a new one per iteration).
    eval_seed: u64,
    /// Iterations between benchmarks (`0`: never, see [`Bench`]).
    bench_every: usize,
    beam: BeamSettings,
    /// Share of each other cube size in the run, by size. `hp` holds the run's own games and buffer.
    mix: [f64; LARGEST_CUBE + 1],
    /// The value scale of each cube size, by size. `game` holds the run's own.
    discounts: [f32; LARGEST_CUBE + 1],
    /// Share of every size's games that are tidy-up games (`0`: none, and values in one band).
    tidy: f64,
    /// SGD steps of an iteration on fresh scrambles, for all sizes of the run together (`0`: none,
    /// see [`ScrambleRecord`]).
    scramble: usize,
    /// The deepest scramble of those steps, by cube size.
    scramble_depths: [usize; LARGEST_CUBE + 1],
    /// The share of a scramble's steps that are a sequence in place of a turn, on a cube that has
    /// sequences as moves.
    sequence_share: f64,
    grow: GrowSettings,
    /// The learning rate at the end of `minutes` (`0`: `hp.learning_rate` throughout).
    lr_end: f64,
    /// SGD steps after a start over which the learning rate rises to its own (see [`WarmUp`]).
    warmup: usize,
}

/// The deepest scramble of the scramble steps by cube size, unless `scramble_depth` says another:
/// the 2x2x2's longest optimal solution, and beyond the 3x3x3's (26 quarter turns), because a
/// random walk seldom takes the shortest way.
const SCRAMBLE_DEPTHS: [usize; LARGEST_CUBE + 1] = [0, 0, 14, 30, 50, 50];

/// What the new network of a tidy-up run values every cube at: a fully scrambled cube's worth, a
/// tenth of its pairs fitting.
const NEW_TIDY_VALUE: f32 = -0.9;

/// The largest cube built in.
const LARGEST_CUBE: usize = 5;

/// The shares of `mix=<size>:<share>,…`, by cube size.
fn parse_mix(text: &str, own_size: usize) -> Result<[f64; LARGEST_CUBE + 1], String> {
    let mut mix = [0.0; LARGEST_CUBE + 1];
    for part in text.split(',').filter(|p| !p.is_empty()) {
        let (size, share) = part
            .split_once(':')
            .and_then(|(size, share)| Some((size.parse::<usize>().ok()?, share.parse::<f64>().ok()?)))
            .filter(|&(size, share)| (2..=LARGEST_CUBE).contains(&size) && size != own_size && share > 0.0)
            .ok_or_else(|| format!("mix: '{part}' is not <another size from 2 to {LARGEST_CUBE}>:<share>"))?;
        mix[size] = share;
    }
    if mix.iter().sum::<f64>() >= 1.0 {
        return Err("mix: the shares leave nothing for the run's own cube".into());
    }
    Ok(mix)
}

/// The values of `<key>=<value>` (every size) or `<key>=<size>:<value>,…` (the sizes not named keep
/// their `defaults`), by cube size: the value scales of `discount`, the depths of `scramble_depth`.
fn parse_by_size<T: std::str::FromStr + Copy>(
    key: &str,
    text: &str,
    defaults: [T; LARGEST_CUBE + 1],
) -> Result<[T; LARGEST_CUBE + 1], String> {
    if let Ok(value) = text.parse::<T>() {
        return Ok([value; LARGEST_CUBE + 1]);
    }
    let mut values = defaults;
    for part in text.split(',').filter(|p| !p.is_empty()) {
        let (size, value) = part
            .split_once(':')
            .and_then(|(size, value)| Some((size.parse::<usize>().ok()?, value.parse::<T>().ok()?)))
            .filter(|&(size, _)| (2..=LARGEST_CUBE).contains(&size))
            .ok_or_else(|| format!("{key}: '{part}' is not <size from 2 to {LARGEST_CUBE}>:<value>"))?;
        values[size] = value;
    }
    Ok(values)
}

/// The beam search phase of an iteration (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
struct BeamSettings {
    /// Seconds per iteration for all sizes of the run together (`0`: by `ratio`).
    secs: f64,
    /// Seconds per second of the size's self-play.
    ratio: f64,
    width: usize,
    ranking: BeamRanking,
    mass: f32,
    margin: f32,
    min_depth: usize,
    span: usize,
    copies: usize,
    threads: usize,
    batch: usize,
}

impl BeamSettings {
    fn parse(args: &Args) -> Result<Self, String> {
        let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
        let threads: usize = args.get("beam_threads", 0)?;
        Ok(Self {
            secs: args.get::<f64>("beam_secs", 0.0)?.max(0.0),
            ratio: args.get::<f64>("beam_ratio", 0.5)?.max(0.0),
            width: args.get::<usize>("beam_width", 512)?.max(1),
            ranking: args.get("beam_ranking", BeamRanking::Value)?,
            mass: args.get::<f32>("beam_mass", 1.0)?.clamp(f32::MIN_POSITIVE, 1.0),
            margin: args.get::<f32>("beam_margin", f32::INFINITY)?.max(0.0),
            min_depth: args.get("beam_min", 0)?,
            span: args.get::<usize>("beam_span", 8)?.max(1),
            copies: args.get("beam_copies", 1)?,
            threads: if threads == 0 { cores } else { threads },
            batch: args.get::<usize>("beam_batch", 8192)?.max(1),
        })
    }

    /// Solves `tasks` by beam search of `width` and this ranking, until `deadline` if there is one;
    /// `distance` says how the network's values measure the moves to solved
    /// ([`RubiksSettings::distance`]). A thread searches enough cubes at once for full network
    /// batches: each cube evaluates `width` times the moves its ranking evaluates per step.
    fn solve<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
        &self,
        distance: Distance,
        service: &Service<I, P>,
        tasks: &[BeamTask<S>],
        width: usize,
        deadline: Option<Instant>,
    ) -> (Vec<(usize, Option<Solution>)>, u64) {
        let evaluated_moves = match self.ranking {
            BeamRanking::Policy | BeamRanking::Parent(_) => 1,
            BeamRanking::Top(k) => k,
            BeamRanking::Value | BeamRanking::Mix(_) => C::moves() - 1,
        };
        let group = self.batch.div_ceil(evaluated_moves * width).max(1);
        let search = BeamSearch {
            mass: self.mass,
            margin: self.margin,
            distance,
            ..BeamSearch::new(width, self.ranking, self.batch)
        };
        beam_solve_many::<C, _, S, I, P>(service.evaluator(), tasks, search, group, self.threads, deadline)
    }

    /// Seconds of beam search for a cube size with `share` of the run, after its self-play of
    /// `self_play_secs`.
    fn secs_after(&self, self_play_secs: f64, share: f64) -> f64 {
        if self.secs > 0.0 { self.secs * share } else { self.ratio * self_play_secs }
    }

    /// The scramble depths searched: from `frontier`, the first round the network's search does
    /// not master, when `min_depth` is automatic. `None` while the frontier is not known, and once
    /// it is past the last round.
    fn depths(&self, rounds: &RoundGame, frontier: Option<usize>) -> Option<std::ops::RangeInclusive<usize>> {
        let max_rounds = rounds.max_rounds as usize;
        let first = if self.min_depth > 0 { self.min_depth.min(max_rounds) } else { frontier?.max(1) };
        (first <= max_rounds).then(|| first..=(first + self.span - 1).min(max_rounds))
    }

    fn describe(&self) -> String {
        if self.secs <= 0.0 && self.ratio <= 0.0 {
            return "beam off".into();
        }
        let from = if self.min_depth == 0 { "auto".to_string() } else { self.min_depth.to_string() };
        let time = if self.secs > 0.0 { format!("{} s", self.secs) } else { format!("{}× the self-play time", self.ratio) };
        format!(
            "beam {time} × width {} by {}{}{} from depth {from} over {} depths, {} cop{} · {} threads",
            self.width,
            self.ranking,
            if self.mass < 1.0 { format!(", prior mass {}", self.mass) } else { String::new() },
            if self.margin.is_finite() { format!(", margin {}", self.margin) } else { String::new() },
            self.span,
            self.copies,
            if self.copies == 1 { "y" } else { "ies" },
            self.threads
        )
    }
}

/// How the beam search phase of an iteration went. Per depth from `first_depth` on: cubes
/// searched, solved, and the total moves of the solutions.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
struct BeamRecord {
    secs: f64,
    width: usize,
    /// How the beam ranked its cubes (see [`BeamRanking`]); empty in records from before the option.
    #[serde(default)]
    ranking: String,
    first_depth: usize,
    reached: Vec<usize>,
    solved: Vec<usize>,
    solve_moves: Vec<usize>,
    /// Of the cubes that tidy-up games rested on (not counted per depth): searched and solved.
    #[serde(default)]
    rests: usize,
    #[serde(default)]
    rests_solved: usize,
    /// Training positions from the solutions (before `beam_copies`).
    positions: usize,
    evaluations: u64,
    /// What the network could learn from them (records from before the measurement leave it out).
    #[serde(default)]
    signal: Option<Signal>,
}

impl BeamRecord {
    /// The scramble depths of the cubes solved per thousand evaluations, as [`ArmRecord::yield_`].
    fn yield_(&self) -> f64 {
        let depths: usize = self.solved.iter().enumerate().map(|(i, &n)| n * (self.first_depth + i)).sum();
        depths as f64 * 1000.0 / self.evaluations.max(1) as f64
    }

    fn line(&self) -> String {
        let (cubes, solved): (usize, usize) = (self.reached.iter().sum(), self.solved.iter().sum());
        let per_depth: Vec<String> = self
            .reached
            .iter()
            .zip(&self.solved)
            .map(|(&r, &s)| if r == 0 { "-".into() } else { format!("{:.0}", 100.0 * s as f64 / r as f64) })
            .collect();
        let rests = match self.rests {
            0 => String::new(),
            rests => format!(" · rest cubes: {}/{rests} solved", self.rests_solved),
        };
        format!(
            "beam w{} {} depths {}–{}: {solved}/{cubes} solved (% per depth {}){rests} · {} positions · {:.0} s \
             · {:.0}k evals/s · yield {:.2}",
            self.width,
            self.ranking,
            self.first_depth,
            self.first_depth + self.reached.len().saturating_sub(1),
            per_depth.join(" "),
            self.positions,
            self.secs,
            self.evaluations as f64 / self.secs.max(1e-6) / 1000.0,
            self.yield_()
        )
    }
}

/// The first round at or after `first` that fewer than 95% of the games of `stats` solved (one
/// past the last round if none): where the beam search of a size without an evaluation starts.
/// `None` if no game reached that round: the games of an iteration are those that ended in it,
/// and after a start none has come far yet.
fn frontier_from(stats: &RoundStats, first: usize) -> Option<usize> {
    let rates = stats.solve_rates();
    match (first.max(1)..=rates.len()).find(|&round| rates[round - 1] < 0.95) {
        Some(round) => (stats.reached[round - 1] > 0).then_some(round),
        None => Some(rates.len() + 1),
    }
}

/// The beam search phase of one cube size (`s` holds its game): solves the cubes `rests` that its
/// tidy-up games rested on, with the move budget of the last round, for the tidy-up games' share
/// of `secs`; then new cubes at the depths from `frontier` on (see [`BeamSettings::depths`]) until
/// `secs` are up. Adds the positions of the solutions to `buffer`. `None` without time or cubes.
fn beam_phase<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    s: &Settings,
    secs: f64,
    frontier: Option<usize>,
    rests: &[[u8; S]],
    service: &Service<I, P>,
    seed: u64,
    buffer: &mut ReplayBuffer<I, P, 1>,
) -> Option<BeamRecord> {
    let t = Instant::now();
    let (beam, rounds) = (s.beam, s.game.rounds);
    let depths: Vec<usize> = beam.depths(&rounds, frontier).map_or(Vec::new(), Iterator::collect);
    if secs <= 0.0 || (depths.is_empty() && rests.is_empty()) {
        return None;
    }
    // Far more scrambled cubes than the time allows, depths taken in turn, so every prefix is
    // balanced. A rest cube has no depth.
    let mut rng = SmallRng::seed_from_u64(seed);
    let scrambled: Vec<(Option<usize>, BeamTask<S>)> = (0..if depths.is_empty() { 0 } else { 4096 })
        .map(|i| depths[i % depths.len()])
        .map(|d| (Some(d), round_task::<C, S, I, P>(&rounds, d, &mut rng)))
        .collect();
    let budget = rounds.move_budget(rounds.max_rounds as usize) as usize;
    let rests = rests.iter().map(|&stickers| (None, BeamTask { stickers, budget }));
    let rests: Vec<(Option<usize>, BeamTask<S>)> = rests.collect();
    let rest_secs = if scrambled.is_empty() { secs } else { secs * s.tidy };
    let mut record = BeamRecord {
        width: beam.width,
        ranking: beam.ranking.to_string(),
        first_depth: depths.first().copied().unwrap_or(0),
        reached: vec![0; depths.len()],
        solved: vec![0; depths.len()],
        solve_moves: vec![0; depths.len()],
        ..BeamRecord::default()
    };
    let mut positions = Vec::new();
    // The rest cubes one at a time: most are beyond the beam and take all their moves, so cubes
    // searched side by side would run far past their time before the first of them ends.
    for (cubes, until, beam) in [(rests, rest_secs, BeamSettings { threads: 1, ..beam }), (scrambled, secs, beam)] {
        let only: Vec<BeamTask<S>> = cubes.iter().map(|(_, task)| *task).collect();
        let deadline = t + std::time::Duration::from_secs_f64(until);
        let distance = s.game.distance();
        let (found, evaluations) = beam.solve::<C, S, I, P>(distance, service, &only, beam.width, Some(deadline));
        record.evaluations += evaluations;
        for (i, solution) in found {
            let (depth, task) = cubes[i];
            let at = depth.map(|d| d - record.first_depth);
            match at {
                Some(k) => record.reached[k] += 1,
                None => record.rests += 1,
            }
            let Some(moves) = solution else { continue };
            match at {
                Some(k) => {
                    record.solved[k] += 1;
                    record.solve_moves[k] += moves.len();
                }
                None => record.rests_solved += 1,
            }
            positions.extend(solution_positions::<C, S, I, P>(task.stickers, &moves, s.game.distance()));
        }
    }
    record.positions = positions.len();
    record.secs = t.elapsed().as_secs_f64();
    record.signal = Some(Signal::measure(service, &positions, record.secs));
    for _ in 0..beam.copies {
        buffer.extend(&positions);
    }
    Some(record)
}

/// How the tidy-up games of one cube size went in an iteration.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct TidyRecord {
    #[serde(flatten)]
    stats: TidyStats,
    positions: usize,
    secs: f64,
    /// What the network could learn from their positions.
    signal: Signal,
}

impl TidyRecord {
    /// The record's line for the `size`-cube, tidiness in fitting pairs of neighbours.
    fn line(&self, size: usize) -> String {
        let pairs = CubeTables::get(size).pairs() as f64;
        format!(
            "tidy-up: {} games from {:.1} to {:.1} of {pairs} pairs, {} solved · {} positions in {:.0} s",
            self.stats.games,
            self.stats.start * pairs,
            self.stats.best * pairs,
            self.stats.solved,
            self.positions,
            self.secs
        )
    }
}

/// The tidy-up games of one cube size in an iteration (`hp` holds how many, `s` its game), played
/// into `buffer`: their record, and the cubes they rested on, tidiest first. `None` without games.
fn tidy_phase<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    s: &Settings,
    hp: &AlphaZeroHyperparams,
    service: &Service<I, P>,
    seed: u64,
    pool: &mut SelfPlayPool<C, I, P, 1>,
    buffer: &mut ReplayBuffer<I, P, 1>,
) -> Option<(TidyRecord, Vec<[u8; S]>)> {
    if hp.games_per_iteration == 0 {
        return None;
    }
    let t = Instant::now();
    let played = s.game.tidy_up::<C, _, S, I, P>(service, hp, seed, pool);
    let secs = t.elapsed().as_secs_f64();
    let (stats, mut rests) = TidyStats::new::<C, S, I, P>(&played);
    rests.sort_by(|a, b| b.1.total_cmp(&a.1));
    let signal = Signal::measure(service, &played.positions, secs);
    buffer.add_games(&played);
    let record = TidyRecord { stats, positions: played.positions.len(), secs, signal };
    Some((record, rests.into_iter().map(|rest| rest.0).collect()))
}

/// A cube of round `depth` as a beam search task with the round's move budget.
fn round_task<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(rounds: &RoundGame, depth: usize, rng: &mut SmallRng) -> BeamTask<S> {
    BeamTask { stickers: C::stickers(&rounds.round::<C, S, I, P>(depth, rng)), budget: rounds.move_budget(depth) as usize }
}

/// The self-play settings `tune=` may tune, with their default ranges.
const TUNABLE: [(&str, &str); 4] = [("sims", "32..800:log:int"), ("c_init", "0.5..4:log"), ("eps", "0.05..0.5"), ("alpha", "0.1..2:log")];

/// How the run tunes its self-play search (see the module docs).
#[derive(Clone, Debug, PartialEq)]
struct TuneSettings {
    params: Vec<Param>,
    pairs: usize,
    sigma: f64,
    rate: f64,
}

impl TuneSettings {
    /// `None` without `tune=`.
    fn parse(args: &Args) -> Result<Option<Self>, String> {
        let list: String = args.get("tune", String::new())?;
        if list.trim().is_empty() {
            return Ok(None);
        }
        let params = list
            .split(',')
            .map(|item| {
                let (name, range) = item.trim().split_once('=').unwrap_or((item.trim(), ""));
                let default = TUNABLE.iter().find(|(n, _)| *n == name).map(|(_, r)| *r);
                let default = default.ok_or_else(|| format!("tune: {name} is not one of sims, c_init, eps, alpha"))?;
                Param::parse(name, if range.is_empty() { default } else { range })
            })
            .collect::<Result<_, _>>()?;
        Ok(Some(Self {
            params,
            pairs: args.get::<usize>("tune_pairs", 2)?.max(1),
            sigma: args.get::<f64>("tune_sigma", 0.1)?.clamp(0.0, 0.5),
            rate: args.get::<f64>("tune_rate", 0.2)?.max(0.0),
        }))
    }

    fn describe(&self) -> String {
        let params: Vec<String> = self.params.iter().map(Param::to_string).collect();
        format!(" · tuning {} by {} pairs, sigma {}, rate {}", params.join(" "), self.pairs, self.sigma, self.rate)
    }
}

/// A tunable self-play setting's value in `hp`.
fn hp_value(hp: &AlphaZeroHyperparams, name: &str) -> f64 {
    match name {
        "sims" => hp.simulations_per_move as f64,
        "c_init" => f64::from(hp.c_init),
        "eps" => f64::from(hp.dirichlet_epsilon),
        "alpha" => f64::from(hp.dirichlet_alpha),
        _ => unreachable!("not a tunable setting: {name}"),
    }
}

fn set_hp_value(hp: &mut AlphaZeroHyperparams, name: &str, value: f64) {
    match name {
        "sims" => hp.simulations_per_move = value.round() as usize,
        "c_init" => hp.c_init = value as f32,
        "eps" => hp.dirichlet_epsilon = value as f32,
        "alpha" => hp.dirichlet_alpha = value as f32,
        _ => unreachable!("not a tunable setting: {name}"),
    }
}

/// The tuner of a run: the SPSA state and the settings' values it last saw in the options, so
/// that a control file's new value moves the centre.
struct SelfPlayTuner {
    spsa: Spsa,
    seen: Vec<f64>,
}

impl SelfPlayTuner {
    /// The tuner for `tune` (`None`: no tuning), kept from `old` where it tunes the same
    /// settings; a new centre starts at `resumed` (a resumed run's last centre) or the options.
    fn update(old: Option<Self>, tune: Option<&TuneSettings>, hp: &AlphaZeroHyperparams, resumed: Option<&BTreeMap<String, f64>>, seed: u64) -> Option<Self> {
        let tune = tune?;
        let mut tuner = match old {
            Some(old) if old.spsa.params == tune.params => old,
            old => {
                let start: Vec<f64> = tune
                    .params
                    .iter()
                    .map(|p| {
                        let kept = old.as_ref().and_then(|o| o.spsa.params.iter().position(|q| q.name == p.name).map(|i| o.spsa.center()[i]));
                        kept.or_else(|| resumed.and_then(|r| r.get(&p.name).copied())).unwrap_or_else(|| hp_value(hp, &p.name))
                    })
                    .collect();
                let seen = tune.params.iter().map(|p| hp_value(hp, &p.name)).collect();
                Self { spsa: Spsa::new(tune.params.clone(), &start, tune.sigma, tune.rate, seed), seen }
            }
        };
        tuner.spsa.sigma = tune.sigma;
        tuner.spsa.rate = tune.rate;
        for i in 0..tune.params.len() {
            let value = hp_value(hp, &tune.params[i].name);
            if value != tuner.seen[i] {
                tuner.spsa.set_center(i, value);
                tuner.seen[i] = value;
            }
        }
        Some(tuner)
    }

    fn center(&self) -> BTreeMap<String, f64> {
        self.spsa.params.iter().map(|p| p.name.clone()).zip(self.spsa.center()).collect()
    }
}

/// An iteration of the self-play tuning, in [`IterationRecord::tuning`].
#[derive(Clone, Debug, Serialize, Deserialize)]
struct TuningRecord {
    /// The centre after the iteration.
    center: BTreeMap<String, f64>,
    arms: Vec<ArmRecord>,
}

/// A setting tried in an iteration, and how its games went.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct ArmRecord {
    values: BTreeMap<String, f64>,
    games: usize,
    /// The scramble depths of the rounds solved, added up.
    solved_depth: usize,
    simulations: usize,
    /// `solved_depth` per thousand simulations.
    #[serde(rename = "yield")]
    yield_: f64,
}

impl TuningRecord {
    fn line(&self) -> String {
        let center: Vec<String> = self.center.iter().map(|(k, v)| format!("{k} {}", short(*v))).collect();
        let arms: Vec<String> = self.arms.iter().map(|a| format!("{:.2}", a.yield_)).collect();
        format!("tuning: centre {} | yields {}", center.join(" · "), arms.join(" "))
    }
}

fn short(v: f64) -> String {
    if v.fract() == 0.0 { format!("{v:.0}") } else { format!("{v:.3}") }
}

/// Self-play split among the tuner's pairs of settings, played side by side (each with its own
/// pool, so a game counts for the settings it was played with); moves the tuner's centre.
/// Returns the games of all settings together, the record, and the simulations searched.
fn tuned_self_play<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    settings: &RubiksSettings,
    hp: &AlphaZeroHyperparams,
    service: &Service<I, P>,
    tuner: &mut SelfPlayTuner,
    pairs: usize,
    pools: &mut Vec<SelfPlayPool<C, I, P, 1>>,
    seed: u64,
) -> (SelfPlayResult<I, P, 1>, TuningRecord, usize) {
    let arms = tuner.spsa.arms(pairs);
    pools.resize_with(arms.len(), Default::default);
    let games = hp.games_per_iteration.div_ceil(arms.len());
    let threads = (resolve_threads(hp.self_play_threads) / arms.len()).max(1);
    let names: Vec<String> = tuner.spsa.params.iter().map(|p| p.name.clone()).collect();
    let played: Vec<(SelfPlayResult<I, P, 1>, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = arms
            .iter()
            .zip(pools.iter_mut())
            .enumerate()
            .map(|(k, (arm, pool))| {
                let mut hp = *hp;
                for (name, &value) in names.iter().zip(&arm.values) {
                    set_hp_value(&mut hp, name, value);
                }
                hp.games_per_iteration = games;
                hp.self_play_threads = threads;
                scope.spawn(move || {
                    (settings.self_play::<C, _, S, I, P>(service, &hp, seed + 7919 * k as u64, pool), hp.simulations_per_move)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("a self-play thread panicked")).collect()
    });

    let mut all = SelfPlayResult::empty();
    let mut records = Vec::with_capacity(arms.len());
    let mut simulations = 0;
    for ((result, sims), arm) in played.into_iter().zip(&arms) {
        let stats = RoundStats::new(&settings.rounds, &result.episodes);
        let solved_depth: usize = stats.solved.iter().enumerate().map(|(i, &n)| n * (i + 1)).sum();
        let arm_simulations = result.searched_moves * sims;
        simulations += arm_simulations;
        records.push(ArmRecord {
            values: names.iter().cloned().zip(arm.values.iter().copied()).collect(),
            games: result.total_games,
            solved_depth,
            simulations: arm_simulations,
            yield_: solved_depth as f64 * 1000.0 / arm_simulations.max(1) as f64,
        });
        all.positions.extend(result.positions);
        all.episodes.extend(result.episodes);
        all.wins[0] += result.wins[0];
        all.draws += result.draws;
        all.total_games += result.total_games;
        all.searched_moves += result.searched_moves;
    }
    let yields: Vec<f64> = records.iter().map(|r| r.yield_).collect();
    tuner.spsa.tell(&arms, &yields);
    (all, TuningRecord { center: tuner.center(), arms: records }, simulations)
}

/// How much the network can still learn from a source's new positions, measured on them before
/// any training on them: their mean policy KL divergence (the target's cross-entropy minus its
/// entropy) and value loss under the current network, and how fast the source made them.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize)]
struct Signal {
    positions: usize,
    /// Seconds the source took to make them.
    secs: f64,
    policy_kl: f64,
    /// Mean squared value error over the positions with a value target.
    value_loss: f64,
}

impl Signal {
    fn measure<const I: usize, const P: usize>(
        service: &Service<I, P>,
        positions: &[TrainingPosition<I, P, 1>],
        secs: f64,
    ) -> Self {
        const CHUNK: usize = 512;
        let (mut kl, mut value, mut valued) = (0.0, 0.0, 0usize);
        let (mut states, mut logits, mut values) = (Vec::new(), vec![[0.0; P]; CHUNK], vec![[0.0; 1]; CHUNK]);
        for chunk in positions.chunks(CHUNK) {
            states.clear();
            states.extend(chunk.iter().map(|p| p.state));
            service.evaluator().evaluate_batch(0, &states, &mut logits[..chunk.len()], &mut values[..chunk.len()]);
            for ((p, l), v) in chunk.iter().zip(&logits).zip(&values) {
                let max = l.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let log_sum = max + l.iter().map(|&x| (x - max).exp()).sum::<f32>().ln();
                let target = p.policy.iter().zip(l).filter(|&(&t, _)| t > 0.0);
                kl += target.map(|(&t, &x)| f64::from(t * (t.ln() - (x - log_sum)))).sum::<f64>();
                if !p.value[0].is_nan() {
                    value += f64::from((v[0] - p.value[0]).powi(2));
                    valued += 1;
                }
            }
        }
        let n = positions.len().max(1) as f64;
        Self { positions: positions.len(), secs, policy_kl: kl / n, value_loss: value / valued.max(1) as f64 }
    }

    /// The loss on the new positions times positions per second: what the source teaches per second.
    fn per_sec(&self) -> f64 {
        (self.policy_kl + self.value_loss) * self.positions as f64 / self.secs.max(1e-6)
    }

    fn describe(&self) -> String {
        format!(
            "{} positions · KL {:.3} · value loss {:.4} → {:.0}/s",
            self.positions,
            self.policy_kl,
            self.value_loss,
            self.per_sec()
        )
    }
}

/// The evaluation by beam search (`eval_beam`): `eval_games` cubes at every scramble depth from 1
/// to `rounds`, each to be solved within its round's move budget, counted as
/// [`RoundStats::benchmark`] counts the MCTS evaluation.
/// The benchmark: the same random cubes, solved by beam search at each width. The cubes are
/// those of `bench_rubiks scramble=<scramble> seed=<seed> cubes=<cubes>`, so the counts compare
/// with its results and with `tune_train`'s.
struct Bench<const S: usize> {
    widths: Vec<usize>,
    ranking: BeamRanking,
    scramble: usize,
    tasks: Vec<BeamTask<S>>,
}

/// One benchmark, as recorded in an iteration's `bench`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct BenchRecord {
    cubes: usize,
    scramble: usize,
    ranking: String,
    widths: Vec<usize>,
    /// Cubes solved at each width.
    solved: Vec<usize>,
    secs: f64,
}

impl<const S: usize> Bench<S> {
    fn parse<C: StickerCube<S, I, P>, const I: usize, const P: usize>(args: &Args) -> Result<Self, String> {
        let widths = args
            .get("bench_widths", "8,16".to_string())?
            .split(',')
            .map(|w| w.trim().parse::<usize>().map_err(|e| format!("bench_widths: {e}")))
            .collect::<Result<Vec<_>, _>>()?;
        let (cubes, scramble, seed): (usize, usize, u64) =
            (args.get("bench_cubes", 300)?, args.get("bench_scramble", 100)?, args.get("bench_seed", 2)?);
        let rounds = RubiksSettings { rounds: RoundGame { max_rounds: 1, ..RoundGame::default() }, ..RubiksSettings::default() }
            .sanitized()
            .rounds;
        let mut rng = SmallRng::seed_from_u64(seed);
        let tasks = (0..cubes).map(|_| round_task::<C, S, I, P>(&rounds, scramble, &mut rng)).collect();
        Ok(Self { widths, ranking: args.get("bench_ranking", BeamRanking::Mix(0.4))?, scramble, tasks })
    }

    fn run<C: StickerCube<S, I, P>, const I: usize, const P: usize>(&self, s: &Settings, service: &Service<I, P>) -> BenchRecord {
        let t = Instant::now();
        let solved = self
            .widths
            .iter()
            .map(|&width| {
                let search =
                    BeamSearch { distance: s.game.distance(), ..BeamSearch::new(width, self.ranking, s.beam.batch) };
                let group = s.beam.batch.div_ceil((C::moves() - 1) * width).max(1);
                let (found, _) = beam_solve_many::<C, _, S, I, P>(service.evaluator(), &self.tasks, search, group, s.beam.threads, None);
                found.iter().filter(|(_, solution)| solution.is_some()).count()
            })
            .collect();
        BenchRecord {
            cubes: self.tasks.len(),
            scramble: self.scramble,
            ranking: self.ranking.to_string(),
            widths: self.widths.clone(),
            solved,
            secs: t.elapsed().as_secs_f64(),
        }
    }
}

impl BenchRecord {
    fn line(&self, size: usize) -> String {
        let at: Vec<String> = self.widths.iter().zip(&self.solved).map(|(w, n)| format!("{n} at width {w}")).collect();
        format!(
            "bench {size}×{size}×{size}: {} of {} random cubes solved by {} · {:.0} s",
            at.join(", "),
            self.cubes,
            self.ranking,
            self.secs
        )
    }
}

/// How a run finds the sequences its cubes lack (see [`cube_growth`] and the module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
struct GrowSettings {
    on: bool,
    /// The beam width of the searches it looks at,
    width: usize,
    /// how many cubes of each size they solve,
    cubes: usize,
    /// and their turn limit, by cube size.
    turns: [usize; LARGEST_CUBE + 1],
    rule: Rule,
}

/// The turn limit of the searches that tell which sequence a cube lacks, by cube size, unless
/// `grow_turns` says another: about twice what a wide beam's solutions take, where that is known
/// (the 3x3x3 and the 4x4x4), so that a search fails by its width and not by its limit.
const GROW_TURNS: [usize; LARGEST_CUBE + 1] = [0, 0, 56, 120, 200, 400];

impl GrowSettings {
    fn parse(args: &Args) -> Result<Self, String> {
        let rule = Rule::default();
        Ok(Self {
            on: args.get::<u8>("grow", 0)? != 0,
            width: args.get::<usize>("grow_width", 128)?.max(1),
            cubes: args.get::<usize>("grow_cubes", 300)?.max(1),
            turns: parse_by_size("grow_turns", &args.get("grow_turns", String::new())?, GROW_TURNS)?,
            rule: Rule {
                fail: args.get("grow_fail", rule.fail)?,
                hits: args.get("grow_hits", rule.hits)?,
                share: args.get("grow_share", rule.share)?,
                most: args.get("grow_most", rule.most)?,
            },
        })
    }
}

/// What an epoch's end told about a cube size's moves, as recorded in an iteration's `growth`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct GrowthRecord {
    cube: usize,
    width: usize,
    probe: Probe,
    verdict: Verdict,
    /// Per sequence of the cube, its share of the steps of scramble walks from here on.
    shares: Vec<f64>,
    secs: f64,
}

impl GrowthRecord {
    fn line(&self) -> String {
        let Probe { cubes, failed, ended, candidates, .. } = &self.probe;
        // The sequence the rule names, or else the one no move yet that the most solutions hold.
        let named = |c: &&cube_growth::Candidate| matches!(&self.verdict, Verdict::Add(word) if *word == c.word);
        let shown = candidates.iter().find(named).or_else(|| candidates.iter().find(|c| !c.is_move));
        let held = |c: &cube_growth::Candidate| {
            let (solutions, searches) = (c.solutions.paths, c.searches.paths);
            format!(" · {} ({}) in {solutions} solutions, {searches} searches", c.word, c.what)
        };
        let percent = |shares: Vec<f64>| shares.iter().map(|share| format!("{:.1}", 100.0 * share)).collect::<Vec<_>>().join(" ");
        let shares = if self.shares.is_empty() {
            String::new()
        } else {
            let (used, trained) = (percent(self.probe.used()), percent(self.shares.clone()));
            format!(" · sequences: {used}% of the solutions' moves, {trained}% of the walks' from now")
        };
        format!(
            "moves {0}×{0}×{0}: {failed} of {cubes} searches of width {1} failed, {ended} ended by a known sequence{2}{shares} · \
             {3} · {4:.0} s",
            self.cube,
            self.width,
            shown.map(held).unwrap_or_default(),
            self.verdict,
            self.secs
        )
    }
}

/// Each size's sequences with their shares of the steps of scramble walks: in a run that finds
/// its sequences what `followed` holds, the searches' use of them; otherwise, and for a size it
/// has nothing of, `sequence_share` with every move that is a sequence as likely as another.
fn walk_shares(s: &Settings, followed: &SequenceShares) -> SequenceShares {
    let even = |n: usize| cube_growth::even_shares(n, s.sequence_share);
    let of = |n: usize| followed.get(&n).filter(|_| s.grow.on).cloned().unwrap_or_else(|| even(n));
    (3..=LARGEST_CUBE).filter(|&n| !sequences(n).is_empty()).map(|n| (n, of(n))).collect()
}

/// The shares a run that finds its sequences goes on with: per size those of its last epoch's
/// end in `records`, and for a sequence that became a move since, what a new one starts with.
fn recorded_shares(records: &[IterationRecord]) -> SequenceShares {
    let last = |n: usize| records.iter().rev().flat_map(|record| &record.growth).find(|found| found.cube == n);
    let with_new = |n: usize, found: &GrowthRecord| {
        let mut shares = found.shares.clone();
        shares.resize(sequences(n).len(), cube_growth::START);
        (n, shares)
    };
    (3..=LARGEST_CUBE).filter_map(|n| last(n).map(|found| with_new(n, found))).collect()
}

/// Looks at searches on fresh cubes of `C` for a sequence the cube lacks, at the end of `epoch`
/// (see [`cube_growth`]): full scrambles of single turns as deep as the benchmark's, other cubes
/// every epoch and for every size. `s` are the settings of the cube's size, `shares` what its
/// sequences have of the walks so far.
fn grow<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    s: &Settings,
    bench: &Bench<S>,
    service: &Service<I, P>,
    shares: &SequenceShares,
    epoch: usize,
) -> Option<GrowthRecord> {
    if !s.grow.on || P != SLOTTED_MOVES {
        return None;
    }
    let t = Instant::now();
    let growth = Growth::get(C::SIZE, Some(&checkpoints::dir()));
    let seed = 0x6772_6f77 + ((C::SIZE as u64) << 32) + epoch as u64;
    let mut rng = SmallRng::seed_from_u64(seed);
    let turns: Vec<CubeMove> = (0..C::turns() as CubeMove).collect();
    let budget = s.grow.turns[C::SIZE];
    let task = |_| BeamTask { stickers: C::scramble_with(&turns, bench.scramble, &mut rng), budget };
    let tasks: Vec<BeamTask<S>> = (0..s.grow.cubes).map(task).collect();
    let width = s.grow.width;
    let search = BeamSearch::new(width, bench.ranking, s.beam.batch);
    let search = BeamSearch { distance: s.game.distance(), endings: Some(&growth.endings), ..search };
    let group = s.beam.batch.div_ceil((C::moves() - 1) * width).max(1);
    let probe = cube_growth::probe::<C, _, S, I, P>(service.evaluator(), &tasks, search, (group, s.beam.threads), growth, seed);
    let verdict = s.grow.rule.verdict(C::SIZE, &probe);
    let shares = shares.get(&C::SIZE).map(|shares| s.grow.rule.followed(shares, &probe)).unwrap_or_default();
    Some(GrowthRecord { cube: C::SIZE, width, probe, verdict, shares, secs: t.elapsed().as_secs_f64() })
}

fn beam_evaluate<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    s: &Settings,
    service: &Service<I, P>,
    seed: u64,
) -> RoundStats {
    let (rounds, depths) = (s.game.rounds, s.game.rounds.max_rounds as usize);
    let mut rng = SmallRng::seed_from_u64(seed);
    let tasks: Vec<BeamTask<S>> =
        (0..s.hp.eval_games * depths).map(|i| round_task::<C, S, I, P>(&rounds, i % depths + 1, &mut rng)).collect();
    let (found, _) = s.beam.solve::<C, S, I, P>(s.game.distance(), service, &tasks, s.eval_beam, None);
    let (mut reached, mut solved, mut solve_moves) = (vec![0; depths], vec![0; depths], vec![0; depths]);
    for (i, solution) in found {
        reached[i % depths] += 1;
        if let Some(moves) = solution {
            solved[i % depths] += 1;
            solve_moves[i % depths] += moves.len();
        }
    }
    RoundStats::from_counts(s.hp.eval_games, reached, solved, solve_moves)
}

/// The last round that makes sense for the `size`-cube: the longest optimal solution of the 2×2×2
/// (14 turns) and of the 3×3×3 (26 face turns); bigger cubes have none known.
const fn longest_round(size: usize) -> u8 {
    match size {
        2 => 14,
        3 => 26,
        _ => u8::MAX,
    }
}

impl Settings {
    /// The settings for the `size`-cube.
    fn parse(args: &Args, size: usize) -> Result<Self, String> {
        let mut hp = RubiksCube::hyperparams();
        hp.games_per_iteration = args.get("games", hp.games_per_iteration)?;
        hp.simulations_per_move = args.get("sims", hp.simulations_per_move)?;
        hp.dirichlet_alpha = args.get("alpha", hp.dirichlet_alpha)?;
        hp.dirichlet_epsilon = args.get("eps", hp.dirichlet_epsilon)?;
        hp.c_init = args.get("c_init", hp.c_init)?;
        hp.value_q_weight = args.get::<f32>("q_weight", hp.value_q_weight)?.clamp(0.0, 1.0);
        hp.self_play_threads = args.get("threads", hp.self_play_threads)?;
        hp.games_in_flight = args.get("in_flight", hp.games_in_flight)?;
        hp.train_steps = args.get("steps", hp.train_steps)?;
        hp.batch_size = args.get("batch", hp.batch_size)?;
        hp.learning_rate = args.get("lr", hp.learning_rate)?;
        hp.weight_decay = args.get("wd", hp.weight_decay)?;
        hp.buffer_capacity = args.get::<usize>("buffer", hp.buffer_capacity)?.max(1);
        hp.eval_games = args.get("eval_games", hp.eval_games)?;
        hp.eval_sims = args.get("eval_sims", hp.eval_sims)?;
        let mix = parse_mix(&args.get("mix", String::new())?, size)?;
        let own_share = 1.0 - mix.iter().sum::<f64>();
        if own_share < 1.0 && hp.games_in_flight == 0 {
            // Every size plays as many games at once as a run of one size, however few of them an
            // iteration needs: small batches would leave the GPU waiting.
            hp.games_in_flight = hp.games_per_iteration;
        }
        hp.games_per_iteration = (hp.games_per_iteration as f64 * own_share).round() as usize;
        hp.buffer_capacity = ((hp.buffer_capacity as f64 * own_share) as usize).max(1);
        let mut defaults = RubiksSettings::default();
        defaults.rounds.max_rounds = defaults.rounds.max_rounds.min(longest_round(size));
        let by_size = |key| args.get(key, String::new());
        let discounts = parse_by_size("discount", &by_size("discount")?, [defaults.discount; LARGEST_CUBE + 1])?;
        let discounts = discounts.map(|d| d.clamp(0.5, 1.0));
        let scramble_depths = parse_by_size("scramble_depth", &by_size("scramble_depth")?, SCRAMBLE_DEPTHS)?;
        let tidy = args.get::<f64>("tidy", 0.0)?.clamp(0.0, 1.0);
        if tidy > 0.0 && args.get("horizon", defaults.horizon)? > 0.0 {
            return Err("tidy: two bands of values need a discount, not a horizon".into());
        }
        let game = RubiksSettings {
            discount: discounts[size],
            horizon: args.get("horizon", defaults.horizon)?,
            min_max: args.get::<u8>("min_max", defaults.min_max as u8)? != 0,
            solve: args.get::<u8>("solve", defaults.solve as u8)? != 0,
            rounds: RoundGame {
                first_round: args.get("first_round", defaults.rounds.first_round)?,
                max_rounds: args.get("rounds", defaults.rounds.max_rounds)?,
                moves_per_turn: args.get("budget_per_turn", defaults.rounds.moves_per_turn)?,
                extra_moves: args.get("budget_extra", defaults.rounds.extra_moves)?,
                max_moves: args.get("budget_max", defaults.rounds.max_moves)?,
                free_scrambles: args.get::<u8>("free_scrambles", defaults.rounds.free_scrambles as u8)? != 0,
                tidy: tidy > 0.0,
            },
        }
        .sanitized();
        let beam = BeamSettings::parse(args)?;
        Ok(Self {
            hp,
            game,
            minutes: args.get("minutes", 60.0)?,
            iterations: args.get("iterations", 0)?,
            eval_every: args.get("eval_every", 1)?,
            snapshot_every: args.get("snapshot_every", 0)?,
            buffer_every: args.get("buffer_every", 0)?,
            epoch: args.get::<f64>("epoch", 0.0)?.max(0.0),
            stop: args.get::<u8>("stop", 0)? != 0,
            fail_values: args.get::<u8>("fail_values", 1)? != 0,
            reuse: args.get::<f64>("reuse", if args.keys().any(|k| k == "steps") { 0.0 } else { 8.0 })?.max(0.0),
            eval_beam: args.get("eval_beam", 0)?,
            eval_seed: args.get("eval_seed", 0)?,
            bench_every: args.get("bench_every", 0)?,
            beam,
            mix,
            discounts,
            tidy,
            scramble: args.get("scramble", 0)?,
            scramble_depths: scramble_depths.map(|depth| depth.max(1)),
            sequence_share: args.get::<f64>("sequence_share", 0.15)?.clamp(0.0, 1.0),
            grow: GrowSettings::parse(args)?,
            lr_end: args.get::<f64>("lr_end", 0.0)?.max(0.0),
            warmup: args.get("warmup", 0)?,
        })
    }

    /// The learning rate after `train_secs` of training: `lr`, falling to `lr_end` by the end of
    /// `minutes` if that is set, by the same factor every minute.
    fn learning_rate(&self, train_secs: f64) -> f64 {
        let lr = self.hp.learning_rate;
        if self.lr_end <= 0.0 || lr <= 0.0 {
            return lr;
        }
        lr * (self.lr_end / lr).powf((train_secs / (self.minutes * 60.0)).clamp(0.0, 1.0))
    }

    /// An iteration's steps on fresh scrambles of the `size`-cube, which has `share` of the run.
    /// `self` are that size's settings.
    fn scramble_steps(&self, size: usize, share: f64) -> Option<ScrambleRecord> {
        let steps = (self.scramble as f64 * share).round() as usize;
        (steps > 0).then(|| ScrambleRecord {
            steps,
            positions: steps * self.hp.batch_size,
            depth: self.scramble_depths[size],
            policy_loss: 0.0,
            value_loss: 0.0,
        })
    }

    /// What the walks of the scramble steps are made from, if the run has any.
    fn walks(&self) -> Option<WalkSettings> {
        (self.scramble > 0).then_some(WalkSettings {
            batch: self.hp.batch_size,
            free: self.game.rounds.free_scrambles,
            depths: self.scramble_depths,
            sequences: self.sequence_share,
            discounts: self.discounts,
        })
    }

    /// Whether the positions of failed rounds keep their value labels: by `fail_values`, and not in
    /// a tidy-up run. Its lower band is for the cubes no way to solved is known from; a round's
    /// cube lies a few turns from solved, and that one search missed the way does not put it there.
    fn round_fail_values(&self) -> bool {
        self.fail_values && self.tidy == 0.0
    }

    /// The search settings of this size's round games and of its tidy-up games: each kind plays
    /// its share of the size's games, as many at once as all of them would.
    fn games(&self) -> [AlphaZeroHyperparams; 2] {
        let all = self.hp.games_per_iteration;
        let tidy = (all as f64 * self.tidy).round() as usize;
        let games_in_flight = if tidy > 0 && self.hp.games_in_flight == 0 { all } else { self.hp.games_in_flight };
        let games = |games_per_iteration| AlphaZeroHyperparams { games_per_iteration, games_in_flight, ..self.hp };
        [all - tidy, tidy].map(games)
    }

    /// The settings of the `size`-cube of the mix: its share of games and buffer, its rounds and
    /// its value scale.
    fn practice(&self, size: usize) -> Self {
        let ratio = self.mix[size] / self.own_share();
        let mut hp = self.hp;
        // At least a game, unless the run plays none.
        let games = (hp.games_per_iteration as f64 * ratio).round() as usize;
        hp.games_per_iteration = games.max(hp.games_per_iteration.min(1));
        hp.buffer_capacity = ((hp.buffer_capacity as f64 * ratio) as usize).max(1);
        let mut game = RubiksSettings { discount: self.discounts[size], ..self.game.resolved(None) };
        game.rounds.max_rounds = game.rounds.max_rounds.min(longest_round(size));
        game.rounds.first_round = game.rounds.first_round.min(game.rounds.max_rounds);
        Self { hp, game, ..*self }
    }

    /// The number of the epoch that ended while the training time went from `before` to `after`
    /// seconds, if one did.
    fn epoch_ended(&self, before: f64, after: f64) -> Option<usize> {
        let epochs = |secs: f64| (secs / (self.epoch * 60.0)) as usize;
        (self.epoch > 0.0 && epochs(after) > epochs(before)).then(|| epochs(after))
    }

    /// The run's own share of the games.
    fn own_share(&self) -> f64 {
        1.0 - self.mix.iter().sum::<f64>()
    }

    /// SGD steps of an iteration for one cube size, whose self-play added `positions` and whose
    /// beam search `beam` (its record) and which plays `share` of the games: as many as train every
    /// self-play position `reuse` times and every copy of a beam position once, or its share of
    /// `steps`.
    fn steps(&self, positions: usize, beam: Option<&BeamRecord>, share: f64) -> usize {
        if self.reuse > 0.0 {
            let beam_positions = beam.map_or(0, |b| b.positions * self.beam.copies);
            ((self.reuse * positions as f64 + beam_positions as f64) / self.hp.batch_size as f64).ceil() as usize
        } else {
            (self.hp.train_steps as f64 * share).round() as usize
        }
    }

    fn describe_mix(&self) -> String {
        let others = self.mix.iter().enumerate().filter(|(_, share)| **share > 0.0);
        let scale = |n: usize| match self.practice(n).game.distance() {
            own if own == self.game.distance() => String::new(),
            other => format!(" ({other})"),
        };
        others.map(|(n, share)| format!(" · {:.0}% {n}×{n}×{n}{}", share * 100.0, scale(n))).collect()
    }

    fn describe(&self) -> String {
        let (hp, r) = (&self.hp, &self.game.rounds);
        let first = if r.first_round == 0 { "auto".to_string() } else { r.first_round.to_string() };
        let self_play = if hp.games_per_iteration == 0 {
            "no self-play".to_string()
        } else {
            format!("self-play {} games × {} sims from round {first}", hp.games_per_iteration, hp.simulations_per_move)
        } + &if hp.value_q_weight > 0.0 { format!(" (q weight {})", hp.value_q_weight) } else { String::new() };
        let steps = if self.reuse > 0.0 { format!("steps for {}× reuse", self.reuse) } else { format!("{} steps", hp.train_steps) };
        let steps = match self.scramble {
            0 => steps,
            scramble => format!("{steps} + {scramble} on scrambles"),
        };
        let lr = match (self.lr_end, self.warmup) {
            (0.0, 0) => hp.learning_rate.to_string(),
            (0.0, warmup) => format!("{} after {warmup} steps", hp.learning_rate),
            (end, 0) => format!("{} → {end}", hp.learning_rate),
            (end, warmup) => format!("{} → {end} after {warmup} steps", hp.learning_rate),
        };
        let search = if self.eval_beam > 0 {
            format!("beam width {} by {}", self.eval_beam, self.beam.ranking)
        } else {
            format!("{} sims", hp.eval_simulations())
        };
        format!(
            "{self_play} ({}{}) · {steps} × {} (lr {lr}) · eval every {} on {} cubes per depth × {search} · {} min",
            self.game.distance(),
            if self.game.min_max { ", min-max Q" } else { "" },
            hp.batch_size,
            self.eval_every,
            hp.eval_games,
            self.minutes
        ) + &format!(
            "{}{}{} · {}",
            self.describe_mix(),
            match self.tidy {
                0.0 => String::new(),
                tidy => format!(" · {:.0}% of the games tidy up full scrambles", tidy * 100.0),
            },
            if self.round_fail_values() { "" } else { " · failed rounds without value labels" },
            self.beam.describe()
        )
    }
}

/// How an iteration went for one other cube size of the mix.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PracticeRecord {
    cube: usize,
    /// Its value scale ([`RubiksSettings::discount`]; `0` in records from before it was recorded).
    #[serde(default)]
    discount: f32,
    self_play: RoundStats,
    positions: usize,
    self_play_secs: f64,
    sgd_steps: usize,
    policy_kl: f32,
    value_loss: f32,
    /// This size's tidy-up games, if it played any (`positions` and `self_play_secs` leave them out).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tidy: Option<TidyRecord>,
    /// This size's beam search phase, if it had one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    beam: Option<BeamRecord>,
    /// This size's steps on fresh scrambles, if it had any (`sgd_steps` leaves them out).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scramble: Option<ScrambleRecord>,
    /// This size's benchmark after the iteration, if there was one: what the network keeps of it.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bench: Option<BenchRecord>,
}

impl PracticeRecord {
    /// Seconds of its self-play, tidy-up games and beam search.
    fn secs(&self) -> f64 {
        self.self_play_secs + self.tidy.map_or(0.0, |t| t.secs) + self.beam.as_ref().map_or(0.0, |b| b.secs)
    }

    /// Its new positions from games, tidy-up games included.
    fn game_positions(&self) -> usize {
        self.positions + self.tidy.map_or(0, |t| t.positions)
    }

    fn line(&self) -> String {
        format!(
            "practice {0}×{0}×{0}: score {1:.2}, best round {2}, {3} positions in {4:.0} s · {5} steps, KL {6:.3} · value loss {7:.4}",
            self.cube,
            self.self_play.score,
            self.self_play.best_round,
            self.positions,
            self.self_play_secs,
            self.sgd_steps,
            self.policy_kl,
            self.value_loss
        )
    }
}

/// A cube of another size than the run's own (input size `I`, `P` moves) that the same network
/// practises: its own self-play and replay buffer, training the trainer's weights.
trait Practice<const I: usize, const P: usize> {
    fn cube(&self) -> usize;

    /// Plays its self-play games and searches its beam phase into its buffer; the record's losses
    /// are still empty.
    fn play(&mut self, s: &Settings, seed: u64) -> PracticeRecord;

    /// One SGD step on a batch of its positions.
    fn train_step(&mut self, trainer: &mut AlphaZeroTrainer<I, P, 1>, batch: usize, rng: &mut SmallRng) -> Result<TrainMetrics, String>;

    /// Whether its replay buffer holds nothing to train on.
    fn buffer_is_empty(&self) -> bool;

    /// Scramble walks of this size, for the run's settings `s` (see [`scramble_walks`]).
    fn scramble_walks(&self, s: &Settings, shares: &SequenceShares, rng: &mut SmallRng) -> Box<dyn BatchSource>;

    /// Has its self-play use the trainer's current weights.
    fn publish(&self) -> Result<(), String>;

    /// Solves this size's benchmark cubes with the weights of its self-play.
    fn bench(&self, s: &Settings) -> BenchRecord;

    /// Looks for a sequence this size lacks (see [`grow`]), if it has room for sequences.
    fn grow(&self, s: &Settings, shares: &SequenceShares, epoch: usize) -> Option<GrowthRecord>;

    fn save_buffer(&self, path: &Path) -> std::io::Result<()>;

    /// Loads its buffer at the capacity `s` gives this size.
    fn load_buffer(&mut self, s: &Settings, path: &Path) -> std::io::Result<()>;
}

struct PracticeCube<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize> {
    service: Service<I, P>,
    pool: SelfPlayPool<C, I, P, 1>,
    tidy_pool: SelfPlayPool<C, I, P, 1>,
    buffer: ReplayBuffer<I, P, 1>,
    bench: Bench<S>,
    /// The frontier of its self-play, as last seen (see [`frontier_from`]).
    frontier: Option<usize>,
    /// Reused between steps: states, policies and values of a batch.
    batch: [Vec<f32>; 3],
}

impl<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize> PracticeCube<C, S, I, P> {
    fn boxed<const OI: usize, const OP: usize>(
        trainer: &mut AlphaZeroTrainer<OI, OP, 1>,
        infer_batch: usize,
        devices: &[NnDevice],
        s: &Settings,
        args: &Args,
    ) -> Result<Box<dyn Practice<OI, OP>>, String> {
        let service = trainer.build_inference_service_for_cube(C::SIZE, infer_batch, devices).map_err(|e| e.to_string())?;
        let buffer = ReplayBuffer::new(s.practice(C::SIZE).hp.buffer_capacity);
        let bench = Bench::parse::<C, I, P>(args)?;
        let (pool, tidy_pool) = Default::default();
        Ok(Box::new(Self { service, pool, tidy_pool, buffer, bench, frontier: None, batch: Default::default() }))
    }
}

impl<C, const S: usize, const I: usize, const P: usize, const OI: usize, const OP: usize> Practice<OI, OP> for PracticeCube<C, S, I, P>
where
    C: StickerCube<S, I, P>,
{
    fn cube(&self) -> usize {
        C::SIZE
    }

    fn play(&mut self, s: &Settings, seed: u64) -> PracticeRecord {
        let t = Instant::now();
        let own = s.practice(C::SIZE);
        let (game, [rounds, tidy]) = (own.game, own.games());
        self.buffer.set_capacity(own.hp.buffer_capacity);
        let mut sp = match rounds.games_per_iteration {
            0 => SelfPlayResult::empty(),
            _ => game.self_play::<C, _, S, I, P>(&self.service, &rounds, seed, &mut self.pool),
        };
        if !s.round_fail_values() {
            forget_failed_values(&mut sp);
        }
        self.buffer.add_games(&sp);
        let self_play = RoundStats::new(&game.rounds, &sp.episodes);
        let self_play_secs = t.elapsed().as_secs_f64();
        self.frontier = frontier_from(&self_play, game.rounds.first()).or(self.frontier);
        let tidied = tidy_phase(&own, &tidy, &self.service, seed + 1, &mut self.tidy_pool, &mut self.buffer);
        let (tidy, rests) = tidied.unzip();
        let beam = beam_phase::<C, S, I, P>(
            &own,
            s.beam.secs_after(t.elapsed().as_secs_f64(), s.mix[C::SIZE]),
            self.frontier,
            &rests.unwrap_or_default(),
            &self.service,
            500_000 + seed,
            &mut self.buffer,
        );
        PracticeRecord {
            cube: C::SIZE,
            discount: game.discount,
            self_play,
            positions: sp.positions.len(),
            self_play_secs,
            sgd_steps: 0,
            policy_kl: 0.0,
            value_loss: 0.0,
            tidy,
            beam,
            scramble: None,
            bench: None,
        }
    }

    fn train_step(&mut self, trainer: &mut AlphaZeroTrainer<OI, OP, 1>, batch: usize, rng: &mut SmallRng) -> Result<TrainMetrics, String> {
        let [states, policies, values] = &mut self.batch;
        self.buffer.sample_flat_batch(batch, states, policies, values, rng);
        trainer.train_step_flat(states, policies, values, batch).map_err(|e| e.to_string())
    }

    fn buffer_is_empty(&self) -> bool {
        self.buffer.is_empty()
    }

    fn scramble_walks(&self, s: &Settings, shares: &SequenceShares, rng: &mut SmallRng) -> Box<dyn BatchSource> {
        scramble_walks::<C, S, I, P>(&s.practice(C::SIZE), shares, rng)
    }

    fn publish(&self) -> Result<(), String> {
        self.service.evaluator().sync_workers().map_err(|e| e.to_string())
    }

    fn bench(&self, s: &Settings) -> BenchRecord {
        self.bench.run::<C, I, P>(&s.practice(C::SIZE), &self.service)
    }

    fn grow(&self, s: &Settings, shares: &SequenceShares, epoch: usize) -> Option<GrowthRecord> {
        grow::<C, S, I, P>(&s.practice(C::SIZE), &self.bench, &self.service, shares, epoch)
    }

    fn save_buffer(&self, path: &Path) -> std::io::Result<()> {
        self.buffer.save(path)
    }

    fn load_buffer(&mut self, s: &Settings, path: &Path) -> std::io::Result<()> {
        self.buffer.set_capacity(s.practice(C::SIZE).hp.buffer_capacity);
        self.buffer.load(path)
    }
}

/// An iteration's SGD steps on fresh scrambles of one cube size, which need no search: cubes that
/// walk away from solved turn by turn, each labelled with the move that undoes its last turn and
/// the value of its depth ([`ScrambleWalks`]). Every position is trained on once, straight from
/// the threads that make them ([`BatchFeed`]), not from the replay buffer: there are as many new
/// ones as the steps can take, at every depth up to `depth`, far beyond what a search solves.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct ScrambleRecord {
    steps: usize,
    positions: usize,
    /// The deepest scramble.
    depth: usize,
    /// The mean cross-entropy of the policy with the move that undoes the last turn.
    policy_loss: f32,
    value_loss: f32,
}

impl ScrambleRecord {
    fn line(&self, cube: usize) -> String {
        format!(
            "{cube}×{cube}×{cube} scrambles to depth {}: {} steps, policy loss {:.3} · value loss {:.4}",
            self.depth, self.steps, self.policy_loss, self.value_loss
        )
    }
}

/// What the walks of the scramble steps are made from; other settings make other walks.
#[derive(Clone, Copy, PartialEq)]
struct WalkSettings {
    batch: usize,
    free: bool,
    depths: [usize; LARGEST_CUBE + 1],
    sequences: f64,
    discounts: [f32; LARGEST_CUBE + 1],
}

/// Scramble walks of cube `C` for a batch each, with `s` the settings of its size and `shares`
/// what each of its sequences has of their steps.
fn scramble_walks<C, const S: usize, const I: usize, const P: usize>(
    s: &Settings,
    shares: &SequenceShares,
    rng: &mut SmallRng,
) -> Box<dyn BatchSource>
where
    C: StickerCube<S, I, P>,
{
    let turns = C::turns() as CubeMove;
    let moves = if s.game.rounds.free_scrambles { C::free_moves() } else { (0..turns).collect() };
    let (batch, depth) = (s.hp.batch_size, s.scramble_depths[C::SIZE]);
    let walks = ScrambleWalks::<C, S, I, P>::new(batch, moves, depth, s.game.distance(), rng);
    let moves = |word: &std::ops::Range<usize>| word.clone().map(|mv| mv as CubeMove).collect();
    let shares = shares.get(&C::SIZE).into_iter().flatten().copied();
    Box::new(walks.with_sequences(sequence_moves(C::SIZE).iter().map(moves).zip(shares).collect()))
}

/// The feed of the scramble steps: on each of `threads` threads walks of the run's own cube `C`
/// and of every size in `practice`, in this order.
fn scramble_feed<C, const S: usize, const I: usize, const P: usize>(
    s: &Settings,
    shares: &SequenceShares,
    practice: &[Box<dyn Practice<I, P>>],
    threads: usize,
    seed: u64,
) -> BatchFeed
where
    C: StickerCube<S, I, P>,
{
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut walks = || {
        let own = scramble_walks::<C, S, I, P>(s, shares, &mut rng);
        std::iter::once(own).chain(practice.iter().map(|p| p.scramble_walks(s, shares, &mut rng))).collect()
    };
    // A few batches of every size ahead: the sizes take turns at random.
    BatchFeed::new((0..threads).map(|_| walks()).collect(), 4, seed)
}

/// The learning rate of an iteration's SGD steps, and its rise over the first steps after a
/// start: the optimizer has no moment estimates yet and would take its first steps too far (a
/// run of scramble steps at `lr=0.001` without the rise fell back to guessing).
struct LearningRate {
    /// The iteration's rate ([`Settings::learning_rate`]).
    rate: f64,
    /// Steps since the start, as far as they count for the rise.
    warmed: usize,
}

impl LearningRate {
    /// Sets the learning rate of the next step while it rises: `rate` after `warmup` steps.
    fn step<const I: usize, const P: usize>(&mut self, trainer: &mut AlphaZeroTrainer<I, P, 1>, warmup: usize) {
        if self.warmed < warmup {
            self.warmed += 1;
            trainer.set_learning_rate(self.rate * self.warmed as f64 / warmup as f64);
        }
    }
}

/// The run's own SGD steps of an iteration: on its replay buffer and on fresh scrambles.
struct OwnSteps<'a> {
    buffer: usize,
    scramble: &'a mut Option<ScrambleRecord>,
}

/// SGD steps on batches of one size and one source each, in random order: of the run's own size
/// `own` and of each of `practice` the steps in its record, where its losses go too. A step's
/// batch comes from the size's replay buffer (`buffer` for the run's own) or, a scramble step's,
/// from `feed`. Then every size's self-play gets the new weights. Returns the mean losses of the
/// run's own steps on its buffer.
#[allow(clippy::too_many_arguments)]
fn train_mixed<const I: usize, const P: usize>(
    trainer: &mut AlphaZeroTrainer<I, P, 1>,
    buffer: &ReplayBuffer<I, P, 1>,
    service: &Service<I, P>,
    practice: &mut [Box<dyn Practice<I, P>>],
    records: &mut [PracticeRecord],
    own: OwnSteps,
    feed: Option<&BatchFeed>,
    s: &Settings,
    lr: &mut LearningRate,
    rng: &mut SmallRng,
) -> Result<TrainMetrics, String> {
    let err = |e: candle_core::Error| e.to_string();
    let batch = s.hp.batch_size;
    // A step's size (`0`: the run's own, then those of `practice`) and whether it is a scramble step.
    let mut order: Vec<(usize, bool)> = Vec::new();
    let mut add = |size: usize, steps: usize, scramble: &Option<ScrambleRecord>| {
        order.extend(std::iter::repeat_n((size, false), steps));
        order.extend(std::iter::repeat_n((size, true), scramble.map_or(0, |scramble| scramble.steps)));
    };
    add(0, own.buffer, own.scramble);
    for (i, record) in records.iter().enumerate() {
        add(i + 1, record.sgd_steps, &record.scramble);
    }
    order.shuffle(rng);
    let mut losses = vec![Vec::new(); practice.len() + 1];
    // The scramble steps' losses stay where the steps left them until all are done.
    let mut scrambled: Vec<Vec<StepLosses>> = losses.iter().map(|_| Vec::new()).collect();
    let [mut states, mut policies, mut values] = [const { Vec::new() }; 3];
    for (size, scramble) in order {
        lr.step(trainer, s.warmup);
        let metrics = match (scramble, size) {
            (true, _) => {
                let feed = feed.expect("scramble steps have a feed");
                let made = feed.take(size);
                let step = trainer.train_step_hot(&made);
                feed.give_back(made);
                scrambled[size].push(step.map_err(err)?);
                continue;
            }
            (false, 0) => {
                buffer.sample_flat_batch(batch, &mut states, &mut policies, &mut values, rng);
                trainer.train_step_flat(&states, &policies, &values, batch).map_err(err)?
            }
            (false, _) => practice[size - 1].train_step(trainer, batch, rng)?,
        };
        losses[size].push(metrics);
    }
    AlphaZeroTrainer::publish(service).map_err(err)?;
    let scrambles = std::iter::once(own.scramble).chain(records.iter_mut().map(|record| &mut record.scramble));
    for (scramble, steps) in scrambles.zip(&scrambled) {
        if let Some(scramble) = scramble {
            let m = TrainMetrics::mean_of(steps);
            (scramble.policy_loss, scramble.value_loss) = (m.policy_loss, m.value_loss);
        }
    }
    for (i, (p, record)) in practice.iter().zip(records).enumerate() {
        p.publish()?;
        let m = TrainMetrics::mean(&losses[i + 1]);
        (record.policy_kl, record.value_loss) = (m.policy_kl, m.value_loss);
    }
    Ok(TrainMetrics::mean(&losses[0]))
}

/// Losses on held-out positions: of the weights, and of their average over the last steps
/// (`ewa_*`). Averaged weights that do clearly better say the learning rate's steps are too
/// noisy (see [`AlphaZeroTrainer::held_out_losses`]).
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
struct HeldOutRecord {
    positions: usize,
    policy_kl: f32,
    value_loss: f32,
    ewa_policy_kl: f32,
    ewa_value_loss: f32,
}

/// One iteration of a run, as recorded in `<save>.iterations.jsonl`. Counters are cumulative
/// over the run; times in seconds.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct IterationRecord {
    iteration: usize,
    /// Self-play and SGD so far (evaluations excluded).
    train_secs: f64,
    /// Since the run started, evaluations and restarts included.
    wall_secs: f64,
    games: usize,
    positions: usize,
    self_play_secs: f64,
    sgd_secs: f64,
    /// SGD steps of this iteration (records from before `reuse` leave it out).
    #[serde(default)]
    sgd_steps: usize,
    sims_per_sec: f64,
    /// Mean positions per network call in self-play.
    batch_mean: f32,
    learning_rate: f64,
    /// The value scale of the run's own size ([`RubiksSettings::discount`]; `0` in records from
    /// before it was recorded).
    #[serde(default)]
    discount: f32,
    /// How often this iteration's steps train each of its new positions of the run's own size, with
    /// `reuse` or with fixed steps (older records leave it out).
    #[serde(default)]
    reuse: f64,
    policy_kl: f32,
    value_loss: f32,
    buffer: usize,
    /// How the self-play round games went.
    self_play: RoundStats,
    /// What the network could learn from the self-play positions (none without self-play, and in
    /// records from before the measurement).
    #[serde(default)]
    self_play_signal: Option<Signal>,
    /// The tidy-up games of the run's own size, if it played any (`positions`, `games` and
    /// `self_play_secs` leave them out; their time counts in `train_secs`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tidy: Option<TidyRecord>,
    /// Losses on the held-out self-play positions of the run's own size after the iteration's
    /// SGD (none before any game was held out, and in records from before the measurement).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    held_out: Option<HeldOutRecord>,
    /// The number of the epoch this iteration ended, if it ended one (see `epoch`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    epoch: Option<usize>,
    /// The evaluation after this iteration, if there was one.
    #[serde(default)]
    eval: Option<RoundStats>,
    /// The beam search phase, if there was one (its time counts in `train_secs`).
    #[serde(default)]
    beam: Option<BeamRecord>,
    /// The benchmark after this iteration, if there was one.
    #[serde(default)]
    bench: Option<BenchRecord>,
    /// The steps on fresh scrambles of the run's own size, if it had any (they count in
    /// `sgd_steps` and `sgd_secs`, not in `positions`, `reuse` and the losses beside them).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    scramble: Option<ScrambleRecord>,
    /// The other cube sizes of the mix (their time counts in `train_secs`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    practice: Vec<PracticeRecord>,
    /// The self-play tuning of this iteration, if the run tunes (see [`TuningRecord`]).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tuning: Option<TuningRecord>,
    /// What the epoch that ended with this iteration told about each size's moves (see [`grow`]).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    growth: Vec<GrowthRecord>,
}

impl IterationRecord {
    /// The steps on fresh scrambles of every size of the run.
    fn scrambles(&self) -> impl Iterator<Item = &ScrambleRecord> {
        self.scramble.iter().chain(self.practice.iter().filter_map(|p| p.scramble.as_ref()))
    }
}

/// The files of run `save` in the checkpoint folder.
struct RunFiles {
    save: String,
}

impl RunFiles {
    fn path(&self, suffix: &str) -> PathBuf {
        checkpoints::path(&format!("{}{suffix}", self.save))
    }

    fn weights(&self) -> PathBuf {
        self.path(checkpoints::EXTENSION)
    }

    fn snapshot(&self, iteration: usize) -> PathBuf {
        self.path(&format!("_iter{iteration:04}{}", checkpoints::EXTENSION))
    }

    fn epoch_snapshot(&self, epoch: usize) -> PathBuf {
        self.path(&format!("_epoch{epoch:03}{}", checkpoints::EXTENSION))
    }

    /// The records of an earlier start of this run (empty for a new run).
    fn read_records(&self) -> Result<Vec<IterationRecord>, String> {
        let path = self.path(".iterations.jsonl");
        let Ok(text) = std::fs::read_to_string(&path) else { return Ok(Vec::new()) };
        text.lines()
            .filter(|l| !l.trim().is_empty())
            .map(|l| serde_json::from_str(l).map_err(|e| format!("{}: {e}", path.display())))
            .collect()
    }

    /// Rewrites the records whole (storage like Cloud Storage FUSE cannot append).
    fn write_records(&self, records: &[IterationRecord]) -> std::io::Result<()> {
        let mut text = String::new();
        for r in records {
            text.push_str(&serde_json::to_string(r).map_err(std::io::Error::other)?);
            text.push('\n');
        }
        write_whole(&self.path(".iterations.jsonl"), text.as_bytes())
    }

    fn read_control(&self) -> Option<String> {
        std::fs::read_to_string(self.path(".control")).ok()
    }
}

/// Writes `bytes` to a temporary file that then replaces `path`, so readers never see half a file.
fn write_whole(path: &Path, bytes: &[u8]) -> std::io::Result<()> {
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, bytes)?;
    std::fs::rename(&tmp, path)
}

/// The exit status of a run that gave a cube a new move: the same command goes on with it.
const RUN_AGAIN: i32 = 75;

/// How a run ended.
enum Ended {
    Done,
    /// A cube got a sequence as a move: a process's cubes keep their moves, so the run goes on
    /// in a new one.
    NewMoves,
}

fn main() {
    match run() {
        Ok(Ended::Done) => {}
        Ok(Ended::NewMoves) => std::process::exit(RUN_AGAIN),
        Err(e) => {
            eprintln!("❌ {e}");
            std::process::exit(1);
        }
    }
}

fn run() -> Result<Ended, String> {
    let cli = Args(std::env::args().skip(1).collect());
    let (slices, sequences): (i32, u8) = (cli.get("slices", -1)?, cli.get("sequence_moves", 0)?);
    match cli.get("cube", 3)? {
        _ if sequences > 2 => Err(format!("sequence_moves={sequences}: 0 (none), 1 or 2")),
        2 if sequences > 0 => Err("sequence_moves: the 2x2x2 has no sequences as moves, as a run's own cube".into()),
        _ if sequences > 0 && slices == 0 => Err("sequence_moves: not with slices=0, every layer must turn".into()),
        2 => train::<Cube2, 24, 144, 6>(cli),
        3 if sequences > 0 => train::<SequenceCube3, 54, 324, SLOTTED_MOVES>(cli),
        3 if slices > 0 => train::<SliceCube3, 54, 324, 18>(cli),
        3 => train::<RubiksCube, 54, 324, 12>(cli),
        4 if sequences > 0 => train::<SequenceCube4, 96, 576, SLOTTED_MOVES>(cli),
        4 if slices == 0 => train::<FreeCube4, 96, 576, 18>(cli),
        4 => train::<Cube4, 96, 576, 24>(cli),
        5 if sequences > 0 => train::<SequenceCube5, 150, 900, SLOTTED_MOVES>(cli),
        5 => train::<Cube5, 150, 900, 30>(cli),
        n => Err(format!("cube={n}: sizes 2 to 5 are built in")),
    }
}

fn train<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(cli: Args) -> Result<Ended, String> {
    let size = C::SIZE;
    let default_save = if (size, P) == (3, 12) { "rubiks_rounds".to_string() } else { format!("cube{size}_rounds") };
    let save = checkpoints::sanitize_name(&cli.get("save", default_save)?).ok_or("invalid save name")?;
    let files = RunFiles { save: save.trim_end_matches(checkpoints::EXTENSION).to_string() };
    let init: String = cli.get("init", String::new())?;
    let infer_batch: usize = cli.get("infer_batch", 512)?;
    let infer_workers: usize = cli.get("infer_workers", 1)?;
    let default_backend = if Backend::Tch.is_available() { "tch" } else { "candle" };
    let backend = Backend::parse(&cli.get("backend", default_backend.to_string())?)
        .filter(|b| b.is_available())
        .ok_or("backend not available (tch needs --features tch)")?;
    let device = if cli.get("device", "gpu".to_string())? == "cpu" { NnDevice::cpu(backend) } else { NnDevice::best(backend) };

    let mut records = files.read_records()?;
    let resume = !records.is_empty() && files.weights().exists();
    if !resume {
        records.clear();
    }
    let start_from = if resume { files.weights() } else if init.is_empty() { PathBuf::new() } else { checkpoints::path(&init) };
    // The cubes' sequences, before anything is made for a cube: those of the weights the run
    // starts from, and what the command line adds.
    let sequences: u8 = cli.get("sequence_moves", 0)?;
    let given = if P == SLOTTED_MOVES {
        let from = (!start_from.as_os_str().is_empty()).then_some(start_from.as_path());
        let given = cube_growth::given(from, sequences == 2, &cli.get("add_sequences", String::new())?)?;
        cube_growth::set(&given, 3..=LARGEST_CUBE)?;
        Some(given)
    } else {
        None
    };

    let mut s = Settings::parse(&cli, size)?;
    if s.tidy > 0.0 && (size, P) == (3, 12) {
        return Err("tidy: on the 3x3x3 with slices=1 only".into());
    }
    let bench = Bench::parse::<C, I, P>(&cli)?;
    let mut control_text = String::new();

    let net_name: String = cli.get("net", "default".to_string())?;
    let presets = C::net_presets();
    let net = presets.iter().find(|(name, _)| *name == net_name).map(|&(_, net)| net).ok_or_else(|| {
        format!("net={net_name}: expected one of {}", presets.iter().map(|p| p.0).collect::<Vec<_>>().join(", "))
    })?;
    let err = |e: candle_core::Error| e.to_string();
    let mut trainer = AlphaZeroTrainer::<I, P, 1>::new(net, s.hp.learning_rate, s.hp.weight_decay, device).map_err(err)?;
    trainer.time_steps(cli.get::<u8>("step_times", 0)? != 0);
    if let Some(given) = &given {
        trainer.record_sequences(given.clone());
    }
    // The cube the weights come from: its replay buffer has no size in its name.
    let mut file_cube = size;
    if !start_from.as_os_str().is_empty() {
        let mut file_net = checkpoints::net_config::<C, I, P, 1>(&start_from)?;
        if let AlphaZeroNetConfig::BrickNet { size: cube, .. } = file_net {
            (file_cube, file_net) = (cube, file_net.for_cube(size));
        }
        if file_net != net {
            return Err(format!("{} holds a different network: {file_net:?}", start_from.display()));
        }
        trainer.load_checkpoint(&start_from).map_err(err)?;
    } else if s.tidy > 0.0 {
        // Most cubes of a tidy-up run are worth little more than the least of the lower band.
        trainer.set_value_bias(NEW_TIDY_VALUE.atanh()).map_err(err)?;
    }
    let service = trainer.build_inference_service(infer_batch, &device.replicas(infer_workers)).map_err(err)?;
    let mut buffer = ReplayBuffer::<I, P, 1>::new(s.hp.buffer_capacity);
    let mut practice: Vec<Box<dyn Practice<I, P>>> = Vec::new();
    for cube in (2..=LARGEST_CUBE).filter(|&n| s.mix[n] > 0.0) {
        let devices = device.replicas(infer_workers);
        let (t, batch) = (&mut trainer, infer_batch);
        practice.push(match cube {
            2 => PracticeCube::<Cube2, 24, 144, 6>::boxed(t, batch, &devices, &s, &cli)?,
            3 if sequences > 0 => PracticeCube::<SequenceCube3, 54, 324, SLOTTED_MOVES>::boxed(t, batch, &devices, &s, &cli)?,
            3 => PracticeCube::<SliceCube3, 54, 324, 18>::boxed(t, batch, &devices, &s, &cli)?,
            4 if sequences > 0 => PracticeCube::<SequenceCube4, 96, 576, SLOTTED_MOVES>::boxed(t, batch, &devices, &s, &cli)?,
            4 => PracticeCube::<Cube4, 96, 576, 24>::boxed(t, batch, &devices, &s, &cli)?,
            _ if sequences > 0 => PracticeCube::<SequenceCube5, 150, 900, SLOTTED_MOVES>::boxed(t, batch, &devices, &s, &cli)?,
            _ => PracticeCube::<Cube5, 150, 900, 30>::boxed(t, batch, &devices, &s, &cli)?,
        });
    }
    for (cube, words) in given.iter().flatten().filter(|(_, words)| !words.is_empty()) {
        let moves = CubeTables::with_moves(*cube, SLOTTED_MOVES).moves();
        println!("🧩 {cube}×{cube}×{cube}: {moves} moves, with their images the sequences {}", words.join(" · "));
    }
    if resume {
        let last = records.last().expect("a resumed run has records");
        println!("📦 Resuming {} at iteration {} ({:.1} train-min)", files.save, last.iteration, last.train_secs / 60.0);
    } else if !init.is_empty() {
        println!("📦 New run {} from {}", files.save, start_from.display());
    }
    let mut rng = SmallRng::seed_from_u64(7 + records.len() as u64);
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let scramble_threads = match cli.get("scramble_threads", 0)? {
        0 => cores.saturating_sub(1).clamp(1, 4),
        threads => threads,
    };
    if s.scramble > 0 && !trainer.trains_beside_inference() {
        return Err("scramble: needs libtorch (backend=tch)".into());
    }

    println!("{device} × {} inference worker(s) · batch {infer_batch} · {net:?}", device.replicas(infer_workers).len());
    let mut tune = TuneSettings::parse(&cli)?;
    // The sizes with a self-play of their own: a control file changes their shares, not which they are.
    let sizes = s.mix.map(|share| share > 0.0);
    let mut apply_control = |s: &mut Settings, tune: &mut Option<TuneSettings>, text: String, trainer: &mut AlphaZeroTrainer<I, P, 1>, buffer: &mut ReplayBuffer<I, P, 1>| {
        if text == control_text {
            return;
        }
        control_text = text;
        let parse = |c: &Args| {
            let next = Settings::parse(&cli.overridden_by(c), size)?;
            if next.mix.map(|share| share > 0.0) != sizes {
                return Err("mix: a size joins or leaves the run on the command line only".to_string());
            }
            Ok((next, TuneSettings::parse(&cli.overridden_by(c))?))
        };
        match Args::parse_control(&control_text).and_then(|c| Ok((parse(&c)?, c))) {
            Ok(((next, next_tune), control)) => {
                if next_tune != *tune {
                    *tune = next_tune;
                    println!("🎛️  control file applied: {}", tune.as_ref().map_or(" · no tuning".into(), TuneSettings::describe));
                }
                let fixed: Vec<&str> = control.keys().filter(|k| FIXED.contains(k)).collect();
                if !fixed.is_empty() {
                    println!("⚠️  control file: {} only take effect on the command line", fixed.join(", "));
                }
                if next != *s {
                    *s = next;
                    trainer.set_learning_rate(s.hp.learning_rate);
                    trainer.set_weight_decay(s.hp.weight_decay);
                    buffer.set_capacity(s.hp.buffer_capacity);
                    println!("🎛️  control file applied: {}", control.describe());
                }
            }
            Err(e) => println!("⚠️  control file ignored: {e}"),
        }
    };
    apply_control(&mut s, &mut tune, files.read_control().unwrap_or_default(), &mut trainer, &mut buffer);
    println!("{}{}", s.describe(), tune.as_ref().map_or(String::new(), TuneSettings::describe));
    // The buffers, at the capacities of the settings in force: a control file may hold other shares.
    if !start_from.as_os_str().is_empty() {
        let load = |cube: usize, load: &mut dyn FnMut(&Path) -> std::io::Result<()>| {
            let path = buffer_file(&start_from, file_cube, cube);
            if path.exists() {
                load(&path).map_err(|e| format!("{}: {e}", path.display()))?;
                println!("📦 Replay buffer: {}", path.display());
            }
            Ok::<_, String>(())
        };
        load(size, &mut |path| buffer.load(path))?;
        for p in &mut practice {
            load(p.cube(), &mut |path| p.load_buffer(&s, path))?;
        }
    }
    let evaluate = |s: &Settings, iter: usize| {
        let t = Instant::now();
        let seed = if s.eval_seed > 0 { s.eval_seed } else { 900_000 + iter as u64 };
        let stats = if s.eval_beam > 0 {
            beam_evaluate::<C, S, I, P>(s, &service, seed)
        } else {
            s.game.evaluate::<C, _, S, I, P>(&service, &s.hp, seed)
        };
        println!(
            "   eval: score {:.2} ± {:.2} · best round {} · {:.0} s\n{}",
            stats.score,
            stats.score_stderr,
            stats.best_round,
            t.elapsed().as_secs_f64(),
            stats.table()
        );
        stats
    };
    let mut last_eval = records.iter().rev().find_map(|r| r.eval.clone());
    if last_eval.is_none() && s.eval_every > 0 {
        last_eval = Some(evaluate(&s, records.last().map_or(0, |r| r.iteration)));
    }

    let wall_start = Instant::now();
    let wall_before = records.last().map_or(0.0, |r| r.wall_secs);
    let mut pool = SelfPlayPool::<C, I, P, 1>::default();
    let mut tidy_pool = SelfPlayPool::<C, I, P, 1>::default();
    let mut arm_pools: Vec<SelfPlayPool<C, I, P, 1>> = Vec::new();
    let resumed_center = records.last().and_then(|r| r.tuning.as_ref()).map(|t| t.center.clone());
    let mut tuner: Option<SelfPlayTuner> = None;
    let started_at = records.len();
    let mut unsaved = false;
    // The frontier of the run's own self-play, as last seen (see `frontier_from`).
    let mut frontier = None;
    // The feed of the scramble steps and what its walks were made from; `followed` are the shares
    // of the sequences where the run lets them follow its searches.
    let mut feed: Option<((WalkSettings, SequenceShares), BatchFeed)> = None;
    let mut followed = if P == SLOTTED_MOVES { recorded_shares(&records) } else { SequenceShares::new() };
    let mut lr = LearningRate { rate: s.hp.learning_rate, warmed: 0 };
    loop {
        // The control file, re-read before every iteration; a broken one changes nothing.
        let before = s;
        apply_control(&mut s, &mut tune, files.read_control().unwrap_or_default(), &mut trainer, &mut buffer);
        if s != before {
            println!("   {}", s.describe());
        }
        let (iter, train_secs) = records.last().map_or((0, 0.0), |r| (r.iteration, r.train_secs));
        if s.stop || train_secs >= s.minutes * 60.0 || (s.iterations > 0 && iter >= s.iterations) {
            break;
        }
        let iter = iter + 1;
        lr.rate = s.learning_rate(train_secs);
        trainer.set_learning_rate(lr.rate);
        let shares = if P == SLOTTED_MOVES { walk_shares(&s, &followed) } else { SequenceShares::new() };
        let walks = s.walks().map(|walks| (walks, shares));
        if feed.as_ref().map(|(walks, _)| walks) != walks.as_ref() {
            // The old threads end before the new ones start.
            drop(feed.take());
            let seed = 2000 + iter as u64;
            feed = walks.map(|walks| {
                let feed = scramble_feed::<C, S, I, P>(&s, &walks.1, &practice, scramble_threads, seed);
                (walks, feed)
            });
            if let Some((_, feed)) = &feed {
                println!("   scramble batches of {} from {} threads", s.hp.batch_size, feed.threads());
            }
        }

        let t = Instant::now();
        service.reset_stats();
        let sp_settings = s.game.resolved(last_eval.as_ref());
        let [rounds, tidy] = s.games();
        tuner = SelfPlayTuner::update(tuner.take(), tune.as_ref(), &rounds, resumed_center.as_ref(), iter as u64);
        let seed = 1000 + iter as u64 * 131;
        let (mut sp, tuning, simulations) = match (&mut tuner, &tune) {
            _ if rounds.games_per_iteration == 0 => (SelfPlayResult::empty(), None, 0),
            (Some(tuner), Some(tune)) => {
                let (sp, record, simulations) =
                    tuned_self_play(&sp_settings, &rounds, &service, tuner, tune.pairs, &mut arm_pools, seed);
                (sp, Some(record), simulations)
            }
            _ => {
                let sp = sp_settings.self_play(&service, &rounds, seed, &mut pool);
                let simulations = sp.searched_moves * rounds.simulations_per_move;
                (sp, None, simulations)
            }
        };
        if !s.round_fail_values() {
            forget_failed_values(&mut sp);
        }
        let self_play_secs = t.elapsed().as_secs_f64();
        let batch_mean = service.batch_size_stats().mean();
        let self_play_signal = (sp.total_games > 0).then(|| Signal::measure(&service, &sp.positions, self_play_secs));
        buffer.add_games(&sp);
        let self_play = RoundStats::new(&sp_settings.rounds, &sp.episodes);
        frontier = frontier_from(&self_play, sp_settings.rounds.first()).or(frontier);
        let (tidy, rests) = tidy_phase(&s, &tidy, &service, seed + 1, &mut tidy_pool, &mut buffer).unzip();
        let (tidy_secs, tidy_positions) = tidy.map_or((0.0, 0), |t: TidyRecord| (t.secs, t.positions));
        // The deeper of the two: a narrow beam evaluation masters fewer rounds than the self-play does.
        let beam_from = last_eval.as_ref().map(RoundStats::frontier).max(frontier);
        let beam_secs = s.beam.secs_after(self_play_secs + tidy_secs, s.own_share());
        let beam_seed = 500_000 + iter as u64 * 7919;
        let rests = rests.unwrap_or_default();
        let beam = beam_phase::<C, S, I, P>(&s, beam_secs, beam_from, &rests, &service, beam_seed, &mut buffer);
        let beam_secs = beam.as_ref().map_or(0.0, |b| b.secs);
        let mut practised: Vec<PracticeRecord> = practice.iter_mut().map(|p| p.play(&s, seed + p.cube() as u64)).collect();
        let practice_secs: f64 = practised.iter().map(PracticeRecord::secs).sum();
        let t_sgd = Instant::now();
        let game_positions = sp.positions.len() + tidy_positions;
        let new_positions = game_positions + beam.as_ref().map_or(0, |b| b.positions * s.beam.copies);
        // An empty buffer has no steps, whatever `steps` says: of a run without games, say.
        let own_steps = if buffer.is_empty() { 0 } else { s.steps(game_positions, beam.as_ref(), s.own_share()) };
        let mut scramble = s.scramble_steps(size, s.own_share());
        for (p, practice) in practised.iter_mut().zip(&practice) {
            let buffer_steps = s.steps(p.game_positions(), p.beam.as_ref(), s.mix[p.cube]);
            p.sgd_steps = if practice.buffer_is_empty() { 0 } else { buffer_steps };
            p.scramble = s.practice(p.cube).scramble_steps(p.cube, s.mix[p.cube]);
        }
        let scrambles = || scramble.iter().chain(practised.iter().filter_map(|p| p.scramble.as_ref()));
        let scramble_steps: usize = scrambles().map(|scramble| scramble.steps).sum();
        let scramble_positions: usize = scrambles().map(|scramble| scramble.positions).sum();
        let sgd_steps = own_steps + practised.iter().map(|p| p.sgd_steps).sum::<usize>() + scramble_steps;
        let m = if sgd_steps == 0 {
            TrainMetrics::default()
        } else if !practice.is_empty() || scramble_steps > 0 {
            let own = OwnSteps { buffer: own_steps, scramble: &mut scramble };
            let (feed, records) = (feed.as_ref().map(|(_, feed)| feed), &mut practised);
            train_mixed(&mut trainer, &buffer, &service, &mut practice, records, own, feed, &s, &mut lr, &mut rng)?
        } else {
            trainer.train_epoch(&buffer, &service, s.hp.batch_size, sgd_steps, &mut rng).map_err(err)?
        };
        let sgd_secs = t_sgd.elapsed().as_secs_f64();
        let step_times = trainer.take_step_times();
        let waited = feed.as_ref().map_or(0.0, |(_, feed)| feed.take_waited().as_secs_f64());
        let held_out = trainer.held_out_losses(&buffer).map_err(err)?.map(|h| HeldOutRecord {
            positions: h.positions,
            policy_kl: h.current.policy_kl,
            value_loss: h.current.value_loss,
            ewa_policy_kl: h.ewa.policy_kl,
            ewa_value_loss: h.ewa.value_loss,
        });
        trainer.save_checkpoint(files.weights()).map_err(err)?;
        if s.snapshot_every > 0 && iter.is_multiple_of(s.snapshot_every) {
            trainer.save_checkpoint(files.snapshot(iter)).map_err(err)?;
        }

        let prev = records.last();
        let trained = train_secs + self_play_secs + tidy_secs + practice_secs + beam_secs + sgd_secs;
        let record = IterationRecord {
            iteration: iter,
            train_secs: trained,
            wall_secs: wall_before + wall_start.elapsed().as_secs_f64(),
            games: prev.map_or(0, |r| r.games) + sp.total_games,
            positions: prev.map_or(0, |r| r.positions) + sp.positions.len(),
            self_play_secs,
            sgd_secs,
            sgd_steps,
            sims_per_sec: simulations as f64 / self_play_secs.max(1e-6),
            batch_mean,
            learning_rate: lr.rate,
            discount: s.game.discount,
            reuse: (own_steps * s.hp.batch_size) as f64 / new_positions.max(1) as f64,
            policy_kl: m.policy_kl,
            value_loss: m.value_loss,
            buffer: buffer.len(),
            held_out,
            epoch: s.epoch_ended(train_secs, trained),
            eval: None,
            bench: None,
            scramble,
            practice: practised,
            tuning,
            growth: Vec::new(),
            beam,
            self_play,
            self_play_signal,
            tidy,
        };
        let self_play_line = if sp.total_games == 0 {
            "no self-play".to_string()
        } else {
            format!(
                "self-play from round {}: score {:.2}, best round {}, {} positions, {:.0}k sims/s, batch {:.0} | {:.0} s",
                sp_settings.rounds.first(),
                record.self_play.score,
                record.self_play.best_round,
                sp.positions.len(),
                record.sims_per_sec / 1000.0,
                batch_mean,
                self_play_secs
            )
        };
        // The losses of the run's own steps on its buffer, if it had any.
        let losses = match own_steps {
            0 => String::new(),
            _ => format!(" | KL {:.3} · value loss {:.4}", m.policy_kl, m.value_loss),
        };
        println!(
            "iter {iter:>4} | {:>6.1} min | {self_play_line} + SGD {sgd_steps} steps {sgd_secs:.0} s{losses} | buffer {}",
            record.train_secs / 60.0,
            record.buffer
        );
        if let Some(t) = &record.tidy {
            println!("          {}", t.line(size));
        }
        if scramble_steps > 0 {
            let rate = scramble_positions as f64 / sgd_secs.max(1e-6) / 1000.0;
            let lr = record.learning_rate;
            let pace = format!("{rate:.0}k per second of SGD, {waited:.1} s of it waiting for batches");
            println!("          scrambles: {scramble_positions} positions, {pace} · lr {lr:.2e}");
        }
        if let Some(times) = step_times {
            println!("          step times: {}", times.line(sgd_secs));
        }
        if let Some(scramble) = &record.scramble {
            println!("          {}", scramble.line(size));
        }
        for p in &record.practice {
            if let Some(scramble) = &p.scramble {
                println!("          {}", scramble.line(p.cube));
            }
            if p.self_play.games == 0 && p.sgd_steps == 0 {
                continue;
            }
            println!("          {}", p.line());
            if let Some(t) = &p.tidy {
                println!("          {0}×{0}×{0} {1}", p.cube, t.line(p.cube));
            }
            if let Some(b) = &p.beam {
                println!("          {0}×{0}×{0} {1}", p.cube, b.line());
            }
        }
        if let Some(t) = &record.tuning {
            println!("          {}", t.line());
        }
        if let Some(b) = &record.beam {
            println!("          {}", b.line());
        }
        let signals: Vec<String> = [
            ("self-play", record.self_play_signal),
            ("tidy-up", record.tidy.map(|t| t.signal)),
            ("beam", record.beam.as_ref().and_then(|b| b.signal)),
        ]
            .into_iter()
            .filter_map(|(source, signal)| signal.map(|g| format!("{source} {}", g.describe())))
            .collect();
        if !signals.is_empty() {
            println!("          learning signal: {}", signals.join(" | "));
        }
        let epoch = record.epoch;
        records.push(record);
        let record = records.last_mut().expect("just pushed");
        if let Some(epoch) = epoch {
            trainer.save_checkpoint(files.epoch_snapshot(epoch)).map_err(err)?;
            println!("   epoch {epoch} ended");
        }
        if epoch.is_some() || (s.eval_every > 0 && iter.is_multiple_of(s.eval_every)) {
            let stats = evaluate(&s, iter);
            record.eval = Some(stats.clone());
            last_eval = Some(stats);
        }
        if epoch.is_some() || (s.bench_every > 0 && iter.is_multiple_of(s.bench_every)) {
            let own = bench.run::<C, I, P>(&s, &service);
            println!("   {}", own.line(size));
            record.bench = Some(own);
            for (p, practised) in practice.iter().zip(&mut record.practice) {
                let kept = p.bench(&s);
                println!("   {}", kept.line(p.cube()));
                practised.bench = Some(kept);
            }
        }
        // The sequences the cubes lack, by what the paths of their searches hold: at most one
        // more per size. And each sequence's share of the walks, by how often the searches take it.
        let mut grown = given.clone();
        if let (Some(epoch), Some(grown)) = (epoch, &mut grown) {
            let shares = walk_shares(&s, &followed);
            let own = grow::<C, S, I, P>(&s, &bench, &service, &shares, epoch);
            for found in own.into_iter().chain(practice.iter().filter_map(|p| p.grow(&s, &shares, epoch))) {
                println!("   {}", found.line());
                if let Verdict::Add(word) = &found.verdict {
                    grown.entry(found.cube).or_default().push(word.clone());
                }
                if !found.shares.is_empty() {
                    followed.insert(found.cube, found.shares.clone());
                }
                record.growth.push(found);
            }
        }
        files.write_records(&records).map_err(|e| format!("writing the iteration records: {e}"))?;
        unsaved = true;
        if epoch.is_some() || (s.buffer_every > 0 && iter.is_multiple_of(s.buffer_every)) {
            save_buffers(&buffer, &practice, &files, size)?;
            unsaved = false;
        }
        if let Some(grown) = grown.filter(|grown| Some(grown) != given.as_ref()) {
            // The epoch's snapshot keeps the moves its network was trained with; the run's weights
            // get the new ones, for the process that goes on.
            trainer.record_sequences(grown);
            trainer.save_checkpoint(files.weights()).map_err(err)?;
            println!("🧩 New moves: the same command goes on with them (exit status {RUN_AGAIN})");
            return Ok(Ended::NewMoves);
        }
    }
    // A run that saves its buffers at all leaves them as they were when it stopped.
    if unsaved && (s.buffer_every > 0 || s.epoch > 0.0) {
        save_buffers(&buffer, &practice, &files, size)?;
    }
    print_summary(&records[started_at..]);
    println!("💾 Weights: {}", files.weights().display());
    Ok(Ended::Done)
}

/// The replay buffer of `cube` beside `checkpoint`, a network last trained as `own_cube`'s.
fn buffer_file(checkpoint: &Path, own_cube: usize, cube: usize) -> PathBuf {
    if cube == own_cube { checkpoints::buffer_path(checkpoint) } else { checkpoint.with_extension(format!("cube{cube}.buffer")) }
}

fn save_buffers<const I: usize, const P: usize>(
    buffer: &ReplayBuffer<I, P, 1>,
    practice: &[Box<dyn Practice<I, P>>],
    files: &RunFiles,
    own_cube: usize,
) -> Result<(), String> {
    let t = Instant::now();
    let path = buffer_file(&files.weights(), own_cube, own_cube);
    buffer.save(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    for p in practice {
        let path = buffer_file(&files.weights(), own_cube, p.cube());
        p.save_buffer(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    println!("💾 Replay buffer: {} positions in {:.0} s", buffer.len(), t.elapsed().as_secs_f64());
    Ok(())
}

/// Throughput of this start's iterations after the first (warm-up), for engine sweeps.
fn print_summary(records: &[IterationRecord]) {
    let measured = records.get(1..).unwrap_or_default();
    if measured.is_empty() {
        return;
    }
    let n = measured.len() as f64;
    let mean = |f: fn(&IterationRecord) -> f64| measured.iter().map(f).sum::<f64>() / n;
    let (self_play, sgd) = (mean(|r| r.self_play_secs), mean(|r| r.sgd_secs));
    let games = measured.iter().map(|r| r.self_play.games as f64).sum::<f64>() / n;
    let positions: usize = measured.iter().flat_map(IterationRecord::scrambles).map(|scramble| scramble.positions).sum();
    let scrambles = match positions as f64 / (sgd * n).max(1e-6) / 1000.0 {
        0.0 => String::new(),
        rate => format!(" · {rate:.0}k scramble positions per second of SGD"),
    };
    println!(
        "summary: {} iterations · self-play {self_play:.1} s + SGD {sgd:.1} s per iteration · {:.0} games per train-minute · {:.0}k sims/s · batch {:.0}{scrambles}",
        measured.len(),
        games * 60.0 / (self_play + sgd).max(1e-6),
        mean(|r| r.sims_per_sec) / 1000.0,
        mean(|r| f64::from(r.batch_mean)),
    );
}
