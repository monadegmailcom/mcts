//! Trains an AlphaZero network to solve the 3x3x3 Rubik's cube by playing the round game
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
//! - `<save>.iterations.jsonl`: one JSON record per iteration (self-play, losses, throughput, the
//!   evaluation when there was one), rewritten whole after every iteration;
//! - `<save>.buffer`: the replay buffer, every `buffer_every` iterations and at the end;
//! - `<save>.control` (written by you): `key=value` options that override the command line from
//!   the next iteration on, e.g. `lr=0.0003 eval_every=10` or `stop=1`. Read before every
//!   iteration; `#` starts a comment.
//!
//! The beam search solves cubes beyond what the MCTS of self-play solves, with the same network,
//! and its solutions become training positions (policy: the solution's move; value: `γ^moves to
//! go`): expert iteration, so the network learns from the cubes its own search fails.
//!
//! Started again with the same `save`, a run continues where it stopped: its weights, iteration
//! count, training time and replay buffer (`init` is then ignored). `minutes` is the run's total.
//!
//! Run (Apple GPU via libtorch, see `start_lab.sh` for the libtorch setup):
//! `cargo run --release --features metal,tch --example train_rubiks -- minutes=60`
//!
//! Options (`key=value`, defaults from [`RubiksCube::hyperparams`] and [`RubiksSettings`]):
//! - run: `minutes=60` (training time, evaluation excluded), `iterations=0` (`0` = no cap),
//!   `eval_every=1` (`0` = never), `snapshot_every=0`, `buffer_every=0` (`0` = never), `stop=0`,
//!   `save=rubiks_rounds`, `init=` (checkpoint to start a new run from)
//! - game: `rounds=26`; round `n` allows `budget_per_turn × n + budget_extra` moves, at most
//!   `budget_max` (`2`, `10`, `100`); `first_round=0`: self-play starts there (`0`: automatic,
//!   from the last evaluation)
//! - self-play: `games=512`, `sims=200`, `discount=0.9`, `alpha=0.5`, `eps=0.25`, `threads=0`,
//!   `in_flight=0` (`0` = auto), `fail_values=1` (`0`: the positions of failed rounds train the
//!   policy only, without their value label 0, see [`forget_failed_values`])
//! - training: `steps=500`, `batch=512`, `lr=0.001`, `wd=0.0001`, `buffer=500000`
//! - evaluation: `eval_games=32` (cubes per depth), `eval_sims=400`
//! - beam search ([`mcts::games::rubiks_beam`]), after self-play: `beam_secs=0` (time per
//!   iteration, `0` = off), `beam_width=512`, `beam_min=0` (shallowest scramble; `0`: automatic,
//!   the first depth the last evaluation solved less than 95% of), `beam_span=8` (depths
//!   `beam_min..beam_min + beam_span`, at most `rounds`), `beam_copies=1` (times each of its
//!   positions goes into the buffer), `beam_ranking=value` (`policy`, `top<k>` or `mix<weight>`,
//!   see [`BeamRanking`]), `beam_threads=0` (`0` = all cores), `beam_batch=8192`
//! - compute (command line only): `backend=tch|candle`, `device=gpu|cpu`, `infer_batch=512`,
//!   `infer_workers=1`
//!
//! At the end it prints a `summary:` line with the throughput averaged over the iterations after
//! the first (warm-up), for engine sweeps (`vertex/sweep.sh`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use rand::prelude::{SeedableRng, SmallRng};
use serde::{Deserialize, Serialize};

use mcts::alphazero::{AlphaZeroGame, SelfPlayPool};
use mcts::backend::{Backend, NetEvaluator, NnDevice};
use mcts::checkpoints;
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, beam_solve_many, solution_positions};
use mcts::games::rubiks_cube::{
    INPUT_SIZE, POLICY_SIZE, RoundGame, RoundStats, RubiksCube, RubiksSettings, forget_failed_values,
};
use mcts::hyperparams::AlphaZeroHyperparams;
use mcts::inference::InferenceService;
use mcts::training::{AlphaZeroTrainer, ReplayBuffer};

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
const FIXED: [&str; 6] = ["backend", "device", "infer_batch", "infer_workers", "save", "init"];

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
    stop: bool,
    /// Whether failed rounds' positions keep their value label 0 (see `fail_values`).
    fail_values: bool,
    beam: BeamSettings,
}

/// The beam search phase of an iteration (see the module docs).
#[derive(Clone, Copy, Debug, PartialEq)]
struct BeamSettings {
    secs: f64,
    width: usize,
    ranking: BeamRanking,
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
            secs: args.get("beam_secs", 0.0)?,
            width: args.get::<usize>("beam_width", 512)?.max(1),
            ranking: args.get("beam_ranking", BeamRanking::Value)?,
            min_depth: args.get("beam_min", 0)?,
            span: args.get::<usize>("beam_span", 8)?.max(1),
            copies: args.get("beam_copies", 1)?,
            threads: if threads == 0 { cores } else { threads },
            batch: args.get::<usize>("beam_batch", 8192)?.max(1),
        })
    }

    /// The scramble depths searched, from the last evaluation when `min_depth` is automatic.
    fn depths(&self, rounds: &RoundGame, last_eval: Option<&RoundStats>) -> std::ops::RangeInclusive<usize> {
        let max_rounds = rounds.max_rounds as usize;
        let first = if self.min_depth > 0 { self.min_depth } else { last_eval.map_or(1, RoundStats::frontier) };
        let first = first.clamp(1, max_rounds);
        first..=(first + self.span - 1).min(max_rounds)
    }

    fn describe(&self) -> String {
        if self.secs <= 0.0 {
            return "beam off".into();
        }
        let from = if self.min_depth == 0 { "auto".to_string() } else { self.min_depth.to_string() };
        format!(
            "beam {} s × width {} by {} from depth {from} over {} depths, {} cop{} · {} threads",
            self.secs,
            self.width,
            self.ranking,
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
    /// Training positions from the solutions (before `beam_copies`).
    positions: usize,
    evaluations: u64,
}

impl BeamRecord {
    fn line(&self) -> String {
        let (cubes, solved): (usize, usize) = (self.reached.iter().sum(), self.solved.iter().sum());
        let per_depth: Vec<String> = self
            .reached
            .iter()
            .zip(&self.solved)
            .map(|(&r, &s)| if r == 0 { "-".into() } else { format!("{:.0}", 100.0 * s as f64 / r as f64) })
            .collect();
        format!(
            "beam w{} {} depths {}–{}: {solved}/{cubes} solved (% per depth {}) · {} positions · {:.0} s · {:.0}k evals/s",
            self.width,
            self.ranking,
            self.first_depth,
            self.first_depth + self.reached.len().saturating_sub(1),
            per_depth.join(" "),
            self.positions,
            self.secs,
            self.evaluations as f64 / self.secs.max(1e-6) / 1000.0
        )
    }
}

/// The beam search phase: solves cubes at `beam.depths` until `beam.secs` are up and adds the
/// positions of the solutions to `buffer`.
fn beam_phase(
    s: &Settings,
    service: &InferenceService<NetEvaluator<INPUT_SIZE, POLICY_SIZE, 1>, INPUT_SIZE, POLICY_SIZE, 1>,
    last_eval: Option<&RoundStats>,
    seed: u64,
    buffer: &mut ReplayBuffer<INPUT_SIZE, POLICY_SIZE, 1>,
) -> BeamRecord {
    let t = Instant::now();
    let (beam, rounds) = (s.beam, s.game.rounds);
    let depths: Vec<usize> = beam.depths(&rounds, last_eval).collect();
    // Far more cubes than the time allows, depths taken in turn, so every prefix is balanced.
    let mut rng = SmallRng::seed_from_u64(seed);
    let tasks: Vec<(usize, BeamTask)> = (0..4096)
        .map(|i| depths[i % depths.len()])
        .map(|d| (d, BeamTask { stickers: rounds.round(d, &mut rng).state().stickers, budget: rounds.move_budget(d) as usize }))
        .collect();
    let only: Vec<BeamTask> = tasks.iter().map(|(_, task)| *task).collect();
    // Enough cubes per group for full network batches: each cube evaluates `width` times the moves
    // its ranking evaluates per step.
    let evaluated_moves = match beam.ranking {
        BeamRanking::Policy => 1,
        BeamRanking::Top(k) => k,
        BeamRanking::Value | BeamRanking::Mix(_) => 11,
    };
    let group = beam.batch.div_ceil(evaluated_moves * beam.width).max(1);
    let deadline = t + std::time::Duration::from_secs_f64(beam.secs);
    let (found, evaluations) = beam_solve_many(service.evaluator(), &only, BeamSearch { width: beam.width, ranking: beam.ranking, max_batch: beam.batch }, group, beam.threads, Some(deadline));
    let mut record = BeamRecord {
        width: beam.width,
        ranking: beam.ranking.to_string(),
        first_depth: depths[0],
        reached: vec![0; depths.len()],
        solved: vec![0; depths.len()],
        solve_moves: vec![0; depths.len()],
        evaluations,
        ..BeamRecord::default()
    };
    for (i, solution) in found {
        let (d, task) = tasks[i];
        let k = d - depths[0];
        record.reached[k] += 1;
        if let Some(moves) = solution {
            record.solved[k] += 1;
            record.solve_moves[k] += moves.len();
            let positions = solution_positions(task.stickers, &moves, s.game.discount);
            record.positions += positions.len();
            for _ in 0..beam.copies {
                buffer.extend(&positions);
            }
        }
    }
    record.secs = t.elapsed().as_secs_f64();
    record
}

impl Settings {
    fn parse(args: &Args) -> Result<Self, String> {
        let mut hp = RubiksCube::hyperparams();
        hp.games_per_iteration = args.get("games", hp.games_per_iteration)?;
        hp.simulations_per_move = args.get("sims", hp.simulations_per_move)?;
        hp.dirichlet_alpha = args.get("alpha", hp.dirichlet_alpha)?;
        hp.dirichlet_epsilon = args.get("eps", hp.dirichlet_epsilon)?;
        hp.self_play_threads = args.get("threads", hp.self_play_threads)?;
        hp.games_in_flight = args.get("in_flight", hp.games_in_flight)?;
        hp.train_steps = args.get("steps", hp.train_steps)?;
        hp.batch_size = args.get("batch", hp.batch_size)?;
        hp.learning_rate = args.get("lr", hp.learning_rate)?;
        hp.weight_decay = args.get("wd", hp.weight_decay)?;
        hp.buffer_capacity = args.get::<usize>("buffer", hp.buffer_capacity)?.max(1);
        hp.eval_games = args.get("eval_games", hp.eval_games)?;
        hp.eval_sims = args.get("eval_sims", hp.eval_sims)?;
        let defaults = RubiksSettings::default();
        let game = RubiksSettings {
            discount: args.get("discount", defaults.discount)?,
            rounds: RoundGame {
                first_round: args.get("first_round", defaults.rounds.first_round)?,
                max_rounds: args.get("rounds", defaults.rounds.max_rounds)?,
                moves_per_turn: args.get("budget_per_turn", defaults.rounds.moves_per_turn)?,
                extra_moves: args.get("budget_extra", defaults.rounds.extra_moves)?,
                max_moves: args.get("budget_max", defaults.rounds.max_moves)?,
            },
        }
        .sanitized();
        Ok(Self {
            hp,
            game,
            minutes: args.get("minutes", 60.0)?,
            iterations: args.get("iterations", 0)?,
            eval_every: args.get("eval_every", 1)?,
            snapshot_every: args.get("snapshot_every", 0)?,
            buffer_every: args.get("buffer_every", 0)?,
            stop: args.get::<u8>("stop", 0)? != 0,
            fail_values: args.get::<u8>("fail_values", 1)? != 0,
            beam: BeamSettings::parse(args)?,
        })
    }

    fn describe(&self) -> String {
        let (hp, r) = (&self.hp, &self.game.rounds);
        let first = if r.first_round == 0 { "auto".to_string() } else { r.first_round.to_string() };
        format!(
            "self-play {} games × {} sims from round {first} (γ {}) · {} steps × {} (lr {}) · eval every {} on {} cubes per depth × {} sims · {} min",
            hp.games_per_iteration,
            hp.simulations_per_move,
            self.game.discount,
            hp.train_steps,
            hp.batch_size,
            hp.learning_rate,
            self.eval_every,
            hp.eval_games,
            hp.eval_simulations(),
            self.minutes
        ) + &format!(
            "{} · {}",
            if self.fail_values { "" } else { " · failed rounds without value labels" },
            self.beam.describe()
        )
    }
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
    sims_per_sec: f64,
    /// Mean positions per network call in self-play.
    batch_mean: f32,
    learning_rate: f64,
    policy_kl: f32,
    value_loss: f32,
    buffer: usize,
    /// How the self-play round games went.
    self_play: RoundStats,
    /// The evaluation after this iteration, if there was one.
    #[serde(default)]
    eval: Option<RoundStats>,
    /// The beam search phase, if there was one (its time counts in `train_secs`).
    #[serde(default)]
    beam: Option<BeamRecord>,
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

fn main() {
    if let Err(e) = run() {
        eprintln!("❌ {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let cli = Args(std::env::args().skip(1).collect());
    let save = checkpoints::sanitize_name(&cli.get("save", "rubiks_rounds".to_string())?).ok_or("invalid save name")?;
    let files = RunFiles { save: save.trim_end_matches(checkpoints::EXTENSION).to_string() };
    let init: String = cli.get("init", String::new())?;
    let infer_batch: usize = cli.get("infer_batch", 512)?;
    let infer_workers: usize = cli.get("infer_workers", 1)?;
    let default_backend = if Backend::Tch.is_available() { "tch" } else { "candle" };
    let backend = Backend::parse(&cli.get("backend", default_backend.to_string())?)
        .filter(|b| b.is_available())
        .ok_or("backend not available (tch needs --features tch)")?;
    let device = if cli.get("device", "gpu".to_string())? == "cpu" { NnDevice::cpu(backend) } else { NnDevice::best(backend) };

    let mut s = Settings::parse(&cli)?;
    let mut control_text = String::new();
    let mut records = files.read_records()?;
    let resume = !records.is_empty() && files.weights().exists();
    if !resume {
        records.clear();
    }

    let net = RubiksCube::net_config();
    let err = |e: candle_core::Error| e.to_string();
    let mut trainer = AlphaZeroTrainer::<INPUT_SIZE, POLICY_SIZE, 1>::new(net, s.hp.learning_rate, s.hp.weight_decay, device).map_err(err)?;
    let start_from = if resume { files.weights() } else if init.is_empty() { PathBuf::new() } else { checkpoints::path(&init) };
    if !start_from.as_os_str().is_empty() {
        let file_net = checkpoints::net_config::<RubiksCube, INPUT_SIZE, POLICY_SIZE, 1>(&start_from)?;
        if file_net != net {
            return Err(format!("{} holds a different network: {file_net:?}", start_from.display()));
        }
        trainer.load_checkpoint(&start_from).map_err(err)?;
    }
    let service = trainer.build_inference_service(infer_batch, &device.replicas(infer_workers)).map_err(err)?;
    let mut buffer = ReplayBuffer::<INPUT_SIZE, POLICY_SIZE, 1>::new(s.hp.buffer_capacity);
    if resume {
        let last = records.last().expect("a resumed run has records");
        println!("📦 Resuming {} at iteration {} ({:.1} train-min)", files.save, last.iteration, last.train_secs / 60.0);
        let buffer_file = files.path(".buffer");
        if buffer_file.exists() {
            buffer.load(&buffer_file).map_err(|e| format!("{}: {e}", buffer_file.display()))?;
            println!("📦 Replay buffer: {} positions from {}", buffer.len(), buffer_file.display());
        }
    } else if !init.is_empty() {
        println!("📦 New run {} from {}", files.save, start_from.display());
    }
    let mut rng = SmallRng::seed_from_u64(7 + records.len() as u64);

    println!("{device} × {} inference worker(s) · batch {infer_batch} · {net:?}", device.replicas(infer_workers).len());
    let mut apply_control = |s: &mut Settings, text: String, trainer: &mut AlphaZeroTrainer<INPUT_SIZE, POLICY_SIZE, 1>, buffer: &mut ReplayBuffer<INPUT_SIZE, POLICY_SIZE, 1>| {
        if text == control_text {
            return;
        }
        control_text = text;
        match Args::parse_control(&control_text).and_then(|c| Ok((Settings::parse(&cli.overridden_by(&c))?, c))) {
            Ok((next, control)) => {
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
    apply_control(&mut s, files.read_control().unwrap_or_default(), &mut trainer, &mut buffer);
    println!("{}", s.describe());
    let evaluate = |s: &Settings, iter: usize| {
        let t = Instant::now();
        let stats = s.game.evaluate(&service, &s.hp, 900_000 + iter as u64);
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
    let mut pool = SelfPlayPool::default();
    let started_at = records.len();
    loop {
        // The control file, re-read before every iteration; a broken one changes nothing.
        let before = s;
        apply_control(&mut s, files.read_control().unwrap_or_default(), &mut trainer, &mut buffer);
        if s != before {
            println!("   {}", s.describe());
        }
        let (iter, train_secs) = records.last().map_or((0, 0.0), |r| (r.iteration, r.train_secs));
        if s.stop || train_secs >= s.minutes * 60.0 || (s.iterations > 0 && iter >= s.iterations) {
            break;
        }
        let iter = iter + 1;

        let t = Instant::now();
        service.reset_stats();
        let sp_settings = s.game.resolved(last_eval.as_ref());
        let mut sp = sp_settings.self_play(&service, &s.hp, 1000 + iter as u64 * 131, &mut pool);
        if !s.fail_values {
            forget_failed_values(&mut sp);
        }
        let self_play_secs = t.elapsed().as_secs_f64();
        let batch_mean = service.batch_size_stats().mean();
        buffer.add_games(&sp);
        let beam = (s.beam.secs > 0.0).then(|| beam_phase(&s, &service, last_eval.as_ref(), 500_000 + iter as u64 * 7919, &mut buffer));
        let beam_secs = beam.as_ref().map_or(0.0, |b| b.secs);
        let t_sgd = Instant::now();
        let m = trainer.train_epoch(&buffer, &service, s.hp.batch_size, s.hp.train_steps, &mut rng).map_err(err)?;
        let sgd_secs = t_sgd.elapsed().as_secs_f64();
        trainer.save_checkpoint(files.weights()).map_err(err)?;
        if s.snapshot_every > 0 && iter.is_multiple_of(s.snapshot_every) {
            trainer.save_checkpoint(files.snapshot(iter)).map_err(err)?;
        }

        let self_play = RoundStats::new(&sp_settings.rounds, &sp.episodes);
        let prev = records.last();
        let record = IterationRecord {
            iteration: iter,
            train_secs: train_secs + self_play_secs + beam_secs + sgd_secs,
            wall_secs: wall_before + wall_start.elapsed().as_secs_f64(),
            games: prev.map_or(0, |r| r.games) + sp.total_games,
            positions: prev.map_or(0, |r| r.positions) + sp.positions.len(),
            self_play_secs,
            sgd_secs,
            sims_per_sec: (sp.searched_moves * s.hp.simulations_per_move) as f64 / self_play_secs.max(1e-6),
            batch_mean,
            learning_rate: s.hp.learning_rate,
            policy_kl: m.policy_kl,
            value_loss: m.value_loss,
            buffer: buffer.len(),
            eval: None,
            beam,
            self_play,
        };
        println!(
            "iter {iter:>4} | {:>6.1} min | self-play from round {}: score {:.2}, best round {}, {} positions, {:.0}k sims/s, batch {:.0} | {:.0} s + SGD {:.0} s | KL {:.3} · value loss {:.4} | buffer {}",
            record.train_secs / 60.0,
            sp_settings.rounds.first(),
            record.self_play.score,
            record.self_play.best_round,
            sp.positions.len(),
            record.sims_per_sec / 1000.0,
            batch_mean,
            self_play_secs,
            sgd_secs,
            m.policy_kl,
            m.value_loss,
            record.buffer
        );
        if let Some(b) = &record.beam {
            println!("          {}", b.line());
        }
        records.push(record);
        if s.eval_every > 0 && iter.is_multiple_of(s.eval_every) {
            let stats = evaluate(&s, iter);
            records.last_mut().expect("just pushed").eval = Some(stats.clone());
            last_eval = Some(stats);
        }
        files.write_records(&records).map_err(|e| format!("writing the iteration records: {e}"))?;
        if s.buffer_every > 0 && iter.is_multiple_of(s.buffer_every) {
            save_buffer(&buffer, &files)?;
        }
    }
    let unsaved = records.last().is_some_and(|r| !r.iteration.is_multiple_of(s.buffer_every.max(1)));
    if s.buffer_every > 0 && records.len() > started_at && unsaved {
        save_buffer(&buffer, &files)?;
    }
    print_summary(&records[started_at..]);
    println!("💾 Weights: {}", files.weights().display());
    Ok(())
}

fn save_buffer(buffer: &ReplayBuffer<INPUT_SIZE, POLICY_SIZE, 1>, files: &RunFiles) -> Result<(), String> {
    let t = Instant::now();
    let path = files.path(".buffer");
    buffer.save(&path).map_err(|e| format!("{}: {e}", path.display()))?;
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
    println!(
        "summary: {} iterations · self-play {self_play:.1} s + SGD {sgd:.1} s per iteration · {:.0} games per train-minute · {:.0}k sims/s · batch {:.0}",
        measured.len(),
        games * 60.0 / (self_play + sgd).max(1e-6),
        mean(|r| r.sims_per_sec) / 1000.0,
        mean(|r| f64::from(r.batch_mean)),
    );
}
