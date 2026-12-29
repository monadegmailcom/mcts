//! Tunes the beam solver for a trained network by multi-objective TPE ([`mcts::tuning`]): which
//! width, ranking, prior mass and margin solve the most random cubes with the fewest network
//! evaluations. The result is a Pareto front, not one winner: the settings no other setting beats
//! in both cubes solved and evaluations per cube, from cheap to thorough.
//!
//! With `objective=moves` the first goal is short solutions instead of many: the mean solution
//! length, an unsolved cube counting as `budget` moves. For a network that solves every cube (the
//! 2x2x2's), the front then trades solution length for evaluations. On the 2x2x2 the output also
//! compares the solutions with optimal ones (see [`mcts::games::ncube::cube2_distances`]).
//!
//! Every trial solves the same cubes, each with at most `evals` evaluations (the beam's
//! `max_evaluations`, which bounds a trial's time). A trial that solves fewer than `min_solved`
//! cubes counts as using the whole budget: else the cheapest useless beam would be a front end,
//! and TPE would keep sampling around it. At the end each setting of the front solves new cubes
//! (the next seed), to show whether it was only good on these.
//!
//! Options (`key=value`):
//! - `cube=3` (`2` to `5`, see [`mcts::games::ncube`]), `slices` (the turns, as in `bench_rubiks`),
//!   `objective=solved|moves`
//! - `model=` (required): the network, a file in the checkpoint folder
//! - `evals=` (required): network evaluations per cube, e.g. `150000`
//! - beam settings, each a value (fixed) or a range (tuned, see [`mcts::tuning::Param`]):
//!   `width=64..2048:log:int`, `priors=0..1` (what the ranking weighs: `0` the network's moves to
//!   solved alone, `1` the path's `Σ ln p` alone, between them `(1 − priors) × -moves + priors ×
//!   Σ ln p`), `mass=0.5..1` (prior mass expanded per cube), `margin=0.5..20:log` (in log units;
//!   `inf` = off)
//! - `value=cube|parent`: whose value the ranking takes. The cube's own, so every new cube is
//!   evaluated ([`BeamRanking::Mix`]), or its parent's, so only the kept ones are
//!   ([`BeamRanking::Parent`]). `discount=0.9`: the network's values are `discount^(moves to solved)`
//! - `trials=40`, `startup=10` (random trials before TPE), `tune_seed=1`, `min_solved=10`,
//!   `sampling=joint|independent` (see [`mcts::tuning::Sampling`]), `validate=1` (`0`: no check
//!   on new cubes)
//! - cubes: `cubes=100`, `scramble=100`, `budget=100` (moves), `seed=2`
//! - `out=tune_beam`: the trials, one JSON line each, in the checkpoint folder; a run with the same
//!   `out` continues the trials that had the same model, cubes, budget, beam settings and sampling
//! - compute: `backend=tch|candle`, `device=gpu|cpu`, `beam_batch=8192`, `threads=<cores>`
//!
//! Run: `cargo run --release --features metal,tch --example tune_beam -- model=sweep_mcts_q.safetensors evals=150000`

use std::io::Write;

use rand::prelude::{SeedableRng, SmallRng};
use serde_json::json;

use mcts::backend::{Backend, NetEvaluator, NnDevice};
use mcts::checkpoints;
use mcts::games::ncube::{Cube2, Cube4, Cube5, FreeCube4, SliceCube3, StickerCube, cube2_distances};
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, beam_solve_many};
use mcts::games::rubiks_cube::RubiksCube;
use mcts::inference::InferenceService;
use mcts::training::AlphaZeroTrainer;
use mcts::tuning::{Param, Sampling, Trial, Tuner};

/// `key=value` command-line options.
struct Args(Vec<String>);

impl Args {
    fn raw(&self, key: &str) -> Option<&str> {
        let prefix = format!("{key}=");
        self.0.iter().find_map(|a| a.strip_prefix(&prefix))
    }

    fn get<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        match self.raw(key) {
            Some(v) => v.parse().map_err(|_| format!("invalid value for {key}: {v}")),
            None => Ok(default),
        }
    }
}

/// The beam settings a trial sets, by name.
const SETTINGS: [(&str, &str); 4] =
    [("width", "64..2048:log:int"), ("priors", "0..1"), ("mass", "0.5..1"), ("margin", "0.5..20:log")];

/// The ranking that weighs the moves to solved by `1 − priors` and the path's `Σ ln p` by `priors`,
/// for values `discount^(moves to solved)`, with the cube's own value or its parent's.
fn ranking(priors: f64, discount: f32, parent: bool) -> BeamRanking {
    let weight = (priors / (1.0 - priors)) as f32 * -discount.ln();
    match (priors, parent) {
        (p, _) if p >= 1.0 => BeamRanking::Policy,
        (_, true) => BeamRanking::Parent(weight),
        (p, false) if p <= 0.0 => BeamRanking::Value,
        (_, false) => BeamRanking::Mix(weight),
    }
}

/// A beam setting: fixed, or tuned in a range.
enum Setting {
    Fixed(f64),
    Tuned(Param),
}

/// How a set of beam settings solved the cubes.
struct Outcome {
    solved: usize,
    evals_per_cube: f64,
    mean_moves: f64,
    /// Mean moves over all cubes, an unsolved one counting as the move budget.
    moves_or_budget: f64,
    /// Of the solved cubes, how many in the fewest moves possible (when known).
    optimal: Option<usize>,
    secs: f64,
}

impl Outcome {
    /// What the tuner maximises: cubes solved (`objective=moves`: minus the mean moves, an unsolved
    /// cube counting as the budget), and minus the evaluations per cube, counted as the whole
    /// budget if fewer than `min_solved` cubes were solved.
    fn objectives(&self, by_moves: bool, evals: u64, min_solved: usize) -> Vec<f64> {
        let cost = if self.solved < min_solved { evals as f64 } else { self.evals_per_cube };
        vec![if by_moves { -self.moves_or_budget } else { self.solved as f64 }, -cost]
    }

    fn describe(&self, cubes: usize) -> String {
        let optimal = self.optimal.map_or(String::new(), |n| format!(" ({:.0}% optimal)", 100.0 * n as f64 / self.solved.max(1) as f64));
        format!(
            "solved {}/{cubes} · {:.1}k evals/cube, {:.0} a step · {:.2} moves{optimal}",
            self.solved,
            self.evals_per_cube / 1e3,
            self.evals_per_cube / self.moves_or_budget.max(1.0),
            self.mean_moves
        )
    }
}

fn main() {
    if let Err(e) = run() {
        eprintln!("❌ {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = Args(std::env::args().skip(1).collect());
    match args.get("cube", 3)? {
        2 => tune::<Cube2, 24, 144, 6>(args),
        3 if args.get("slices", 0)? != 0 => tune::<SliceCube3, 54, 324, 18>(args),
        3 => tune::<RubiksCube, 54, 324, 12>(args),
        4 if args.get("slices", 1)? == 0 => tune::<FreeCube4, 96, 576, 18>(args),
        4 => tune::<Cube4, 96, 576, 24>(args),
        5 => tune::<Cube5, 150, 900, 30>(args),
        n => Err(format!("cube={n}: sizes 2 to 5 are built in")),
    }
}

fn tune<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(args: Args) -> Result<(), String> {
    let by_moves = match args.get("objective", "solved".to_string())?.as_str() {
        "solved" => false,
        "moves" => true,
        other => return Err(format!("objective='{other}' is not solved or moves")),
    };
    let model = checkpoints::sanitize_name(&args.get("model", String::new())?).ok_or("model=<checkpoint> is required")?;
    let evals: u64 = args.get("evals", 0)?;
    if evals == 0 {
        return Err("evals=<network evaluations per cube> is required".into());
    }
    let settings: Vec<(&str, Setting)> = SETTINGS
        .iter()
        .map(|&(name, default)| {
            let raw = args.raw(name).unwrap_or(default);
            let setting = match raw.parse::<f64>() {
                Ok(v) => Setting::Fixed(v),
                Err(_) => Setting::Tuned(Param::parse(name, raw)?),
            };
            Ok((name, setting))
        })
        .collect::<Result<_, String>>()?;
    let params: Vec<Param> =
        settings.iter().filter_map(|(_, s)| if let Setting::Tuned(p) = s { Some(p.clone()) } else { None }).collect();
    let parent = match args.get("value", "cube".to_string())?.as_str() {
        "cube" => false,
        "parent" => true,
        other => return Err(format!("value='{other}' is not cube or parent")),
    };
    let discount: f32 = args.get("discount", 0.9)?;
    if !(discount > 0.0 && discount < 1.0) {
        return Err(format!("discount={discount} is not between 0 and 1"));
    }
    let trials: usize = args.get("trials", 40)?;
    let validate = args.get::<u8>("validate", 1)? != 0;
    let min_solved: usize = args.get("min_solved", 10)?;
    let sampling = match args.get("sampling", "joint".to_string())?.as_str() {
        "joint" => Sampling::Joint,
        "independent" => Sampling::Independent,
        other => return Err(format!("sampling='{other}' is not joint or independent")),
    };
    let (cubes, scramble, budget, seed): (usize, u8, usize, u64) =
        (args.get("cubes", 100)?, args.get("scramble", 100)?, args.get("budget", 100)?, args.get("seed", 2)?);
    let beam_batch: usize = args.get("beam_batch", 8192)?;
    let threads: usize = args.get("threads", std::thread::available_parallelism().map_or(4, |n| n.get()))?;
    let out = checkpoints::path(&format!("{}.jsonl", args.get("out", "tune_beam".to_string())?));

    let default_backend = if Backend::Tch.is_available() { "tch" } else { "candle" };
    let backend = Backend::parse(&args.get("backend", default_backend.to_string())?)
        .filter(|b| b.is_available())
        .ok_or("backend not available (tch needs --features tch)")?;
    let device = if args.get("device", "gpu".to_string())? == "cpu" { NnDevice::cpu(backend) } else { NnDevice::best(backend) };
    let err = |e: candle_core::Error| e.to_string();
    let path = checkpoints::path(&model);
    let net = checkpoints::net_config::<C, I, P, 1>(&path)?.for_cube(C::SIZE);
    let mut trainer = AlphaZeroTrainer::<I, P, 1>::new(net, 1e-3, 1e-4, device).map_err(err)?;
    trainer.load_checkpoint(&path).map_err(err)?;
    let service = trainer.build_inference_service(512, &device.replicas(1)).map_err(err)?;

    let tasks = |seed: u64| -> Vec<BeamTask<S>> {
        let mut rng = SmallRng::seed_from_u64(seed);
        (0..cubes).map(|_| BeamTask { stickers: C::scramble(scramble as usize, &mut rng), budget }).collect()
    };
    // The 2x2x2's optimal solution lengths, by sticker array.
    let optimal: Option<std::collections::HashMap<Vec<u8>, u8>> =
        (C::SIZE == 2).then(|| cube2_distances().into_iter().map(|(stickers, d)| (stickers.to_vec(), d)).collect());
    let (cubes_tuned, cubes_new) = (tasks(seed), tasks(seed + 1));
    // The beam of a trial's values (in `params` order).
    let search = |values: &[f64]| -> BeamSearch {
        let mut tuned = values.iter();
        let mut value = |s: &Setting| match s {
            Setting::Fixed(v) => *v,
            Setting::Tuned(_) => *tuned.next().expect("a value per tuned setting"),
        };
        let [width, priors, mass, margin] = [0, 1, 2, 3].map(|i| value(&settings[i].1));
        BeamSearch {
            mass: mass as f32,
            margin: margin as f32,
            max_evaluations: evals,
            ..BeamSearch::new(width as usize, ranking(priors, discount, parent), beam_batch)
        }
    };
    let attempt = |search: BeamSearch, tasks: &[BeamTask<S>]| solve::<C, S, I, P>(&service, search, tasks, threads, optimal.as_ref());

    println!(
        "{device} · 📦 {model} · {cubes} cubes of {scramble} quarter turns, {budget} moves, {evals} evaluations each · tuning {}",
        params.iter().map(Param::to_string).collect::<Vec<_>>().join(" ")
    );
    let mut tuner = Tuner::new(params.clone(), 2, args.get("startup", 10)?, args.get("tune_seed", 1)?)?.with_sampling(sampling);
    // What the trials of this run have in common: an earlier run's trials continue only if it matches.
    let space = format!(
        "{model} · {cubes} cubes of {scramble} quarter turns, seed {seed}, {budget} moves, {evals} evaluations · {} · \
         maximising {} and -evaluations (all of them below {min_solved} solved) · {sampling:?} · value of the {} · \
         discount {discount}",
        if by_moves { "-moves (unsolved: budget)" } else { "solved" },
        SETTINGS.iter().map(|&(name, default)| format!("{name}={}", args.raw(name).unwrap_or(default))).collect::<Vec<_>>().join(" "),
        if parent { "parent" } else { "cube" }
    );
    let names: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();
    for line in std::fs::read_to_string(&out).unwrap_or_default().lines() {
        let trial: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("{}: {e}", out.display()))?;
        let values: Option<Vec<f64>> = names.iter().map(|n| trial["tuned"][n].as_f64()).collect();
        let objectives: Option<Vec<f64>> = trial["objectives"].as_array().map(|o| o.iter().filter_map(|v| v.as_f64()).collect());
        if let (true, Some(values), Some(objectives)) = (trial["space"] == space.as_str(), values, objectives) {
            tuner.tell(values, objectives)?;
        }
    }
    if !tuner.trials().is_empty() {
        println!("continuing after {} trials from {}", tuner.trials().len(), out.display());
    }
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(&out).map_err(|e| e.to_string())?;
    while tuner.trials().len() < trials {
        let values = tuner.ask();
        let beam = search(&values);
        let outcome = attempt(beam, &cubes_tuned);
        let objectives = outcome.objectives(by_moves, evals, min_solved);
        let tuned: serde_json::Map<String, serde_json::Value> = names.iter().zip(&values).map(|(n, v)| (n.to_string(), json!(v))).collect();
        println!("trial {:>3}: {} → {} · {:.0} s", tuner.trials().len() + 1, describe(&beam), outcome.describe(cubes), outcome.secs);
        let line = json!({
            "space": space, "tuned": tuned, "beam": describe(&beam), "solved": outcome.solved,
            "evals_per_cube": outcome.evals_per_cube, "mean_moves": outcome.mean_moves, "secs": outcome.secs, "objectives": objectives,
        });
        writeln!(file, "{line}").map_err(|e| e.to_string())?;
        tuner.tell(values, objectives)?;
    }

    let front: Vec<&Trial> = tuner.front().into_iter().filter(|t| -t.objectives[1] < evals as f64).collect();
    let best = if by_moves { "shortest" } else { "most solved" };
    println!(
        "\nPareto front: {} settings, {best} first{}",
        front.len(),
        if validate { format!(", and on {cubes} new cubes (seed {})", seed + 1) } else { String::new() }
    );
    for trial in front {
        let beam = search(&trial.values);
        let tuned = attempt(beam, &cubes_tuned);
        let check = if validate { format!(" · new cubes: {}", attempt(beam, &cubes_new).describe(cubes)) } else { String::new() };
        println!("  {}: {}{check}", describe(&beam), tuned.describe(cubes));
    }
    Ok(())
}

/// The beam as a step of a `bench_rubiks` plan, e.g. `beam:117:mix0.012:mass0.58:margin17.3`.
fn describe(beam: &BeamSearch) -> String {
    let ranking = match beam.ranking {
        BeamRanking::Mix(w) => format!("mix{w:.4}"),
        BeamRanking::Parent(w) => format!("parent{w:.4}"),
        ranking => ranking.to_string(),
    };
    let mass = if beam.mass < 1.0 { format!(":mass{:.3}", beam.mass) } else { String::new() };
    let margin = if beam.margin.is_finite() { format!(":margin{:.2}", beam.margin) } else { String::new() };
    format!("beam:{}:{ranking}{mass}{margin}", beam.width)
}

/// Solves `tasks` with `search` on `threads` threads; `optimal` holds the optimal solution length
/// of every cube, when known.
fn solve<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    service: &InferenceService<NetEvaluator<I, P, 1>, I, P, 1>,
    search: BeamSearch,
    tasks: &[BeamTask<S>],
    threads: usize,
    optimal: Option<&std::collections::HashMap<Vec<u8>, u8>>,
) -> Outcome {
    let t = std::time::Instant::now();
    // About 2^18 new cubes per step over all threads, so memory stays bounded.
    let group = ((1 << 18) / ((P - 1) * search.width * threads)).max(1);
    let (found, evaluations) = beam_solve_many::<C, _, S, I, P>(service.evaluator(), tasks, search, group, threads, None);
    let solved: Vec<(usize, usize)> = found.iter().filter_map(|(i, s)| s.as_ref().map(|s| (*i, s.len()))).collect();
    let moves: usize = solved.iter().map(|&(_, n)| n).sum();
    let unsolved = tasks.len() - solved.len();
    Outcome {
        solved: solved.len(),
        evals_per_cube: evaluations as f64 / tasks.len().max(1) as f64,
        mean_moves: moves as f64 / solved.len().max(1) as f64,
        moves_or_budget: (moves + unsolved * tasks.first().map_or(0, |t| t.budget)) as f64 / tasks.len().max(1) as f64,
        optimal: optimal.map(|d| solved.iter().filter(|&&(i, n)| usize::from(d[tasks[i].stickers.as_slice()]) == n).count()),
        secs: t.elapsed().as_secs_f64(),
    }
}
