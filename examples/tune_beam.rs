//! Tunes the beam solver for a trained network by multi-objective TPE ([`mcts::tuning`]): which
//! width, mix weight, prior mass and margin solve the most random cubes with the fewest network
//! evaluations. The result is a Pareto front, not one winner: the settings no other setting beats
//! in both cubes solved and evaluations per cube, from cheap to thorough.
//!
//! Every trial solves the same cubes, each with at most `evals` evaluations (the beam's
//! `max_evaluations`, which bounds a trial's time). A trial that solves fewer than `min_solved`
//! cubes counts as using the whole budget: else the cheapest useless beam would be a front end,
//! and TPE would keep sampling around it. At the end each setting of the front solves new cubes
//! (the next seed), to show whether it was only good on these.
//!
//! Options (`key=value`):
//! - `model=` (required): the network, a file in the checkpoint folder
//! - `evals=` (required): network evaluations per cube, e.g. `150000`
//! - beam settings, each a value (fixed) or a range (tuned, see [`mcts::tuning::Param`]):
//!   `width=64..2048:log:int`, `mix=0..1` (`ln value + mix × Σ ln p`), `mass=0.5..1` (prior mass
//!   expanded per cube), `margin=0.5..20:log` (in log units; `inf` = off)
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

use mcts::alphazero::AlphaZeroGame;
use mcts::backend::{Backend, NetEvaluator, NnDevice};
use mcts::checkpoints;
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, beam_solve_many};
use mcts::games::rubiks_cube::{INPUT_SIZE, POLICY_SIZE, RubiksCube, RubiksState};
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
const SETTINGS: [(&str, &str); 4] = [("width", "64..2048:log:int"), ("mix", "0..1"), ("mass", "0.5..1"), ("margin", "0.5..20:log")];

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
    secs: f64,
}

impl Outcome {
    /// What the tuner maximises: cubes solved, and minus the evaluations per cube, counted as the
    /// whole budget if fewer than `min_solved` cubes were solved.
    fn objectives(&self, evals: u64, min_solved: usize) -> Vec<f64> {
        let cost = if self.solved < min_solved { evals as f64 } else { self.evals_per_cube };
        vec![self.solved as f64, -cost]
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
    let mut trainer = AlphaZeroTrainer::<INPUT_SIZE, POLICY_SIZE, 1>::new(RubiksCube::net_config(), 1e-3, 1e-4, device).map_err(err)?;
    trainer.load_checkpoint(checkpoints::path(&model)).map_err(err)?;
    let service = trainer.build_inference_service(512, &device.replicas(1)).map_err(err)?;

    let tasks = |seed: u64| -> Vec<BeamTask> {
        let mut rng = SmallRng::seed_from_u64(seed);
        (0..cubes).map(|_| BeamTask { stickers: RubiksState::scrambled(scramble, budget as u8, &mut rng).stickers, budget }).collect()
    };
    let (cubes_tuned, cubes_new) = (tasks(seed), tasks(seed + 1));
    // The beam of a trial's values (in `params` order).
    let search = |values: &[f64]| -> BeamSearch {
        let mut tuned = values.iter();
        let mut value = |s: &Setting| match s {
            Setting::Fixed(v) => *v,
            Setting::Tuned(_) => *tuned.next().expect("a value per tuned setting"),
        };
        let [width, mix, mass, margin] = [0, 1, 2, 3].map(|i| value(&settings[i].1));
        BeamSearch {
            mass: mass as f32,
            margin: margin as f32,
            max_evaluations: evals,
            ..BeamSearch::new(width as usize, BeamRanking::Mix(mix as f32), beam_batch)
        }
    };
    let attempt = |search: BeamSearch, tasks: &[BeamTask]| solve(&service, search, tasks, threads);

    println!(
        "{device} · 📦 {model} · {cubes} cubes of {scramble} quarter turns, {budget} moves, {evals} evaluations each · tuning {}",
        params.iter().map(Param::to_string).collect::<Vec<_>>().join(" ")
    );
    let mut tuner = Tuner::new(params.clone(), 2, args.get("startup", 10)?, args.get("tune_seed", 1)?)?.with_sampling(sampling);
    // What the trials of this run have in common: an earlier run's trials continue only if it matches.
    let space = format!(
        "{model} · {cubes} cubes of {scramble} quarter turns, seed {seed}, {budget} moves, {evals} evaluations · {} · \
         maximising solved and -evaluations (all of them below {min_solved} solved) · {sampling:?}",
        SETTINGS.iter().map(|&(name, default)| format!("{name}={}", args.raw(name).unwrap_or(default))).collect::<Vec<_>>().join(" ")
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
        let objectives = outcome.objectives(evals, min_solved);
        let tuned: serde_json::Map<String, serde_json::Value> = names.iter().zip(&values).map(|(n, v)| (n.to_string(), json!(v))).collect();
        println!(
            "trial {:>3}: {} → solved {}/{cubes} · {:.0}k evals/cube · {:.1} moves · {:.0} s",
            tuner.trials().len() + 1,
            describe(&beam),
            outcome.solved,
            outcome.evals_per_cube / 1e3,
            outcome.mean_moves,
            outcome.secs
        );
        let line = json!({
            "space": space, "tuned": tuned, "beam": describe(&beam), "solved": outcome.solved,
            "evals_per_cube": outcome.evals_per_cube, "mean_moves": outcome.mean_moves, "secs": outcome.secs, "objectives": objectives,
        });
        writeln!(file, "{line}").map_err(|e| e.to_string())?;
        tuner.tell(values, objectives)?;
    }

    let front: Vec<&Trial> = tuner.front().into_iter().filter(|t| t.objectives[0] >= min_solved as f64).collect();
    println!("\nPareto front: {} settings, most solved first{}", front.len(), if validate { format!(", and on {cubes} new cubes (seed {})", seed + 1) } else { String::new() });
    for trial in front {
        let beam = search(&trial.values);
        let check = if validate {
            let new = attempt(beam, &cubes_new);
            format!(" · new cubes: solved {}/{cubes} · {:.1}k evals/cube · {:.1} moves", new.solved, new.evals_per_cube / 1e3, new.mean_moves)
        } else {
            String::new()
        };
        println!("  {}: solved {}/{cubes} · {:.1}k evals/cube{check}", describe(&beam), trial.objectives[0], -trial.objectives[1] / 1e3);
    }
    Ok(())
}

fn describe(beam: &BeamSearch) -> String {
    let margin = if beam.margin.is_finite() { format!("{:.2}", beam.margin) } else { "off".into() };
    let mix = match beam.ranking {
        BeamRanking::Mix(w) => format!("mix {w:.2}"),
        ranking => ranking.to_string(),
    };
    format!("width {} · {mix} · mass {:.2} · margin {margin}", beam.width, beam.mass)
}

/// Solves `tasks` with `search` on `threads` threads.
fn solve(
    service: &InferenceService<NetEvaluator<INPUT_SIZE, POLICY_SIZE, 1>, INPUT_SIZE, POLICY_SIZE, 1>,
    search: BeamSearch,
    tasks: &[BeamTask],
    threads: usize,
) -> Outcome {
    let t = std::time::Instant::now();
    // About 2^18 new cubes per step over all threads, so memory stays bounded.
    let group = ((1 << 18) / (11 * search.width * threads)).max(1);
    let (found, evaluations) = beam_solve_many(service.evaluator(), tasks, search, group, threads, None);
    let moves: Vec<usize> = found.iter().filter_map(|(_, s)| s.as_ref().map(Vec::len)).collect();
    Outcome {
        solved: moves.len(),
        evals_per_cube: evaluations as f64 / tasks.len().max(1) as f64,
        mean_moves: moves.iter().sum::<usize>() as f64 / moves.len().max(1) as f64,
        secs: t.elapsed().as_secs_f64(),
    }
}
