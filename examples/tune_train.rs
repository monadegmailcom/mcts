//! Tunes the training of the cube network by TPE ([`mcts::tuning`]): which `train_rubiks`
//! settings improve a network the most in a fixed training time.
//!
//! Every trial starts from the same checkpoint `init` (with the replay buffer saved beside it),
//! trains it for `minutes` with its settings, and then solves the same random cubes by beam
//! search (`plan`). The objective is the number of cubes solved, summed over the plan's steps.
//! Since every trial trains for the same time, the trials compare at equal compute. Before the
//! first trial the untrained `init` network solves the same cubes, as the mark to beat.
//!
//! Options (`key=value`):
//! - `init=` (required): the checkpoint every trial starts from, a file in the checkpoint folder
//! - `minutes=30`: training time per trial; `trials=20`, `startup=6` (random trials before TPE),
//!   `tune_seed=1`
//! - `workers=1`: trials run at once, worker `i` on GPU `i` (`CUDA_VISIBLE_DEVICES`) and on its
//!   share of the cores (`threads`, `beam_threads`)
//! - `reference=`: the settings of the first trial, e.g. `q_weight:0,beam_secs:60` (the settings
//!   `init` was trained with), so the tuning knows how far plain continued training gets
//! - the cubes: `plan=beam:8:mix0.4,beam:16:mix0.4`, `cubes=300`, `scramble=100`, `seed=2`
//! - `out=tune_train`: the trials, one JSON line each, in the checkpoint folder, and their runs in
//!   the folder of that name; a run with the same `out` continues the trials of the same search
//! - every other `key=value` goes to `train_rubiks`: a range `low..high[:log][:int]` is tuned
//!   (see [`mcts::tuning::Param`]), anything else is fixed. Trials train without evaluations,
//!   snapshots or saved buffers unless the options say otherwise, and with the trainer's other
//!   defaults: beam search for `beam_ratio=0.5` of the self-play time unless `beam_secs` or
//!   `beam_ratio` is set (`beam_ratio=0`: self-play only).
//!
//! `train_rubiks` and `bench_rubiks` must sit beside this binary (as `mcts-build` installs them).
//!
//! Run: `tune_train init=rubiks_vertex_run7.safetensors workers=4 minutes=30 trials=40
//! reference=q_weight:0,beam_secs:60,beam_width:1024 q_weight=0..1 beam_secs=15..120:log
//! beam_width=128..2048:log:int games=256 steps=250 lr=0.0001 ...`

use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::Mutex;

use serde_json::json;

use mcts::checkpoints;
use mcts::tuning::{Param, Tuner};

/// The options of `tune_train` itself; all others go to `train_rubiks`.
const OWN: [&str; 12] = ["init", "minutes", "trials", "startup", "tune_seed", "workers", "reference", "plan", "cubes", "scramble", "seed", "out"];

/// `key=value` command-line options.
struct Args(Vec<(String, String)>);

impl Args {
    fn raw(&self, key: &str) -> Option<&str> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v.as_str())
    }

    fn get<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        match self.raw(key) {
            Some(v) => v.parse().map_err(|_| format!("invalid value for {key}: {v}")),
            None => Ok(default),
        }
    }
}

/// What the trials share.
struct Search {
    init: String,
    minutes: f64,
    workers: usize,
    threads: usize,
    params: Vec<Param>,
    fixed: Vec<String>,
    bench: Vec<String>,
    root: PathBuf,
}

/// How a trained network solved the cubes.
struct Outcome {
    solved: Vec<u64>,
    iterations: usize,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("❌ {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = Args(
        std::env::args()
            .skip(1)
            .map(|a| a.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())).ok_or(format!("{a} is not key=value")))
            .collect::<Result<_, _>>()?,
    );
    let init = checkpoints::sanitize_name(args.raw("init").ok_or("init=<checkpoint> is required")?).ok_or("invalid init name")?;
    if !checkpoints::path(&init).exists() {
        return Err(format!("{} does not exist", checkpoints::path(&init).display()));
    }
    let workers: usize = args.get::<usize>("workers", 1)?.max(1);
    let trials: usize = args.get("trials", 20)?;
    let out: String = args.get("out", "tune_train".to_string())?;
    let mut params = Vec::new();
    let mut fixed = Vec::new();
    for (key, value) in args.0.iter().filter(|(k, _)| !OWN.contains(&k.as_str())) {
        if value.contains("..") {
            params.push(Param::parse(key, value)?);
        } else {
            fixed.push(format!("{key}={value}"));
        }
    }
    let (plan, cubes, scramble, seed) =
        (args.get("plan", "beam:8:mix0.4,beam:16:mix0.4".to_string())?, args.get::<usize>("cubes", 300)?, args.get::<u8>("scramble", 100)?, args.get::<u64>("seed", 2)?);
    let search = Search {
        init: init.clone(),
        minutes: args.get("minutes", 30.0)?,
        workers,
        threads: (std::thread::available_parallelism().map_or(4, |n| n.get()) / workers).max(1),
        params: params.clone(),
        fixed,
        bench: vec![format!("plan={plan}"), format!("cubes={cubes}"), format!("scramble={scramble}"), format!("seed={seed}")],
        root: checkpoints::path(&out),
    };
    let mut tuner = Tuner::new(params.clone(), 1, args.get("startup", 6)?, args.get("tune_seed", 1)?)?;
    let space = format!(
        "{init} · {} min · {} · fixed {} · tuned {}",
        search.minutes,
        search.bench.join(" "),
        search.fixed.join(" "),
        params.iter().map(Param::to_string).collect::<Vec<_>>().join(" ")
    );
    let names: Vec<&str> = params.iter().map(|p| p.name.as_str()).collect();

    // Earlier trials of the same search; the mark of the untrained network.
    let results = checkpoints::path(&format!("{out}.jsonl"));
    let mut mark = None;
    for line in std::fs::read_to_string(&results).unwrap_or_default().lines() {
        let record: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("{}: {e}", results.display()))?;
        if record["space"] != space.as_str() {
            continue;
        }
        let values: Option<Vec<f64>> = names.iter().map(|n| record["tuned"][n].as_f64()).collect();
        match (values, record["objective"].as_f64()) {
            (Some(values), Some(objective)) => tuner.tell(values, vec![objective])?,
            (None, Some(objective)) => mark = Some(objective),
            _ => {}
        }
    }
    let file = Mutex::new(std::fs::OpenOptions::new().create(true).append(true).open(&results).map_err(|e| e.to_string())?);
    let write = |record: serde_json::Value| writeln!(file.lock().expect("results file"), "{record}").map_err(|e| e.to_string());
    println!("📦 {init} · {workers} worker(s) × {} threads · {} min per trial · tuning {}", search.threads, search.minutes, names.join(", "));
    if tuner.trials().is_empty() {
        let reference = parse_reference(args.raw("reference").unwrap_or(""), &params)?;
        if mark.is_none() {
            let outcome = search.bench_init()?;
            let objective = outcome.solved.iter().sum::<u64>() as f64;
            println!("untrained {init}: solved {:?} → {objective}", outcome.solved);
            write(json!({ "space": space, "network": init, "solved": outcome.solved, "objective": objective }))?;
            mark = Some(objective);
        }
        if let Some(values) = reference {
            let outcome = search.trial(0, 0, &values)?;
            report(&search, &write, &space, &mut tuner, 0, values, outcome, mark)?;
        }
    } else {
        println!("continuing after {} trials from {}", tuner.trials().len(), results.display());
    }

    let tuner = Mutex::new(tuner);
    let started = Mutex::new(tuner.lock().expect("tuner").trials().len());
    std::thread::scope(|scope| {
        for worker in 0..workers {
            let (search, tuner, started, write, space) = (&search, &tuner, &started, &write, &space);
            scope.spawn(move || {
                loop {
                    let (index, values) = {
                        let mut started = started.lock().expect("trial counter");
                        if *started >= trials {
                            return;
                        }
                        *started += 1;
                        (*started - 1, tuner.lock().expect("tuner").ask())
                    };
                    let done = search.trial(index, worker, &values).and_then(|outcome| {
                        report(search, write, space, &mut tuner.lock().expect("tuner"), index, values, outcome, mark)
                    });
                    if let Err(e) = done {
                        eprintln!("❌ trial {index} (worker {worker}): {e}");
                        return;
                    }
                }
            });
        }
    });

    let tuner = tuner.into_inner().expect("tuner");
    let mut ranked: Vec<_> = tuner.trials().iter().collect();
    ranked.sort_by(|a, b| b.objectives[0].total_cmp(&a.objectives[0]));
    println!("\nbest trials{}:", mark.map_or(String::new(), |m| format!(" (untrained: {m})")));
    for trial in ranked.iter().take(5) {
        println!("  {} → {}", describe(&search.params, &trial.values), trial.objectives[0]);
    }
    Ok(())
}

/// Logs a finished trial and tells the tuner.
#[allow(clippy::too_many_arguments)]
fn report(
    search: &Search,
    write: &impl Fn(serde_json::Value) -> Result<(), String>,
    space: &str,
    tuner: &mut Tuner,
    index: usize,
    values: Vec<f64>,
    outcome: Outcome,
    mark: Option<f64>,
) -> Result<(), String> {
    let objective = outcome.solved.iter().sum::<u64>() as f64;
    let tuned: serde_json::Map<String, serde_json::Value> = search.params.iter().zip(&values).map(|(p, v)| (p.name.clone(), json!(v))).collect();
    println!(
        "trial {index:>3}: {} → solved {:?} = {objective}{} · {} iterations",
        describe(&search.params, &values),
        outcome.solved,
        mark.map_or(String::new(), |m| format!(" ({:+})", objective - m)),
        outcome.iterations
    );
    write(json!({ "space": space, "trial": index, "tuned": tuned, "solved": outcome.solved, "objective": objective, "iterations": outcome.iterations }))?;
    tuner.tell(values, vec![objective])
}

/// The settings of the `reference` trial (`name:value,…`), in `params` order.
fn parse_reference(raw: &str, params: &[Param]) -> Result<Option<Vec<f64>>, String> {
    if raw.is_empty() {
        return Ok(None);
    }
    let pairs: Vec<(&str, f64)> = raw
        .split(',')
        .map(|pair| {
            let (name, value) = pair.split_once(':').ok_or(format!("reference: {pair} is not name:value"))?;
            Ok((name, value.parse().map_err(|_| format!("reference: invalid value in {pair}"))?))
        })
        .collect::<Result<_, String>>()?;
    params
        .iter()
        .map(|p| pairs.iter().find(|(n, _)| *n == p.name).map(|&(_, v)| v).ok_or(format!("reference has no value for {}", p.name)))
        .collect::<Result<_, _>>()
        .map(Some)
}

fn describe(params: &[Param], values: &[f64]) -> String {
    params.iter().zip(values).map(|(p, v)| format!("{}={}", p.name, format_value(p, *v))).collect::<Vec<_>>().join(" ")
}

fn format_value(param: &Param, value: f64) -> String {
    if param.integer { format!("{}", value.round() as i64) } else { format!("{value:.4}") }
}

impl Search {
    /// Trains a copy of `init` with `values` in its own folder, then solves the cubes.
    fn trial(&self, index: usize, worker: usize, values: &[f64]) -> Result<Outcome, String> {
        let dir = self.root.join(format!("trial_{index:03}"));
        let _ = std::fs::remove_dir_all(&dir); // a trial cut off by an earlier stop starts over
        self.place_init(&dir)?;
        let mut train = vec![format!("init={}", self.init), "save=trial".to_string(), format!("minutes={}", self.minutes)];
        train.extend(self.params.iter().zip(values).map(|(p, v)| format!("{}={}", p.name, format_value(p, *v))));
        train.extend(self.fixed.iter().cloned());
        train.extend(["eval_every=0", "snapshot_every=0", "buffer_every=0"].map(String::from));
        train.extend([format!("threads={}", self.threads), format!("beam_threads={}", self.threads)]);
        self.run("train_rubiks", &train, &dir, worker)?;
        let iterations = std::fs::read_to_string(dir.join("trial.iterations.jsonl")).map_or(0, |t| t.lines().count());
        Ok(Outcome { solved: self.bench("trial.safetensors", &dir, worker)?, iterations })
    }

    /// Solves the cubes with the untrained `init`.
    fn bench_init(&self) -> Result<Outcome, String> {
        let dir = self.root.join("untrained");
        let _ = std::fs::remove_dir_all(&dir);
        self.place_init(&dir)?;
        Ok(Outcome { solved: self.bench(&self.init, &dir, 0)?, iterations: 0 })
    }

    /// `init` and the buffer beside it in `dir`, as hard links (copies where links fail).
    fn place_init(&self, dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
        let weights = checkpoints::path(&self.init);
        for from in [weights.clone(), checkpoints::buffer_path(&weights)].into_iter().filter(|p| p.exists()) {
            let to = dir.join(from.file_name().expect("a file name"));
            std::fs::hard_link(&from, &to).or_else(|_| std::fs::copy(&from, &to).map(|_| ())).map_err(|e| format!("{}: {e}", to.display()))?;
        }
        Ok(())
    }

    /// Solves the cubes with network `model` in `dir`; the cubes solved per plan step.
    fn bench(&self, model: &str, dir: &Path, worker: usize) -> Result<Vec<u64>, String> {
        let mut args = vec![format!("model={model}"), "out=bench".to_string(), format!("threads={}", self.threads)];
        args.extend(self.bench.iter().cloned());
        self.run("bench_rubiks", &args, dir, worker)?;
        let path = dir.join("bench.jsonl");
        let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        text.lines()
            .map(|line| {
                let record: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("{}: {e}", path.display()))?;
                record["stats"]["solved"][0].as_u64().ok_or(format!("{}: no solved count", path.display()))
            })
            .collect()
    }

    /// Runs the sibling binary `name` with `args` on the checkpoint folder `dir`, its output in
    /// `dir/<name>.log`, on GPU `worker` when several workers share the machine.
    fn run(&self, name: &str, args: &[String], dir: &Path, worker: usize) -> Result<(), String> {
        let binary = std::env::current_exe().map_err(|e| e.to_string())?.with_file_name(name);
        let log_path = dir.join(format!("{name}.log"));
        let log = std::fs::File::create(&log_path).map_err(|e| format!("{}: {e}", log_path.display()))?;
        let mut command = Command::new(&binary);
        command.args(args).env("MCTS_CHECKPOINT_DIR", dir).stdout(log.try_clone().map_err(|e| e.to_string())?).stderr(log).stdin(Stdio::null());
        if self.workers > 1 {
            command.env("CUDA_VISIBLE_DEVICES", worker.to_string());
        }
        let status = command.status().map_err(|e| format!("{}: {e}", binary.display()))?;
        if !status.success() {
            return Err(format!("{name} failed ({status}), see {}", log_path.display()));
        }
        Ok(())
    }
}
