//! Benchmarks how well a trained cube network solves, with more search than training uses: the
//! MCTS of the evaluation at several simulation counts, and beam search over the network's value
//! ([`mcts::games::rubiks_beam`]) at several beam widths. Answers whether the search or the
//! network limits the solver; headless, e.g. as a Vertex AI job (see `docs/vertex-ai.md`).
//!
//! Every step solves `cubes` cubes at every scramble depth 1–`depths`, each within its round's
//! move budget (`2n + 10`), and scores them like the evaluation benchmark (`Σₙ p₁⋯pₙ`, see
//! [`RoundStats::benchmark`]). After every step the results so far are written to
//! `<out>.jsonl` in the checkpoint folder (`checkpoints/`, or `$MCTS_CHECKPOINT_DIR`), one JSON
//! record per step, so a cancelled job keeps the finished steps.
//!
//! Options (`key=value`):
//! - `model=` (required): the network, a file in the checkpoint folder
//! - `out=<model>_bench`: name of the results file
//! - `plan=mcts:100,mcts:400,mcts:1600,beam:1,beam:16,beam:256,beam:2048,mcts:6400`: the steps,
//!   in order; `mcts:<sims>` or `beam:<width>[:<ranking>]`, ranked by `value` (the default),
//!   `policy`, `top<k>` or `mix<weight>` (see [`mcts::games::rubiks_beam::BeamRanking`])
//! - `depths=16`, `cubes=128` (per depth), `seed=1`
//! - compute: `backend=tch|candle`, `device=gpu|cpu`, `infer_batch=512` (MCTS), `beam_batch=8192`
//!   (positions per network call), `beam_children=262144` (new positions per beam step over all threads:
//!   each thread searches groups of about `beam_children / (11 × width × threads)` cubes),
//!   `threads=<cores>` (beam search threads; they share the network)
//!
//! Run: `cargo run --release --features metal,tch --example bench_rubiks -- model=rubiks_vertex_run1.safetensors`

use std::path::Path;
use std::time::Instant;

use rand::prelude::{SeedableRng, SmallRng};
use serde::Serialize;

use mcts::alphazero::AlphaZeroGame;
use mcts::backend::{Backend, NnDevice};
use mcts::checkpoints;
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, beam_solve_many};
use mcts::games::rubiks_cube::{INPUT_SIZE, POLICY_SIZE, RoundGame, RoundStats, RubiksCube, RubiksSettings};
use mcts::training::AlphaZeroTrainer;

const DEFAULT_PLAN: &str = "mcts:100,mcts:400,mcts:1600,beam:1,beam:16,beam:256,beam:2048,mcts:6400";

/// `key=value` command-line options.
struct Args(Vec<String>);

impl Args {
    fn get<T: std::str::FromStr>(&self, key: &str, default: T) -> Result<T, String> {
        let prefix = format!("{key}=");
        match self.0.iter().find_map(|a| a.strip_prefix(&prefix)) {
            Some(v) => v.parse().map_err(|_| format!("invalid value for {key}: {v}")),
            None => Ok(default),
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Mcts(usize),
    Beam(usize, BeamRanking),
}

impl Step {
    fn parse(word: &str) -> Result<Self, String> {
        let bad = || format!("plan step '{word}' is not mcts:<sims> or beam:<width>[:<ranking>]");
        let mut parts = word.split(':');
        let (kind, n, ranking) = (parts.next(), parts.next().ok_or_else(bad)?, parts.next());
        let n: usize = n.parse().ok().filter(|&n| n > 0).ok_or_else(bad)?;
        match (kind, ranking, parts.next()) {
            (Some("mcts"), None, None) => Ok(Self::Mcts(n)),
            (Some("beam"), ranking, None) => Ok(Self::Beam(n, ranking.map_or(Ok(BeamRanking::Value), str::parse)?)),
            _ => Err(bad()),
        }
    }

    fn name(self) -> String {
        match self {
            Self::Mcts(sims) => format!("mcts:{sims}"),
            Self::Beam(width, BeamRanking::Value) => format!("beam:{width}"),
            Self::Beam(width, ranking) => format!("beam:{width}:{ranking}"),
        }
    }
}

/// One step's result, a line of `<out>.jsonl`.
#[derive(Serialize)]
struct StepRecord {
    step: String,
    model: String,
    secs: f64,
    /// Network evaluations (beam search only).
    evaluations: Option<u64>,
    stats: RoundStats,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("❌ {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = Args(std::env::args().skip(1).collect());
    let model: String = args.get("model", String::new())?;
    if model.is_empty() {
        return Err("model=<checkpoint> is required".into());
    }
    let out: String = args.get("out", format!("{}_bench", model.trim_end_matches(checkpoints::EXTENSION)))?;
    let out = checkpoints::sanitize_name(&out).ok_or("invalid out name")?.trim_end_matches(checkpoints::EXTENSION).to_string();
    let model = checkpoints::sanitize_name(&model).ok_or("invalid model name")?;
    let plan: Vec<Step> = args.get("plan", DEFAULT_PLAN.to_string())?.split(',').map(Step::parse).collect::<Result<_, _>>()?;
    let depths: u8 = args.get("depths", 16)?;
    let cubes: usize = args.get("cubes", 128)?;
    let seed: u64 = args.get("seed", 1)?;
    let infer_batch: usize = args.get("infer_batch", 512)?;
    let beam_batch: usize = args.get("beam_batch", 8192)?;
    let beam_children: usize = args.get("beam_children", 1 << 18)?;
    let threads: usize = args.get("threads", std::thread::available_parallelism().map_or(4, |n| n.get()))?;
    let default_backend = if Backend::Tch.is_available() { "tch" } else { "candle" };
    let backend = Backend::parse(&args.get("backend", default_backend.to_string())?)
        .filter(|b| b.is_available())
        .ok_or("backend not available (tch needs --features tch)")?;
    let device = if args.get("device", "gpu".to_string())? == "cpu" { NnDevice::cpu(backend) } else { NnDevice::best(backend) };

    let net = RubiksCube::net_config();
    let path = checkpoints::path(&model);
    let file_net = checkpoints::net_config::<RubiksCube, INPUT_SIZE, POLICY_SIZE, 1>(&path)?;
    if file_net != net {
        return Err(format!("{} holds a different network: {file_net:?}", path.display()));
    }
    let err = |e: candle_core::Error| e.to_string();
    let mut trainer = AlphaZeroTrainer::<INPUT_SIZE, POLICY_SIZE, 1>::new(net, 1e-3, 1e-4, device).map_err(err)?;
    trainer.load_checkpoint(&path).map_err(err)?;
    let service = trainer.build_inference_service(infer_batch, &device.replicas(1)).map_err(err)?;
    println!("{device} · {net:?}");
    println!(
        "📦 {} · {cubes} cubes at depths 1–{depths} · plan {}",
        path.display(),
        plan.iter().map(|s| s.name()).collect::<Vec<_>>().join(", ")
    );

    let settings = RubiksSettings { rounds: RoundGame { max_rounds: depths, ..RoundGame::default() }, ..RubiksSettings::default() }.sanitized();
    let rounds = settings.rounds;
    let depths = rounds.max_rounds as usize;

    // The beam searches all solve the same cubes.
    let mut rng = SmallRng::seed_from_u64(seed);
    let tasks: Vec<(usize, BeamTask)> = (1..=depths)
        .flat_map(|d| (0..cubes).map(move |_| d))
        .map(|d| (d, BeamTask { stickers: rounds.round(d, &mut rng).state().stickers, budget: rounds.move_budget(d) as usize }))
        .collect();

    let records_path = checkpoints::path(&format!("{out}.jsonl"));
    let mut records: Vec<StepRecord> = Vec::new();
    for (i, &step) in plan.iter().enumerate() {
        println!("=== {} ({}/{})", step.name(), i + 1, plan.len());
        let t = Instant::now();
        let (stats, evaluations) = match step {
            Step::Mcts(sims) => {
                let mut hp = RubiksCube::hyperparams();
                hp.eval_games = cubes;
                hp.eval_sims = sims;
                (settings.evaluate(&service, &hp, seed * 1_000_003 + i as u64), None)
            }
            Step::Beam(width, ranking) => {
                // About `beam_children` new cubes per step over all threads, so memory stays bounded.
                let group = (beam_children / (11 * width * threads)).max(1);
                let only: Vec<BeamTask> = tasks.iter().map(|(_, task)| *task).collect();
                let (found, evaluations) = beam_solve_many(service.evaluator(), &only, BeamSearch { width, ranking, max_batch: beam_batch }, group, threads, None);
                let solves: Vec<Option<usize>> = found.into_iter().map(|(_, s)| s.map(|m| m.len())).collect();
                let (mut reached, mut solved, mut solve_moves) = (vec![0; depths], vec![0; depths], vec![0; depths]);
                for ((d, _), moves) in tasks.iter().zip(&solves) {
                    reached[d - 1] += 1;
                    if let Some(m) = moves {
                        solved[d - 1] += 1;
                        solve_moves[d - 1] += m;
                    }
                }
                (RoundStats::from_counts(cubes, reached, solved, solve_moves), Some(evaluations))
            }
        };
        let secs = t.elapsed().as_secs_f64();
        println!(
            "   {}: score {:.2} ± {:.2} · best round {} · {:.0} s{}\n{}",
            step.name(),
            stats.score,
            stats.score_stderr,
            stats.best_round,
            secs,
            evaluations.map_or(String::new(), |e| format!(" · {:.1}M evaluations", e as f64 / 1e6)),
            stats.table()
        );
        records.push(StepRecord { step: step.name(), model: model.clone(), secs, evaluations, stats });
        write_records(&records_path, &records).map_err(|e| format!("{}: {e}", records_path.display()))?;
    }
    println!("Results: {}", records_path.display());
    Ok(())
}

/// Rewrites the records whole via a temporary file (storage like Cloud Storage FUSE cannot append).
fn write_records(path: &Path, records: &[StepRecord]) -> std::io::Result<()> {
    let mut text = String::new();
    for r in records {
        text.push_str(&serde_json::to_string(r).map_err(std::io::Error::other)?);
        text.push('\n');
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}
