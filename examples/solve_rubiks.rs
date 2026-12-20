//! Solves randomly scrambled cubes with a trained network and prints how many moves the solutions
//! take: a histogram per solver. Unlike `bench_rubiks`, the cubes are not graded by scramble
//! depth: every cube gets `scramble` random quarter turns (100 by default, enough for a uniformly
//! random cube) and `budget` moves to be solved.
//!
//! Options (`key=value`):
//! - `model=` (required): the network, a file in the checkpoint folder
//! - `plan=beam:2048,mcts:1600`: the solvers, in order; `beam:<width>[:<ranking>]` (`value`, the
//!   default, `policy`, `top<k>` or `mix<weight>`, see `BeamRanking`) or `mcts:<sims per move>`
//! - `cubes=100`, `scramble=100`, `budget=100`, `seed=1`
//! - compute: `backend=tch|candle`, `device=gpu|cpu`, `infer_batch=512`, `beam_batch=8192`,
//!   `threads=<cores>`
//!
//! Run: `cargo run --release --features metal,tch --example solve_rubiks -- model=rubiks_vertex_run4.safetensors`

use rand::prelude::{SeedableRng, SmallRng};

use mcts::alphazero::{AlphaZeroGame, SelfPlayConfig, run_self_play_with_initializer};
use mcts::backend::{Backend, NnDevice};
use mcts::checkpoints;
use mcts::game::PlayerIndex;
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, Solution, beam_solve_many};
use mcts::games::rubiks_cube::{INPUT_SIZE, MOVE_NAMES, NUM_STICKERS, POLICY_SIZE, RubiksCube, RubiksGame, RubiksSettings, RubiksState};
use mcts::training::AlphaZeroTrainer;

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

fn main() {
    if let Err(e) = run() {
        eprintln!("❌ {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = Args(std::env::args().skip(1).collect());
    let model = checkpoints::sanitize_name(&args.get("model", String::new())?).ok_or("model=<checkpoint> is required")?;
    let plan: String = args.get("plan", "beam:2048,mcts:1600".to_string())?;
    let cubes: usize = args.get("cubes", 100)?;
    let scramble: u8 = args.get("scramble", 100)?;
    let budget: u8 = args.get("budget", 100)?;
    let seed: u64 = args.get("seed", 1)?;
    let infer_batch: usize = args.get("infer_batch", 512)?;
    let beam_batch: usize = args.get("beam_batch", 8192)?;
    let threads: usize = args.get("threads", std::thread::available_parallelism().map_or(4, |n| n.get()))?;
    let default_backend = if Backend::Tch.is_available() { "tch" } else { "candle" };
    let backend = Backend::parse(&args.get("backend", default_backend.to_string())?)
        .filter(|b| b.is_available())
        .ok_or("backend not available (tch needs --features tch)")?;
    let device = if args.get("device", "gpu".to_string())? == "cpu" { NnDevice::cpu(backend) } else { NnDevice::best(backend) };

    let net = RubiksCube::net_config();
    let path = checkpoints::path(&model);
    let err = |e: candle_core::Error| e.to_string();
    let mut trainer = AlphaZeroTrainer::<INPUT_SIZE, POLICY_SIZE, 1>::new(net, 1e-3, 1e-4, device).map_err(err)?;
    trainer.load_checkpoint(&path).map_err(err)?;
    let service = trainer.build_inference_service(infer_batch, &device.replicas(1)).map_err(err)?;
    println!("{device} · 📦 {} · {cubes} cubes, {scramble} random quarter turns each, {budget} moves to solve", path.display());

    // Every solver gets the same cubes.
    let mut rng = SmallRng::seed_from_u64(seed);
    let starts: Vec<RubiksState> = (0..cubes).map(|_| RubiksState::scrambled(scramble, budget, &mut rng)).collect();

    for step in plan.split(',') {
        let t = std::time::Instant::now();
        // Solution per cube (`None` if unsolved within the budget; MCTS records only its length) and
        // network evaluations (beam search only).
        let (solutions, evaluations): (Vec<Option<Moves>>, Option<u64>) = match step.split_once(':') {
            Some(("beam", rest)) => {
                let (width, ranking) = rest.split_once(':').unwrap_or((rest, "value"));
                let width: usize = width.parse().map_err(|_| format!("bad step {step}"))?;
                let ranking: BeamRanking = ranking.parse()?;
                let tasks: Vec<BeamTask<NUM_STICKERS>> = starts.iter().map(|s| BeamTask { stickers: s.stickers, budget: budget as usize }).collect();
                let group = ((1 << 18) / (11 * width * threads)).max(1);
                let (found, evaluations) = beam_solve_many::<RubiksCube, _, _, _, _>(service.evaluator(), &tasks, BeamSearch::new(width, ranking, beam_batch), group, threads, None);
                let mut solutions = vec![None; cubes];
                for (i, solution) in found {
                    solutions[i] = solution.map(Moves::Played);
                }
                (solutions, Some(evaluations))
            }
            Some(("mcts", sims)) => {
                let sims: usize = sims.parse().map_err(|_| format!("bad step {step}"))?;
                let hp = RubiksCube::hyperparams();
                let config = SelfPlayConfig::new(cubes, sims, seed)
                    .with_workers(hp.eval_thread_count())
                    .with_opening_moves(0)
                    .with_puct(hp.c_base, hp.c_init)
                    .with_fpu(hp.fpu)
                    .with_dirichlet(0.3, 0.0)
                    .with_discount(RubiksSettings::default().discount);
                let games = run_self_play_with_initializer(&service, &config, |i, _| RubiksGame::new(PlayerIndex::P0, starts[i]));
                (games.episodes.iter().map(|g| g.first().filter(|e| e.payoffs[0] > 0.0).map(|e| Moves::Counted(e.moves))).collect(), None)
            }
            _ => return Err(format!("plan step '{step}' is not beam:<width>[:<ranking>] or mcts:<sims>")),
        };
        report(step, &solutions, evaluations, t.elapsed().as_secs_f64());
    }
    Ok(())
}

/// A solution: its moves (beam search) or only their number (MCTS).
#[derive(Clone)]
enum Moves {
    Played(Solution),
    Counted(usize),
}

impl Moves {
    fn len(&self) -> usize {
        match self {
            Self::Played(moves) => moves.len(),
            Self::Counted(n) => *n,
        }
    }
}

/// Prints the solved share, the network evaluations, the mean and median length, a histogram in
/// bins of 2 moves, and as one JSON line the lengths and, where known, the solutions in notation.
fn report(step: &str, solutions: &[Option<Moves>], evaluations: Option<u64>, secs: f64) {
    let lengths: Vec<Option<usize>> = solutions.iter().map(|s| s.as_ref().map(Moves::len)).collect();
    let notation: Vec<Option<String>> = solutions
        .iter()
        .map(|s| match s {
            Some(Moves::Played(moves)) => Some(moves.iter().map(|&m| MOVE_NAMES[m as usize]).collect::<Vec<_>>().join(" ")),
            _ => None,
        })
        .collect();
    let mut solved: Vec<usize> = lengths.iter().flatten().copied().collect();
    solved.sort_unstable();
    let evaluated = evaluations.map_or(String::new(), |e| format!(" · {:.0}M evaluations", e as f64 / 1e6));
    println!("\n=== {step}: solved {}/{} in {secs:.0} s{evaluated}", solved.len(), lengths.len());
    if let (Some(&min), Some(&max)) = (solved.first(), solved.last()) {
        let mean = solved.iter().sum::<usize>() as f64 / solved.len() as f64;
        println!("moves: min {min} · median {} · mean {mean:.1} · max {max}", solved[solved.len() / 2]);
        for lo in (min - min % 2..=max).step_by(2) {
            let n = solved.iter().filter(|&&m| m >= lo && m < lo + 2).count();
            println!("{:>3}–{:<3} {:>3} {}", lo, lo + 1, n, "█".repeat(n));
        }
    }
    println!("json {}", serde_json::json!({ "step": step, "secs": secs, "evaluations": evaluations, "lengths": lengths, "solutions": notation }));
}
