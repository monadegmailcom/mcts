//! Writes the reference data the iOS cube solver's tests check against (`ios/`): the cube's move
//! permutations, the network's outputs for random cubes, and beam solves of those cubes.
//!
//! ```text
//! cargo run --release --features metal,tch --example cube_fixtures -- \
//!     [model=rubiks_best_t2.safetensors] [out=ios/generated/fixtures.json] [cubes=100] [scramble=100] [seed=2] \
//!     [width=117] [ranking=mix0.01] [mass=0.58] [margin=17.29]
//! ```
//!
//! The cubes are the ones `bench_rubiks scramble=100 seed=2` and the lab's presets were measured on.
//! The default search is the lab's "thorough" preset.

use std::time::Instant;

use rand::prelude::{SeedableRng, SmallRng};
use serde::Serialize;

use mcts::alphazero::AlphaZeroGame;
use mcts::backend::{Backend, NnDevice};
use mcts::checkpoints;
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, beam_solve};
use mcts::games::rubiks_cube::{
    INPUT_SIZE, NO_MOVE, NUM_MOVES, NUM_STICKERS, POLICY_SIZE, RoundGame, RubiksCube, RubiksSettings, RubiksState,
    apply_move_stickers, encode_one_hot,
};
use mcts::inference::BatchEvaluator;
use mcts::training::AlphaZeroTrainer;

#[derive(Serialize)]
struct Fixtures {
    model: String,
    /// Per move (`U U' D D' L L' R R' F F' B B'`): `next[i] = current[perm[i]]`.
    perms: Vec<Vec<u8>>,
    /// The network's output for the first cubes: policy logits and value.
    net: Vec<NetCase>,
    search: SearchSettings,
    /// Per cube: its stickers and how the beam solved it.
    solves: Vec<Solve>,
}

#[derive(Serialize)]
struct NetCase {
    stickers: Vec<u8>,
    logits: Vec<f32>,
    value: f32,
}

#[derive(Serialize)]
struct SearchSettings {
    width: usize,
    ranking: String,
    mass: f32,
    margin: f32,
    budget: usize,
}

#[derive(Serialize)]
struct Solve {
    stickers: Vec<u8>,
    solution: Option<Vec<u8>>,
    evaluations: u64,
}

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

fn main() -> Result<(), String> {
    let args = Args(std::env::args().skip(1).collect());
    let model: String = args.get("model", "rubiks_best_t2.safetensors".to_string())?;
    let out: String = args.get("out", "ios/generated/fixtures.json".to_string())?;
    let cubes: usize = args.get("cubes", 100)?;
    let scramble: usize = args.get("scramble", 100)?;
    let seed: u64 = args.get("seed", 2)?;
    let width: usize = args.get("width", 117)?;
    let ranking: BeamRanking = args.get::<String>("ranking", "mix0.01".into())?.parse()?;
    let mass: f32 = args.get("mass", 0.58)?;
    let margin: f32 = args.get("margin", 17.29)?;

    let backend = if Backend::Tch.is_available() { Backend::Tch } else { Backend::Candle };
    let device = NnDevice::best(backend);
    let net = RubiksCube::net_config();
    let path = checkpoints::path(&model);
    let err = |e: candle_core::Error| e.to_string();
    let mut trainer = AlphaZeroTrainer::<INPUT_SIZE, POLICY_SIZE, 1>::new(net, 1e-3, 1e-4, device).map_err(err)?;
    trainer.load_checkpoint(&path).map_err(err)?;
    let service = trainer.build_inference_service(512, &device.replicas(1)).map_err(err)?;
    let evaluator = service.evaluator();
    println!("{device} · {}", path.display());

    let identity: [u8; NUM_STICKERS] = std::array::from_fn(|i| i as u8);
    let perms = (0..NUM_MOVES).map(|mv| apply_move_stickers(&identity, mv).to_vec()).collect();

    let rounds =
        RubiksSettings { rounds: RoundGame { max_rounds: 1, ..RoundGame::default() }, ..RubiksSettings::default() }
            .sanitized()
            .rounds;
    let mut rng = SmallRng::seed_from_u64(seed);
    let tasks: Vec<BeamTask> = (0..cubes)
        .map(|_| rounds.round(scramble, &mut rng))
        .map(|g| BeamTask { stickers: g.state().stickers, budget: g.state().remaining_steps as usize })
        .collect();

    let probes = &tasks[..tasks.len().min(32)];
    let inputs: Vec<[f32; INPUT_SIZE]> = probes
        .iter()
        .map(|t| {
            let mut input = [0.0; INPUT_SIZE];
            encode_one_hot(&RubiksState { stickers: t.stickers, remaining_steps: 1, last_move: NO_MOVE }, &mut input);
            input
        })
        .collect();
    let mut logits = vec![[0.0; POLICY_SIZE]; probes.len()];
    let mut values = vec![[0.0; 1]; probes.len()];
    evaluator.evaluate_batch(0, &inputs, &mut logits, &mut values);
    let net = probes
        .iter()
        .zip(logits.iter().zip(&values))
        .map(|(t, (l, v))| NetCase { stickers: t.stickers.to_vec(), logits: l.to_vec(), value: v[0] })
        .collect();

    let search = BeamSearch { mass, margin, ..BeamSearch::new(width, ranking, 8192) };
    let t = Instant::now();
    let solves: Vec<Solve> = tasks
        .iter()
        .map(|task| {
            let (solutions, evaluations) = beam_solve(evaluator, 0, std::slice::from_ref(task), search);
            let solution = solutions.into_iter().next().flatten();
            Solve { stickers: task.stickers.to_vec(), solution, evaluations }
        })
        .collect();
    let solved: Vec<usize> = solves.iter().filter_map(|s| s.solution.as_ref().map(Vec::len)).collect();
    let evaluations: u64 = solves.iter().map(|s| s.evaluations).sum();
    println!(
        "solved {}/{} · {:.1}k evaluations per cube · {:.1} moves · {:.1} s",
        solved.len(),
        solves.len(),
        evaluations as f64 / solves.len() as f64 / 1000.0,
        solved.iter().sum::<usize>() as f64 / solved.len().max(1) as f64,
        t.elapsed().as_secs_f64()
    );

    let fixtures = Fixtures {
        model,
        perms,
        net,
        search: SearchSettings {
            width,
            ranking: ranking.to_string(),
            mass,
            margin,
            budget: tasks.first().map_or(0, |t| t.budget),
        },
        solves,
    };
    if let Some(dir) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(&out, serde_json::to_string(&fixtures).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    println!("📝 {out}");
    Ok(())
}
