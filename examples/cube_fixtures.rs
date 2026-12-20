//! Writes the reference data the iOS cube solver's tests check against (`ios/`): the cube's move
//! permutations, the network's outputs for random cubes, and beam solves of those cubes.
//!
//! ```text
//! cargo run --release --features metal,tch --example cube_fixtures -- [cube=3] \
//!     [model=rubiks_best_t2.safetensors] [out=ios/generated/fixtures.json] [cubes=100] [scramble=100] [seed=2] \
//!     [width=117] [ranking=mix0.01] [mass=0.58] [margin=17.29] [budget=100]
//! ```
//!
//! The cubes are the ones `bench_rubiks scramble=100 seed=2` and the lab's presets were measured on.
//! The default search is the lab's "thorough" preset. With `cube=2` the defaults are the 2x2x2's:
//! the network `cube2_pilot`, `out=ios/generated/fixtures2.json`, and the search `tune_beam`
//! found shortest for its cost (width 155 · mix 0.053 · mass 0.998 · margin 4.77 · budget 50).

use std::time::Instant;

use rand::prelude::{SeedableRng, SmallRng};
use serde::Serialize;

use mcts::backend::{Backend, NnDevice};
use mcts::checkpoints;
use mcts::games::ncube::{Cube2, StickerCube};
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, beam_solve};
use mcts::games::rubiks_cube::RubiksCube;
use mcts::inference::BatchEvaluator;
use mcts::training::AlphaZeroTrainer;

#[derive(Serialize)]
struct Fixtures {
    model: String,
    /// Per move (on the 3x3x3 `U U' D D' L L' R R' F F' B B'`, see [`mcts::games::ncube`]):
    /// `next[i] = current[perm[i]]`.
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
    match args.get("cube", 3)? {
        2 => write::<Cube2, 24, 144, 6>(&args, ("cube2_pilot", "fixtures2", 155, "mix0.053", 0.998, 4.77, 50)),
        3 => write::<RubiksCube, 54, 324, 12>(&args, ("rubiks_best_t2", "fixtures", 117, "mix0.01", 0.58, 17.29, 100)),
        n => Err(format!("cube={n}: only 2 and 3 have an iOS network")),
    }
}

/// The defaults of a cube size: model, fixtures file name, beam width, ranking, mass, margin and
/// move budget.
type Defaults = (&'static str, &'static str, usize, &'static str, f32, f32, usize);

fn write<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    args: &Args,
    (model, out, width, ranking, mass, margin, budget): Defaults,
) -> Result<(), String> {
    let model: String = args.get("model", format!("{model}.safetensors"))?;
    let out: String = args.get("out", format!("ios/generated/{out}.json"))?;
    let cubes: usize = args.get("cubes", 100)?;
    let scramble: usize = args.get("scramble", 100)?;
    let seed: u64 = args.get("seed", 2)?;
    let width: usize = args.get("width", width)?;
    let ranking: BeamRanking = args.get::<String>("ranking", ranking.into())?.parse()?;
    let mass: f32 = args.get("mass", mass)?;
    let margin: f32 = args.get("margin", margin)?;
    let budget: usize = args.get("budget", budget)?;

    let backend = if Backend::Tch.is_available() { Backend::Tch } else { Backend::Candle };
    let device = NnDevice::best(backend);
    let net = C::net_config();
    let path = checkpoints::path(&model);
    let err = |e: candle_core::Error| e.to_string();
    let mut trainer = AlphaZeroTrainer::<I, P, 1>::new(net, 1e-3, 1e-4, device).map_err(err)?;
    trainer.load_checkpoint(&path).map_err(err)?;
    let service = trainer.build_inference_service(512, &device.replicas(1)).map_err(err)?;
    let evaluator = service.evaluator();
    println!("{device} · {}", path.display());

    let identity: [u8; S] = std::array::from_fn(|i| i as u8);
    let perms = (0..P as u8).map(|mv| C::turn(&identity, mv).to_vec()).collect();

    // The 3x3x3's cubes as the lab's benchmarks scramble them (the same random stream).
    let mut rng = SmallRng::seed_from_u64(seed);
    let tasks: Vec<BeamTask<S>> =
        (0..cubes).map(|_| BeamTask { stickers: C::scramble(scramble, &mut rng), budget }).collect();

    let probes = &tasks[..tasks.len().min(32)];
    let inputs: Vec<[f32; I]> = probes
        .iter()
        .map(|t| {
            let mut input = [0.0; I];
            C::encode_stickers(&t.stickers, &mut input);
            input
        })
        .collect();
    let mut logits = vec![[0.0; P]; probes.len()];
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
            let (solutions, evaluations) = beam_solve::<C, _, S, I, P>(evaluator, 0, std::slice::from_ref(task), search);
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
            budget,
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
