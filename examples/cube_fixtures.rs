//! Writes the reference data the iOS cube solver's tests and its Core ML models are made from
//! (`ios/`): a cube size's moves and views, the brick network's geometry and its outputs for random
//! cubes, and beam solves of those cubes with further tries in their views.
//!
//! ```text
//! cargo run --release --features metal,tch --example cube_fixtures -- [cube=3] \
//!     [model=scramble234.safetensors] [out=ios/generated/fixtures3.json] [cubes=100] [scramble=100] [seed=2] \
//!     [width=…] [ranking=…] [mass=…] [budget=…] [tries=24]
//! ```
//!
//! `cube` is 2, 3 (with its middle layers' turns) or 4: the sizes of the one network `scramble234`.
//! The default search of each size is the app's (`BeamSettings.recommended` in `ios/CubeCore`).

use std::time::Instant;

use rand::prelude::{SeedableRng, SmallRng};
use serde::Serialize;

use mcts::backend::{Backend, NnDevice};
use mcts::checkpoints;
use mcts::games::ncube::{Cube2, Cube4, CubeLayout, CubeViews, SliceCube3, StickerCube};
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, beam_solve_views};
use mcts::inference::BatchEvaluator;
use mcts::training::AlphaZeroTrainer;

#[derive(Serialize)]
struct Fixtures {
    model: String,
    /// Per move, in notation and as a permutation: `next[i] = current[perm[i]]`.
    moves: Vec<String>,
    perms: Vec<Vec<u8>>,
    /// The 24 views of the first cube ([`CubeViews`]).
    views: Vec<Vec<u8>>,
    layout: Layout,
    /// The network's output for the first cubes: policy logits and value.
    net: Vec<NetCase>,
    search: SearchSettings,
    /// Per cube: its stickers and how the beam solved it.
    solves: Vec<Solve>,
    /// Network evaluations of all solves.
    evaluations: u64,
}

/// The brick network's geometry of the cube ([`CubeLayout`]).
#[derive(Serialize)]
struct Layout {
    bricks: usize,
    stickers: Vec<i64>,
    brick_position: Vec<f32>,
    layer_position: Vec<f32>,
    moves: Vec<i64>,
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
    budget: usize,
    tries: usize,
}

#[derive(Serialize)]
struct Solve {
    stickers: Vec<u8>,
    solution: Option<Vec<u16>>,
    /// The views searched.
    tries: usize,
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
        2 => write::<Cube2, 24, 144, 6>(&args, (100, 16, "policy", 1.0, 30)),
        3 => write::<SliceCube3, 54, 324, 18>(&args, (100, 64, "policy", 0.35, 100)),
        4 => write::<Cube4, 96, 576, 24>(&args, (10, 4096, "parent0.0307", 0.35, 200)),
        n => Err(format!("cube={n}: the network solves 2, 3 and 4")),
    }
}

/// The defaults of a cube size: cubes, beam width, ranking, mass and move budget.
type Defaults = (usize, usize, &'static str, f32, usize);

fn write<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    args: &Args,
    (cubes, width, ranking, mass, budget): Defaults,
) -> Result<(), String> {
    let model: String = args.get("model", "scramble234.safetensors".into())?;
    let out: String = args.get("out", format!("ios/generated/fixtures{}.json", C::SIZE))?;
    let cubes: usize = args.get("cubes", cubes)?;
    let scramble: usize = args.get("scramble", 100)?;
    let seed: u64 = args.get("seed", 2)?;
    let width: usize = args.get("width", width)?;
    let ranking: BeamRanking = args.get::<String>("ranking", ranking.into())?.parse()?;
    let mass: f32 = args.get("mass", mass)?;
    let budget: usize = args.get("budget", budget)?;
    let tries: usize = args.get("tries", CubeViews::<S>::COUNT)?;

    let backend = if Backend::Tch.is_available() { Backend::Tch } else { Backend::Candle };
    let device = NnDevice::best(backend);
    let path = checkpoints::path(&model);
    let net = checkpoints::net_config::<C, I, P, 1>(&path)?.for_cube(C::SIZE);
    let err = |e: candle_core::Error| e.to_string();
    let mut trainer = AlphaZeroTrainer::<I, P, 1>::new(net, 1e-3, 1e-4, device).map_err(err)?;
    trainer.load_checkpoint(&path).map_err(err)?;
    let service = trainer.build_inference_service(512, &device.replicas(1)).map_err(err)?;
    let evaluator = service.evaluator();
    println!("{device} · {}", path.display());

    let identity: [u8; S] = std::array::from_fn(|i| i as u8);
    let perms = (0..P as u16).map(|mv| C::turn(&identity, mv).to_vec()).collect();
    let layout = CubeLayout::new(C::SIZE, P);

    // The cubes as the lab's benchmarks scramble them (the same random stream).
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

    let all = CubeViews::<S>::new::<C, I, P>();
    let views = (0..CubeViews::<S>::COUNT).map(|view| all.apply(view, &tasks[0].stickers).to_vec()).collect();

    let search = BeamSearch { mass, ..BeamSearch::new(width, ranking, 8192) };
    let t = Instant::now();
    let (found, evaluations) = beam_solve_views::<C, _, S, I, P>(evaluator, &tasks, search, tries, 1, 4);
    let solves: Vec<Solve> = tasks
        .iter()
        .zip(found)
        .map(|(task, (solution, tries))| Solve { stickers: task.stickers.to_vec(), solution, tries })
        .collect();
    let solved: Vec<usize> = solves.iter().filter_map(|s| s.solution.as_ref().map(Vec::len)).collect();
    println!(
        "solved {}/{} · {:.1}k evaluations per cube · {:.1} moves · {:.2} tries · {:.1} s",
        solved.len(),
        solves.len(),
        evaluations as f64 / solves.len() as f64 / 1000.0,
        solved.iter().sum::<usize>() as f64 / solved.len().max(1) as f64,
        solves.iter().map(|s| s.tries).sum::<usize>() as f64 / solves.len() as f64,
        t.elapsed().as_secs_f64()
    );

    let fixtures = Fixtures {
        model,
        moves: (0..P as u16).map(C::move_name).collect(),
        perms,
        views,
        layout: Layout {
            bricks: layout.bricks,
            stickers: layout.stickers,
            brick_position: layout.brick_position,
            layer_position: layout.layer_position,
            moves: layout.moves,
        },
        net,
        search: SearchSettings { width, ranking: ranking.to_string(), mass, budget, tries },
        solves,
        evaluations,
    };
    if let Some(dir) = std::path::Path::new(&out).parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    std::fs::write(&out, serde_json::to_string(&fixtures).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    println!("📝 {out}");
    Ok(())
}
