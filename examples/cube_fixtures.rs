//! Writes the reference data the iOS cube solver's tests and its Core ML models are made from
//! (`ios/`): a cube size's moves and views, the brick network's geometry and its outputs for random
//! cubes, and beam solves of those cubes with further tries in their views.
//!
//! ```text
//! cargo run --release --features metal,tch --example cube_fixtures -- [cube=3] \
//!     [model=chosen234_epoch012.safetensors] [out=ios/generated/fixtures3.json] \
//!     [moves_out=ios/CubeSolver/CubeSolver/CubeMoves3.json] [cubes=100] [scramble=100] [seed=2] \
//!     [width=…] [ranking=…] [mass=…] [budget=…] [tries=24] [chosen=1]
//! ```
//!
//! `cube` is 2, 3 (with its middle layers' turns) or 4: the sizes of the one network `chosen234`
//! (`docs/playbooks/cube-ladder-plan.md`, section 22). From the 3x3x3 on its cubes have sequences
//! of turns as moves: those the checkpoint records, or the ones chosen by hand for a checkpoint
//! from before they were recorded (`chosen=0` for a network of single turns, which has neither
//! and gets no `moves_out`). A search there also ends where it keeps a cube that one known
//! commutator solves ([`mcts::games::cube_growth`]). What the app needs of this beside the
//! network goes to `moves_out`: each sequence as the cube's turns, and those endings.
//! The default search of each size is the app's (`BeamSettings.recommended` in `ios/CubeCore`).

use std::time::Instant;

use rand::prelude::{SeedableRng, SmallRng};
use serde::Serialize;

use mcts::backend::{Backend, NnDevice};
use mcts::checkpoints;
use mcts::games::cube_growth::{self, Growth};
use mcts::games::ncube::{
    Cube2, CubeLayout, CubeMove, CubeViews, SLOTTED_MOVES, SequenceCube3, SequenceCube4, StickerCube, sequences,
};
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, beam_solve_views};
use mcts::inference::BatchEvaluator;
use mcts::training::AlphaZeroTrainer;

#[derive(Serialize)]
struct Fixtures {
    model: String,
    /// Per move, in notation and as a permutation: `next[i] = current[perm[i]]`. The first
    /// `turns` are single quarter turns, the others sequences of them.
    moves: Vec<String>,
    perms: Vec<Vec<u8>>,
    turns: usize,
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
    /// Some cubes with a known rest of the way, each with that rest.
    endings: Vec<Ending>,
}

/// What the app's solver needs of a cube beside its network.
#[derive(Serialize)]
struct Moves {
    /// The words of the sequences the cube has as moves, in notation.
    words: Vec<String>,
    /// Per move that is a sequence, in the network's order: its quarter turns as moves.
    sequences: Vec<Vec<CubeMove>>,
    /// The known rests of the way: each solves the cube that undoing it makes of the solved one.
    endings: Vec<Vec<u8>>,
}

#[derive(Serialize)]
struct Ending {
    stickers: Vec<u8>,
    rest: Vec<u8>,
}

/// The brick network's geometry of the cube ([`CubeLayout`]).
#[derive(Serialize)]
struct Layout {
    bricks: usize,
    stickers: Vec<i64>,
    brick_position: Vec<f32>,
    layer_position: Vec<f32>,
    moves: Vec<i64>,
    sequence_position: Vec<f32>,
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
    /// Quarter turns: a sequence as its turns.
    solution: Option<Vec<CubeMove>>,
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
    let cube = args.get("cube", 3)?;
    if cube > 2 {
        // Before any cube of the process is made: its moves.
        let model = checkpoints::path(&args.get("model", MODEL.to_string())?);
        let chosen = args.get("chosen", 1)? != 0;
        cube_growth::set(&cube_growth::given(Some(&model), chosen, "")?, [cube])?;
    }
    match cube {
        2 => write::<Cube2, 24, 144, 6>(&args, (100, 16, 30)),
        3 => write::<SequenceCube3, 54, 324, SLOTTED_MOVES>(&args, (100, 64, 40)),
        4 => write::<SequenceCube4, 96, 576, SLOTTED_MOVES>(&args, (100, 128, 200)),
        n => Err(format!("cube={n}: the network solves 2, 3 and 4")),
    }
}

const MODEL: &str = "chosen234_epoch012.safetensors";

/// The defaults of a cube size: cubes, beam width and budget in quarter turns.
type Defaults = (usize, usize, usize);

fn write<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    args: &Args,
    (cubes, width, budget): Defaults,
) -> Result<(), String> {
    let model: String = args.get("model", MODEL.into())?;
    let out: String = args.get("out", format!("ios/generated/fixtures{}.json", C::SIZE))?;
    let moves_out: String = args.get("moves_out", format!("ios/CubeSolver/CubeSolver/CubeMoves{}.json", C::SIZE))?;
    let cubes: usize = args.get("cubes", cubes)?;
    let scramble: usize = args.get("scramble", 100)?;
    let seed: u64 = args.get("seed", 2)?;
    let width: usize = args.get("width", width)?;
    let ranking: BeamRanking = args.get::<String>("ranking", "policy".into())?.parse()?;
    let mass: f32 = args.get("mass", 1.0)?;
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
    let all_moves = || 0..C::moves() as CubeMove;
    let perms = all_moves().map(|mv| C::turn(&identity, mv).to_vec()).collect();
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
        .map(|(t, (l, v))| NetCase { stickers: t.stickers.to_vec(), logits: l[..C::moves()].to_vec(), value: v[0] })
        .collect();

    let all = CubeViews::<S>::new::<C, I, P>();
    let views = (0..CubeViews::<S>::COUNT).map(|view| all.apply(view, &tasks[0].stickers).to_vec()).collect();

    // A cube with sequences as moves has its table of known rests of the way.
    let known = (C::moves() > C::turns()).then(|| &Growth::get(C::SIZE, Some(&checkpoints::dir())).endings);
    let search = BeamSearch { mass, endings: known, ..BeamSearch::new(width, ranking, 8192) };
    let t = Instant::now();
    let (found, evaluations) = beam_solve_views::<C, _, S, I, P>(evaluator, &tasks, search, tries, 1, 4);
    let solve = |(task, (solution, tries)): (&BeamTask<S>, (Option<Vec<CubeMove>>, usize))| {
        let solution = solution.map(|moves| C::expand(&moves));
        Solve { stickers: task.stickers.to_vec(), solution, tries }
    };
    let solves: Vec<Solve> = tasks.iter().zip(found).map(solve).collect();
    let solved: Vec<usize> = solves.iter().filter_map(|s| s.solution.as_ref().map(Vec::len)).collect();
    println!(
        "solved {}/{} · {:.1}k evaluations per cube · {:.1} quarter turns · {:.2} tries · {:.1} s",
        solved.len(),
        solves.len(),
        evaluations as f64 / solves.len() as f64 / 1000.0,
        solved.iter().sum::<usize>() as f64 / solved.len().max(1) as f64,
        solves.iter().map(|s| s.tries).sum::<usize>() as f64 / solves.len() as f64,
        t.elapsed().as_secs_f64()
    );

    // In one order every time: by the rest, then the cube.
    let mut rests: Vec<(&Vec<u8>, &Vec<u8>)> = known.iter().flat_map(|known| known.iter()).collect();
    rests.sort_unstable_by_key(|&(cube, rest)| (rest, cube));
    let ending = |&(cube, rest): &(&Vec<u8>, &Vec<u8>)| Ending { stickers: cube.clone(), rest: rest.clone() };
    let fixtures = Fixtures {
        model,
        moves: all_moves().map(C::move_name).collect(),
        perms,
        turns: C::turns(),
        views,
        layout: Layout {
            bricks: layout.bricks,
            stickers: layout.stickers,
            brick_position: layout.brick_position,
            layer_position: layout.layer_position,
            moves: layout.moves,
            sequence_position: layout.sequence_position,
        },
        net,
        search: SearchSettings { width, ranking: ranking.to_string(), mass, budget, tries },
        solves,
        evaluations,
        endings: rests.iter().take(32).map(ending).collect(),
    };
    let write = |out: &str, json: String| -> Result<(), String> {
        if let Some(dir) = std::path::Path::new(out).parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        std::fs::write(out, json).map_err(|e| e.to_string())?;
        println!("📝 {out}");
        Ok(())
    };
    write(&out, serde_json::to_string(&fixtures).map_err(|e| e.to_string())?)?;
    if known.is_some() {
        let moves = Moves {
            words: sequences(C::SIZE).to_vec(),
            sequences: (C::turns() as CubeMove..C::moves() as CubeMove).map(|mv| C::expand(&[mv])).collect(),
            endings: rests.iter().map(|&(_, rest)| rest.clone()).collect(),
        };
        write(&moves_out, serde_json::to_string(&moves).map_err(|e| e.to_string())?)?;
    }
    Ok(())
}
