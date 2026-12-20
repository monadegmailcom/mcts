//! Measures a 2×2×2 network's beam search against optimal solutions. The 2×2×2 has only 3,674,160
//! positions, so a breadth-first search from the solved cube gives every position's distance; the
//! benchmark then solves positions drawn uniformly from all of them.
//!
//! ```text
//! cargo run --release --features metal,tch --example optimal_cube2 -- \
//!     [model=cube2_rounds.safetensors] [cubes=1000] [widths=1,8,64] [ranking=mix0.4] [budget=50] [seed=3]
//! ```
//!
//! Per width it prints the share solved, and of the solved cubes the mean solution length, the
//! mean optimal length, and how many were solved optimally.

use std::collections::HashMap;
use std::time::Instant;

use rand::RngExt;
use rand::prelude::{SeedableRng, SmallRng};

use mcts::alphazero::AlphaZeroGame;
use mcts::backend::{Backend, NnDevice};
use mcts::checkpoints;
use mcts::games::ncube::{Cube2, cube2_distances};
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, beam_solve_many};
use mcts::training::AlphaZeroTrainer;

type Stickers = [u8; 24];

fn main() {
    if let Err(e) = run() {
        eprintln!("❌ {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args: HashMap<String, String> = std::env::args()
        .skip(1)
        .filter_map(|a| a.split_once('=').map(|(k, v)| (k.to_string(), v.to_string())))
        .collect();
    let get = |key: &str, default: &str| args.get(key).cloned().unwrap_or_else(|| default.to_string());
    let number = |key: &str, default: &str| get(key, default).parse::<u64>().map_err(|e| format!("{key}: {e}"));
    let model = checkpoints::sanitize_name(&get("model", "cube2_rounds")).ok_or("invalid model name")?;
    let (cubes, budget, seed) =
        (number("cubes", "1000")? as usize, number("budget", "50")? as usize, number("seed", "3")?);
    let widths: Vec<usize> = get("widths", "1,8,64")
        .split(',')
        .map(|w| w.trim().parse().map_err(|e| format!("widths: {e}")))
        .collect::<Result<_, _>>()?;
    let ranking: BeamRanking = get("ranking", "mix0.4").parse()?;
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());

    let t = Instant::now();
    let table = cube2_distances();
    let diameter = table.values().copied().max().unwrap_or(0);
    println!(
        "🧊 2x2x2: {} positions, at most {diameter} quarter turns from solved ({:.1} s)",
        table.len(),
        t.elapsed().as_secs_f64()
    );

    let device = NnDevice::best(if Backend::Tch.is_available() { Backend::Tch } else { Backend::Candle });
    let net = Cube2::net_config();
    let path = checkpoints::path(&model);
    let file_net = checkpoints::net_config::<Cube2, 144, 6, 1>(&path)?;
    if file_net != net {
        return Err(format!("{} holds a different network: {file_net:?}", path.display()));
    }
    let err = |e: candle_core::Error| e.to_string();
    let mut trainer = AlphaZeroTrainer::<144, 6, 1>::new(net, 1e-3, 1e-4, device).map_err(err)?;
    trainer.load_checkpoint(&path).map_err(err)?;
    let service = trainer.build_inference_service(512, &device.replicas(1)).map_err(err)?;
    println!("{device} · {}", path.display());

    let positions: Vec<(&Stickers, &u8)> = table.iter().filter(|&(_, &d)| d > 0).collect();
    let mut rng = SmallRng::seed_from_u64(seed);
    let sample: Vec<(Stickers, u8)> =
        (0..cubes).map(|_| positions[rng.random_range(0..positions.len())]).map(|(&s, &d)| (s, d)).collect();
    let tasks: Vec<BeamTask<24>> = sample.iter().map(|&(stickers, _)| BeamTask { stickers, budget }).collect();
    let mean_optimal = sample.iter().map(|&(_, d)| f64::from(d)).sum::<f64>() / cubes.max(1) as f64;
    println!("{cubes} uniformly random positions (mean distance {mean_optimal:.2}) · budget {budget} · {ranking}");

    for width in widths {
        let t = Instant::now();
        let search = BeamSearch::new(width, ranking, 8192);
        let group = 8192usize.div_ceil(5 * width).max(1);
        let (found, evaluations) =
            beam_solve_many::<Cube2, _, 24, 144, 6>(service.evaluator(), &tasks, search, group, threads, None);
        let (mut solved, mut length, mut optimal_length, mut optimal) = (0, 0, 0, 0);
        for (i, solution) in found {
            if let Some(moves) = solution {
                let best = usize::from(sample[i].1);
                assert!(moves.len() >= best, "a solution shorter than the optimal one");
                solved += 1;
                length += moves.len();
                optimal_length += best;
                optimal += usize::from(moves.len() == best);
            }
        }
        let per = |x: usize| x as f64 / solved.max(1) as f64;
        println!(
            "width {width:>4}: solved {:.1}% · {:.2} moves vs {:.2} optimal · {:.1}% optimal · {:.0} evaluations per cube · {:.1} s",
            100.0 * solved as f64 / cubes.max(1) as f64,
            per(length),
            per(optimal_length),
            100.0 * per(optimal),
            evaluations as f64 / cubes.max(1) as f64,
            t.elapsed().as_secs_f64()
        );
    }
    Ok(())
}
