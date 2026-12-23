//! Measures a 2×2×2 network's beam search against optimal solutions. The 2×2×2 has only 3,674,160
//! positions, so a breadth-first search from the solved cube gives every position's distance; the
//! benchmark then solves positions drawn uniformly from all of them.
//!
//! ```text
//! cargo run --release --features metal,tch --example optimal_cube2 -- \
//!     [model=cube2_rounds.safetensors] [cubes=1000] [widths=1,8,64] [ranking=mix0.4] [budget=50] [seed=3] \
//!     [discount=0.9] [horizon=0] [input=stickers|bricks]
//! ```
//!
//! `input` is what the network was trained to read (`train_rubiks input=`).
//!
//! `discount` and `horizon` say how the network's values measure the moves to solved, as in its
//! training (`horizon > 0`: linearly, see `RubiksSettings::horizon`).
//!
//! It first compares the distances the network's value estimates with the true ones: per true
//! distance the mean estimate and its mean error, and over all pairs of cubes at different
//! distances how often the value orders them right. Then per width it prints the share solved,
//! and of the solved cubes the mean solution length, the mean optimal length, and how many were
//! solved optimally.

use std::collections::HashMap;
use std::time::Instant;

use rand::RngExt;
use rand::prelude::{SeedableRng, SmallRng};

use mcts::backend::{Backend, NnDevice};
use mcts::games::ncube::StickerCube;
use mcts::inference::BatchEvaluator;
use mcts::mcts::Distance;
use mcts::checkpoints;
use mcts::games::ncube::{BrickCube2, Cube2, cube2_distances};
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
    match args.get("input").map_or("stickers", String::as_str) {
        "stickers" => measure::<Cube2, 144>(&args),
        "bricks" => measure::<BrickCube2, 192>(&args),
        other => Err(format!("input={other}: expected stickers or bricks")),
    }
}

fn measure<C: StickerCube<24, I, 6>, const I: usize>(args: &HashMap<String, String>) -> Result<(), String> {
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
    let real = |key: &str, default: &str| get(key, default).parse::<f32>().map_err(|e| format!("{key}: {e}"));
    let horizon = real("horizon", "0")?;
    let distance = if horizon > 0.0 { Distance::Linear { horizon } } else { Distance::Discount(real("discount", "0.9")?) };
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
    let path = checkpoints::path(&model);
    let net = checkpoints::net_config::<C, I, 6, 1>(&path)?.for_cube(2);
    let err = |e: candle_core::Error| e.to_string();
    let mut trainer = AlphaZeroTrainer::<I, 6, 1>::new(net, 1e-3, 1e-4, device).map_err(err)?;
    trainer.load_checkpoint(&path).map_err(err)?;
    let service = trainer.build_inference_service(512, &device.replicas(1)).map_err(err)?;
    println!("{device} · {}", path.display());

    // Sorted, since a hash map's order differs from run to run: one seed, one set of cubes.
    let mut positions: Vec<(&Stickers, &u8)> = table.iter().filter(|&(_, &d)| d > 0).collect();
    positions.sort_unstable();
    let mut rng = SmallRng::seed_from_u64(seed);
    let sample: Vec<(Stickers, u8)> =
        (0..cubes).map(|_| positions[rng.random_range(0..positions.len())]).map(|(&s, &d)| (s, d)).collect();
    let tasks: Vec<BeamTask<24>> = sample.iter().map(|&(stickers, _)| BeamTask { stickers, budget }).collect();
    let mean_optimal = sample.iter().map(|&(_, d)| f64::from(d)).sum::<f64>() / cubes.max(1) as f64;
    println!("{cubes} uniformly random positions (mean distance {mean_optimal:.2}) · budget {budget} · {ranking} · values {distance}");
    estimate_distances::<C, I>(service.evaluator(), &sample, distance);

    for width in widths {
        let t = Instant::now();
        let search = BeamSearch { distance, ..BeamSearch::new(width, ranking, 8192) };
        let group = 8192usize.div_ceil(5 * width).max(1);
        let (found, evaluations) =
            beam_solve_many::<C, _, 24, I, 6>(service.evaluator(), &tasks, search, group, threads, None);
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

/// Prints how well the network's values estimate the true distances of `sample`.
fn estimate_distances<C: StickerCube<24, I, 6>, const I: usize>(
    net: &impl BatchEvaluator<I, 6, 1>,
    sample: &[(Stickers, u8)],
    distance: Distance,
) {
    let mut estimates = Vec::with_capacity(sample.len());
    for chunk in sample.chunks(512) {
        let states: Vec<[f32; I]> = chunk
            .iter()
            .map(|(stickers, _)| {
                let mut state = [0.0; I];
                C::encode_stickers(stickers, &mut state);
                state
            })
            .collect();
        let (mut policies, mut values) = (vec![[0.0; 6]; chunk.len()], vec![[0.0; 1]; chunk.len()]);
        net.evaluate_batch(0, &states, &mut policies, &mut values);
        estimates.extend(values.iter().map(|v| distance.moves(v[0])));
    }
    let diameter = sample.iter().map(|&(_, d)| usize::from(d)).max().unwrap_or(0);
    let (mut count, mut sum, mut error) = (vec![0usize; diameter + 1], vec![0.0f64; diameter + 1], vec![0.0f64; diameter + 1]);
    for (&(_, d), &estimate) in sample.iter().zip(&estimates) {
        let d = usize::from(d);
        count[d] += 1;
        sum[d] += f64::from(estimate);
        error[d] += (f64::from(estimate) - d as f64).abs();
    }
    let rows: Vec<String> = (1..=diameter)
        .filter(|&d| count[d] > 0)
        .map(|d| format!("{d}: {:.1}±{:.1} ({})", sum[d] / count[d] as f64, error[d] / count[d] as f64, count[d]))
        .collect();
    println!("estimated distance (mean ± mean error, cubes) by true distance: {}", rows.join(" · "));
    let (mut pairs, mut right) = (0u64, 0u64);
    for (i, &(_, a)) in sample.iter().enumerate() {
        for (j, &(_, b)) in sample.iter().enumerate().skip(i + 1) {
            if a != b {
                pairs += 1;
                right += u64::from((a < b) == (estimates[i] < estimates[j]));
            }
        }
    }
    let mean_error = error.iter().sum::<f64>() / sample.len().max(1) as f64;
    println!(
        "mean error {mean_error:.2} moves · ordered right: {:.1}% of {pairs} pairs at different distances",
        100.0 * right as f64 / pairs.max(1) as f64
    );
}
