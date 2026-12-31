//! Trains a 2×2×2 network directly on exact answers, without self-play: the value is `γ^d` of the
//! true distance `d`, the policy is spread evenly over the moves that shorten it. Minutes instead
//! of a self-play run tell how fast an architecture learns what it is shown.
//!
//! ```text
//! cargo run --release --features metal,tch --example fit_cube2 -- \
//!     [net=default|bricks] [width=0] [blocks=0] [lr=0.001] [warmup=0] [steps=3000] [batch=512] [seed=1]
//! ```
//!
//! `width` and `blocks` resize the network (0: its own size); the learning rate rises linearly
//! over the first `warmup` steps. Training draws a distance `1..=14` evenly, then a cube at it;
//! 4096 cubes at distances 7 to 13, drawn the same way, are held out and measured: the value's
//! error in moves, and how often the likeliest move shortens the distance.

use std::collections::{HashMap, HashSet};
use std::time::Instant;

use rand::RngExt;
use rand::prelude::{SeedableRng, SmallRng};

use mcts::alphazero::AlphaZeroGame;
use mcts::backend::{Backend, NnDevice};
use mcts::games::ncube::{Cube2, StickerCube, cube2_distances};
use mcts::inference::BatchEvaluator;
use mcts::mcts::Distance;
use mcts::training::AlphaZeroTrainer;

type Stickers = [u8; 24];

const HELD_OUT: usize = 4096;
const VALUE: Distance = Distance::Discount(0.9);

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
    let number = |key: &str, default: f64| {
        args.get(key).map_or(Ok(default), |v| v.parse::<f64>().map_err(|e| format!("{key}={v}: {e}")))
    };
    let name = args.get("net").map_or("default", String::as_str);
    let net =
        Cube2::net_presets().into_iter().find(|(n, _)| *n == name).ok_or_else(|| format!("net={name}: unknown"))?.1;
    let net = net.with_size(number("blocks", 0.0)? as usize, number("width", 0.0)? as usize);
    let (lr, warmup, steps) = (number("lr", 1e-3)?, number("warmup", 0.0)? as usize, number("steps", 3000.0)? as usize);
    let (batch, seed) = (number("batch", 512.0)? as usize, number("seed", 1.0)? as u64);

    let table = cube2_distances();
    let mut by_distance: Vec<Vec<Stickers>> = vec![Vec::new(); 15];
    for (&cube, &d) in &table {
        by_distance[usize::from(d)].push(cube);
    }
    // A hash map's order differs from run to run.
    by_distance.iter_mut().for_each(|cubes| cubes.sort_unstable());
    let mut rng = SmallRng::seed_from_u64(0);
    let mut draw = |d: usize| by_distance[d][rng.random_range(0..by_distance[d].len())];
    let held_out: Vec<Stickers> = (0..HELD_OUT).map(|i| draw(7 + i % 7)).collect();
    let skip: HashSet<Stickers> = held_out.iter().copied().collect();
    let shortens = |cube: &Stickers, mv: u16| table[&Cube2::turn(cube, mv)] < table[cube];

    let device = NnDevice::best(if Backend::Tch.is_available() { Backend::Tch } else { Backend::Candle });
    let err = |e: candle_core::Error| e.to_string();
    let mut trainer = AlphaZeroTrainer::<144, 6, 1>::new(net, lr, 1e-4, device).map_err(err)?;
    let service = trainer.build_inference_service(1024, &device.replicas(1)).map_err(err)?;
    let mut rng = SmallRng::seed_from_u64(seed);
    let mut train_secs = 0.0;
    let chance = held_out.iter().map(|cube| (0..6).filter(|&mv| shortens(cube, mv)).count()).sum::<usize>() as f32;
    println!(
        "{net:?} · lr {lr} · warmup {warmup} · a random move is right in {:.1}%",
        100.0 * chance / (6 * HELD_OUT) as f32
    );
    for step in 1..=steps {
        let t = Instant::now();
        let (mut states, mut policies, mut values) = (vec![[0.0; 144]; batch], vec![[0.0; 6]; batch], vec![0.0; batch]);
        for ((state, policy), value) in states.iter_mut().zip(&mut policies).zip(&mut values) {
            let d = rng.random_range(1..=14);
            let cube = loop {
                let cube = by_distance[d][rng.random_range(0..by_distance[d].len())];
                if !skip.contains(&cube) {
                    break cube;
                }
            };
            Cube2::encode_stickers(&cube, state);
            let good: Vec<u16> = (0..6).filter(|&mv| shortens(&cube, mv)).collect();
            good.iter().for_each(|&mv| policy[usize::from(mv)] = 1.0 / good.len() as f32);
            *value = VALUE.value(d as u32);
        }
        if step <= warmup {
            trainer.set_learning_rate(lr * step as f64 / warmup as f64);
        }
        let m = trainer.train_step_flat(states.as_flattened(), policies.as_flattened(), &values, batch).map_err(err)?;
        train_secs += t.elapsed().as_secs_f64();
        if step.is_multiple_of((steps / 4).max(1)) {
            AlphaZeroTrainer::publish(&service).map_err(err)?;
            let (mut error, mut good) = (0.0, 0);
            for cubes in held_out.chunks(1024) {
                let mut states = vec![[0.0; 144]; cubes.len()];
                cubes.iter().zip(&mut states).for_each(|(cube, state)| Cube2::encode_stickers(cube, state));
                let (mut p, mut v) = (vec![[0.0; 6]; cubes.len()], vec![[0.0; 1]; cubes.len()]);
                service.evaluator().evaluate_batch(0, &states, &mut p, &mut v);
                for ((cube, p), v) in cubes.iter().zip(&p).zip(&v) {
                    error += (VALUE.moves(v[0]) - f32::from(table[cube])).abs();
                    let best =
                        (0..6u16).max_by(|&a, &b| p[usize::from(a)].total_cmp(&p[usize::from(b)])).expect("6 moves");
                    good += usize::from(shortens(cube, best));
                }
            }
            println!(
                "step {step:>5} · {train_secs:>4.0} s · value loss {:.5} · held out: distance error {:.2} moves, move right {:.1}%",
                m.value_loss,
                error / HELD_OUT as f32,
                100.0 * good as f32 / HELD_OUT as f32
            );
        }
    }
    Ok(())
}
