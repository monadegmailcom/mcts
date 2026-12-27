//! Trains a cube network on scrambles alone, without any search: a cube scrambled with `k` quarter
//! turns is solved by undoing them, so the policy target is the move that undoes the last turn
//! and the value target `γ^k` (`k` is an upper bound of the distance: a random walk may reach its
//! cube a shorter way). The labels cost nothing and exist at every depth, also far beyond what a
//! search with the network solves; whether a network learns from them tells apart "it cannot
//! learn deeper cubes" from "it is never shown them".
//!
//! ```text
//! cargo run --release --features metal,tch --example fit_scrambles -- cube=4 save=<name> \
//!     [model=<start>.safetensors | net=bricks [blocks=0] [width=0] [filters=0]] [slices=1] [depth=40] \
//!     [minutes=60] [snapshot=0] [mix=] [free_scrambles=1] \
//!     [lr=0.001] [warmup=0] [batch=512] [discount=0.955] [value=1] [seed=1] [report=2000]
//! ```
//!
//! Every position is drawn anew: a depth `1..=depth` evenly, then a scramble of that length with
//! the cube's free turns ([`StickerCube::free_moves`]), or with `free_scrambles=0` with all its
//! turns, as `train_rubiks` and `bench_rubiks` scramble. `value=0` trains the policy alone.
//! `mix=2:0.1` gives the 2×2×2 a tenth of the batches (one network for several sizes, as
//! `train_rubiks mix=`; a brick network with libtorch).
//! `blocks`, `width` and `filters` resize a new network (`0` keeps the preset's size): the residual
//! tower, and for a brick network its weighted sums over the bricks.
//! `minutes=0` only measures `model`. Every `report` steps, and at the end, it measures fresh
//! scrambles at fixed depths: how often the likeliest move undoes the last turn, and the value in
//! moves. Every `snapshot` minutes it saves `<save>_m<minutes>.safetensors`; at the end
//! `<save>.safetensors`, both in the checkpoint folder.

use std::time::Instant;

use rand::RngExt;
use rand::prelude::{SeedableRng, SmallRng};

use mcts::backend::{Backend, NnDevice};
use mcts::checkpoints;
use mcts::games::ncube::{Cube2, Cube4, Cube5, FreeCube4, SliceCube3, StickerCube};
use mcts::games::rubiks_cube::RubiksCube;
use mcts::inference::BatchEvaluator;
use mcts::mcts::Distance;
use mcts::nn::AlphaZeroNetConfig;
use mcts::training::AlphaZeroTrainer;

/// Scramble depths measured, as far as `depth` reaches, and cubes per depth.
const MEASURED: [usize; 10] = [4, 8, 12, 16, 20, 25, 30, 40, 50, 60];
const HELD_OUT: usize = 512;

fn main() {
    if let Err(e) = run() {
        eprintln!("❌ {e}");
        std::process::exit(1);
    }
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

fn run() -> Result<(), String> {
    let args = Args(std::env::args().skip(1).collect());
    match args.get("cube", 4)? {
        2 => fit::<Cube2, 24, 144, 6>(args),
        3 if args.get("slices", 1)? != 0 => fit::<SliceCube3, 54, 324, 18>(args),
        3 => fit::<RubiksCube, 54, 324, 12>(args),
        4 if args.get("slices", 1)? == 0 => fit::<FreeCube4, 96, 576, 18>(args),
        4 => fit::<Cube4, 96, 576, 24>(args),
        5 => fit::<Cube5, 150, 900, 30>(args),
        n => Err(format!("cube={n}: sizes 2 to 5 are built in")),
    }
}

/// The solved cube after `depth` quarter turns out of `moves`, drawn as [`StickerCube::scramble_with`]
/// draws them, and the last of them.
fn scrambled<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    moves: &[u8],
    depth: usize,
    rng: &mut SmallRng,
) -> ([u8; S], u8) {
    let (mut stickers, mut last, mut before) = (C::solved(), None, None);
    for _ in 0..depth {
        let mv = loop {
            let mv = moves[rng.random_range(0..moves.len())];
            if last != Some(mv ^ 1) && !(last == Some(mv) && before == Some(mv)) {
                break mv;
            }
        };
        stickers = C::turn(&stickers, mv);
        (before, last) = (last, Some(mv));
    }
    (stickers, last.expect("a scramble has at least one turn"))
}

/// The turns of a scramble: the cube's free turns, or all of them.
fn turns<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(free: bool) -> Vec<u8> {
    if free { C::free_moves() } else { (0..P as u8).collect() }
}

/// The training batches of one cube size: scrambles of `1..=depth` turns, each labelled with the
/// move that undoes its last turn and, with a `scale`, the value of its depth.
struct Scrambles<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize> {
    moves: Vec<u8>,
    depth: usize,
    scale: Option<Distance>,
    states: Vec<[f32; I]>,
    policies: Vec<[f32; P]>,
    values: Vec<f32>,
    cube: std::marker::PhantomData<C>,
}

impl<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize> Scrambles<C, S, I, P> {
    fn new(free: bool, depth: usize, scale: Option<Distance>, batch: usize) -> Self {
        let (states, policies, values) = (vec![[0.0; I]; batch], vec![[0.0; P]; batch], vec![0.0; batch]);
        let moves = turns::<C, S, I, P>(free);
        Self { moves, depth, scale, states, policies, values, cube: std::marker::PhantomData }
    }
}

/// Batches of new training positions of some cube size, flat: states, policies and values.
trait Batches {
    fn next(&mut self, rng: &mut SmallRng) -> [&[f32]; 3];
}

impl<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize> Batches for Scrambles<C, S, I, P> {
    fn next(&mut self, rng: &mut SmallRng) -> [&[f32]; 3] {
        for ((state, policy), value) in self.states.iter_mut().zip(&mut self.policies).zip(&mut self.values) {
            let depth = rng.random_range(1..=self.depth);
            let (cube, last) = scrambled::<C, S, I, P>(&self.moves, depth, rng);
            C::encode_stickers(&cube, state);
            policy.fill(0.0);
            policy[usize::from(last ^ 1)] = 1.0;
            *value = self.scale.map_or(f32::NAN, |scale| scale.value(depth as u32));
        }
        [self.states.as_flattened(), self.policies.as_flattened(), &self.values]
    }
}

/// The shares of `mix=<size>:<share>,…` and the batches of those sizes, which `trainer` then
/// trains on too: scrambles as deep as the run's own, at most the size's longest solution where
/// that is known (14 turns on the 2×2×2, where deeper scrambles are no farther from solved).
fn practice<const I: usize, const P: usize>(
    mix: &str,
    trainer: &mut AlphaZeroTrainer<I, P, 1>,
    free: bool,
    depth: usize,
    scale: Option<Distance>,
    batch: usize,
) -> Result<Vec<(f64, Box<dyn Batches>)>, String> {
    let device = [trainer.device()];
    let mut sizes: Vec<(f64, Box<dyn Batches>)> = Vec::new();
    for part in mix.split(',').filter(|part| !part.trim().is_empty()) {
        let bad = || format!("mix: '{part}' is not <size>:<share>");
        let (size, share) = part.split_once(':').ok_or_else(bad)?;
        let size: usize = size.trim().parse().map_err(|_| bad())?;
        let share: f64 = share.trim().parse().map_err(|_| bad())?;
        let err = |e: candle_core::Error| e.to_string();
        sizes.push((share, match size {
            2 => {
                trainer.build_inference_service_for_cube::<144, 6>(2, batch, &device).map_err(err)?;
                Box::new(Scrambles::<Cube2, 24, 144, 6>::new(free, depth.min(14), scale, batch))
            }
            3 => {
                trainer.build_inference_service_for_cube::<324, 18>(3, batch, &device).map_err(err)?;
                Box::new(Scrambles::<SliceCube3, 54, 324, 18>::new(free, depth, scale, batch))
            }
            n => return Err(format!("mix: no {n}-cube beside the run's own (2 and 3 are built in)")),
        }));
    }
    if sizes.iter().map(|(share, _)| share).sum::<f64>() >= 1.0 {
        return Err("mix: the shares leave nothing for the run's own cube".into());
    }
    Ok(sizes)
}

fn fit<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(args: Args) -> Result<(), String> {
    let model: String = args.get("model", String::new())?;
    let save: String = args.get("save", String::new())?;
    let (depth, minutes): (usize, f64) = (args.get("depth", 40)?, args.get("minutes", 60.0)?);
    let snapshot: f64 = args.get("snapshot", 0.0)?;
    let (lr, warmup): (f64, usize) = (args.get("lr", 1e-3)?, args.get("warmup", 0)?);
    let batch: usize = args.get("batch", 512)?;
    let (discount, with_value): (f32, bool) = (args.get("discount", 0.955)?, args.get::<u8>("value", 1)? != 0);
    let (seed, report): (u64, usize) = (args.get("seed", 1)?, args.get("report", 2000)?);
    if minutes > 0.0 && save.is_empty() {
        return Err("save=<name> is required".into());
    }
    let scale = Distance::Discount(discount);

    let device = NnDevice::best(if Backend::Tch.is_available() { Backend::Tch } else { Backend::Candle });
    let err = |e: candle_core::Error| e.to_string();
    let start = (!model.is_empty()).then(|| checkpoints::path(&model));
    let net = match &start {
        Some(path) => checkpoints::net_config::<C, I, P, 1>(path)?,
        None => {
            let name: String = args.get("net", "bricks".to_string())?;
            let preset = C::net_presets().into_iter().find(|(n, _)| *n == name);
            let preset = preset.ok_or_else(|| format!("net={name}: unknown"))?.1;
            let mut net = preset.with_size(args.get("blocks", 0)?, args.get("width", 0)?);
            let wanted: usize = args.get("filters", 0)?;
            if let AlphaZeroNetConfig::BrickNet { filters, .. } = &mut net
                && wanted > 0
            {
                *filters = wanted;
            }
            net
        }
    }
    .for_cube(C::SIZE);
    let mut trainer = AlphaZeroTrainer::<I, P, 1>::new(net, lr, 1e-4, device).map_err(err)?;
    if let Some(path) = &start {
        trainer.load_checkpoint(path).map_err(err)?;
    }
    let service = trainer.build_inference_service(1024, &device.replicas(1)).map_err(err)?;
    let free = args.get::<u8>("free_scrambles", 1)? != 0;
    let moves = turns::<C, S, I, P>(free);
    println!(
        "{device} · {net:?} · {} · scrambles of 1–{depth} of {} turns · lr {lr} · warmup {warmup} \
         · γ {discount}{}",
        start.as_ref().map_or("from scratch".to_string(), |p| format!("from {}", p.display())),
        moves.len(),
        if with_value { "" } else { " · policy only" },
    );

    let mut rng = SmallRng::seed_from_u64(0);
    let held_out: Vec<(usize, Vec<([u8; S], u8)>)> = MEASURED
        .iter()
        .filter(|&&d| d <= depth.max(MEASURED[4]))
        .map(|&d| (d, (0..HELD_OUT).map(|_| scrambled::<C, S, I, P>(&moves, d, &mut rng)).collect()))
        .collect();
    let measure = |label: String| -> Result<(), String> {
        AlphaZeroTrainer::publish(&service).map_err(err)?;
        let line: Vec<String> = held_out
            .iter()
            .map(|(d, cubes)| {
                let mut states = vec![[0.0; I]; cubes.len()];
                cubes.iter().zip(&mut states).for_each(|((cube, _), state)| C::encode_stickers(cube, state));
                let (mut p, mut v) = (vec![[0.0; P]; cubes.len()], vec![[0.0; 1]; cubes.len()]);
                service.evaluator().evaluate_batch(0, &states, &mut p, &mut v);
                let undone = cubes
                    .iter()
                    .zip(&p)
                    .filter(|((_, last), p)| {
                        let best = (0..P).max_by(|&a, &b| p[a].total_cmp(&p[b])).expect("a cube has moves");
                        best == usize::from(last ^ 1)
                    })
                    .count();
                let value = v.iter().map(|v| v[0]).sum::<f32>() / cubes.len() as f32;
                format!("{d}: {:.0}% {:.1}", 100.0 * undone as f32 / cubes.len() as f32, scale.moves(value))
            })
            .collect();
        println!("{label} · depth: undoes the last turn, value in moves · {}", line.join(" · "));
        Ok(())
    };
    measure("start".to_string())?;
    if minutes <= 0.0 {
        return Ok(());
    }

    let mut rng = SmallRng::seed_from_u64(seed);
    let (mut train_secs, mut step, mut next_snapshot) = (0.0, 0usize, snapshot);
    let (mut policy_loss, mut value_loss, mut since) = (0.0, 0.0, 0);
    let labels = with_value.then_some(scale);
    let mut own = Scrambles::<C, S, I, P>::new(free, depth, labels, batch);
    let mut others = practice(&args.get("mix", String::new())?, &mut trainer, free, depth, labels, batch)?;
    while train_secs < 60.0 * minutes {
        let t = Instant::now();
        step += 1;
        // The size of this step's batch: each other size by its share, else the run's own.
        let mut draw: f64 = rng.random();
        let other = others.iter_mut().find_map(|(share, size)| {
            draw -= *share;
            (draw < 0.0).then_some(size)
        });
        let is_own = other.is_none();
        let [states, policies, values] = match other {
            Some(size) => size.next(&mut rng),
            None => own.next(&mut rng),
        };
        if step <= warmup {
            trainer.set_learning_rate(lr * step as f64 / warmup as f64);
        }
        let m = trainer.train_step_flat(states, policies, values, batch).map_err(err)?;
        // The losses reported are those of the run's own cube.
        if is_own {
            policy_loss += f64::from(m.policy_loss);
            value_loss += f64::from(m.value_loss);
            since += 1;
        }
        train_secs += t.elapsed().as_secs_f64();
        if step.is_multiple_of(report) {
            let label = format!(
                "step {step} · {:.1} min · {:.1}M positions · policy loss {:.3} · value loss {:.4}",
                train_secs / 60.0,
                (step * batch) as f64 / 1e6,
                policy_loss / f64::from(since),
                value_loss / f64::from(since),
            );
            measure(label)?;
            (policy_loss, value_loss, since) = (0.0, 0.0, 0);
        }
        if snapshot > 0.0 && train_secs >= 60.0 * next_snapshot {
            let name = format!("{save}_m{:03}{}", next_snapshot as usize, checkpoints::EXTENSION);
            trainer.save_checkpoint(checkpoints::path(&name)).map_err(err)?;
            println!("💾 {name} · step {step}");
            next_snapshot += snapshot;
        }
    }
    let positions = (step * batch) as f64 / 1e6;
    measure(format!("end · step {step} · {:.1} min · {positions:.1}M positions", train_secs / 60.0))?;
    let name = format!("{save}{}", checkpoints::EXTENSION);
    trainer.save_checkpoint(checkpoints::path(&name)).map_err(err)?;
    println!("💾 {name}");
    Ok(())
}
