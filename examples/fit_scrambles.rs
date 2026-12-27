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
//!     [minutes=60] [snapshot=0] [mix=] [free_scrambles=1] [discount=0.955] [value=1] \
//!     [lr=0.001] [lr_end=<lr>] [warmup=0] [batch=512] [seed=1] [report=2000]
//! ```
//!
//! - **Positions.** A batch holds one position of each of `batch` cubes that walk away from solved
//!   one turn per batch, with the cube's free turns ([`StickerCube::free_moves`]) or with
//!   `free_scrambles=0` with all its turns (as `train_rubiks` and `bench_rubiks` scramble), and
//!   start again from solved after `depth` turns: every depth `1..=depth` equally often, at the
//!   cost of one turn per position. `value=0` trains the policy alone.
//! - **Several sizes.** `mix=2:0.05,3:0.3` gives the 2×2×2 and the 3×3×3 those shares of the
//!   batches and the run's own cube the rest (one network for all of them, as `train_rubiks mix=`;
//!   a brick network with libtorch). A size beside the run's own has its own depth and value
//!   scale, see [`beside`].
//! - **Network.** `blocks`, `width` and `filters` resize a new network (`0` keeps the preset's
//!   size): the residual tower, and for a brick network its weighted sums over the bricks.
//! - **Learning rate.** From `lr` to `lr_end` over the run's `minutes`, by the same factor per
//!   minute; over the first `warmup` steps of a start it rises from 0.
//! - **Records.** Every `report` steps it measures every size on fixed scrambles at fixed depths
//!   (how often the likeliest move undoes the last turn, and the mean value in moves), saves
//!   `<save>.safetensors` and adds a line to `<save>.scrambles.jsonl`. Every `snapshot` minutes it
//!   saves `<save>_m<minutes>.safetensors`. All in the checkpoint folder.
//! - **Stopping and going on.** A start with the `save` of a run that has records continues it:
//!   weights, steps and minutes (the optimizer starts anew, so give it a `warmup`). While it
//!   runs, `<save>.control` is read at its start and at every report: `key=value` options separated by whitespace,
//!   `#` begins a comment. `stop=1` ends the run after that report, `lr=` holds the learning rate
//!   at a value, `mix=` changes the shares (not which sizes there are). An option taken out of
//!   the file is back at its command-line value.
//! - `minutes=0` only measures `model`.

use std::path::Path;
use std::time::Instant;

use rand::RngExt;
use rand::prelude::{SeedableRng, SmallRng};
use serde::{Deserialize, Serialize};

use mcts::backend::{Backend, NetEvaluator, NnDevice};
use mcts::checkpoints;
use mcts::games::ncube::{Cube2, Cube4, Cube5, FreeCube4, SliceCube3, StickerCube};
use mcts::games::rubiks_cube::RubiksCube;
use mcts::inference::{BatchEvaluator, InferenceService};
use mcts::mcts::Distance;
use mcts::nn::AlphaZeroNetConfig;
use mcts::training::AlphaZeroTrainer;

/// Scramble depths measured, as far as `depth` reaches, and cubes per depth.
const MEASURED: [usize; 10] = [4, 8, 12, 16, 20, 25, 30, 40, 50, 60];
const HELD_OUT: usize = 512;
/// The file of a run's records, after its name.
const RECORDS: &str = ".scrambles.jsonl";
/// What a size's line of a report lists for each depth.
const DEPTHS: &str = "depth: undoes the last turn, value in moves";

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

/// The next turn of a scramble whose latest turns were `before` and then `last`: none that undoes
/// the last turn or turns one layer three times in a row (both shorter another way).
fn next_turn(moves: &[u8], last: Option<u8>, before: Option<u8>, rng: &mut SmallRng) -> u8 {
    loop {
        let mv = moves[rng.random_range(0..moves.len())];
        if last != Some(mv ^ 1) && !(last == Some(mv) && before == Some(mv)) {
            return mv;
        }
    }
}

/// A cube on its way from solved: its stickers, its turns so far and the latest two of them.
#[derive(Clone, Copy)]
struct Walk<const S: usize> {
    stickers: [u8; S],
    turns: usize,
    last: Option<u8>,
    before: Option<u8>,
}

impl<const S: usize> Walk<S> {
    fn new<C: StickerCube<S, I, P>, const I: usize, const P: usize>() -> Self {
        Self { stickers: C::solved(), turns: 0, last: None, before: None }
    }

    /// One more turn out of `moves`, from solved again after `depth` turns; returns the turn.
    fn turn<C: StickerCube<S, I, P>, const I: usize, const P: usize>(
        &mut self,
        moves: &[u8],
        depth: usize,
        rng: &mut SmallRng,
    ) -> u8 {
        if self.turns == depth {
            *self = Self::new::<C, I, P>();
        }
        let mv = next_turn(moves, self.last, self.before, rng);
        self.stickers = C::turn(&self.stickers, mv);
        (self.before, self.last, self.turns) = (self.last, Some(mv), self.turns + 1);
        mv
    }
}

/// The solved cube after `depth` quarter turns out of `moves`, and the last of them.
fn scrambled<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    moves: &[u8],
    depth: usize,
    rng: &mut SmallRng,
) -> ([u8; S], u8) {
    let mut walk = Walk::new::<C, I, P>();
    let last = (0..depth).map(|_| walk.turn::<C, I, P>(moves, depth, rng)).last();
    (walk.stickers, last.expect("a scramble has at least one turn"))
}

/// The turns of a scramble: the cube's free turns, or all of them.
fn turns<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(free: bool) -> Vec<u8> {
    if free { C::free_moves() } else { (0..P as u8).collect() }
}

/// The depth and the value scale of the scrambles of a size trained beside the run's own: the
/// run's depth at most, and at most the size's longest solutions where they are known or close
/// (14 turns on the 2×2×2, where a deeper scramble is no farther from solved; 30 on the 3×3×3),
/// valued on `train_rubiks`' scale for those sizes.
fn beside(size: usize, depth: usize) -> Result<(usize, Distance), String> {
    match size {
        2 => Ok((depth.min(14), Distance::Discount(0.9))),
        3 => Ok((depth.min(30), Distance::Discount(0.9))),
        n => Err(format!("mix: no {n}-cube beside the run's own (2 and 3 are built in)")),
    }
}

/// The network on fixed scrambles of one depth.
#[derive(Serialize, Deserialize)]
struct AtDepth {
    depth: usize,
    /// The share of the cubes whose likeliest move undoes the last turn.
    undone: f32,
    /// The mean value, in moves to solved.
    moves: f32,
}

/// One cube size of a run: its training batches, and the network measured on it.
trait Size {
    fn cube(&self) -> usize;

    /// A batch of new training positions, flat: states, policies and values.
    fn batch(&mut self, rng: &mut SmallRng) -> [&[f32]; 3];

    /// The trained weights on this size's fixed scrambles, depth by depth.
    fn measure(&self) -> Result<Vec<AtDepth>, String>;
}

/// The cubes of size `C` on their walks, each labelled with the move that undoes its last turn
/// and, with `labels`, the value of its depth; and fixed scrambles at the measured depths.
struct Scrambles<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize> {
    moves: Vec<u8>,
    depth: usize,
    scale: Distance,
    labels: bool,
    walks: Vec<Walk<S>>,
    states: Vec<[f32; I]>,
    policies: Vec<[f32; P]>,
    values: Vec<f32>,
    held_out: Vec<(usize, Vec<([u8; S], u8)>)>,
    service: InferenceService<NetEvaluator<I, P, 1>, I, P, 1>,
    cube: std::marker::PhantomData<C>,
}

impl<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize> Scrambles<C, S, I, P> {
    /// `batch` walks of up to `depth` turns, begun at depths spread evenly by `seed`.
    fn new(
        service: InferenceService<NetEvaluator<I, P, 1>, I, P, 1>,
        (free, depth, scale, labels): (bool, usize, Distance, bool),
        batch: usize,
        seed: u64,
    ) -> Self {
        let moves = turns::<C, S, I, P>(free);
        let mut rng = SmallRng::seed_from_u64(0);
        let held_out = MEASURED
            .iter()
            .filter(|&&d| d <= depth.max(MEASURED[4]))
            .map(|&d| (d, (0..HELD_OUT).map(|_| scrambled::<C, S, I, P>(&moves, d, &mut rng)).collect()))
            .collect();
        let mut rng = SmallRng::seed_from_u64(seed);
        let walks = (0..batch)
            .map(|_| {
                let mut walk = Walk::new::<C, I, P>();
                for _ in 0..rng.random_range(0..depth) {
                    walk.turn::<C, I, P>(&moves, depth, &mut rng);
                }
                walk
            })
            .collect();
        let (states, policies, values) = (vec![[0.0; I]; batch], vec![[0.0; P]; batch], vec![0.0; batch]);
        let cube = std::marker::PhantomData;
        Self { moves, depth, scale, labels, walks, states, policies, values, held_out, service, cube }
    }
}

impl<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize> Size for Scrambles<C, S, I, P> {
    fn cube(&self) -> usize {
        C::SIZE
    }

    fn batch(&mut self, rng: &mut SmallRng) -> [&[f32]; 3] {
        let labelled = self.states.iter_mut().zip(&mut self.policies).zip(&mut self.values);
        for (walk, ((state, policy), value)) in self.walks.iter_mut().zip(labelled) {
            let last = walk.turn::<C, I, P>(&self.moves, self.depth, rng);
            C::encode_stickers(&walk.stickers, state);
            policy.fill(0.0);
            policy[usize::from(last ^ 1)] = 1.0;
            *value = if self.labels { self.scale.value(walk.turns as u32) } else { f32::NAN };
        }
        [self.states.as_flattened(), self.policies.as_flattened(), &self.values]
    }

    fn measure(&self) -> Result<Vec<AtDepth>, String> {
        self.service.evaluator().sync_workers().map_err(|e| e.to_string())?;
        let at_depth = |(depth, cubes): &(usize, Vec<([u8; S], u8)>)| {
            let mut states = vec![[0.0; I]; cubes.len()];
            cubes.iter().zip(&mut states).for_each(|((cube, _), state)| C::encode_stickers(cube, state));
            let (mut p, mut v) = (vec![[0.0; P]; cubes.len()], vec![[0.0; 1]; cubes.len()]);
            self.service.evaluator().evaluate_batch(0, &states, &mut p, &mut v);
            let undoes = |((_, last), p): &(&([u8; S], u8), &[f32; P])| {
                let best = (0..P).max_by(|&a, &b| p[a].total_cmp(&p[b])).expect("a cube has moves");
                best == usize::from(last ^ 1)
            };
            let undone = cubes.iter().zip(&p).filter(undoes).count() as f32 / cubes.len() as f32;
            let value = v.iter().map(|v| v[0]).sum::<f32>() / cubes.len() as f32;
            AtDepth { depth: *depth, undone, moves: self.scale.moves(value) }
        };
        Ok(self.held_out.iter().map(at_depth).collect())
    }
}

/// The share of the batches of each of `sizes` by `mix=<size>:<share>,…`: the run's own cube,
/// the first, has what the others leave; a size not named has none.
fn shares(mix: &str, sizes: &[Box<dyn Size>]) -> Result<Vec<f64>, String> {
    let mut shares = vec![0.0; sizes.len()];
    for (size, share) in parse_mix(mix)? {
        let beside = sizes.iter().skip(1).position(|s| s.cube() == size);
        shares[1 + beside.ok_or_else(|| format!("mix: the run has no {size}-cube beside its own"))?] = share;
    }
    shares[0] = 1.0 - shares.iter().sum::<f64>();
    if shares[0] <= 0.0 { Err("mix: the shares leave nothing for the run's own cube".into()) } else { Ok(shares) }
}

/// The sizes and shares of `mix=<size>:<share>,…`.
fn parse_mix(mix: &str) -> Result<Vec<(usize, f64)>, String> {
    let part = |part: &str| {
        let (size, share) = part.split_once(':')?;
        Some((size.trim().parse().ok()?, share.trim().parse().ok().filter(|share| (0.0..1.0).contains(share))?))
    };
    let parts = mix.split(',').filter(|part| !part.trim().is_empty());
    parts.map(|p| part(p).ok_or_else(|| format!("mix: '{p}' is not <size>:<share>"))).collect()
}

/// A size's part of a [`Record`].
#[derive(Serialize, Deserialize)]
struct SizeRecord {
    cube: usize,
    share: f64,
    /// Positions trained on since the run began.
    positions: u64,
    /// Mean losses of its batches since the last record (`None` without any).
    policy_loss: Option<f32>,
    value_loss: Option<f32>,
    depths: Vec<AtDepth>,
}

/// A line of `<save>.scrambles.jsonl`: the run when it was measured.
#[derive(Serialize, Deserialize)]
struct Record {
    step: usize,
    /// Training time so far.
    minutes: f64,
    learning_rate: f64,
    sizes: Vec<SizeRecord>,
}

impl Record {
    fn print(&self, label: &str) {
        let positions = self.sizes.iter().map(|s| s.positions).sum::<u64>() as f64 / 1e6;
        println!("{label} · {:.1} min · {positions:.1}M positions · lr {:.2e}", self.minutes, self.learning_rate);
        for size in &self.sizes {
            let n = size.cube;
            let losses = size.policy_loss.zip(size.value_loss);
            let losses = losses.map(|(p, v)| format!("policy loss {p:.3} · value loss {v:.4} · "));
            let losses = losses.unwrap_or_default();
            let depths = size.depths.iter().map(|d| format!("{}: {:.0}% {:.1}", d.depth, 100.0 * d.undone, d.moves));
            let depths = depths.collect::<Vec<_>>().join(" · ");
            let share = 100.0 * size.share;
            println!("  {n}×{n}×{n} · {share:.0}% · {losses}{DEPTHS} · {depths}");
        }
    }
}

/// The records of the run saved as `save`, as they stand in its file, and the last of them.
fn records(save: &str) -> (String, Option<Record>) {
    let text = std::fs::read_to_string(checkpoints::path(&format!("{save}{RECORDS}"))).unwrap_or_default();
    let last = text.lines().rfind(|line| !line.trim().is_empty()).and_then(|line| serde_json::from_str(line).ok());
    (text, last)
}

/// Writes `text` to a file beside `path` that then replaces it, so that a reader never sees half
/// a file (and whole, since storage like Cloud Storage FUSE cannot append).
fn write_whole(path: &Path, text: &str) -> Result<(), String> {
    let beside = path.with_extension("tmp");
    std::fs::write(&beside, text).and_then(|()| std::fs::rename(&beside, path)).map_err(|e| e.to_string())
}

/// Where a run stands: its steps and training seconds, and for each size the positions it was
/// trained on and, since the last record, the sums of its policy and value losses and its batches.
struct Progress {
    step: usize,
    secs: f64,
    positions: Vec<u64>,
    losses: Vec<[f64; 3]>,
}

impl Progress {
    /// Of a new run, or where `record` left the run of `sizes`.
    fn new(record: Option<&Record>, sizes: &[Box<dyn Size>]) -> Self {
        let trained = |size: &Box<dyn Size>| record?.sizes.iter().find(|s| s.cube == size.cube()).map(|s| s.positions);
        Self {
            step: record.map_or(0, |r| r.step),
            secs: record.map_or(0.0, |r| 60.0 * r.minutes),
            positions: sizes.iter().map(|size| trained(size).unwrap_or(0)).collect(),
            losses: vec![[0.0; 3]; sizes.len()],
        }
    }

    /// The run measured now on `sizes` with their shares `share`, at `learning_rate`.
    fn record(&self, sizes: &[Box<dyn Size>], share: &[f64], learning_rate: f64) -> Result<Record, String> {
        let size = |(i, size): (usize, &Box<dyn Size>)| {
            let [policy, value, batches] = self.losses[i];
            let mean = |sum: f64| (batches > 0.0).then(|| (sum / batches) as f32);
            Ok(SizeRecord {
                cube: size.cube(),
                share: share[i],
                positions: self.positions[i],
                policy_loss: mean(policy),
                value_loss: mean(value),
                depths: size.measure()?,
            })
        };
        let sizes = sizes.iter().enumerate().map(size).collect::<Result<_, String>>()?;
        Ok(Record { step: self.step, minutes: self.secs / 60.0, learning_rate, sizes })
    }
}

/// What `<save>.control` changes while a run goes on.
struct Control {
    /// The learning rate held, in place of the planned one.
    lr: Option<f64>,
    share: Vec<f64>,
    stop: bool,
}

impl Control {
    /// The options in the file's `text`; without a `mix`, the command line's.
    fn parse(text: &str, mix: &str, sizes: &[Box<dyn Size>]) -> Result<Self, String> {
        let words = text.lines().flat_map(|line| line.split('#').next().unwrap_or("").split_whitespace());
        let options = Args(words.map(String::from).collect());
        let lr: f64 = options.get("lr", 0.0)?;
        let share = shares(&options.get("mix", mix.to_string())?, sizes)?;
        Ok(Self { lr: (lr > 0.0).then_some(lr), share, stop: options.get::<u8>("stop", 0)? != 0 })
    }
}

fn fit<C, const S: usize, const I: usize, const P: usize>(args: Args) -> Result<(), String>
where
    C: StickerCube<S, I, P> + 'static,
{
    let model: String = args.get("model", String::new())?;
    let save: String = args.get("save", String::new())?;
    let (depth, minutes): (usize, f64) = (args.get("depth", 40)?, args.get("minutes", 60.0)?);
    let snapshot: f64 = args.get("snapshot", 0.0)?;
    let (lr, warmup): (f64, usize) = (args.get("lr", 1e-3)?, args.get("warmup", 0)?);
    let lr_end: f64 = args.get("lr_end", lr)?;
    let batch: usize = args.get("batch", 512)?;
    let (discount, with_value): (f32, bool) = (args.get("discount", 0.955)?, args.get::<u8>("value", 1)? != 0);
    let (seed, report): (u64, usize) = (args.get("seed", 1)?, args.get("report", 2000)?);
    let mix: String = args.get("mix", String::new())?;
    if minutes > 0.0 && save.is_empty() {
        return Err("save=<name> is required".into());
    }
    let file = |ending: &str| checkpoints::path(&format!("{save}{ending}"));
    let (mut noted, last) = records(&save);
    let resumed = last.filter(|_| minutes > 0.0 && file(checkpoints::EXTENSION).exists());
    if resumed.is_some() && !model.is_empty() {
        return Err(format!("{save} has records and continues from its own weights: no model="));
    }

    let device = NnDevice::best(if Backend::Tch.is_available() { Backend::Tch } else { Backend::Candle });
    let err = |e: candle_core::Error| e.to_string();
    let start = match &resumed {
        Some(_) => Some(file(checkpoints::EXTENSION)),
        None => (!model.is_empty()).then(|| checkpoints::path(&model)),
    };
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

    // The sizes, the run's own first. A run that continues draws other scrambles than before.
    let free = args.get::<u8>("free_scrambles", 1)? != 0;
    let seed = seed.wrapping_add(resumed.as_ref().map_or(0, |r| r.step as u64));
    let service = trainer.build_inference_service(HELD_OUT, &[device]).map_err(err)?;
    let own = (free, depth, Distance::Discount(discount), with_value);
    let mut sizes: Vec<Box<dyn Size>> = vec![Box::new(Scrambles::<C, S, I, P>::new(service, own, batch, seed))];
    for (size, _) in parse_mix(&mix)? {
        let (depth, scale) = beside(size, depth)?;
        let of = (free, depth, scale, with_value);
        sizes.push(if size == 2 {
            let service = trainer.build_inference_service_for_cube::<144, 6>(2, HELD_OUT, &[device]).map_err(err)?;
            Box::new(Scrambles::<Cube2, 24, 144, 6>::new(service, of, batch, seed))
        } else {
            let service = trainer.build_inference_service_for_cube::<324, 18>(3, HELD_OUT, &[device]).map_err(err)?;
            Box::new(Scrambles::<SliceCube3, 54, 324, 18>::new(service, of, batch, seed))
        });
    }
    let mut run = Progress::new(resumed.as_ref(), &sizes);
    let began = run.step;
    println!(
        "{device} · {net:?} · {} · scrambles of 1–{depth} of {} turns · batch {batch} · lr {lr} to {lr_end} \
         · warmup {warmup} · γ {discount}{}",
        match (&resumed, &start) {
            (Some(_), _) => format!("resuming {save} at step {began}"),
            (None, Some(path)) => format!("from {}", path.display()),
            (None, None) => "from scratch".to_string(),
        },
        turns::<C, S, I, P>(free).len(),
        if with_value { "" } else { " · policy only" },
    );

    // The learning rate: the planned one or the one `held`, rising over the first steps of this start.
    let rate = |run: &Progress, held: Option<f64>| {
        let planned = lr * (lr_end / lr).powf((run.secs / (60.0 * minutes)).min(1.0));
        held.unwrap_or(planned) * ((run.step - began) as f64 / warmup.max(1) as f64).min(1.0)
    };
    // The control file's options, read anew when its text has changed; a file that does not parse
    // changes nothing.
    let (mut control, mut control_text) = (Control::parse("", &mix, &sizes)?, String::new());
    let mut read_control = |control: &mut Control, sizes: &[Box<dyn Size>]| {
        let text = std::fs::read_to_string(file(".control")).unwrap_or_default();
        if text != control_text {
            match Control::parse(&text, &mix, sizes) {
                Ok(changed) => {
                    *control = changed;
                    println!("control: {}", text.split_whitespace().collect::<Vec<_>>().join(" "));
                }
                Err(e) => println!("control: not applied, {e}"),
            }
            control_text = text;
        }
    };
    if resumed.is_none() {
        run.record(&sizes, &control.share, lr)?.print("start");
    }
    if minutes <= 0.0 {
        return Ok(());
    }
    read_control(&mut control, &sizes);

    let mut rng = SmallRng::seed_from_u64(seed);
    let snapshots_made = if snapshot > 0.0 { (run.secs / 60.0 / snapshot).floor() } else { f64::INFINITY };
    let mut next_snapshot = snapshot * (snapshots_made + 1.0);
    let mut note = |record: &Record| {
        noted += &serde_json::to_string(record).map_err(|e| e.to_string())?;
        noted.push('\n');
        write_whole(&file(RECORDS), &noted)
    };
    while run.secs < 60.0 * minutes && !control.stop {
        let t = Instant::now();
        run.step += 1;
        // The size of this step's batch, by the shares.
        let mut draw: f64 = rng.random();
        let by_share = |share: &f64| {
            draw -= share;
            draw < 0.0
        };
        let i = control.share.iter().position(by_share).unwrap_or(0);
        let learning_rate = rate(&run, control.lr);
        trainer.set_learning_rate(learning_rate);
        let [states, policies, values] = sizes[i].batch(&mut rng);
        let m = trainer.train_step_flat(states, policies, values, batch).map_err(err)?;
        run.positions[i] += batch as u64;
        let sums = [m.policy_loss, m.value_loss, 1.0].into_iter().zip(&mut run.losses[i]);
        sums.for_each(|(loss, sum)| *sum += f64::from(loss));
        run.secs += t.elapsed().as_secs_f64();
        if run.step.is_multiple_of(report) {
            let record = run.record(&sizes, &control.share, learning_rate)?;
            record.print(&format!("step {}", run.step));
            trainer.save_checkpoint(file(checkpoints::EXTENSION)).map_err(err)?;
            note(&record)?;
            run.losses.fill([0.0; 3]);
            read_control(&mut control, &sizes);
        }
        if run.secs >= 60.0 * next_snapshot {
            let name = format!("{save}_m{:04}{}", next_snapshot as usize, checkpoints::EXTENSION);
            trainer.save_checkpoint(checkpoints::path(&name)).map_err(err)?;
            println!("💾 {name} · step {}", run.step);
            next_snapshot += snapshot;
        }
    }
    if !run.step.is_multiple_of(report) {
        let record = run.record(&sizes, &control.share, rate(&run, control.lr))?;
        record.print(&format!("end · step {}", run.step));
        note(&record)?;
    }
    trainer.save_checkpoint(file(checkpoints::EXTENSION)).map_err(err)?;
    let stopped = if control.stop { " · stopped by the control file" } else { "" };
    println!("💾 {save}{}{stopped}", checkpoints::EXTENSION);
    Ok(())
}
