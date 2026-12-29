//! Benchmarks how well a trained cube network solves, with more search than training uses: the
//! MCTS of the evaluation at several simulation counts, and beam search over the network's value
//! ([`mcts::games::rubiks_beam`]) at several beam widths. Answers whether the search or the
//! network limits the solver; headless, e.g. as a Vertex AI job (see `docs/vertex-ai.md`).
//!
//! Every step solves `cubes` cubes at every scramble depth 1–`depths`, each within its round's
//! move budget (`2n + 10`), and scores them like the evaluation benchmark (`Σₙ p₁⋯pₙ`, see
//! [`RoundStats::benchmark`]). After every step the results so far are written to
//! `<out>.jsonl` in the checkpoint folder (`checkpoints/`, or `$MCTS_CHECKPOINT_DIR`), one JSON
//! record per step, so a cancelled job keeps the finished steps.
//!
//! Options (`key=value`):
//! - `cube=3` (`2` to `5`, see [`mcts::games::ncube`]); `slices`: as in `train_rubiks` (`1`: the 3x3x3 turns
//!   its middle layers too; `0`: the 4x4x4 without its `D`, `L` and `B` turns)
//! - `model=` (required): the network, a file in the checkpoint folder; a network that fits every
//!   size ([`mcts::nn::AlphaZeroNetConfig::BrickNet`]) may come from another cube
//! - `out=<model>_bench`: name of the results file
//! - `plan=mcts:100,mcts:400,mcts:1600,beam:1,beam:16,beam:256,beam:2048,mcts:6400`: the steps,
//!   in order; `mcts:<sims>[:<option>…]`, `solve:<sims>[:<option>…]` or `beam:<width>[:<ranking>]`.
//!   - `solve` searches like the beam: one tree per cube, no move played until the tree reaches
//!     a solved cube (which is then the solution) or has spent `sims` network evaluations (a
//!     failure; simulations that end in known terminal cubes cost none, at most `20 × sims` of
//!     them run). It takes the MCTS options below except `stop`, which it implies.
//!   - MCTS options change the evaluation's search: `c<c_init>` (PUCT exploration, default
//!     1.25), `cb<c_base>` (its growth with the visits, default 19652), `fpu<q>` (absolute
//!     first-play urgency, default 0) or `rfpu<reduction>` (relative), `mm` (MuZero's min-max
//!     normalisation of `Q` to `[0, 1]` by the values in the tree, see
//!     [`mcts::mcts::Puct::with_min_max`]),
//!     and for one-player puzzles `max` (back up the best value, choose moves by it, see
//!     [`mcts::mcts::Backup::Max`]), `log` (compare `Q` with exploration in moves to solved, see
//!     [`mcts::mcts::QScale::Moves`]; `c` and `rfpu` are then in moves) and `stop` (stop at the
//!     first solution found and play it out), and `pt<T>`: priors `∝ P^(1/T)` (policy temperature,
//!     default 1). E.g. `mcts:1600:max:log:c2:rfpu1:stop`, `solve:48000:pt0.5`.
//!   - Beam options: the ranking, `value` (the default), `policy`, `top<k>`, `mix<weight>` or
//!     `parent<weight>` (see [`mcts::games::rubiks_beam::BeamRanking`]); `mass<p>` (expand each
//!     cube's most likely moves up to prior mass `p`), `margin<δ>` (keep only cubes within `δ` of
//!     the step's best score, in log units) and `memory<n>` (remember the kept cubes of the latest
//!     `n` steps only), see [`BeamSearch`]; `views<k>` (search
//!     each cube in `k` of its 24 views, the whole cube turned and recoloured, and count it as solved
//!     by any). E.g. `beam:256:mix0.4:mass0.9:margin3`.
//! - All steps solve the same cubes. Each step records its network evaluations: requests to the
//!   inference service for MCTS, cubes ranked for beam search.
//! - `depths=16`, `cubes=128` (per depth), `seed=1`, `scramble=0` (`> 0`: instead, `cubes` cubes
//!   all scrambled with this many quarter turns, e.g. `scramble=100` for random cubes; each step
//!   then reports how many it solved), `turns=` (scramble with these turns and their inverses only,
//!   default all): `turns=U,R,F` turns only the outer layers, so that a bigger cube is scrambled
//!   like a 3x3x3; a turn may join several moves (`"turns=U 2U,R 2R,F 2F"`: a 4x4x4 as a 2x2x2);
//!   `tidy=0` (`1`: the network comes from a tidy-up run of `train_rubiks`, whose values have two
//!   bands, see [`mcts::mcts::Distance::Bands`]), `values=` (instead of a plan: the network's
//!   value of the cubes these moves lead to from solved, e.g. `"values=R,R U,R U R' U'"`),
//!   `budget_max=100` (the most moves a solution may take, up to 255; a cube scrambled with `n`
//!   turns gets `2n + 10` of them)
//! - compute: `backend=tch|candle`, `device=gpu|cpu`, `infer_batch=512` (MCTS), `beam_batch=8192`
//!   (positions per network call), `beam_children=262144` (new positions per beam step over all threads:
//!   each thread searches groups of about `beam_children / (moves × width × threads)` cubes),
//!   `threads=<cores>` (beam search threads; they share the network), `in_flight=0` (MCTS games
//!   at once, `0` = auto; lower it for many sims, each game's tree holds `16 × sims` nodes;
//!   `solve` steps default to 64)
//!
//! Run: `cargo run --release --features metal,tch --example bench_rubiks -- model=rubiks_vertex_run1.safetensors`

use std::collections::HashMap;
use std::path::Path;
use std::task::Poll;
use std::time::Instant;

use rand::prelude::{RngExt, SeedableRng, SmallRng};
use serde::Serialize;

use mcts::alphazero::{AlphaZeroGame, NnEvaluator};
use mcts::backend::{Backend, NnDevice};
use mcts::checkpoints;
use mcts::game::Game;
use mcts::games::ncube::{Cube2, Cube4, Cube5, FreeCube4, SliceCube3, StickerCube, sticker_geometry};
use mcts::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, beam_solve_many};
use mcts::games::rubiks_cube::{NO_MOVE, RoundGame, RoundStats, RubiksCube, RubiksSettings};
use mcts::hyperparams::AlphaZeroHyperparams;
use mcts::inference::{BatchEvaluator, InferenceService};
use mcts::matchup::{PollableSlot, run_parallel_games};
use mcts::mcts::{Backup, Distance, Fpu, MctsSearch, Puct, QScale};
use mcts::training::AlphaZeroTrainer;

const DEFAULT_PLAN: &str = "mcts:100,mcts:400,mcts:1600,beam:1,beam:16,beam:256,beam:2048,mcts:6400";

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

/// An MCTS step: the evaluation's search with `sims` per move (or per cube, `solver`) and these
/// changes.
#[derive(Clone, Copy, Debug, Default)]
struct MctsStep {
    solver: bool,
    sims: usize,
    c_init: Option<f32>,
    c_base: Option<f32>,
    fpu: Option<Fpu>,
    max: bool,
    log: bool,
    min_max: bool,
    stop: bool,
    policy_temperature: Option<f32>,
}

impl MctsStep {
    fn parse(solver: bool, sims: usize, options: &[&str]) -> Option<Self> {
        let mut step = Self { solver, sims, stop: solver, ..Self::default() };
        for option in options {
            let number = |prefix: &str| option.strip_prefix(prefix).and_then(|v| v.parse::<f32>().ok()).filter(|v| v.is_finite());
            if let Some(flag) = match *option {
                "max" => Some(&mut step.max),
                "log" => Some(&mut step.log),
                "mm" => Some(&mut step.min_max),
                "stop" => Some(&mut step.stop),
                _ => None,
            } {
                *flag = true;
            } else if let Some(v) = number("pt").filter(|&v| v > 0.0) {
                step.policy_temperature = Some(v);
            } else if let Some(v) = number("rfpu") {
                step.fpu = Some(Fpu::Relative(v));
            } else if let Some(v) = number("fpu") {
                step.fpu = Some(Fpu::Absolute(v));
            } else if let Some(v) = number("cb").filter(|&v| v > 0.0) {
                step.c_base = Some(v);
            } else if let Some(v) = number("c").filter(|&v| v > 0.0) {
                step.c_init = Some(v);
            } else {
                return None;
            }
        }
        Some(step)
    }

    fn name(self) -> String {
        let mut name = format!("{}:{}", if self.solver { "solve" } else { "mcts" }, self.sims);
        for (flag, word) in [(self.max, ":max"), (self.log, ":log"), (self.min_max, ":mm"), (self.stop && !self.solver, ":stop")] {
            if flag {
                name += word;
            }
        }
        if let Some(c) = self.c_init {
            name += &format!(":c{c}");
        }
        if let Some(c) = self.c_base {
            name += &format!(":cb{c}");
        }
        match self.fpu {
            Some(Fpu::Absolute(q)) => name += &format!(":fpu{q}"),
            Some(Fpu::Relative(r)) => name += &format!(":rfpu{r}"),
            None => {}
        }
        if let Some(t) = self.policy_temperature {
            name += &format!(":pt{t}");
        }
        name
    }

    /// The evaluation's hyperparameters with this step's `c_init` and FPU.
    fn hyperparams(self, cubes: usize) -> AlphaZeroHyperparams {
        let mut hp = RubiksCube::hyperparams();
        hp.eval_games = cubes;
        hp.eval_sims = self.sims;
        hp.c_init = self.c_init.unwrap_or(hp.c_init);
        hp.c_base = self.c_base.unwrap_or(hp.c_base);
        hp.fpu = self.fpu.unwrap_or(hp.fpu);
        hp
    }

    fn backup(self) -> Backup {
        if self.max { Backup::Max } else { Backup::Mean }
    }

    fn q_scale(self, distance: Distance) -> QScale {
        if self.log { QScale::Moves { distance } } else { QScale::Payoff }
    }
}

#[derive(Clone, Copy, Debug)]
enum Step {
    Mcts(MctsStep),
    /// Its `max_batch` is set when it runs. The number is how many views of each cube it searches.
    Beam(BeamSearch, usize),
}

impl Step {
    fn parse(word: &str) -> Result<Self, String> {
        let bad = || {
            format!(
                "plan step '{word}' is not mcts:<sims>[:<option>…], solve:<sims>[:<option>…] \
                 or beam:<width>[:<option>…]"
            )
        };
        let parts: Vec<&str> = word.split(':').collect();
        let n: usize = parts.get(1).and_then(|n| n.parse().ok()).filter(|&n| n > 0).ok_or_else(bad)?;
        match (parts[0], &parts[2..]) {
            ("mcts", options) => MctsStep::parse(false, n, options).map(Self::Mcts).ok_or_else(bad),
            ("solve", options) => MctsStep::parse(true, n, options).map(Self::Mcts).ok_or_else(bad),
            ("beam", options) => {
                let mut search = BeamSearch::new(n, BeamRanking::Value, 0);
                let mut views = 1;
                for option in options {
                    let number = |prefix| option.strip_prefix(prefix).and_then(|x| x.parse::<f32>().ok());
                    if let Some(mass) = number("mass").filter(|m| *m > 0.0 && *m <= 1.0) {
                        search.mass = mass;
                    } else if let Some(margin) = number("margin").filter(|m| *m >= 0.0) {
                        search.margin = margin;
                    } else if let Some(k) = option.strip_prefix("views") {
                        views = k.parse().ok().filter(|k| (1..=24).contains(k)).ok_or_else(bad)?;
                    } else if let Some(steps) = option.strip_prefix("memory") {
                        search.memory = steps.parse().ok().filter(|&n| n > 0).ok_or_else(bad)?;
                    } else {
                        search.ranking = option.parse()?;
                    }
                }
                Ok(Self::Beam(search, views))
            }
            _ => Err(bad()),
        }
    }

    fn name(self) -> String {
        match self {
            Self::Mcts(step) => step.name(),
            Self::Beam(search, views) => {
                let mut name = format!("beam:{}", search.width);
                if search.ranking != BeamRanking::Value {
                    name += &format!(":{}", search.ranking);
                }
                if search.mass < 1.0 {
                    name += &format!(":mass{}", search.mass);
                }
                if search.margin.is_finite() {
                    name += &format!(":margin{}", search.margin);
                }
                if search.memory != usize::MAX {
                    name += &format!(":memory{}", search.memory);
                }
                if views > 1 {
                    name += &format!(":views{views}");
                }
                name
            }
        }
    }
}

/// One step's result, a line of `<out>.jsonl`.
#[derive(Serialize)]
struct StepRecord {
    step: String,
    model: String,
    secs: f64,
    /// Network evaluations: requests to the inference service (MCTS) or cubes ranked (beam).
    evaluations: u64,
    stats: RoundStats,
    /// Beam steps: per view the moves of each cube's solution, `null` where it found none.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    solutions: Vec<Vec<Option<usize>>>,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("❌ {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = Args(std::env::args().skip(1).collect());
    match args.get("cube", 3)? {
        2 => bench::<Cube2, 24, 144, 6>(args),
        3 if args.get("slices", 0)? != 0 => bench::<SliceCube3, 54, 324, 18>(args),
        3 => bench::<RubiksCube, 54, 324, 12>(args),
        4 if args.get("slices", 1)? == 0 => bench::<FreeCube4, 96, 576, 18>(args),
        4 => bench::<Cube4, 96, 576, 24>(args),
        5 => bench::<Cube5, 150, 900, 30>(args),
        n => Err(format!("cube={n}: sizes 2 to 5 are built in")),
    }
}

fn bench<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(args: Args) -> Result<(), String> {
    let model: String = args.get("model", String::new())?;
    if model.is_empty() {
        return Err("model=<checkpoint> is required".into());
    }
    let out: String = args.get("out", format!("{}_bench", model.trim_end_matches(checkpoints::EXTENSION)))?;
    let out = checkpoints::sanitize_name(&out).ok_or("invalid out name")?.trim_end_matches(checkpoints::EXTENSION).to_string();
    let model = checkpoints::sanitize_name(&model).ok_or("invalid model name")?;
    let plan: Vec<Step> = args.get("plan", DEFAULT_PLAN.to_string())?.split(',').map(Step::parse).collect::<Result<_, _>>()?;
    let scramble: u8 = args.get("scramble", 0)?;
    let depths: u8 = if scramble > 0 { 1 } else { args.get("depths", 16)? };
    let cubes: usize = args.get("cubes", 128)?;
    let seed: u64 = args.get("seed", 1)?;
    let infer_batch: usize = args.get("infer_batch", 512)?;
    let beam_batch: usize = args.get("beam_batch", 8192)?;
    let beam_children: usize = args.get("beam_children", 1 << 18)?;
    let threads: usize = args.get("threads", std::thread::available_parallelism().map_or(4, |n| n.get()))?;
    let in_flight: usize = args.get("in_flight", 0)?;
    let default_backend = if Backend::Tch.is_available() { "tch" } else { "candle" };
    let backend = Backend::parse(&args.get("backend", default_backend.to_string())?)
        .filter(|b| b.is_available())
        .ok_or("backend not available (tch needs --features tch)")?;
    let device = if args.get("device", "gpu".to_string())? == "cpu" { NnDevice::cpu(backend) } else { NnDevice::best(backend) };

    let path = checkpoints::path(&model);
    let net = checkpoints::net_config::<C, I, P, 1>(&path)?.for_cube(C::SIZE);
    let err = |e: candle_core::Error| e.to_string();
    let mut trainer = AlphaZeroTrainer::<I, P, 1>::new(net, 1e-3, 1e-4, device).map_err(err)?;
    trainer.load_checkpoint(&path).map_err(err)?;
    let service = trainer.build_inference_service(infer_batch, &device.replicas(1)).map_err(err)?;
    println!("{device} · {net:?}");
    let turns: Vec<Vec<u8>> = match args.get("turns", String::new())?.as_str() {
        "" => Vec::new(),
        list => list.split(',').map(C::parse_moves).collect::<Result<_, _>>()?,
    };
    let values: String = args.get("values", String::new())?;
    if !values.is_empty() {
        let turned = |moves: Vec<u8>| moves.iter().fold(C::solved(), |cube, &mv| C::turn(&cube, mv));
        let cubes: Vec<[u8; S]> = values.split(',').map(|moves| C::parse_moves(moves).map(turned)).collect::<Result<_, _>>()?;
        let mut states = vec![[0.0; I]; cubes.len()];
        cubes.iter().zip(&mut states).for_each(|(cube, state)| C::encode_stickers(cube, state));
        let (mut policies, mut value) = (vec![[0.0; P]; cubes.len()], vec![[0.0; 1]; cubes.len()]);
        service.evaluator().evaluate_batch(0, &states, &mut policies, &mut value);
        for ((moves, cube), value) in values.split(',').zip(&cubes).zip(&value) {
            println!("value {:+.3} · tidiness {:.3} · {}", value[0], C::tidiness(cube), moves.trim());
        }
        return Ok(());
    }
    let which = if scramble > 0 { format!("scrambled with {scramble} quarter turns") } else { format!("at depths 1–{depths}") };
    println!("📦 {} · {cubes} cubes {which} · plan {}", path.display(), plan.iter().map(|s| s.name()).collect::<Vec<_>>().join(", "));

    let budget_max: u8 = args.get("budget_max", RoundGame::default().max_moves)?;
    let tidy = args.get::<u8>("tidy", 0)? != 0;
    let rounds = RoundGame { max_rounds: depths, max_moves: budget_max, tidy, ..RoundGame::default() };
    let settings = RubiksSettings { rounds, ..RubiksSettings::default() }.sanitized();
    let rounds = settings.rounds;
    let depths = rounds.max_rounds as usize;

    // Every step solves the same cubes, cube `i` at depth `i % depths + 1` (as `RoundStats::benchmark` counts).
    let mut rng = SmallRng::seed_from_u64(seed);
    let scrambled = |i: usize| if scramble > 0 { scramble as usize } else { i % depths + 1 };
    let cubes_list: Vec<Game<C, 1>> = (0..cubes * depths)
        .map(|i| match &turns[..] {
            [] => rounds.round(scrambled(i), &mut rng),
            turns => C::game(scramble_with::<C, S, I, P>(turns, scrambled(i), &mut rng), rounds.move_budget(scrambled(i)) as usize),
        })
        .collect();
    let tasks: Vec<BeamTask<S>> = cubes_list
        .iter()
        .enumerate()
        .map(|(i, g)| BeamTask { stickers: C::stickers(g), budget: rounds.move_budget(scrambled(i)) as usize })
        .collect();

    let records_path = checkpoints::path(&format!("{out}.jsonl"));
    let mut records: Vec<StepRecord> = Vec::new();
    for (i, &step) in plan.iter().enumerate() {
        println!("=== {} ({}/{})", step.name(), i + 1, plan.len());
        let t = Instant::now();
        let (stats, evaluations, solutions) = match step {
            Step::Mcts(mcts) if mcts.solver => {
                service.reset_stats();
                let in_flight = if in_flight > 0 { in_flight } else { 64 };
                let step_seed = seed * 1_000_003 + i as u64;
                let solutions =
                    solve_with_mcts(&service, &settings, mcts, &cubes_list, threads, in_flight, step_seed);
                (solve_stats(&solutions, cubes, depths), service.dedup_counts().0, Vec::new())
            }
            Step::Mcts(mcts) => {
                let config = settings
                    .eval_config(&mcts.hyperparams(cubes), seed * 1_000_003 + i as u64)
                    .with_games_in_flight(in_flight)
                    .with_backup(mcts.backup())
                    .with_q_scale(mcts.q_scale(settings.distance()))
                    .with_q_min_max(mcts.min_max)
                    .with_stop_at_solution(mcts.stop)
                    .with_policy_temperature(mcts.policy_temperature.unwrap_or(1.0));
                service.reset_stats();
                let stats = settings.evaluate_cubes(&service, &config, &cubes_list);
                (stats, service.dedup_counts().0, Vec::new())
            }
            Step::Beam(search, views) => {
                // About `beam_children` new cubes per step over all threads, so memory stays bounded.
                let group = (beam_children / ((P - 1) * search.width * threads)).max(1);
                let search = BeamSearch { max_batch: beam_batch, distance: settings.distance(), ..search };
                // Per view each cube's solution; a cube counts as solved by its shortest solution of any view.
                let mut by_view: Vec<Vec<Option<usize>>> = Vec::new();
                let mut evaluations = 0;
                let all_views = if views > 1 { Some(Views::<S>::new::<C, I, P>()?) } else { None };
                for view in 0..views {
                    let seen = |t: &BeamTask<S>| BeamTask {
                        stickers: all_views.as_ref().map_or(t.stickers, |v| v.apply(view, &t.stickers)),
                        ..*t
                    };
                    let seen: Vec<BeamTask<S>> = tasks.iter().map(seen).collect();
                    let (found, n) =
                        beam_solve_many::<C, _, _, _, _>(service.evaluator(), &seen, search, group, threads, None);
                    evaluations += n;
                    let mut moves = vec![None; tasks.len()];
                    found.into_iter().for_each(|(cube, solution)| moves[cube] = solution.map(|s| s.len()));
                    by_view.push(moves);
                    if views > 1 {
                        // Per view, so that a run cut short keeps what it measured.
                        println!("   {}", views_report(&by_view));
                    }
                }
                let shortest = |cube: usize| by_view.iter().filter_map(|moves| moves[cube]).min();
                let solutions: Vec<Option<usize>> = (0..tasks.len()).map(shortest).collect();
                (solve_stats(&solutions, cubes, depths), evaluations, by_view)
            }
        };
        let secs = t.elapsed().as_secs_f64();
        let result = if scramble > 0 {
            format!("solved {}/{cubes}", stats.solved[0])
        } else {
            format!("score {:.2} ± {:.2} · best round {}", stats.score, stats.score_stderr, stats.best_round)
        };
        println!(
            "   {}: {result} · {secs:.0} s · {:.1}M evaluations ({:.0}k per cube)\n{}",
            step.name(),
            evaluations as f64 / 1e6,
            evaluations as f64 / 1e3 / cubes_list.len() as f64,
            stats.table()
        );
        records.push(StepRecord { step: step.name(), model: model.clone(), secs, evaluations, stats, solutions });
        write_records(&records_path, &records).map_err(|e| format!("{}: {e}", records_path.display()))?;
    }
    println!("Results: {}", records_path.display());
    Ok(())
}

/// A cube scrambled with `depth` of `turns` (each a sequence of moves) or their inverses, never
/// undoing the last one.
fn scramble_with<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    turns: &[Vec<u8>],
    depth: usize,
    rng: &mut SmallRng,
) -> [u8; S] {
    loop {
        let (mut stickers, mut last) = (C::solved(), None);
        for _ in 0..depth {
            let (turn, inverse) = loop {
                let next = (rng.random_range(0..turns.len()), rng.random_bool(0.5));
                if last != Some((next.0, !next.1)) {
                    break next;
                }
            };
            let turned = |cube, &mv: &u8| C::turn(&cube, if inverse { mv ^ 1 } else { mv });
            stickers = if inverse { turns[turn].iter().rev().fold(stickers, turned) } else { turns[turn].iter().fold(stickers, turned) };
            last = Some((turn, inverse));
        }
        if stickers != C::solved() {
            return stickers;
        }
    }
}

/// Benchmark statistics of solution lengths (`None`: unsolved) of the cubes, cube `i` at depth `i % depths + 1`.
/// The 24 views of a cube: the whole cube turned, its colours renamed so that the solved cube stays the solved
/// cube, and turned once more to where the moves hold it (one layer of every axis never turns). A turn of the
/// cube is one turn of its view, so a view is as far from solved as the cube; the network reads other stickers.
struct Views<const S: usize> {
    /// Where every sticker goes in each of the 24 whole-cube turns, the cube as it is first.
    turns: Vec<Vec<usize>>,
    /// The stickers no move moves.
    held: Vec<usize>,
    solved: [u8; S],
}

impl<const S: usize> Views<S> {
    fn new<C: StickerCube<S, I, P>, const I: usize, const P: usize>() -> Result<Self, String> {
        let at: HashMap<_, usize> = (0..S).map(|i| (sticker_geometry(C::SIZE, i), i)).collect();
        let quarter = |turn: fn([i8; 3]) -> [i8; 3]| -> Vec<usize> {
            (0..S).map(|i| sticker_geometry(C::SIZE, i)).map(|(pos, normal)| at[&(turn(pos), turn(normal))]).collect()
        };
        let quarters = [quarter(|v| [v[2], v[1], -v[0]]), quarter(|v| [v[0], -v[2], v[1]])];
        let mut turns: Vec<Vec<usize>> = vec![(0..S).collect()];
        let mut next = 0;
        while next < turns.len() {
            for quarter in &quarters {
                let then: Vec<usize> = turns[next].iter().map(|&to| quarter[to]).collect();
                if !turns.contains(&then) {
                    turns.push(then);
                }
            }
            next += 1;
        }
        let ids: [u8; S] = std::array::from_fn(|i| i as u8);
        let held = (0..S).filter(|&i| (0..P as u8).all(|mv| C::turn(&ids, mv)[i] == ids[i])).collect();
        let views = Self { turns, held, solved: C::solved() };
        // A view keeps the solved cube, and a turn of the cube is one turn of the view.
        let cube = (0..40u32).fold(views.solved, |s, i| C::turn(&s, ((i * 7 + i * i) % P as u32) as u8));
        for view in 0..views.turns.len() {
            let seen = |stickers: &[u8; S]| views.apply(view, stickers);
            let one_turn = |mv: u8| (0..P as u8).any(|other| seen(&C::turn(&cube, mv)) == C::turn(&seen(&cube), other));
            let keeps = S <= 256 && views.turns.len() == 24 && seen(&views.solved) == views.solved;
            if !keeps || !(0..P as u8).all(one_turn) {
                return Err(format!("view {view} of {} is not a view of the cube", views.turns.len()));
            }
        }
        Ok(views)
    }

    fn apply(&self, view: usize, stickers: &[u8; S]) -> [u8; S] {
        let turned = |cube: &[u8; S], to: &[usize]| {
            let mut after = [0; S];
            (0..S).for_each(|i| after[to[i]] = cube[i]);
            after
        };
        let to = &self.turns[view];
        let mut colors = [0; 256];
        (0..S).for_each(|i| colors[self.solved[i] as usize] = self.solved[to[i]]);
        let seen = turned(&stickers.map(|color| colors[color as usize]), to);
        let home = |cube: &[u8; S]| self.held.iter().all(|&i| cube[i] == self.solved[i]);
        self.turns.iter().map(|back| turned(&seen, back)).find(home).expect("a cube turns to where the moves hold it")
    }
}

/// Per view the cubes it solved, the cubes solved by any of the first views, and how often one view solves a cube
/// another failed on (over all ordered pairs).
fn views_report(solutions: &[Vec<Option<usize>>]) -> String {
    let solved: Vec<Vec<bool>> = solutions.iter().map(|view| view.iter().map(Option::is_some).collect()).collect();
    let cubes = solved[0].len();
    let per_view: Vec<usize> = solved.iter().map(|v| v.iter().filter(|&&s| s).count()).collect();
    let by_any: Vec<usize> =
        (1..=solved.len()).map(|k| (0..cubes).filter(|&c| solved[..k].iter().any(|v| v[c])).count()).collect();
    let (mut failed, mut rescued) = (0, 0);
    for (a, first) in solved.iter().enumerate() {
        for other in solved.iter().enumerate().filter(|&(b, _)| b != a).map(|(_, other)| other) {
            failed += first.iter().filter(|&&s| !s).count();
            rescued += first.iter().zip(other).filter(|&(&s, &o)| !s && o).count();
        }
    }
    let rescue = if failed > 0 { 100.0 * rescued as f64 / failed as f64 } else { 0.0 };
    format!(
        "views: solved {per_view:?} of {cubes} · by any of the first 1, 2, …: {by_any:?} · \
         a view solves {rescue:.1}% of another's failures"
    )
}

fn solve_stats(solutions: &[Option<usize>], cubes: usize, depths: usize) -> RoundStats {
    let (mut reached, mut solved, mut solve_moves) = (vec![0; depths], vec![0; depths], vec![0; depths]);
    for (i, solution) in solutions.iter().enumerate() {
        let d = i % depths;
        reached[d] += 1;
        if let Some(moves) = solution {
            solved[d] += 1;
            solve_moves[d] += moves;
        }
    }
    RoundStats::from_counts(cubes, reached, solved, solve_moves)
}

/// A cube searched by one MCTS tree until the tree reaches a solved cube or has spent its budget
/// of network evaluations.
struct SolveSlot<'a, C: AlphaZeroGame<I, P, 1>, E: BatchEvaluator<I, P, 1> + 'static, const I: usize, const P: usize> {
    search: MctsSearch<C, 1, Puct>,
    evaluator: NnEvaluator<'a, E, I, P, 1>,
    budget: u64,
    /// The evaluator's count when this cube started.
    start: u64,
}

impl<C: AlphaZeroGame<I, P, 1, Move = u8>, E: BatchEvaluator<I, P, 1> + 'static, const I: usize, const P: usize> SolveSlot<'_, C, E, I, P> {
    /// Simulations run between checks of the budget.
    const CHUNK: usize = 64;

    fn begin(&mut self, cube: Game<C, 1>) {
        self.search.reset(cube, NO_MOVE);
        self.start = self.evaluator.evaluations();
    }
}

impl<C: AlphaZeroGame<I, P, 1, Move = u8>, E: BatchEvaluator<I, P, 1> + 'static, const I: usize, const P: usize> PollableSlot
    for SolveSlot<'_, C, E, I, P>
{
    /// The solution's length, if the tree found one.
    type Output = Option<usize>;

    fn poll_step(&mut self) -> Poll<Option<usize>> {
        loop {
            let spent = self.evaluator.evaluations() - self.start;
            let simulations = u64::from(self.search.tree().root().payload.visits);
            if self.search.solution().len() > 0 || spent >= self.budget || simulations >= 20 * self.budget {
                return Poll::Ready(Some(self.search.solution().len()).filter(|&n| n > 0));
            }
            if self.search.poll_simulations(Self::CHUNK, &mut self.evaluator).is_pending() {
                return Poll::Pending;
            }
        }
    }

    fn notify_pending(&mut self) {
        self.evaluator.notify();
    }
}

/// The `solve` steps: every cube searched by its own tree (see [`SolveSlot`]), `in_flight` at once.
fn solve_with_mcts<C, E, const S: usize, const I: usize, const P: usize>(
    service: &InferenceService<E, I, P, 1>,
    settings: &RubiksSettings,
    step: MctsStep,
    cubes: &[Game<C, 1>],
    threads: usize,
    in_flight: usize,
    seed: u64,
) -> Vec<Option<usize>>
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1> + 'static,
{
    let hp = step.hyperparams(0);
    let puct = Puct::new(hp.c_base, hp.c_init)
        .with_fpu(hp.fpu)
        .with_q_scale(step.q_scale(settings.distance()))
        .with_min_max(step.min_max);
    // Simulations expand one cube each, into at most `P` nodes; at most `20 × sims` run (most end
    // in terminal cubes, which expand nothing), and nothing is reused.
    let arena = P * (step.sims + SolveSlot::<C, E, I, P>::CHUNK) + 1;
    let workers = threads.min(in_flight).max(1);
    let finished = run_parallel_games(
        cubes.len(),
        None,
        workers,
        in_flight.div_ceil(workers),
        |_| Vec::new(),
        |_, _, cube| {
            let mut slot = SolveSlot {
                search: MctsSearch::new(cubes[cube].clone(), NO_MOVE, puct, arena, seed ^ cube as u64)
                    .with_distance(settings.distance())
                    .with_backup(step.backup())
                    .with_stop_at_solution(true),
                evaluator: NnEvaluator::new(service, seed ^ (cube as u64).rotate_left(32))
                    .with_policy_temperature(step.policy_temperature.unwrap_or(1.0)),
                budget: step.sims as u64,
                start: 0,
            };
            slot.begin(cubes[cube].clone());
            slot
        },
        |_, slot, cube| slot.begin(cubes[cube].clone()),
        |found: &mut Vec<(usize, Option<usize>)>, cube, solution| found.push((cube, solution)),
    );
    let mut solutions = vec![None; cubes.len()];
    for (cube, solution) in finished.into_iter().flatten() {
        solutions[cube] = solution;
    }
    solutions
}

/// Rewrites the records whole via a temporary file (storage like Cloud Storage FUSE cannot append).
fn write_records(path: &Path, records: &[StepRecord]) -> std::io::Result<()> {
    let mut text = String::new();
    for r in records {
        text.push_str(&serde_json::to_string(r).map_err(std::io::Error::other)?);
        text.push('\n');
    }
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, text)?;
    std::fs::rename(&tmp, path)
}
