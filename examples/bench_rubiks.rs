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
//!     by any) or `tries<k>` (a cube's next view only while it is unsolved, up to `k`, see
//!     [`beam_solve_views`]). E.g. `beam:256:mix0.4:mass0.9:margin3`. To look into a search:
//!     `turns` (single turns only, the policy taken among them) or `turnsasgiven` (with the
//!     probabilities the policy gives them beside the sequences), for a network with sequences
//!     as moves; `nearest` (report where the searches without a solution came nearest to
//!     one, see [`nearest_report`]); and `endings` (a kept cube that one sequence on up to
//!     three bricks solves ends the search with it, see [`BeamSearch::endings`]: the commutators
//!     of parts up to `parts=3` moves between setups, up to `longest=14` moves in all; the
//!     report tells the kinds of sequences taken, the candidates for moves, see
//!     [`endings_report`]), or `endingsahead` (the same for every new cube of a step, before
//!     the ranking drops most of them: the table as a way to solve).
//! - A beam step records each solved cube's shortest solution (`paths` in the results file). With
//!   `tries<k>` and without views these are the cube's own moves; with `views<k>` they are turned
//!   back from the view that found them.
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
//!   `budget_max=100` (the most quarter turns a solution may take, up to 255; a cube scrambled
//!   with `n` turns gets `2n + 10` of them), `turn_limit=0` (`> 0`: every cube's limit in a beam
//!   step, also beyond 255), `walks=` (instead of a plan: what the network says
//!   of this many scrambles of single turns, at every depth up to `walk_depth=30` with the value
//!   scale `discount=0.9`: its value's error, how often it would undo the last turn, and the
//!   cross-entropy of that turn among the turns, so that networks with other moves compare;
//!   `walk_sequences=0`: this share of the steps is one of the cube's sequences in place of a
//!   turn, and the report also says how often the network would undo it, as its first choice
//!   among the sequences and among all moves)
//! - `sequence_moves=0` (`1`: the cubes from the 3x3x3 on with sequences of turns as moves too:
//!   those recorded in the model's file, see [`mcts::games::ncube`]; `2`: the same, and a model
//!   from before they were recorded has those of [`mcts::games::cube_sequences::chosen_words`];
//!   `add_sequences=`: more of them, without training, `<cube size>:<turns separated by dots>`,
//!   several separated by `/`; the cubes are scrambled with single turns all the same, and a
//!   solution's length and a cube's budget count a sequence's turns)
//! - `grow=<width>` in place of a plan: which sequence the cube lacks, as a run with `grow=1`
//!   asks at an epoch's end (see [`mcts::games::cube_growth`]): the cubes are solved by a beam
//!   of this width, ranked as `grow_ranking=policy`, that ends where it keeps a cube one known
//!   commutator solves (`grow_table=0`: without that, so that every turn of a path is the
//!   network's own); the paths of the searches, of the failed ones too, are read turn by turn
//!   for the stretches that change few bricks (of the `kinds=12` first the report says how many
//!   solutions and how many searches hold each, beside how many would with the same turns in
//!   other orders), with the rule's verdict (`grow_fail=0.05`, `grow_hits=10`, `grow_share=0.2`,
//!   `grow_most=0.5`, as in `train_rubiks`) and how often the paths take each sequence the cube
//!   has, beside its share of the walks (`sequence_share=0.15`) and what that would become
//! - `along=<width>` in place of a plan: what the policy says on the way of solutions, apart from
//!   what a search takes of it. The cubes are solved by a beam of this width (ranked as
//!   `grow_ranking=policy`), the network is asked on every cube of each solution, and per tenth
//!   of a solution's quarter turns the report says how much of the policy lies on sequences, how
//!   often its first choice is one, how often the search's move is one, and how often the
//!   search's move is the policy's first choice.
//! - instead of a plan, without a network:
//!   - `analyze=<results>`: what the solutions recorded in `<results>.jsonl` do on their way (see
//!     [`mcts::games::cube_paths`]): whether the piece groups come into order one after another,
//!     and stretches of moves that change few bricks or recur, each beside random walks back to
//!     the solved cube or the solutions' own moves shuffled. `stretch=16` (the longest stretch
//!     looked at), `walks=8` (random walks and shuffled orders per solution), `kinds=12` (the
//!     kinds of stretches that change few bricks listed, the most frequent first), `seed=1`. `cube`
//!     and `slices` as when the solutions were found. With `model=`, also what that network
//!     says of the solutions' moves, in the stretches that change few bricks and outside them.
//!   - `sequences=<k>`: the survey of the cube's sequences that change few bricks (see
//!     [`mcts::games::cube_sequences`]): which effects can exist, which of them every sequence of
//!     up to `k` moves has, and which the commutators of parts up to `parts=3` moves have between
//!     setups, up to `longest=14` moves in all, and two of those in a row up to `pairs=` moves
//!     (default twice `longest`). `bricks=` (the most bricks changed, default half of
//!     what one turn changes), `exist=0` (do not count what can exist, which gets long above
//!     four bricks), `known=<file>` (sequences to look up, one `name: moves` per line, the moves
//!     as the layers that turn). The kinds are written to `checkpoints/sequences<n>.tsv`. `cube`
//!     and `slices` choose the cube, here up to 15.
//!   - `groups=<n>` or `groups=<from>-<to>`: the piece groups of these cube sizes and what the
//!     moves keep of them (see [`mcts::games::cube_groups`]).
//! - compute: `backend=tch|candle`, `device=gpu|cpu`, `infer_batch=512` (MCTS), `beam_batch=8192`
//!   (positions per network call), `beam_children=262144` (new positions per beam step over all threads:
//!   each thread searches groups of about `beam_children / (moves × width × threads)` cubes),
//!   `threads=<cores>` (beam search threads; they share the network), `in_flight=0` (MCTS games
//!   at once, `0` = auto; lower it for many sims, each game's tree holds `16 × sims` nodes;
//!   `solve` steps default to 64)
//!
//! Run: `cargo run --release --features metal,tch --example bench_rubiks -- model=rubiks_vertex_run1.safetensors`

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;
use std::task::Poll;
use std::time::Instant;

use rand::prelude::{RngExt, SeedableRng, SmallRng};
use serde::Serialize;

use mcts::alphazero::{AlphaZeroGame, NnEvaluator};
use mcts::backend::{Backend, NnDevice};
use mcts::checkpoints;
use mcts::game::Game;
use mcts::games::cube_groups::{PieceGroup, PieceGroups};
use mcts::games::cube_sequences::{Colors, Kind, SEARCHES, Sequences, shortened};
use mcts::games::cube_paths::PathAnalysis;
use mcts::games::cube_growth::{self, Growth, Rule};
use mcts::games::ncube::{
    Cube2, Cube4, Cube5, CubeMove, CubeTables, CubeViews, FreeCube4, MAX_SIZE, SLOTTED_MOVES, SequenceCube3, SequenceCube4,
    SequenceCube5, SliceCube3, StickerCube, all_turns, scramble_turn,
};
use mcts::games::rubiks_beam::{
    BeamEnd, BeamMoves, BeamRanking, BeamSearch, BeamStop, BeamTask, Endings, Nearest, beam_search_many,
    beam_solve_views,
};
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
    /// Its `max_batch` is set when it runs.
    Beam(BeamSearch, Views),
}

/// The views of each cube a beam step searches: so many of them, every one to its end; or up to
/// so many, the next only while the cube is unsolved.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Views {
    All(usize),
    Until(usize),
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
                let mut views = Views::All(1);
                let count = |k: &str| k.parse().ok().filter(|k| (1..=CubeViews::<1>::COUNT).contains(k));
                for option in options {
                    let number = |prefix| option.strip_prefix(prefix).and_then(|x| x.parse::<f32>().ok());
                    if let Some(mass) = number("mass").filter(|m| *m > 0.0 && *m <= 1.0) {
                        search.mass = mass;
                    } else if let Some(margin) = number("margin").filter(|m| *m >= 0.0) {
                        search.margin = margin;
                    } else if let Some(k) = option.strip_prefix("views") {
                        views = Views::All(count(k).ok_or_else(bad)?);
                    } else if let Some(k) = option.strip_prefix("tries") {
                        views = Views::Until(count(k).ok_or_else(bad)?);
                    } else if let Some(steps) = option.strip_prefix("memory") {
                        search.memory = steps.parse().ok().filter(|&n| n > 0).ok_or_else(bad)?;
                    } else if *option == "turns" {
                        search.moves = BeamMoves::Turns;
                    } else if *option == "turnsasgiven" {
                        search.moves = BeamMoves::TurnsAsGiven;
                    } else if *option == "nearest" {
                        search.nearest = Some(&[]);
                    } else if *option == "endings" || *option == "endingsahead" {
                        search.endings = Some(no_endings());
                        search.ahead = *option == "endingsahead";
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
                name += match search.moves {
                    BeamMoves::All => "",
                    BeamMoves::Turns => ":turns",
                    BeamMoves::TurnsAsGiven => ":turnsasgiven",
                };
                if search.nearest.is_some() {
                    name += ":nearest";
                }
                if search.endings.is_some() {
                    name += if search.ahead { ":endingsahead" } else { ":endings" };
                }
                match views {
                    Views::All(1) => {}
                    Views::All(k) => name += &format!(":views{k}"),
                    Views::Until(k) => name += &format!(":tries{k}"),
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
    /// Beam steps: each cube's shortest solution, in the cube's own moves by number.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    paths: Vec<Option<Vec<CubeMove>>>,
}

fn main() {
    if let Err(e) = run() {
        eprintln!("❌ {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let args = Args(std::env::args().skip(1).collect());
    let groups: String = args.get("groups", String::new())?;
    if !groups.is_empty() {
        return print_groups(&groups);
    }
    let sequence_moves: u8 = args.get("sequence_moves", 0)?;
    let cube: usize = args.get("cube", 3)?;
    if sequence_moves > 0 && (3..=5).contains(&cube) {
        // The cube's sequences, before anything is made for it: those of the model.
        let model = checkpoints::sanitize_name(&args.get("model", String::new())?).map(|model| checkpoints::path(&model));
        let given = cube_growth::given(model.as_deref(), sequence_moves == 2, &args.get("add_sequences", String::new())?)?;
        cube_growth::set(&given, [cube])?;
    }
    match cube {
        _ if sequence_moves > 2 => Err(format!("sequence_moves={sequence_moves}: 0 (none), 1 or 2")),
        2 => bench::<Cube2, 24, 144, 6>(args),
        3 if sequence_moves > 0 => bench::<SequenceCube3, 54, 324, SLOTTED_MOVES>(args),
        3 if args.get("slices", 0)? != 0 => bench::<SliceCube3, 54, 324, 18>(args),
        3 => bench::<RubiksCube, 54, 324, 12>(args),
        4 if sequence_moves > 0 => bench::<SequenceCube4, 96, 576, SLOTTED_MOVES>(args),
        4 if args.get("slices", 1)? == 0 => bench::<FreeCube4, 96, 576, 18>(args),
        4 => bench::<Cube4, 96, 576, 24>(args),
        5 if sequence_moves > 0 => bench::<SequenceCube5, 150, 900, SLOTTED_MOVES>(args),
        5 => bench::<Cube5, 150, 900, 30>(args),
        n if (6..=MAX_SIZE).contains(&n) && args.get("sequences", 0)? > 0 => {
            sequences(n, CubeTables::get(n).moves(), &args)
        }
        n => Err(format!("cube={n}: sizes 2 to 5 are built in, up to {MAX_SIZE} for sequences= only")),
    }
}

/// No network: an analysis of solutions alone.
struct NoNet;

impl<const I: usize, const P: usize> BatchEvaluator<I, P, 1> for NoNet {
    fn evaluate_batch(&self, _: usize, _: &[[f32; I]], _: &mut [[f32; P]], _: &mut [[f32; 1]]) {
        unreachable!("an analysis without a network asks it nothing")
    }
}

/// The piece groups of the cube sizes `sizes` (`<n>` or `<from>-<to>`), and the types of group per size.
fn print_groups(sizes: &str) -> Result<(), String> {
    let size = |text: &str| text.parse::<usize>().ok().filter(|n| (2..=MAX_SIZE).contains(n));
    let (from, to) = sizes.split_once('-').unwrap_or((sizes, sizes));
    let range = size(from).zip(size(to));
    let (from, to) = range.ok_or(format!("groups={sizes}: sizes 2 to {MAX_SIZE}, as <n> or <from>-<to>"))?;
    let mut types = String::new();
    for n in from..=to {
        let tables = CubeTables::get(n);
        let groups = PieceGroups::new(tables);
        let bricks: usize = groups.groups.iter().map(|group| group.bricks.len()).sum();
        let (moves, stickers, count) = (tables.moves(), 6 * n * n, groups.groups.len());
        println!("{n}x{n}x{n} · {moves} moves · {stickers} stickers on {bricks} bricks in {count} groups");
        println!("{}", groups.table());
        let names: Vec<&str> = groups.types().into_iter().map(|kind| kind.name()).collect();
        types += &format!("{n:>3}{:>8}{:>7}   {}\n", groups.groups.len(), names.len(), names.join(", "));
    }
    if from < to {
        println!("{:>3}{:>8}{:>7}   types\n{types}", "n", "groups", "types");
    }
    Ok(())
}

/// A beam step's mark that it asks for endings, until the cube's are made ([`endings`]).
fn no_endings() -> &'static Endings {
    static NONE: OnceLock<Endings> = OnceLock::new();
    NONE.get_or_init(Endings::new)
}

/// Which sequence the cube `C` lacks, by the searches of beam width `width` on `tasks` that fail
/// (see [`cube_growth`]), and what the rule of the options makes of it.
fn grow_report<C, E, const S: usize, const I: usize, const P: usize>(
    net: &E,
    tasks: &[BeamTask<S>],
    width: usize,
    (batch, children, threads): (usize, usize, usize),
    args: &Args,
) -> Result<(), String>
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    let rule = Rule::default();
    let rule = Rule {
        fail: args.get("grow_fail", rule.fail)?,
        hits: args.get("grow_hits", rule.hits)?,
        share: args.get("grow_share", rule.share)?,
        most: args.get("grow_most", rule.most)?,
    };
    let search = BeamSearch::new(width, args.get("grow_ranking", BeamRanking::Policy)?, batch);
    let search = BeamSearch { distance: RubiksSettings::default().distance(), ..search };
    let clock = Instant::now();
    let growth = Growth::get(C::SIZE, Some(&checkpoints::dir()));
    println!("endings: {} cubes ({:.0} s)", growth.endings.len(), clock.elapsed().as_secs_f64());
    let endings = (args.get("grow_table", 1)? != 0).then_some(&growth.endings);
    let search = BeamSearch { endings, ..search };
    let group = (children / ((C::moves() - 1) * width * threads)).max(1);
    let clock = Instant::now();
    let probe = cube_growth::probe::<C, E, S, I, P>(net, tasks, search, (group, threads), growth, args.get("seed", 1)?);
    println!(
        "width {width}: {} of {} searches failed, {} ended by a known sequence · {:.1} moves per path · {:.0}k evaluations per \
         cube · {:.0} s",
        probe.failed,
        probe.cubes,
        probe.ended,
        probe.moves as f64 / probe.cubes as f64,
        probe.evaluations as f64 / 1e3 / probe.cubes as f64,
        clock.elapsed().as_secs_f64()
    );
    let percent = |shares: &[f64]| shares.iter().map(|share| format!("{:.1}", 100.0 * share)).collect::<Vec<_>>().join(" ");
    if !probe.taken.is_empty() {
        let even = cube_growth::even_shares(C::SIZE, args.get("sequence_share", 0.15)?);
        let (used, followed) = (percent(&probe.used()), percent(&rule.followed(&even, &probe)));
        println!("the cube's sequences: {used}% of the solutions' moves; of the walks {}%, then {followed}%", percent(&even));
    }
    println!("solutions that hold it, by chance · searches, by chance · stretch of single turns that changes few bricks");
    for c in probe.candidates.iter().take(args.get("kinds", 12)?) {
        let is_move = if c.is_move { " · a move already" } else { "" };
        let (solutions, searches) = (c.solutions, c.searches);
        println!("  {:>4} {:>6.1} · {:>4} {:>6.1} · {} · {}{is_move}", solutions.paths, solutions.chance, searches.paths, searches.chance, c.word, c.what);
    }
    let Rule { fail, hits, share, most } = rule;
    println!("rule (fail {fail}, hits {hits}, share {share}, most {most}): {}", rule.verdict(C::SIZE, &probe));
    Ok(())
}

/// What the policy says on the way of the solutions that a beam of `width` finds for `tasks`
/// (see `along=` above), by tenth of a solution's quarter turns.
fn along_report<C, E, const S: usize, const I: usize, const P: usize>(
    net: &E,
    tasks: &[BeamTask<S>],
    width: usize,
    (batch, children, threads): (usize, usize, usize),
    args: &Args,
) -> Result<(), String>
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    let search = BeamSearch::new(width, args.get("grow_ranking", BeamRanking::Policy)?, batch);
    let search = BeamSearch { distance: RubiksSettings::default().distance(), ..search };
    let group = (children / ((C::moves() - 1) * width * threads)).max(1);
    let (ends, _) = beam_search_many::<C, E, S, I, P>(net, tasks, search, group, threads, None);
    // Per cube on a solution's way: its input, the move taken there and the tenth it lies in.
    let (mut states, mut taken, mut solved) = (Vec::new(), Vec::new(), 0);
    for (cube, end) in &ends {
        let Some(solution) = &end.solution else { continue };
        solved += 1;
        let total: usize = solution.iter().map(|&mv| C::cost(mv)).sum();
        let (mut stickers, mut done) = (tasks[*cube].stickers, 0);
        for &mv in solution {
            let mut state = [0.0; I];
            C::encode_stickers(&stickers, &mut state);
            states.push(state);
            taken.push((usize::from(mv), ((20 * done + 10 * C::cost(mv)) / (2 * total)).min(9)));
            (stickers, done) = (C::turn(&stickers, mv), done + C::cost(mv));
        }
    }
    let (mut policies, mut values) = (vec![[0.0; P]; states.len()], vec![[0.0; 1]; states.len()]);
    let outputs = policies.chunks_mut(4096).zip(values.chunks_mut(4096));
    for (states, (policies, values)) in states.chunks(4096).zip(outputs) {
        net.evaluate_batch(0, states, policies, values);
    }
    // Per tenth the sums: cubes, the policy's share on sequences, first choices that are
    // sequences, moves taken that are sequences, moves taken that are the first choice.
    let (turns, mut sums) = (C::turns(), [[0.0f64; 5]; 10]);
    for (logits, &(mv, tenth)) in policies.iter().zip(&taken) {
        let logits = &logits[..C::moves()];
        let most = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let weight = |among: &[f32]| among.iter().map(|&l| f64::from((l - most).exp())).sum::<f64>();
        let first = (0..logits.len()).max_by(|&a, &b| logits[a].total_cmp(&logits[b])).expect("a cube has moves");
        let is = |yes: bool| f64::from(u8::from(yes));
        let added = [1.0, weight(&logits[turns..]) / weight(logits), is(first >= turns), is(mv >= turns), is(first == mv)];
        sums[tenth] = std::array::from_fn(|k| sums[tenth][k] + added[k]);
    }
    println!("width {width}: {solved} of {} cubes solved, {} cubes on the way of their solutions", tasks.len(), states.len());
    println!("    tenth | cubes | policy on sequences | first choice a sequence | move taken a sequence | taken = first choice");
    for (tenth, [cubes, share, first, moved, agreed]) in sums.into_iter().enumerate() {
        let per = 100.0 / cubes.max(1.0);
        println!(
            "{:>9} | {cubes:>5} | {:>18.1}% | {:>22.1}% | {:>20.1}% | {:>18.1}%",
            tenth + 1,
            share * per,
            first * per,
            moved * per,
            agreed * per
        );
    }
    Ok(())
}

/// The cubes of `C` that one sequence on up to three bricks solves, each with that sequence
/// ([`Sequences::endings`]): made once for all steps. For a cube whose every layer turns, and
/// without `parts` or `longest`, they are those a run with `grow=1` ends its searches with, kept
/// in the checkpoint folder ([`Growth::get`]).
fn endings<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    args: &Args,
) -> Result<&'static Endings, String> {
    static MADE: OnceLock<Endings> = OnceLock::new();
    let (parts, longest): (usize, usize) = (args.get("parts", 0)?, args.get("longest", 0)?);
    if (parts, longest) == (0, 0) && C::turns() == all_turns(C::SIZE) {
        return Ok(&Growth::get(C::SIZE, Some(&checkpoints::dir())).endings);
    }
    let (parts, longest) = (if parts == 0 { 3 } else { parts }, if longest == 0 { 14 } else { longest });
    Ok(MADE.get_or_init(|| {
        let clock = Instant::now();
        // Of the cube's single turns: a rest of the way costs a quarter turn a move.
        let endings = Sequences::new(CubeTables::with_moves(C::SIZE, C::turns()), Some(3)).endings(parts, longest);
        let lengths = spread(endings.values().map(Vec::len).collect());
        println!("endings: {} cubes, moves median {lengths} ({:.0} s)", endings.len(), clock.elapsed().as_secs_f64());
        endings
    }))
}

/// What the known endings `rests` that finished searches of `C` do, by kind
/// ([`Sequences::describe`]), with their moves.
fn endings_report<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    table: &Endings,
    rests: &[Vec<u8>],
) -> String {
    let survey = Sequences::new(CubeTables::with_moves(C::SIZE, C::turns()), Some(3));
    let kind = |rest: &[u8]| survey.kind(&survey.effect(rest));
    // Per kind the endings used, and how many the table holds of it with their moves.
    let mut used: BTreeMap<Colors, Vec<&[u8]>> = BTreeMap::new();
    rests.iter().for_each(|rest| used.entry(kind(rest)).or_default().push(rest));
    let mut held: BTreeMap<Colors, Vec<usize>> = BTreeMap::new();
    table.values().for_each(|rest| held.entry(kind(rest)).or_default().push(rest.len()));
    let mut used: Vec<(Colors, Vec<&[u8]>)> = used.into_iter().collect();
    used.sort_by_key(|(_, rests)| std::cmp::Reverse(rests.len()));
    let (cubes, kinds) = (rests.len(), used.len());
    let mut text = format!("   solved by a known ending: {cubes} cubes, {kinds} kinds of {}\n", held.len());
    for (kind, rests) in &used {
        let shortest = rests.iter().min_by_key(|rest| rest.len()).expect("a kind used");
        text += &format!(
            "      {:3} × {} · {} such endings, moves median {} · e.g. {}\n",
            rests.len(),
            survey.describe(&survey.effect(shortest)).1,
            held[kind].len(),
            spread(held[kind].clone()),
            survey.format(shortest)
        );
    }
    text
}

/// The survey of the sequences of the `n`-cube with `moves` moves that change few bricks.
fn sequences(n: usize, moves: usize, args: &Args) -> Result<(), String> {
    let (tried, parts): (usize, usize) = (args.get("sequences", 0)?, args.get("parts", 3)?);
    let (longest, bricks): (usize, usize) = (args.get("longest", 14)?, args.get("bricks", 0)?);
    let tables = CubeTables::with_moves(n, moves);
    let survey = Sequences::new(tables, (bricks > 0).then_some(bricks));
    let (turn, limit) = (survey.turn, survey.limit);
    println!("{n}x{n}x{n} · {moves} moves · one turn changes {turn} bricks · sequences that change 1 to {limit}");
    let clock = Instant::now();
    let seconds = |clock: Instant| clock.elapsed().as_secs_f64();
    let possible = if args.get("exist", 1)? > 0 {
        let (possible, order) = survey.possible();
        println!("{} effects can exist of {order:.4e} cubes in all ({:.0} s)", possible.len(), seconds(clock));
        possible
    } else {
        Default::default()
    };
    let clock = Instant::now();
    let (all, counts) = survey.all(tried);
    let counts = counts.iter().map(u64::to_string).collect::<Vec<_>>().join(" ");
    let (effects, secs) = (all.len(), seconds(clock));
    println!("every sequence of up to {tried} moves: {counts} per length, {effects} effects ({secs:.0} s)");
    if !all.is_empty() {
        println!("these effects by the bricks they change, their piece groups and moves:\n{}", survey.lengths(&all));
    }
    let clock = Instant::now();
    let cores = survey.commutators(parts);
    let commutators = survey.shown(&survey.with_setups(&cores, longest));
    println!("commutators of parts up to {parts} moves: {} effects", survey.shown(&cores).len());
    println!("between setups, up to {longest} moves in all: {} effects ({:.0} s)", commutators.len(), seconds(clock));
    let clock = Instant::now();
    let both: usize = args.get("pairs", 2 * longest)?;
    let pairs = survey.pairs(&commutators, both);
    println!("two of them in a row, up to {both} moves: {} effects ({:.0} s)\n", pairs.len(), seconds(clock));
    let kinds = survey.kinds(&possible, [&all, &commutators, &pairs]);
    println!("{}", survey.table(&kinds));
    let cells = |word: &Vec<u8>| format!("{}\t{}", word.len(), survey.format(word));
    let word = |word: &Option<Vec<u8>>| word.as_ref().map_or("\t".to_string(), cells);
    let row = |kind: &Kind| {
        let words: Vec<String> = kind.shortest.iter().map(word).collect();
        format!("{}\t{}\t{}\t{}", kind.bricks, kind.what, kind.effects, words.join("\t"))
    };
    let mut rows: Vec<String> = kinds.values().map(row).collect();
    rows.sort();
    let path = checkpoints::path(&format!("sequences{n}.tsv"));
    let head: String = SEARCHES.iter().map(|search| format!("\tk\t{search}")).collect();
    let text = format!("bricks\twhat changes\teffects{head}\n{}\n", rows.join("\n"));
    std::fs::write(&path, text).map_err(|e| format!("{}: {e}", path.display()))?;
    println!("{} kinds in {}", kinds.len(), path.display());

    let known: String = args.get("known", String::new())?;
    if known.is_empty() {
        return Ok(());
    }
    let text = std::fs::read_to_string(&known).map_err(|e| format!("{known}: {e}"))?;
    // A turn of an inner layer is two turns for who turns faces only (the two faces beside it).
    let inner = |mv: u8| usize::from(tables.layers[mv as usize / 2].1 > 0);
    let faces = |turns: &[u8]| turns.iter().map(|&mv| 1 + inner(mv)).sum::<usize>();
    let (name, what) = ("known sequence", "what changes");
    println!("\n{name:<46}{:>4}{:>6}{:>3}  {what:<52}{:>6}{:>6}{:>6}", "k", "faces", "D", "tried", "comm.", "two");
    for line in text.lines().map(str::trim).filter(|line| !line.is_empty() && !line.starts_with('#')) {
        let (name, moves) = line.rsplit_once(':').ok_or(format!("{known}: `{line}` is not `name: moves`"))?;
        let turns = tables.parse(moves)?;
        let word = survey.words.moves(&turns);
        let effect = survey.effect(&word);
        let (bricks, what) = survey.describe(&effect);
        let kind = kinds.get(&survey.kind(&effect));
        let found = |search: usize| {
            let word = kind.and_then(|kind| kind.shortest[search].as_ref());
            word.map_or("-".to_string(), |word| word.len().to_string())
        };
        let (name, k, faces) = (name.trim(), word.len(), faces(&turns));
        println!("{name:<46}{k:>4}{faces:>6}{bricks:>3}  {what:<52}{:>6}{:>6}{:>6}", found(0), found(1), found(2));
    }
    Ok(())
}

/// What the network says of the moves of `paths`: for the moves that begin a stretch changing few
/// bricks, the other moves of such stretches and the rest, how often the move is the policy's
/// first choice, the policy's probability of it, its part of the solutions' `-ln p` (what a
/// ranking by policy pays for the path), and how often the value rises with it.
fn network_report<C, E, const S: usize, const I: usize, const P: usize>(
    net: &E,
    analysis: &PathAnalysis,
    paths: &[Vec<u8>],
    stretch: usize,
    batch: usize,
) -> String
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    #[derive(Clone, Copy, Default)]
    struct Moves {
        count: usize,
        first: usize,
        p: f64,
        cost: f64,
        rises: usize,
    }
    let mut kinds = [Moves::default(); 3];
    for path in paths {
        let start = path.iter().rev().fold(C::solved(), |cube, &mv| C::turn(&cube, CubeMove::from(mv ^ 1)));
        let cubes: Vec<[u8; S]> = path
            .iter()
            .scan(start, |cube, &mv| Some(std::mem::replace(cube, C::turn(cube, CubeMove::from(mv)))))
            .chain([C::solved()])
            .collect();
        let mut states = vec![[0.0; I]; cubes.len()];
        cubes.iter().zip(&mut states).for_each(|(cube, state)| C::encode_stickers(cube, state));
        let (mut policies, mut values) = (vec![[0.0; P]; cubes.len()], vec![[0.0; 1]; cubes.len()]);
        let outputs = policies.chunks_mut(batch).zip(values.chunks_mut(batch));
        for (states, (policies, values)) in states.chunks(batch).zip(outputs) {
            net.evaluate_batch(0, states, policies, values);
        }
        for (step, (&mv, &(within, begins))) in path.iter().zip(&analysis.in_few(path, stretch)).enumerate() {
            let logits = &policies[step];
            let top = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let total: f32 = logits.iter().map(|&logit| (logit - top).exp()).sum();
            let p = f64::from((logits[mv as usize] - top).exp() / total);
            let kind = &mut kinds[if begins { 0 } else if within { 1 } else { 2 }];
            kind.count += 1;
            kind.first += usize::from(logits[mv as usize] == top);
            kind.p += p;
            kind.cost -= p.max(1e-12).ln();
            kind.rises += usize::from(values[step + 1][0] > values[step][0]);
        }
    }
    let (moves, cost) = kinds.iter().fold((0, 0.0), |(moves, cost), kind| (moves + kind.count, cost + kind.cost));
    let mut text = format!(
        "What the network says of the solutions' moves\n{:<34}{:>8}{:>10}{:>16}{:>9}{:>14}{:>13}\n",
        "moves", "count", "of all", "policy's first", "mean p", "of the -ln p", "value rises"
    );
    let names = ["that begin a few-brick stretch", "further in such a stretch", "outside"];
    for (name, kind) in names.iter().zip(&kinds).filter(|(_, kind)| kind.count > 0) {
        let share = |part: f64, whole: f64| 100.0 * part / whole;
        let n = kind.count as f64;
        text += &format!(
            "{name:<34}{:>8}{:>9.1}%{:>15.1}%{:>9.2}{:>13.1}%{:>12.1}%\n",
            kind.count,
            share(n, moves as f64),
            share(kind.first as f64, n),
            kind.p / n,
            share(kind.cost, cost),
            share(kind.rises as f64, n)
        );
    }
    text
}

/// The analysis of the solutions recorded in `<results>.jsonl`, step by step; with a network,
/// also what it says of their moves.
fn analyze<C, E, const S: usize, const I: usize, const P: usize>(
    results: &str,
    args: &Args,
    net: Option<&E>,
) -> Result<(), String>
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    let name = checkpoints::sanitize_name(results).ok_or("invalid results name")?;
    let name = name.trim_end_matches(checkpoints::EXTENSION).trim_end_matches(".jsonl");
    let path = checkpoints::path(&format!("{name}.jsonl"));
    let text = std::fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
    let (stretch, walks, seed) = (args.get("stretch", 16)?, args.get("walks", 8)?, args.get("seed", 1)?);
    let kinds: usize = args.get("kinds", 12)?;
    if P == SLOTTED_MOVES {
        return Err("analyze: for solutions of single turns, without sequence_moves".into());
    }
    let analysis = PathAnalysis::new(CubeTables::with_moves(C::SIZE, P));
    for line in text.lines().filter(|line| !line.trim().is_empty()) {
        let record: serde_json::Value = serde_json::from_str(line).map_err(|e| format!("{}: {e}", path.display()))?;
        let paths: Vec<Option<Vec<u8>>> = match record.get("paths") {
            Some(paths) => serde_json::from_value(paths.clone()).map_err(|e| format!("{}: {e}", path.display()))?,
            None => continue,
        };
        let paths: Vec<Vec<u8>> = paths.into_iter().flatten().collect();
        if let Some(mv) = paths.iter().flatten().find(|&&mv| mv as usize >= C::moves()) {
            let moves = C::moves();
            return Err(format!("{}: move {mv} is none of this cube's {moves}: other `cube` or `slices`?", path.display()));
        }
        println!("=== {} · {}", record["step"].as_str().unwrap_or("?"), record["model"].as_str().unwrap_or("?"));
        println!("{}", analysis.report(&paths, stretch, walks, kinds, seed));
        if let Some(net) = net {
            let batch = args.get("beam_batch", 8192)?;
            println!("{}", network_report::<C, E, S, I, P>(net, &analysis, &paths, stretch, batch));
        }
    }
    Ok(())
}

fn bench<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(args: Args) -> Result<(), String> {
    if args.get("sequences", 0)? > 0 {
        return sequences(C::SIZE, C::turns(), &args);
    }
    let results: String = args.get("analyze", String::new())?;
    let model: String = args.get("model", String::new())?;
    if !results.is_empty() && model.is_empty() {
        return analyze::<C, NoNet, S, I, P>(&results, &args, None);
    }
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
    if !results.is_empty() {
        return analyze::<C, _, S, I, P>(&results, &args, Some(service.evaluator()));
    }
    let turns: Vec<Vec<CubeMove>> = match args.get("turns", String::new())?.as_str() {
        "" => Vec::new(),
        list => list.split(',').map(C::parse_moves).collect::<Result<_, _>>()?,
    };
    let values: String = args.get("values", String::new())?;
    if !values.is_empty() {
        let turned = |moves: Vec<CubeMove>| moves.iter().fold(C::solved(), |cube, &mv| C::turn(&cube, mv));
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
    let walks: usize = args.get("walks", 0)?;
    if walks > 0 {
        let distance = Distance::Discount(args.get("discount", RubiksSettings::default().discount)?);
        let walks = (walks, args.get("walk_depth", 30)?, args.get("walk_sequences", 0.0)?);
        return walks_report::<C, _, S, I, P>(service.evaluator(), walks, distance, seed);
    }
    let which = if scramble > 0 { format!("scrambled with {scramble} quarter turns") } else { format!("at depths 1–{depths}") };
    println!("📦 {} · {cubes} cubes {which} · plan {}", path.display(), plan.iter().map(|s| s.name()).collect::<Vec<_>>().join(", "));

    let budget_max: u8 = args.get("budget_max", RoundGame::default().max_moves)?;
    let turn_limit: usize = args.get("turn_limit", 0)?;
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
        .map(|task| if turn_limit > 0 { BeamTask { budget: turn_limit, ..task } } else { task })
        .collect();

    let width: usize = args.get("along", 0)?;
    if width > 0 {
        let compute = (beam_batch, beam_children, threads);
        return along_report::<C, _, S, I, P>(service.evaluator(), &tasks, width, compute, &args);
    }
    let width: usize = args.get("grow", 0)?;
    if width > 0 {
        return grow_report::<C, _, S, I, P>(service.evaluator(), &tasks, width, (beam_batch, beam_children, threads), &args);
    }

    let records_path = checkpoints::path(&format!("{out}.jsonl"));
    let mut records: Vec<StepRecord> = Vec::new();
    for (i, &step) in plan.iter().enumerate() {
        println!("=== {} ({}/{})", step.name(), i + 1, plan.len());
        let t = Instant::now();
        let (stats, evaluations, solutions, paths) = match step {
            Step::Mcts(mcts) if mcts.solver => {
                service.reset_stats();
                let in_flight = if in_flight > 0 { in_flight } else { 64 };
                let step_seed = seed * 1_000_003 + i as u64;
                let solutions =
                    solve_with_mcts(&service, &settings, mcts, &cubes_list, threads, in_flight, step_seed);
                (solve_stats(&solutions, cubes, depths), service.dedup_counts().0, Vec::new(), Vec::new())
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
                (stats, service.dedup_counts().0, Vec::new(), Vec::new())
            }
            Step::Beam(search, views) => {
                // About `beam_children` new cubes per step over all threads, so memory stays bounded.
                let group = (beam_children / ((C::moves() - 1) * search.width * threads)).max(1);
                // A search that notes its nearest cubes tells its paths apart by the parities they change.
                let groups = search.nearest.map(|_| PieceGroups::new(CubeTables::with_moves(C::SIZE, P)));
                let nearest = groups.as_ref().map(|groups| &*groups.seen_odd().leak());
                let endings = match search.endings {
                    Some(_) => Some(endings::<C, S, I, P>(&args)?),
                    None => None,
                };
                let (max_batch, distance) = (beam_batch, settings.distance());
                let search = BeamSearch { max_batch, distance, nearest, endings, ..search };
                // Per view each cube's solution; a cube counts as solved by its shortest solution of any view.
                let mut by_view: Vec<Vec<Option<usize>>> = Vec::new();
                let mut paths: Vec<Option<Vec<CubeMove>>> = vec![None; tasks.len()];
                let mut shorter = |cube: usize, solution: Vec<CubeMove>| {
                    if paths[cube].as_ref().is_none_or(|path| solution.len() < path.len()) {
                        paths[cube] = Some(solution);
                    }
                };
                let mut evaluations = 0;
                match views {
                    Views::All(views) => {
                        let all = CubeViews::<S>::new::<C, I, P>();
                        for view in 0..views {
                            let seen = |t: &BeamTask<S>| BeamTask { stickers: all.apply(view, &t.stickers), ..*t };
                            let seen: Vec<BeamTask<S>> = tasks.iter().map(seen).collect();
                            let net = service.evaluator();
                            let found = beam_search_many::<C, _, _, _, _>(net, &seen, search, group, threads, None);
                            let (found, n) = found;
                            evaluations += n;
                            // The rests of the way that endings gave: single turns.
                            let mut known: Vec<Vec<u8>> = Vec::new();
                            for (_, end) in &found {
                                if let (BeamStop::Ending(moves), Some(solution)) = (end.stop, &end.solution) {
                                    known.push(solution[solution.len() - moves..].iter().map(|&turn| turn as u8).collect());
                                }
                            }
                            if !known.is_empty() {
                                print!("{}", endings_report::<C, S, I, P>(endings.expect("asked for"), &known));
                            }
                            if let Some(groups) = &groups {
                                let ends: Vec<&BeamEnd<S>> = found.iter().map(|(_, end)| end).collect();
                                print!("{}", nearest_report::<C, S, I, P>(groups, &seen, &ends));
                            }
                            let mut moves = vec![None; tasks.len()];
                            for (cube, BeamEnd { solution, .. }) in found {
                                moves[cube] = solution.as_deref().map(turn_count::<C, S, I, P>);
                                if let Some(solution) = solution {
                                    let own = all.solution::<C, I, P>(view, &tasks[cube].stickers, &solution);
                                    let after = own.iter().fold(tasks[cube].stickers, |c, &mv| C::turn(&c, mv));
                                    assert!(after == C::solved(), "a view's solution solves the cube");
                                    shorter(cube, own);
                                }
                            }
                            by_view.push(moves);
                            if views > 1 {
                                // Per view, so that a run cut short keeps what it measured.
                                println!("   {}", views_report(&by_view));
                            }
                        }
                    }
                    Views::Until(views) => {
                        let net = service.evaluator();
                        let (found, n) = beam_solve_views::<C, _, _, _, _>(net, &tasks, search, views, group, threads);
                        evaluations = n;
                        let solves = |cube: usize, s: &Vec<CubeMove>| {
                            s.iter().fold(tasks[cube].stickers, |c, &mv| C::turn(&c, mv)) == C::solved()
                        };
                        for (cube, (solution, tries)) in found.iter().enumerate() {
                            assert!(solution.iter().all(|s| solves(cube, s)), "a view's solution solves the cube");
                            by_view.resize(by_view.len().max(*tries), vec![None; tasks.len()]);
                            by_view[tries - 1][cube] = solution.as_deref().map(turn_count::<C, S, I, P>);
                            solution.iter().for_each(|solution| shorter(cube, solution.clone()));
                        }
                        println!("   {}", tries_report(&by_view));
                    }
                }
                let shortest = |cube: usize| by_view.iter().filter_map(|moves| moves[cube]).min();
                let solutions: Vec<Option<usize>> = (0..tasks.len()).map(shortest).collect();
                (solve_stats(&solutions, cubes, depths), evaluations, by_view, paths)
            }
        };
        let secs = t.elapsed().as_secs_f64();
        let result = if scramble > 0 {
            let turns = stats.solve_moves[0] as f64 / stats.solved[0].max(1) as f64;
            let moves: Vec<CubeMove> = paths.iter().flatten().flatten().copied().collect();
            let sequences = moves.iter().filter(|&&mv| C::cost(mv) > 1).count() as f64 / moves.len().max(1) as f64;
            let sequences = format!(", {:.0}% of the moves sequences", 100.0 * sequences);
            let sequences = if C::turns() < C::moves() { sequences } else { String::new() };
            format!("solved {}/{cubes} · {turns:.1} turns each{sequences}", stats.solved[0])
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
        let (step, model) = (step.name(), model.clone());
        records.push(StepRecord { step, model, secs, evaluations, stats, solutions, paths });
        write_records(&records_path, &records).map_err(|e| format!("{}: {e}", records_path.display()))?;
    }
    println!("Results: {}", records_path.display());
    Ok(())
}

/// The median of `counts` with their least, their most and how many they are.
fn spread(mut counts: Vec<usize>) -> String {
    counts.sort_unstable();
    match counts.as_slice() {
        [] => "none".to_string(),
        [first, .., last] | [first @ last] => {
            format!("{} (from {first} to {last}, {} cubes)", counts[counts.len() / 2], counts.len())
        }
    }
}

/// Where the searches that found no solution came nearest to one ([`mcts::games::rubiks_beam::Nearest`]):
/// why they ended, and the bricks amiss in the nearest cube they kept, with the turns that led
/// to it. A search's paths fall into classes by the parities their moves changed
/// ([`PieceGroups::seen_odd`]): the report tells the nearest cube of the class that holds the
/// solved cube from the nearest of the others, where no path can end solved. To read the
/// numbers by, also the bricks amiss in the solved searches' cubes so many turns before their
/// end. A brick is amiss where the cube differs from the solved one as the search knows it.
fn nearest_report<C, const S: usize, const I: usize, const P: usize>(
    groups: &PieceGroups,
    tasks: &[BeamTask<S>],
    ends: &[&BeamEnd<S>],
) -> String
where
    C: StickerCube<S, I, P>,
{
    const BEFORE: [usize; 5] = [3, 5, 10, 20, 40];
    let solved = C::solved();
    let amiss = |cube: &[u8; S]| groups.amiss(cube, &solved);
    let all = |cube: &[u8; S]| amiss(cube).iter().map(|&(own, other)| own + other).sum::<usize>();
    let failed: Vec<(&BeamTask<S>, &BeamEnd<S>)> =
        tasks.iter().zip(ends.iter().copied()).filter(|(_, end)| end.solution.is_none()).collect();
    let stopped = |stop: BeamStop| failed.iter().filter(|(_, end)| end.stop == stop).count();
    let mut text = format!(
        "   no solution for {} of {} cubes: the turns used up in {}, nothing new left in {}, the evaluations in {}\n",
        failed.len(),
        ends.len(),
        stopped(BeamStop::Budget),
        stopped(BeamStop::NothingNew),
        stopped(BeamStop::Evaluations),
    );
    let bricks: usize = groups.groups.iter().map(|g| g.bricks.len()).sum();
    text += &format!(
        "   of {bricks} bricks amiss at their start: median {}\n",
        spread(failed.iter().map(|(task, _)| all(&task.stickers)).collect())
    );
    // The paths that can end solved change the parities the task's cube shows.
    let mut same = Vec::new();
    let mut other = Vec::new();
    for (task, end) in &failed {
        let start = groups.parities(&task.stickers, &solved);
        for (class, cube) in &end.nearest {
            let parities = groups.parities(&cube.stickers, &solved);
            assert_eq!(parities, start ^ class, "a path's class is its cube's parities");
        }
        same.extend(end.nearest.iter().find(|(class, _)| *class == start).map(|(_, cube)| *cube));
        let others = end.nearest.iter().filter(|(class, _)| *class != start).map(|(_, cube)| *cube);
        other.extend(others.min_by_key(|cube| cube.unlike));
    }
    let mut describe = |which: &str, nearest: &[Nearest<S>]| {
        if nearest.is_empty() {
            return;
        }
        text += &format!(
            "   their nearest cube {which}: bricks amiss median {}, after turns median {}, stickers unlike median {}\n",
            spread(nearest.iter().map(|n| all(&n.stickers)).collect()),
            spread(nearest.iter().map(|n| n.turns).collect()),
            spread(nearest.iter().map(|n| n.unlike).collect())
        );
        // What is amiss in each nearest cube, the commonest first: per group the bricks amiss,
        // those that show their own colours another way round apart.
        let mut kinds = BTreeMap::<String, usize>::new();
        for cube in nearest {
            let part = |(group, &(own, other)): (&PieceGroup, &(usize, usize))| {
                let turned = if own > 0 { format!(", {own} of them turned in place") } else { String::new() };
                (own + other > 0).then(|| format!("{} {}{turned}", own + other, group.name))
            };
            let kind: Vec<String> = groups.groups.iter().zip(&amiss(&cube.stickers)).filter_map(part).collect();
            *kinds.entry(kind.join(" and ")).or_default() += 1;
        }
        let mut kinds: Vec<(String, usize)> = kinds.into_iter().collect();
        kinds.sort_by_key(|(_, cubes)| std::cmp::Reverse(*cubes));
        let kinds: Vec<String> = kinds.iter().take(10).map(|(kind, cubes)| format!("{cubes} × {kind}")).collect();
        text += &format!("      amiss in them: {}\n", kinds.join(" · "));
    };
    describe("among the paths that can end solved", &same);
    describe("among the other paths", &other);
    let mut before: Vec<Vec<usize>> = vec![Vec::new(); BEFORE.len()];
    for (task, end) in tasks.iter().zip(ends) {
        let Some(solution) = &end.solution else { continue };
        let turns = C::expand(solution);
        let mut cube = task.stickers;
        for (done, &turn) in turns.iter().enumerate() {
            if let Some(k) = BEFORE.iter().position(|&k| k == turns.len() - done) {
                before[k].push(all(&cube));
            }
            cube = C::turn(&cube, turn);
        }
    }
    for (k, counts) in BEFORE.iter().zip(before) {
        text += &format!("   solved cubes {k} turns before their end, bricks amiss: median {}\n", spread(counts));
    }
    text
}

/// The quarter turns of `solution`: its sequences turn by turn, without a turn beside its undoing.
fn turn_count<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(solution: &[CubeMove]) -> usize {
    let turns: Vec<u8> = C::expand(solution).iter().map(|&turn| turn as u8).collect();
    shortened(&turns).len()
}

/// What the network says of `walks` scrambles, each cube on the way to `depth` quarter turns: by
/// depth its value's squared error from `distance`'s value of the depth and, after a turn, how
/// often the turn that undoes it is the policy's first choice among the turns, that turn's
/// cross-entropy among the turns, and what the policy gives the moves that are no turns. With
/// `share` of the steps a sequence in place of a turn (as [`mcts::games::ncube::ScrambleWalks`]
/// makes them), after a sequence also how often the one that undoes it is the first choice
/// among the sequences, and among all moves.
fn walks_report<C, E, const S: usize, const I: usize, const P: usize>(
    net: &E,
    (walks, depth, share): (usize, usize, f64),
    distance: Distance,
    seed: u64,
) -> Result<(), String>
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    let (turns, mut rng) = (C::turns(), SmallRng::seed_from_u64(seed));
    let (first, all) = (turns as CubeMove, C::moves() as CubeMove);
    let (moves, sequences): (Vec<CubeMove>, Vec<CubeMove>) = ((0..first).collect(), (first..all).collect());
    let share = if sequences.is_empty() { 0.0 } else { share };
    // Per position: its cube, the move that undoes the last one, and the walk's quarter turns.
    let (mut states, mut labels) = (Vec::new(), Vec::new());
    for _ in 0..walks {
        let (mut cube, mut last, mut before, mut turned) = (C::solved(), None, None, 0);
        while turned < depth {
            let sequence = share > 0.0 && rng.random_bool(share);
            let mv = scramble_turn(if sequence { &sequences } else { &moves }, last, before, &mut rng);
            cube = C::turn(&cube, mv);
            (before, last, turned) = (last, Some(mv), turned + C::cost(mv));
            let mut state = [0.0; I];
            C::encode_stickers(&cube, &mut state);
            states.push(state);
            labels.push((usize::from(mv ^ 1), turned));
        }
    }
    let (mut policies, mut values) = (vec![[0.0; P]; states.len()], vec![[0.0; 1]; states.len()]);
    let outputs = policies.chunks_mut(4096).zip(values.chunks_mut(4096));
    for (states, (policies, values)) in states.chunks(4096).zip(outputs) {
        net.evaluate_batch(0, states, policies, values);
    }
    // Per five depths the sums: positions and squared value errors; after a turn positions, first
    // choices, cross-entropy and the other moves' share; after a sequence positions and first
    // choices among the sequences and among all moves.
    let mut sums = vec![[0.0f64; 9]; depth.div_ceil(5)];
    for ((logits, value), &(undoing, turned)) in policies.iter().zip(&values).zip(&labels) {
        let log_sum = |logits: &[f32]| {
            let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            f64::from(logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln() + max)
        };
        let first = |among: &[f32]| f64::from(u8::from(among.iter().all(|&l| l <= logits[undoing])));
        let error = f64::from(value[0] - distance.value(turned as u32));
        let added = if undoing < turns {
            let (among_turns, among_all) = (log_sum(&logits[..turns]), log_sum(logits));
            let (entropy, others) = (among_turns - f64::from(logits[undoing]), 1.0 - (among_turns - among_all).exp());
            [1.0, error * error, 1.0, first(&logits[..turns]), entropy, others, 0.0, 0.0, 0.0]
        } else {
            [1.0, error * error, 0.0, 0.0, 0.0, 0.0, 1.0, first(&logits[turns..]), first(logits)]
        };
        let sum = &mut sums[(turned.min(depth) - 1) / 5];
        *sum = std::array::from_fn(|k| sum[k] + added[k]);
    }
    let with = if share > 0.0 { format!(", {:.0}% of the steps a sequence", 100.0 * share) } else { String::new() };
    println!("{walks} scrambles of single turns{with} · value scale {distance:?}");
    let after = if share > 0.0 { " | undoes the last sequence: among sequences, among all" } else { "" };
    let turns = "undoes the last turn | cross-entropy among turns | given to other moves";
    println!("    depth | value error² | {turns}{after}");
    let line = |name: String, rows: &[[f64; 9]]| {
        let [n, error, after_turn, first, entropy, others, after_sequence, among, undone] =
            std::array::from_fn(|k| rows.iter().map(|row| row[k]).sum::<f64>());
        let (first, others, entropy) = (100.0 * first / after_turn, 100.0 * others / after_turn, entropy / after_turn);
        let per = 100.0 / after_sequence.max(1.0);
        let undone = format!(" | {:>40.1}% {:>9.1}%", among * per, undone * per);
        let undone = if share > 0.0 { undone } else { String::new() };
        println!("{name:>9} | {:>12.5} | {first:>19.1}% | {entropy:>25.3} | {others:>19.1}%{undone}", error / n);
    };
    for (i, rows) in sums.chunks(1).enumerate() {
        line(format!("{}–{}", 5 * i + 1, (5 * i + 5).min(depth)), rows);
    }
    line("all".to_string(), &sums);
    Ok(())
}

/// A cube scrambled with `depth` of `turns` (each a sequence of moves) or their inverses, never
/// undoing the last one.
fn scramble_with<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>(
    turns: &[Vec<CubeMove>],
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
            let turned = |cube, &mv: &CubeMove| C::turn(&cube, if inverse { mv ^ 1 } else { mv });
            stickers = if inverse { turns[turn].iter().rev().fold(stickers, turned) } else { turns[turn].iter().fold(stickers, turned) };
            last = Some((turn, inverse));
        }
        if stickers != C::solved() {
            return stickers;
        }
    }
}

/// Benchmark statistics of solution lengths (`None`: unsolved) of the cubes, cube `i` at depth `i % depths + 1`.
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

/// The cubes solved by each try (a cube's next view while it is unsolved) and by all tries up to it.
fn tries_report(solutions: &[Vec<Option<usize>>]) -> String {
    let solved: Vec<usize> = solutions.iter().map(|view| view.iter().flatten().count()).collect();
    let so_far: Vec<usize> = solved.iter().scan(0, |sum, &n| Some(std::mem::replace(sum, *sum + n) + n)).collect();
    format!("tries: solved by try 1, 2, …: {solved:?} · by all up to it: {so_far:?}")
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

impl<C: AlphaZeroGame<I, P, 1, Move = CubeMove>, E: BatchEvaluator<I, P, 1> + 'static, const I: usize, const P: usize> SolveSlot<'_, C, E, I, P> {
    /// Simulations run between checks of the budget.
    const CHUNK: usize = 64;

    fn begin(&mut self, cube: Game<C, 1>) {
        self.search.reset(cube, NO_MOVE);
        self.start = self.evaluator.evaluations();
    }
}

impl<C: AlphaZeroGame<I, P, 1, Move = CubeMove>, E: BatchEvaluator<I, P, 1> + 'static, const I: usize, const P: usize> PollableSlot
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
