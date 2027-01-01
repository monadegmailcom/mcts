//! Beam search over a cube network's value: a solver for the network that self-play trains, and a
//! teacher for it.
//!
//! Self-play and the evaluation benchmark solve a cube with MCTS, one move at a time: search,
//! commit to a move, search again. A wrong move can't be taken back. Beam search keeps the `width`
//! most promising cubes of every step instead and expands all of them, so it can drop a path that
//! turns out badly. It ranks cubes by the network's value alone (the policy is not used), like
//! DeepCubeA ranks them by its learned cost-to-go.
//!
//! [`beam_solve`] searches many cubes in lockstep so that the network sees large batches;
//! [`beam_solve_many`] spreads groups of cubes over threads. The solutions it finds reach well
//! beyond what MCTS solves with the same network, and [`solution_positions`] turns them into
//! training positions (expert iteration): the network then learns from cubes its own search fails.

use std::collections::{HashMap, HashSet, VecDeque};
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use super::ncube::{CubeMove, CubeViews, StickerCube};
use crate::alphazero::TrainingPosition;
use crate::inference::BatchEvaluator;
use crate::mcts::Distance;

/// A cube to solve: its stickers and the most quarter turns a solution may take.
#[derive(Clone, Copy, Debug)]
pub struct BeamTask<const S: usize> {
    pub stickers: [u8; S],
    pub budget: usize,
}

/// A solution: the moves from the task's cube to the solved cube.
pub type Solution = Vec<CubeMove>;

/// The moves a beam may take.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeamMoves {
    /// Every move of the cube.
    All,
    /// Single quarter turns only ([`StickerCube::turns`]), with the policy among them: the
    /// sequences are left out before the probabilities are taken.
    Turns,
    /// Single quarter turns only, with the probabilities the policy gives them beside the
    /// sequences: a cube whose policy prefers a sequence ranks its turns lower.
    TurnsAsGiven,
}

/// Why a search ended.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BeamStop {
    Solved,
    /// A kept cube, or with [`BeamSearch::ahead`] a new one, had a known rest of the way
    /// ([`BeamSearch::endings`]), of this many moves.
    Ending(usize),
    /// The task's quarter turns were used up.
    Budget,
    /// Every cube the beam reached was one it remembered.
    NothingNew,
    /// [`BeamSearch::max_evaluations`] was reached.
    Evaluations,
}

/// A cube a search kept that had the fewest stickers unlike the solved cube's (the first such),
/// the quarter turns of the path to it, and the step that kept it (0: the task's cube).
#[derive(Clone, Copy, Debug)]
pub struct Nearest<const S: usize> {
    pub stickers: [u8; S],
    pub unlike: usize,
    pub turns: usize,
    pub step: usize,
}

/// How one cube's search ended: its solution if it found one, why it stopped and after how many
/// steps, and with [`BeamSearch::nearest`] the kept cubes nearest to solved, one per class of
/// path, each with its class.
#[derive(Clone, Debug)]
pub struct BeamEnd<const S: usize> {
    pub solution: Option<Solution>,
    /// Without a solution: the moves to the cube the search kept last whose path the policy finds
    /// likeliest (of several the first), what the search would have gone on with.
    pub way: Option<Solution>,
    pub stop: BeamStop,
    pub steps: usize,
    pub nearest: Vec<(u64, Nearest<S>)>,
}

/// Cubes with a known rest of the way: each one's stickers with the single turns that solve it.
pub type Endings = HashMap<Vec<u8>, Vec<u8>>;

/// No move: the start of a search.
const NO_MOVE: CubeMove = CubeMove::MAX;

/// A fast hash for sticker arrays (the default SipHash dominated the search's CPU time). Every
/// sticker reaches every bit of the hash, since [`SeenCubes`] keeps the hash in place of the cube:
/// each word is multiplied to 128 bits, whose halves are folded together.
#[derive(Clone, Copy, Default)]
struct StickerHasher(u64);

impl Hasher for StickerHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            let mixed = self.0.rotate_left(5) ^ u64::from_le_bytes(word) ^ 0x9e37_79b9_7f4a_7c15;
            let product = u128::from(mixed) * 0x517c_c1b7_2722_0a95_u128;
            self.0 = (product >> 64) as u64 ^ product as u64;
        }
    }

    fn write_usize(&mut self, n: usize) {
        self.write(&n.to_le_bytes());
    }

    fn finish(&self) -> u64 {
        // Mix the high bits down: the table picks buckets by the low bits.
        (self.0 ^ (self.0 >> 31)).wrapping_mul(0x9e37_79b9_7f4a_7c15)
    }
}

/// Passes a `u64` through: the cubes' hashes are spread already.
#[derive(Clone, Copy, Default)]
struct HashAsIs(u64);

impl Hasher for HashAsIs {
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys")
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = n;
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

/// The cubes a search remembers, as 64-bit hashes of their stickers: the cubes its beam kept, not
/// every new cube it ranked, so `width` hashes per step in place of `width` times the moves
/// expanded (a 4×4×4 search of width 65,536 and 200 steps holds 13 million, 0.1 GB of hashes, where
/// their stickers would take 1.3 GB). A cube that was ranked out can be reached and ranked again in
/// a later step. A new cube shares its hash with a remembered one, and is dropped as seen, in
/// about one of 10,000 such searches.
#[derive(Default)]
struct SeenCubes {
    hashes: HashSet<u64, BuildHasherDefault<HashAsIs>>,
    /// The new cubes of the current step, kept or not: a cube reached twice in a step is ranked once.
    step: HashSet<u64, BuildHasherDefault<HashAsIs>>,
    /// Per remembered step the hashes it added, oldest first; empty when every step is remembered.
    steps: VecDeque<Vec<u64>>,
}

impl SeenCubes {
    fn hash<const S: usize>(stickers: &[u8; S]) -> u64 {
        let mut hasher = StickerHasher::default();
        hasher.write(stickers);
        hasher.finish()
    }

    /// Remembers `stickers`, a cube the beam kept; `false` if the search remembers them already.
    fn insert<const S: usize>(&mut self, stickers: &[u8; S]) -> bool {
        let hash = Self::hash(stickers);
        let new = self.hashes.insert(hash);
        if new && let Some(step) = self.steps.back_mut() {
            step.push(hash);
        }
        new
    }

    /// Whether `stickers` are new to this step and not remembered: a cube to rank. It is remembered
    /// only once the beam keeps it ([`Self::insert`]).
    fn propose<const S: usize>(&mut self, stickers: &[u8; S]) -> bool {
        let hash = Self::hash(stickers);
        !self.hashes.contains(&hash) && self.step.insert(hash)
    }

    /// Starts a step of a search that remembers the cubes of its `memory` latest steps, this one
    /// included, and forgets the older ones. The cubes from before the first step stay.
    fn start_step(&mut self, memory: usize) {
        self.step.clear();
        if memory == usize::MAX {
            return;
        }
        while self.steps.len() >= memory.max(1) {
            for hash in self.steps.pop_front().into_iter().flatten() {
                self.hashes.remove(&hash);
            }
        }
        self.steps.push_back(Vec::new());
    }
}

/// How beam search ranks the new cubes of a step, to keep the best `width` of them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum BeamRanking {
    /// By the network's value, like DeepCubeA ranks by its learned cost-to-go. The policy is not
    /// used.
    Value,
    /// By the probability of the path to the cube under the network's policy, `Σ ln p(move)`, like
    /// a language model's beam search. The new cubes are ranked before they are evaluated, so only
    /// the kept ones are: about 11 times fewer evaluations per step than [`Self::Value`] at the
    /// same width.
    Policy,
    /// By value, expanding only each cube's `k` most likely moves under the policy: `k`/11 of the
    /// evaluations of [`Self::Value`] at the same width.
    Top(usize),
    /// By `ln value + weight × Σ ln p(move)`: the value, with paths the policy finds unlikely
    /// pushed down.
    Mix(f32),
    /// By `ln value(parent) + weight × Σ ln p(move)`: [`Self::Mix`] with the value of the cube
    /// before the move, which the search has evaluated already. Like [`Self::Policy`] it ranks the
    /// new cubes before evaluating them, at the same evaluations, and adds how near to solved the
    /// path had come one move earlier.
    Parent(f32),
}

impl BeamRanking {
    fn uses_policy(self) -> bool {
        self != Self::Value
    }

    /// Whether the new cubes are ranked from what is known of their parents, so that only the kept
    /// ones are evaluated.
    fn ranks_before_evaluating(self) -> bool {
        matches!(self, Self::Policy | Self::Parent(_))
    }
}

impl std::str::FromStr for BeamRanking {
    type Err = String;

    /// `value`, `policy`, `top<k>` (e.g. `top4`), `mix<weight>` (e.g. `mix0.5`) or `parent<weight>`.
    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("beam ranking '{s}' is not value, policy, top<k>, mix<weight> or parent<weight>");
        let weight = |w: &str| w.parse().ok().filter(|w: &f32| w.is_finite() && *w >= 0.0);
        match s {
            "value" => Ok(Self::Value),
            "policy" => Ok(Self::Policy),
            _ => {
                if let Some(k) = s.strip_prefix("top") {
                    k.parse().ok().filter(|&k: &usize| k >= 1).map(Self::Top).ok_or_else(bad)
                } else if let Some(w) = s.strip_prefix("mix") {
                    weight(w).map(Self::Mix).ok_or_else(bad)
                } else if let Some(w) = s.strip_prefix("parent") {
                    weight(w).map(Self::Parent).ok_or_else(bad)
                } else {
                    Err(bad())
                }
            }
        }
    }
}

impl fmt::Display for BeamRanking {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Value => write!(f, "value"),
            Self::Policy => write!(f, "policy"),
            Self::Top(k) => write!(f, "top{k}"),
            Self::Mix(w) => write!(f, "mix{w}"),
            Self::Parent(w) => write!(f, "parent{w}"),
        }
    }
}

/// How a beam search runs: at most `width` cubes per step, ranked by `ranking`, the network seeing
/// batches of up to `max_batch` cubes.
///
/// `max_evaluations` stops a cube's search once it has evaluated that many cubes (after the step
/// that reaches it): a fixed compute budget per cube. `u64::MAX` (the default) means no limit.
///
/// `mass` and `margin` let the network's certainty set how much is searched (both off by
/// default):
/// - `mass < 1` expands each cube by its most likely moves under the policy until their prior
///   (over the moves allowed there) adds up to `mass`, at least one: few moves where the network
///   is sure, many where it is not.
/// - A finite `margin` keeps only the cubes whose score is within `margin` of the step's best, in
///   the units of [`Self::value_score`]: a narrow beam where one cube stands out, up to `width`
///   where many look alike.
///
/// `memory` is the number of latest steps whose kept cubes a search remembers (see [`SeenCubes`]),
/// to drop a cube it reaches again: `usize::MAX` (the default) remembers them all, so the search
/// never walks in circles; `1` only drops a cube reached twice in the same step. A short memory keeps a wide
/// beam's memory from growing with the length of the search, and must still cover the short
/// loops (four times the same turn comes back after four steps): ranked by policy on random
/// 4×4×4 cubes, 1 or 2 steps solved 2 of 100 where 8 steps and all solved 22.
///
/// `distance` is how the network's values measure the moves to solved (as in its training).
///
/// `moves` are the moves the beam may take (all by default), and `nearest` makes each search
/// note the kept cubes nearest to solved ([`Nearest`], off by default): both for looking into
/// what a search does, see [`beam_search`]. `nearest` gives per move the classes it changes, as
/// bits (a move beyond the slice changes none), and a search notes one cube per class of path:
/// the classes its moves changed an odd number of times. With the parities a move changes
/// ([`super::cube_groups::PieceGroups::odd`]), the paths of one class lead to cubes of one
/// parity, of which only one holds the solved cube; in the others the nearest cube is a swap of
/// two bricks, which shows fewer stickers amiss than anything the solved cube's class has.
///
/// `endings` are cubes with a known rest of the way (none by default), also for looking into a
/// search and not a way to solve: a search ends as soon as it keeps one of them and the task's
/// turns suffice for the rest, of several in a step the one with the fewest turns in all. The
/// rest costs no evaluation and no ranking, as a sequence that solves the cube costs none as a
/// move of its own: so the endings taken tell which sequences the cube's moves lack
/// ([`super::cube_growth`] chooses a cube's sequences so). With `ahead`, a step's new cubes are
/// looked up as well, before the ranking drops most of them: a table lookup per new cube, as a
/// way to solve with the table in place of sequences as moves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeamSearch {
    pub width: usize,
    pub ranking: BeamRanking,
    pub max_batch: usize,
    pub mass: f32,
    pub margin: f32,
    pub max_evaluations: u64,
    pub memory: usize,
    pub distance: Distance,
    pub moves: BeamMoves,
    pub nearest: Option<&'static [u64]>,
    pub endings: Option<&'static Endings>,
    pub ahead: bool,
}

impl BeamSearch {
    /// `width` cubes per step by `ranking`, every move expanded, no margin, no evaluation limit,
    /// the kept cubes of every step remembered, for a network trained on values
    /// `0.9^(moves to solved)` (the cube's default).
    pub const fn new(width: usize, ranking: BeamRanking, max_batch: usize) -> Self {
        Self {
            width,
            ranking,
            max_batch,
            mass: 1.0,
            margin: f32::INFINITY,
            max_evaluations: u64::MAX,
            memory: usize::MAX,
            distance: Distance::Discount(0.9),
            moves: BeamMoves::All,
            nearest: None,
            endings: None,
            ahead: false,
        }
    }

    /// A network value as the beam weighs it against log-probabilities and margins: `ln value`
    /// for values `γ^(moves to solved)` (so `ln γ` per move), minus the moves to solved for a
    /// linear distance (so `1` per move). Of two bands, the lower continues below the least
    /// value of the upper, by the logarithm of the worth a value stands for.
    fn value_score(&self, value: f32) -> f32 {
        const LEAST: f32 = 1e-6;
        match self.distance {
            Distance::Bands(_) if value <= 0.0 => LEAST.ln() + (value + 1.0).max(LEAST).ln(),
            Distance::Discount(_) | Distance::Bands(_) => value.max(LEAST).ln(),
            Distance::Linear { .. } => -self.distance.moves(value),
        }
    }

    fn uses_priors(&self) -> bool {
        self.ranking.uses_policy() || self.mass < 1.0
    }

    /// A ranking score in the units of [`Self::value_score`], for the margin.
    fn log_score(&self, score: f32) -> f32 {
        match self.ranking {
            BeamRanking::Value | BeamRanking::Top(_) => self.value_score(score),
            BeamRanking::Policy | BeamRanking::Mix(_) | BeamRanking::Parent(_) => score,
        }
    }
}

/// A cube of a beam: its stickers, the move that led to it, the quarter turns of the path to it
/// ([`StickerCube::cost`]), the path's class ([`BeamSearch::nearest`]), its log-probability, the
/// network's value of the cube, and the log-probabilities of its next moves (value 1 and
/// log-probabilities 0 when the ranking doesn't use them).
#[derive(Clone, Copy)]
struct Node<const S: usize, const P: usize> {
    stickers: [u8; S],
    last: CubeMove,
    turns: u16,
    class: u64,
    log_p: f32,
    value: f32,
    priors: [f32; P],
}

/// One cube's search: its beam, the path back to the start of every cube of every step so far,
/// the cubes it has seen, and how it ended.
struct Beam<const S: usize, const P: usize> {
    /// The current step's cubes; `frontier[i]` is node `i` of the last level of `levels`.
    frontier: Vec<Node<S, P>>,
    /// Per step, per kept cube: its parent's index in the step before, and the move from there.
    levels: Vec<Vec<(u32, CubeMove)>>,
    seen: SeenCubes,
    budget: usize,
    /// Cubes of this search the network has evaluated.
    evaluations: u64,
    solved: Option<Solution>,
    alive: bool,
    /// Why the search ended, once it has.
    stop: BeamStop,
    /// Whether the budget kept a cube of the current step from a move.
    cut: bool,
    /// Per class of path the kept cube nearest to solved, if the search notes them.
    nearest: Vec<(u64, Nearest<S>)>,
}

impl<const S: usize, const P: usize> Beam<S, P> {
    /// The moves from the start to node `index` of the last level.
    fn to(&self, mut index: usize) -> Solution {
        let mut moves = Vec::with_capacity(self.levels.len());
        for level in self.levels.iter().skip(1).rev() {
            let (parent, mv) = level[index];
            moves.push(mv);
            index = parent as usize;
        }
        moves.reverse();
        moves
    }

    /// The moves from the start to node `index` of the last level, then `last`.
    fn path(&self, index: usize, last: CubeMove) -> Solution {
        let mut moves = self.to(index);
        moves.push(last);
        moves
    }

    /// The moves to the kept cube whose path the policy finds likeliest, of several the first.
    fn likeliest(&self) -> Solution {
        let better = |best: usize, (i, node): (usize, &Node<S, P>)| if node.log_p > self.frontier[best].log_p { i } else { best };
        self.to(self.frontier.iter().enumerate().fold(0, better))
    }
}

/// A new cube of a step: its beam, stickers, the move from its parent, the quarter turns and the
/// class of its path, the parent's index in the beam's frontier, and the path's log-probability.
struct Child<const S: usize> {
    beam: usize,
    stickers: [u8; S],
    mv: CubeMove,
    turns: u16,
    class: u64,
    parent: u32,
    log_p: f32,
}

/// The network, evaluating cubes in batches of up to `max_batch` and counting the evaluations.
struct Net<'a, C, E, const I: usize, const P: usize> {
    cube: std::marker::PhantomData<C>,
    evaluator: &'a E,
    /// The inference worker the batches are evaluated as (it picks the evaluator's model replica).
    worker: usize,
    max_batch: usize,
    /// The moves the probabilities are taken among: the first so many.
    among: usize,
    evaluations: u64,
    inputs: Vec<[f32; I]>,
    policies: Vec<[f32; P]>,
    outputs: Vec<[f32; 1]>,
}

impl<C, E, const I: usize, const P: usize> Net<'_, C, E, I, P>
where
    E: BatchEvaluator<I, P, 1>,
{
    /// The value and the log-probabilities of the next moves of each cube, appended to `values`
    /// and `priors`.
    fn evaluate<const S: usize>(&mut self, cubes: impl Iterator<Item = [u8; S]>, values: &mut Vec<f32>, priors: &mut Vec<[f32; P]>)
    where
        C: StickerCube<S, I, P>,
    {
        let cubes: Vec<_> = cubes.collect();
        for chunk in cubes.chunks(self.max_batch) {
            let n = chunk.len();
            self.inputs.resize(n, [0.0; I]);
            self.policies.resize(n, [0.0; P]);
            self.outputs.resize(n, [0.0; 1]);
            for (input, stickers) in self.inputs.iter_mut().zip(chunk) {
                C::encode_stickers(stickers, input);
            }
            self.evaluator.evaluate_batch(self.worker, &self.inputs[..n], &mut self.policies[..n], &mut self.outputs[..n]);
            values.extend(self.outputs[..n].iter().map(|v| v[0]));
            priors.extend(self.policies[..n].iter().map(|logits| log_softmax(logits, self.among)));
            self.evaluations += n as u64;
        }
    }
}

/// The log-probabilities of the first `among` moves among themselves; the others get none.
fn log_softmax<const P: usize>(logits: &[f32; P], among: usize) -> [f32; P] {
    let max = logits[..among].iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = logits[..among].iter().map(|&l| (l - max).exp()).sum::<f32>().ln() + max;
    std::array::from_fn(|mv| if mv < among { logits[mv] - log_sum } else { f32::NEG_INFINITY })
}

/// [`beam_search`] for the solutions alone: per task the solution found (`None`: none within the
/// budget), and the number of network evaluations.
pub fn beam_solve<C, E, const S: usize, const I: usize, const P: usize>(
    evaluator: &E,
    worker: usize,
    tasks: &[BeamTask<S>],
    search: BeamSearch,
) -> (Vec<Option<Solution>>, u64)
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    let (ends, evaluations) = beam_search::<C, E, S, I, P>(evaluator, worker, tasks, search);
    (ends.into_iter().map(|end| end.solution).collect(), evaluations)
}

/// Solves `tasks` by beam search as `search` says, evaluating cubes as inference worker `worker`
/// (a libtorch evaluator runs them on its model replica `worker % replicas`). Returns per task how
/// its search ended ([`BeamEnd`]), and the number of network evaluations.
///
/// Every step expands each live beam by all moves except undoing the last one ([`BeamRanking::Top`]:
/// its most likely ones). A beam ends with a solve as soon as one of its new cubes is solved;
/// cubes its search has seen before are dropped (so it never walks in circles); of the rest, the
/// `width` ranked highest form the next beam. A beam also ends when its budget is used up or
/// nothing new is left.
pub fn beam_search<C, E, const S: usize, const I: usize, const P: usize>(
    evaluator: &E,
    worker: usize,
    tasks: &[BeamTask<S>],
    search: BeamSearch,
) -> (Vec<BeamEnd<S>>, u64)
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    let solved_stickers = C::solved();
    let BeamSearch { width, ranking, max_batch, mass, margin, max_evaluations, memory, .. } = search;
    let width = width.max(1);
    let allowed = if search.moves == BeamMoves::All { C::moves() } else { C::turns() };
    let unlike = |stickers: &[u8; S]| stickers.iter().zip(&solved_stickers).filter(|(a, b)| a != b).count();
    let classes: [u64; P] = std::array::from_fn(|mv| search.nearest.and_then(|c| c.get(mv)).copied().unwrap_or(0));
    // Notes `stickers` if no cube of its class noted so far is as near to solved.
    let note = |noted: &mut Vec<(u64, Nearest<S>)>, stickers: &[u8; S], class: u64, turns: u16, step: usize| {
        let cube = Nearest { stickers: *stickers, unlike: unlike(stickers), turns: usize::from(turns), step };
        match noted.iter_mut().find(|(c, _)| *c == class) {
            Some((_, nearest)) if cube.unlike < nearest.unlike => *nearest = cube,
            Some(_) => {}
            None => noted.push((class, cube)),
        }
    };
    let mut net = Net::<C, E, I, P> {
        cube: std::marker::PhantomData,
        evaluator,
        worker,
        max_batch: max_batch.max(1),
        among: if search.moves == BeamMoves::Turns { allowed } else { C::moves() },
        evaluations: 0,
        inputs: Vec::new(),
        policies: Vec::new(),
        outputs: Vec::new(),
    };
    let (mut values, mut priors) = (Vec::new(), Vec::new());
    if search.uses_priors() {
        net.evaluate(tasks.iter().map(|t| t.stickers), &mut values, &mut priors);
    }
    let mut beams: Vec<Beam<S, P>> = tasks
        .iter()
        .enumerate()
        .map(|(i, t)| {
            let solved = t.stickers == solved_stickers;
            let priors = priors.get(i).copied().unwrap_or([0.0; P]);
            let value = values.get(i).copied().unwrap_or(1.0);
            let mut seen = SeenCubes::default();
            seen.insert(&t.stickers);
            let mut nearest = Vec::new();
            if search.nearest.is_some() {
                note(&mut nearest, &t.stickers, 0, 0, 0);
            }
            let start = Node { stickers: t.stickers, last: NO_MOVE, turns: 0, class: 0, log_p: 0.0, value, priors };
            Beam {
                frontier: vec![start],
                levels: vec![vec![(u32::MAX, NO_MOVE)]],
                seen,
                budget: t.budget,
                evaluations: u64::from(search.uses_priors()),
                solved: solved.then(Vec::new),
                alive: !solved && t.budget > 0,
                stop: if solved { BeamStop::Solved } else { BeamStop::Budget },
                cut: false,
                nearest,
            }
        })
        .collect();

    let mut children: Vec<Child<S>> = Vec::new();
    let mut scores: Vec<f32> = Vec::new();
    let mut moves: Vec<CubeMove> = Vec::with_capacity(P);
    let costs: [u16; P] = std::array::from_fn(|mv| if mv < C::moves() { C::cost(mv as CubeMove) as u16 } else { 0 });
    let mut steps = vec![0; beams.len()];
    for step in 1.. {
        // Expand every live beam; children are grouped by beam, in beam order.
        children.clear();
        for (b, beam) in beams.iter_mut().enumerate() {
            if !beam.alive {
                continue;
            }
            if step > beam.budget {
                (beam.alive, beam.stop) = (false, BeamStop::Budget);
                continue;
            }
            if let Some(endings) = search.endings {
                let rest = |node: &Node<S, P>| endings.get(node.stickers.as_slice());
                let known = |(i, node)| rest(node).map(|rest| (usize::from(node.turns) + rest.len(), i, rest));
                let within = |(turns, ..): &(usize, usize, &Vec<u8>)| *turns <= beam.budget;
                let ended = beam.frontier.iter().enumerate().filter_map(known).filter(within).min();
                if let Some((_, index, rest)) = ended {
                    let (first, then) = rest.split_first().expect("a cube with a rest of the way is not solved");
                    let mut solution = beam.path(index, CubeMove::from(*first));
                    solution.extend(then.iter().map(|&turn| CubeMove::from(turn)));
                    beam.solved = Some(solution);
                    (beam.alive, beam.stop) = (false, BeamStop::Ending(rest.len()));
                    continue;
                }
            }
            steps[b] = step;
            beam.seen.start_step(memory);
            beam.cut = false;
            // With `ahead`: the new cube with a known rest that takes the fewest turns in all.
            let known = search.endings.filter(|_| search.ahead);
            let mut ahead: Option<(usize, usize, CubeMove, &Vec<u8>)> = None;
            'expand: for (parent, node) in beam.frontier.iter().enumerate() {
                moves.clear();
                // A task's budget is in quarter turns: a sequence takes several of them.
                let fits = |mv: CubeMove| usize::from(node.turns + costs[mv as usize]) <= beam.budget;
                let onward = |mv: &CubeMove| node.last == NO_MOVE || *mv != node.last ^ 1;
                moves.extend((0..allowed as CubeMove).filter(onward));
                let all = moves.len();
                moves.retain(|&mv| fits(mv));
                beam.cut |= moves.len() < all;
                if let BeamRanking::Top(k) = ranking {
                    moves.sort_unstable_by(|&x, &y| node.priors[y as usize].total_cmp(&node.priors[x as usize]));
                    moves.truncate(k);
                }
                if mass < 1.0 {
                    moves.sort_unstable_by(|&x, &y| node.priors[y as usize].total_cmp(&node.priors[x as usize]));
                    let p = |mv: CubeMove| node.priors[mv as usize].exp();
                    let total: f32 = moves.iter().map(|&mv| p(mv)).sum();
                    let mut sum = 0.0;
                    let n = moves.iter().position(|&mv| {
                        sum += p(mv);
                        sum >= mass * total
                    });
                    moves.truncate(n.map_or(moves.len(), |i| i + 1));
                }
                for &mv in &moves {
                    let stickers = C::turn(&node.stickers, mv);
                    if stickers == solved_stickers {
                        beam.solved = Some(beam.path(parent, mv));
                        (beam.alive, beam.stop) = (false, BeamStop::Solved);
                        break 'expand;
                    }
                    if beam.seen.propose(&stickers) {
                        let log_p = node.log_p + node.priors[mv as usize];
                        let turns = node.turns + costs[mv as usize];
                        if let Some(rest) = known.and_then(|known| known.get(stickers.as_slice())) {
                            let all = usize::from(turns) + rest.len();
                            if all <= beam.budget && ahead.is_none_or(|(least, ..)| all < least) {
                                ahead = Some((all, parent, mv, rest));
                            }
                        }
                        let class = node.class ^ classes[mv as usize];
                        children.push(Child { beam: b, stickers, mv, turns, class, parent: parent as u32, log_p });
                    }
                }
            }
            if let (true, Some((_, parent, mv, rest))) = (beam.alive, ahead) {
                let mut solution = beam.path(parent, mv);
                solution.extend(rest.iter().map(|&turn| CubeMove::from(turn)));
                beam.solved = Some(solution);
                (beam.alive, beam.stop) = (false, BeamStop::Ending(rest.len()));
            }
        }
        children.retain(|c| beams[c.beam].alive);

        // Rank the new cubes: from their parents before any evaluation, or by their own values.
        if !ranking.ranks_before_evaluating() {
            children.iter().for_each(|c| beams[c.beam].evaluations += 1);
        }
        values.clear();
        priors.clear();
        scores.clear();
        if let BeamRanking::Parent(weight) = ranking {
            let parent_value = |c: &Child<S>| beams[c.beam].frontier[c.parent as usize].value;
            scores.extend(children.iter().map(|c| search.value_score(parent_value(c)) + weight * c.log_p));
        } else if ranking == BeamRanking::Policy {
            scores.extend(children.iter().map(|c| c.log_p));
        } else {
            net.evaluate(children.iter().map(|c| c.stickers), &mut values, &mut priors);
            scores.extend(children.iter().zip(&values).map(|(c, &v)| match ranking {
                BeamRanking::Mix(weight) => search.value_score(v) + weight * c.log_p,
                _ => v,
            }));
        }

        // Each beam keeps its `width` best children; a live beam without any has nothing new left.
        let mut kept: Vec<usize> = Vec::new();
        let mut got_children = vec![false; beams.len()];
        let mut start = 0;
        while start < children.len() {
            let b = children[start].beam;
            got_children[b] = true;
            let end = start + children[start..].iter().take_while(|c| c.beam == b).count();
            let mut order: Vec<usize> = (start..end).collect();
            if order.len() > width {
                order.select_nth_unstable_by(width - 1, |&x, &y| scores[y].total_cmp(&scores[x]));
                order.truncate(width);
            }
            if margin.is_finite() {
                let best = order.iter().map(|&i| search.log_score(scores[i])).fold(f32::NEG_INFINITY, f32::max);
                order.retain(|&i| search.log_score(scores[i]) >= best - margin);
            }
            kept.extend(order);
            start = end;
        }
        kept.iter().map(|&i| &children[i]).for_each(|c| _ = beams[c.beam].seen.insert(&c.stickers));
        // A ranking from the parents evaluates only the cubes it keeps: they rank the next step.
        let (kept_values, kept_priors): (Vec<f32>, Vec<[f32; P]>) = if ranking.ranks_before_evaluating() {
            kept.iter().for_each(|&i| beams[children[i].beam].evaluations += 1);
            net.evaluate(kept.iter().map(|&i| children[i].stickers), &mut values, &mut priors);
            (std::mem::take(&mut values), std::mem::take(&mut priors))
        } else if search.uses_priors() {
            kept.iter().map(|&i| (values[i], priors[i])).unzip()
        } else {
            (vec![1.0; kept.len()], vec![[0.0; P]; kept.len()])
        };
        // A search without new cubes ends below: it keeps the cubes it had.
        for (beam, _) in beams.iter_mut().zip(&got_children).filter(|(beam, got)| beam.alive && **got) {
            beam.frontier.clear();
            beam.levels.push(Vec::new());
        }
        for ((&i, &value), &priors) in kept.iter().zip(&kept_values).zip(&kept_priors) {
            let c = &children[i];
            let beam = &mut beams[c.beam];
            let (stickers, last, turns, class) = (c.stickers, c.mv, c.turns, c.class);
            if search.nearest.is_some() {
                note(&mut beam.nearest, &stickers, class, turns, step);
            }
            beam.frontier.push(Node { stickers, last, turns, class, log_p: c.log_p, value, priors });
            beam.levels.last_mut().expect("a level per step").push((c.parent, c.mv));
        }
        for (beam, &got) in beams.iter_mut().zip(&got_children).filter(|(beam, _)| beam.alive) {
            if !got {
                (beam.alive, beam.stop) = (false, if beam.cut { BeamStop::Budget } else { BeamStop::NothingNew });
            } else if beam.evaluations >= max_evaluations {
                (beam.alive, beam.stop) = (false, BeamStop::Evaluations);
            }
        }
        if beams.iter().all(|b| !b.alive) {
            break;
        }
    }
    let end = |(b, steps): (Beam<S, P>, usize)| {
        let way = b.solved.is_none().then(|| b.likeliest());
        BeamEnd { solution: b.solved, way, stop: b.stop, steps, nearest: b.nearest }
    };
    (beams.into_iter().zip(steps).map(end).collect(), net.evaluations)
}

/// [`beam_search_many`] for the solutions alone: the searched tasks' indices with their
/// solutions, in index order, and the number of network evaluations.
pub fn beam_solve_many<C, E, const S: usize, const I: usize, const P: usize>(
    evaluator: &E,
    tasks: &[BeamTask<S>],
    search: BeamSearch,
    group: usize,
    threads: usize,
    deadline: Option<Instant>,
) -> (Vec<(usize, Option<Solution>)>, u64)
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    let (ends, evaluations) = beam_search_many::<C, E, S, I, P>(evaluator, tasks, search, group, threads, deadline);
    (ends.into_iter().map(|(i, end)| (i, end.solution)).collect(), evaluations)
}

/// [`beam_search`] on `threads` threads, each solving groups of `group` tasks in lockstep. With a
/// `deadline`, no group starts after it (groups already started finish), so only some tasks may
/// be searched. Returns the searched tasks' indices with how their searches ended, in index
/// order, and the number of network evaluations.
///
/// Thread `i` evaluates as inference worker `i`, so the threads spread over the evaluator's model
/// replicas (one per GPU and worker). Threads on the same replica take turns on it, while the rest
/// of their search (moves, hashing, encoding, ranking) runs in parallel.
pub fn beam_search_many<C, E, const S: usize, const I: usize, const P: usize>(
    evaluator: &E,
    tasks: &[BeamTask<S>],
    search: BeamSearch,
    group: usize,
    threads: usize,
    deadline: Option<Instant>,
) -> (Vec<(usize, BeamEnd<S>)>, u64)
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    let group = group.max(1);
    let next = AtomicUsize::new(0);
    let results = Mutex::new((Vec::with_capacity(tasks.len()), 0u64));
    std::thread::scope(|scope| {
        for worker in 0..threads.max(1) {
            let (next, results) = (&next, &results);
            scope.spawn(move || {
                loop {
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        break;
                    }
                    let start = next.fetch_add(group, Ordering::Relaxed);
                    if start >= tasks.len() {
                        break;
                    }
                    let end = (start + group).min(tasks.len());
                    let tasks = &tasks[start..end];
                    let (ends, evaluations) = beam_search::<C, E, S, I, P>(evaluator, worker, tasks, search);
                    let mut r = results.lock().expect("beam results poisoned");
                    r.0.extend(ends.into_iter().enumerate().map(|(i, end)| (start + i, end)));
                    r.1 += evaluations;
                }
            });
        }
    });
    let (mut solved, evaluations) = results.into_inner().expect("beam results poisoned");
    solved.sort_unstable_by_key(|&(i, _)| i);
    (solved, evaluations)
}

/// [`beam_solve_many`] with further tries for the cubes it fails: each in its next view
/// ([`CubeViews`]), until it is solved or `views` of its views are searched. A wide beam buys a
/// higher solve rate with every cube's search; tries spend only on the cubes that need them.
/// Returns per task the solution of the cube itself, whichever view it was found in, and the
/// number of views searched; and the number of network evaluations.
pub fn beam_solve_views<C, E, const S: usize, const I: usize, const P: usize>(
    evaluator: &E,
    tasks: &[BeamTask<S>],
    search: BeamSearch,
    views: usize,
    group: usize,
    threads: usize,
) -> (Vec<(Option<Solution>, usize)>, u64)
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    let all = CubeViews::<S>::new::<C, I, P>();
    let mut results = vec![(None, 0); tasks.len()];
    let mut evaluations = 0;
    for view in 0..views.clamp(1, CubeViews::<S>::COUNT) {
        let open: Vec<usize> = (0..tasks.len()).filter(|&i| results[i].0.is_none()).collect();
        if open.is_empty() {
            break;
        }
        let seen = |&i: &usize| BeamTask { stickers: all.apply(view, &tasks[i].stickers), ..tasks[i] };
        let seen: Vec<BeamTask<S>> = open.iter().map(seen).collect();
        let (found, n) = beam_solve_many::<C, E, S, I, P>(evaluator, &seen, search, group, threads, None);
        evaluations += n;
        for (task, solution) in found {
            let i = open[task];
            results[i] = (solution.map(|s| all.solution::<C, I, P>(view, &tasks[i].stickers, &s)), view + 1);
        }
    }
    (results, evaluations)
}

/// Training positions along `solution` from the cube `stickers`, labelled like a solved round of
/// self-play: the policy target is the solution's move, the value target `distance.value(k)`
/// (e.g. `γ^k`) for a cube `k` quarter turns before the end (the self-play label of a round
/// solved in the same moves).
pub fn solution_positions<C, const S: usize, const I: usize, const P: usize>(
    stickers: [u8; S],
    solution: &[CubeMove],
    distance: Distance,
) -> Vec<TrainingPosition<I, P, 1>>
where
    C: StickerCube<S, I, P>,
{
    let mut cube = stickers;
    let mut positions = Vec::with_capacity(solution.len());
    let mut to_go: usize = solution.iter().map(|&mv| C::cost(mv)).sum();
    for &mv in solution {
        let mut state = [0.0; I];
        C::encode_stickers(&cube, &mut state);
        let mut policy = [0.0; P];
        policy[mv as usize] = 1.0;
        positions.push(TrainingPosition { state, policy, value: [distance.value(to_go as u32)] });
        to_go -= C::cost(mv);
        cube = C::turn(&cube, mv);
    }
    debug_assert_eq!(cube, C::solved(), "the solution does not solve the cube");
    positions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::rubiks_cube::{
        INPUT_SIZE, NUM_MOVES, NUM_STICKERS, POLICY_SIZE, RubiksCube, RubiksMove, RubiksState, SOLVED_STICKERS, apply_move_stickers,
        encode_one_hot, inverse_move,
    };
    use crate::inference::FnBatchEvaluator;
    use rand::prelude::{SeedableRng, SmallRng};

    fn by_value(width: usize, max_batch: usize) -> BeamSearch {
        BeamSearch::new(width, BeamRanking::Value, max_batch)
    }

    /// A value that counts stickers on their solved face: enough to guide short scrambles.
    fn sticker_value() -> impl BatchEvaluator<INPUT_SIZE, POLICY_SIZE, 1> {
        let mut solved = [0.0f32; INPUT_SIZE];
        encode_one_hot(&RubiksState::solved(1), &mut solved);
        FnBatchEvaluator(move |states: &[[f32; INPUT_SIZE]], _p: &mut [[f32; POLICY_SIZE]], v: &mut [[f32; 1]]| {
            for (s, out) in states.iter().zip(v.iter_mut()) {
                out[0] = s.iter().zip(&solved).map(|(a, b)| a * b).sum::<f32>() / 54.0;
            }
        })
    }

    /// Stickers on their solved face, as a share of all 54.
    fn solved_share(stickers: &[u8; NUM_STICKERS]) -> f32 {
        stickers.iter().zip(&SOLVED_STICKERS).filter(|(a, b)| a == b).count() as f32 / 54.0
    }

    /// [`sticker_value`] with a policy that looks one move ahead: each move's logit is the solved
    /// share after it, sharpened.
    fn lookahead() -> impl BatchEvaluator<INPUT_SIZE, POLICY_SIZE, 1> {
        FnBatchEvaluator(|states: &[[f32; INPUT_SIZE]], p: &mut [[f32; POLICY_SIZE]], v: &mut [[f32; 1]]| {
            for ((s, policy), out) in states.iter().zip(p.iter_mut()).zip(v.iter_mut()) {
                let stickers: [u8; NUM_STICKERS] =
                    std::array::from_fn(|i| s[i * 6..i * 6 + 6].iter().position(|&x| x == 1.0).expect("one-hot") as u8);
                out[0] = solved_share(&stickers);
                for mv in 0..NUM_MOVES {
                    policy[mv as usize] = 20.0 * solved_share(&apply_move_stickers(&stickers, mv));
                }
            }
        })
    }

    fn replay(stickers: [u8; NUM_STICKERS], moves: &[RubiksMove]) -> [u8; NUM_STICKERS] {
        moves.iter().fold(stickers, |s, &mv| apply_move_stickers(&s, mv))
    }

    #[test]
    fn beam_search_solves_short_scrambles_and_respects_the_budget() {
        let mut rng = SmallRng::seed_from_u64(3);
        let tasks: Vec<BeamTask<NUM_STICKERS>> = (1..=4)
            .map(|d| BeamTask { stickers: RubiksState::scrambled(d, 0, &mut rng).stickers, budget: 2 * d as usize + 2 })
            .collect();
        let (solved, evaluations) = beam_solve::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, by_value(4096, 1000));
        assert!(evaluations > 0);
        for (task, moves) in tasks.iter().zip(&solved) {
            let moves = moves.as_ref().expect("a wide beam solves a short scramble");
            assert!(moves.len() <= task.budget);
            assert_eq!(replay(task.stickers, moves), SOLVED_STICKERS, "the returned path solves the cube");
        }
        // Without any budget nothing is solved, and an already solved cube needs no moves.
        let none = [BeamTask { stickers: tasks[3].stickers, budget: 0 }, BeamTask { stickers: SOLVED_STICKERS, budget: 5 }];
        assert_eq!(beam_solve::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &none, by_value(8, 8)).0, vec![None, Some(Vec::new())]);
    }

    #[test]
    fn a_search_tells_why_it_ended_and_which_kept_cube_was_nearest() {
        let stickers = replay(SOLVED_STICKERS, &[0, 2, 4]);
        let unlike = |s: &[u8; NUM_STICKERS]| s.iter().zip(&SOLVED_STICKERS).filter(|(a, b)| a != b).count();
        let tasks = [BeamTask { stickers, budget: 8 }, BeamTask { stickers, budget: 2 }];
        // One class for every path, and then a class per parity of the turns.
        let search = BeamSearch { nearest: Some(&[]), ..by_value(4096, 1000) };
        let (ends, _) = beam_search::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, search);
        let solved = &ends[0];
        assert_eq!((solved.stop, solved.steps, solved.solution.as_ref().map(Vec::len)), (BeamStop::Solved, 3, Some(3)));
        // Two turns do not undo three: the search ends at its budget, a turn from solved at best.
        assert_eq!((ends[1].stop, ends[1].steps, &ends[1].solution), (BeamStop::Budget, 2, &None));
        // In place of a solution it has the way to a cube it kept last; a solved search has none.
        assert_eq!((solved.way.as_ref(), ends[1].way.as_ref().map(Vec::len)), (None, Some(2)));
        let [(0, nearest)] = ends[1].nearest[..] else { panic!("one class, one cube: {:?}", ends[1].nearest) };
        assert_eq!((nearest.step, nearest.turns, nearest.unlike), (2, 2, unlike(&nearest.stickers)));
        assert!(nearest.unlike < unlike(&stickers));
        assert!((0..18).any(|mv| apply_move_stickers(&nearest.stickers, mv) == SOLVED_STICKERS));
        let by_parity = BeamSearch { nearest: Some(&[1; 18]), ..search };
        let (ends, _) = beam_search::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, by_parity);
        let [(0, even), (1, odd)] = ends[1].nearest[..] else { panic!("two classes: {:?}", ends[1].nearest) };
        assert_eq!((even.turns, even.stickers, odd.turns), (2, nearest.stickers, 1));
        // Unasked, no cube is noted.
        let (ends, _) = beam_search::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, by_value(4096, 1000));
        assert!(ends.iter().all(|end| end.nearest.is_empty()));
    }

    #[test]
    fn a_kept_cube_with_a_known_rest_of_the_way_ends_the_search() {
        // Five turns from solved, and the cubes two turns from solved known with their rest.
        let scramble = [0, 2, 4, 6, 8];
        let stickers = replay(SOLVED_STICKERS, &scramble);
        let rest: Vec<u8> = scramble[..2].iter().rev().map(|mv| (mv ^ 1) as u8).collect();
        let known = replay(SOLVED_STICKERS, &scramble[..2]).to_vec();
        let endings: &Endings = Box::leak(Box::new(HashMap::from([(known, rest)])));
        let tasks = [BeamTask { stickers, budget: 5 }, BeamTask { stickers, budget: 4 }];
        let search = BeamSearch { endings: Some(endings), ..by_value(4096, 1000) };
        let (ends, _) = beam_search::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, search);
        let solution = ends[0].solution.as_ref().expect("three turns to the known cube and its two");
        assert_eq!((ends[0].stop, ends[0].steps, solution.len()), (BeamStop::Ending(2), 3, 5));
        assert_eq!(replay(stickers, solution), SOLVED_STICKERS);
        // The rest counts against the task's turns as the moves before it do.
        assert_eq!((ends[1].stop, &ends[1].solution), (BeamStop::Budget, &None));
        // A task's own cube may be one of them.
        let tasks = [BeamTask { stickers: replay(SOLVED_STICKERS, &scramble[..2]), budget: 2 }];
        let (ends, evaluations) = beam_search::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, search);
        assert_eq!((ends[0].stop, ends[0].steps, evaluations), (BeamStop::Ending(2), 0, 0));
    }

    #[test]
    fn a_beam_of_single_turns_takes_no_sequence() {
        use crate::games::ncube::{SLOTTED_MOVES, SequenceCube4 as Cube, with_chosen_sequences};
        with_chosen_sequences();
        let flat = FnBatchEvaluator(|_: &[[f32; 576]], p: &mut [[f32; SLOTTED_MOVES]], v: &mut [[f32; 1]]| {
            p.iter_mut().for_each(|p| p.fill(0.0));
            v.iter_mut().for_each(|v| v[0] = 0.5);
        });
        // The cube's first sequence: a commutator of two turns.
        let turns = <Cube as StickerCube<96, 576, SLOTTED_MOVES>>::turns();
        let sequence = turns as CubeMove;
        let task = [BeamTask { stickers: Cube::turn(&Cube::solved(), sequence), budget: 4 }];
        let solve = |moves| {
            let search = BeamSearch { moves, ..by_value(16384, 8192) };
            beam_solve::<Cube, _, 96, 576, SLOTTED_MOVES>(&flat, 0, &task, search).0[0].clone().expect("four turns undo it")
        };
        assert_eq!(solve(BeamMoves::All), vec![sequence ^ 1]);
        for moves in [BeamMoves::Turns, BeamMoves::TurnsAsGiven] {
            let solution = solve(moves);
            assert!(solution.len() == 4 && solution.iter().all(|&mv| usize::from(mv) < turns), "{solution:?}");
        }
        // Among the turns alone their probabilities add up to one, and a sequence has none.
        let (all, two) = (log_softmax(&[0.0, 0.0, 1.0], 3), log_softmax(&[0.0, 0.0, 1.0], 2));
        assert!((two[0] - 0.5f32.ln()).abs() < 1e-6 && two[2] == f32::NEG_INFINITY && all[0] < two[0]);
    }

    #[test]
    fn a_short_memory_forgets_the_cubes_of_older_steps_and_still_solves() {
        let mut seen = SeenCubes::default();
        assert!(seen.insert(&[0u8; 4]), "the start");
        for step in 1..=3u8 {
            seen.start_step(2);
            assert!(seen.insert(&[step; 4]) && !seen.insert(&[step; 4]));
        }
        // Steps 2 and 3 are remembered and the start is, step 1 is forgotten.
        assert!(!seen.insert(&[0; 4]) && !seen.insert(&[2; 4]) && !seen.insert(&[3; 4]));
        assert!(seen.insert(&[1; 4]));
        // A search that remembers everything keeps no list of steps.
        let mut all = SeenCubes::default();
        (1..=3u8).for_each(|step| {
            all.start_step(usize::MAX);
            all.insert(&[step; 4]);
        });
        assert!(!all.insert(&[1; 4]) && all.steps.is_empty());
        // A cube is ranked once a step, and again in a later step unless the beam kept it.
        assert!(all.propose(&[9; 4]) && !all.propose(&[9; 4]) && !all.propose(&[1; 4]));
        all.start_step(usize::MAX);
        assert!(all.propose(&[9; 4]) && all.insert(&[9; 4]));
        all.start_step(usize::MAX);
        assert!(!all.propose(&[9; 4]));

        let mut rng = SmallRng::seed_from_u64(3);
        let task = |d| BeamTask { stickers: RubiksState::scrambled(d, 0, &mut rng).stickers, budget: 10 };
        let tasks: Vec<BeamTask<NUM_STICKERS>> = (1..=4).map(task).collect();
        for memory in [1, 2, usize::MAX] {
            let search = BeamSearch { memory, ..BeamSearch::new(64, BeamRanking::Policy, 1000) };
            let (solved, _) = beam_solve::<RubiksCube, _, _, _, _>(&lookahead(), 0, &tasks, search);
            for (task, moves) in tasks.iter().zip(&solved) {
                let moves = moves.as_ref().unwrap_or_else(|| panic!("memory {memory} solves a short scramble"));
                assert_eq!(replay(task.stickers, moves), SOLVED_STICKERS);
            }
        }
    }

    #[test]
    fn every_ranking_returns_valid_solutions_and_the_policy_needs_fewer_evaluations() {
        let mut rng = SmallRng::seed_from_u64(7);
        let tasks: Vec<BeamTask<NUM_STICKERS>> =
            (0..8).map(|i| BeamTask { stickers: RubiksState::scrambled(2 + i % 3, 0, &mut rng).stickers, budget: 10 }).collect();
        let mut evaluations = Vec::new();
        let parent = BeamRanking::Parent(0.5);
        for ranking in [BeamRanking::Value, BeamRanking::Policy, BeamRanking::Top(4), BeamRanking::Mix(0.5), parent] {
            let (solved, n) = beam_solve::<RubiksCube, _, _, _, _>(&lookahead(), 0, &tasks, BeamSearch::new(64, ranking, 1000));
            for (task, moves) in tasks.iter().zip(&solved) {
                let moves = moves.as_ref().unwrap_or_else(|| panic!("{ranking} solves a short scramble"));
                assert_eq!(replay(task.stickers, moves), SOLVED_STICKERS, "{ranking}: the path solves the cube");
            }
            evaluations.push(n);
        }
        // The policy ranking evaluates only the cubes it keeps, `top4` 4 of 11 moves per cube.
        assert!(evaluations[1] < evaluations[0] / 2 && evaluations[2] < evaluations[0] / 2, "{evaluations:?}");
        // Ranking by the parent's value evaluates only the kept cubes too.
        assert!(evaluations[4] < evaluations[0] / 2, "{evaluations:?}");
    }

    #[test]
    fn prior_mass_and_margin_narrow_the_search_where_the_network_is_sure() {
        let mut rng = SmallRng::seed_from_u64(11);
        let tasks: Vec<BeamTask<NUM_STICKERS>> =
            (0..8).map(|i| BeamTask { stickers: RubiksState::scrambled(2 + i % 3, 0, &mut rng).stickers, budget: 10 }).collect();
        let full = BeamSearch::new(64, BeamRanking::Mix(0.5), 1000);
        let (solved, all) = beam_solve::<RubiksCube, _, _, _, _>(&lookahead(), 0, &tasks, full);
        // A margin wider than any score difference and the whole prior mass change nothing.
        let loose = BeamSearch { mass: 1.0, margin: 1e9, ..full };
        assert_eq!(beam_solve::<RubiksCube, _, _, _, _>(&lookahead(), 0, &tasks, loose), (solved, all));

        // The look-ahead policy is sharp: a mass of 0.9 expands about one move per cube.
        let sure = BeamSearch { mass: 0.9, ..full };
        let (solved, n) = beam_solve::<RubiksCube, _, _, _, _>(&lookahead(), 0, &tasks, sure);
        assert!(n < all / 4, "{n} of {all} evaluations");
        for (task, moves) in tasks.iter().zip(&solved) {
            if let Some(moves) = moves {
                assert_eq!(replay(task.stickers, moves), SOLVED_STICKERS, "the path solves the cube");
            }
        }
        // The smallest mass expands one move per cube: one cube per step, one evaluation each.
        let one = BeamTask { budget: 6, ..tasks[0] };
        let (_, n) = beam_solve::<RubiksCube, _, _, _, _>(&lookahead(), 0, &[one], BeamSearch { mass: 1e-6, ..full });
        assert!(n <= 1 + 6, "{n}");
        // An evaluation limit stops the search after the step that reaches it.
        let deep = BeamTask { stickers: RubiksState::scrambled(12, 0, &mut rng).stickers, budget: 20 };
        let (capped, n) = beam_solve::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &[deep], BeamSearch { max_evaluations: 300, ..by_value(64, 1000) });
        assert!(capped[0].is_none() && (300..300 + 64 * 11).contains(&n), "{n}");
        let (_, alone) = beam_solve::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, by_value(64, 1000));
        let (_, apart) = beam_solve::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, BeamSearch { max_evaluations: u64::MAX - 1, ..by_value(64, 1000) });
        assert_eq!(alone, apart, "a limit nobody reaches changes nothing");
        // A margin of 0 keeps only the step's best cubes.
        let (_, n) = beam_solve::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, BeamSearch { margin: 0.0, ..by_value(64, 1000) });
        let (_, wide) = beam_solve::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, by_value(64, 1000));
        assert!(n < wide / 2, "{n} of {wide} evaluations");
    }

    #[test]
    fn of_two_bands_the_beam_ranks_every_way_to_solved_above_every_tidy_cube() {
        let search = BeamSearch { distance: Distance::Bands(0.9), ..BeamSearch::new(16, BeamRanking::Value, 0) };
        let scores = [-1.0, -0.9, -0.1, 0.0, 1e-4, 0.3, 1.0].map(|value| search.value_score(value));
        assert!(scores.is_sorted_by(|a, b| a <= b) && scores.iter().all(|score| score.is_finite()), "{scores:?}");
        assert!(scores[2] < scores[4], "the tidiest cube without a way lies below the farthest with one");
        // Within the upper band as the discount ranks: `ln γ` per move.
        let step = search.value_score(Distance::Bands(0.9).value(4)) - search.value_score(Distance::Bands(0.9).value(5));
        assert!((step + 0.9f32.ln()).abs() < 1e-5);
    }

    #[test]
    fn rankings_parse_and_print() {
        for s in ["value", "policy", "top4", "mix0.5", "parent0.5"] {
            assert_eq!(s.parse::<BeamRanking>().map(|r| r.to_string()), Ok(s.to_string()));
        }
        for s in ["", "top0", "mix-1", "parent", "values"] {
            assert!(s.parse::<BeamRanking>().is_err(), "{s}");
        }
    }

    #[test]
    fn one_move_scrambles_are_solved_in_one_move_with_a_beam_of_one() {
        let tasks: Vec<BeamTask<NUM_STICKERS>> =
            (0..NUM_MOVES).map(|mv| BeamTask { stickers: apply_move_stickers(&SOLVED_STICKERS, mv), budget: 3 }).collect();
        let (solved, _) = beam_solve::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, by_value(1, 7));
        for (mv, moves) in (0..NUM_MOVES).zip(&solved) {
            assert_eq!(moves.as_deref(), Some(&[inverse_move(mv)][..]));
        }
    }

    #[test]
    fn threads_find_the_same_solutions_and_a_past_deadline_starts_nothing() {
        let mut rng = SmallRng::seed_from_u64(5);
        let tasks: Vec<BeamTask<NUM_STICKERS>> =
            (0..12).map(|i| BeamTask { stickers: RubiksState::scrambled(1 + i % 4, 0, &mut rng).stickers, budget: 12 }).collect();
        let (alone, _) = beam_solve::<RubiksCube, _, _, _, _>(&sticker_value(), 0, &tasks, by_value(256, 500));
        let (many, _) = beam_solve_many::<RubiksCube, _, _, _, _>(&sticker_value(), &tasks, by_value(256, 500), 5, 3, None);
        assert_eq!(many.iter().map(|(i, _)| *i).collect::<Vec<_>>(), (0..12).collect::<Vec<_>>());
        assert_eq!(many.into_iter().map(|(_, s)| s).collect::<Vec<_>>(), alone);
        let (none, evaluations) = beam_solve_many::<RubiksCube, _, _, _, _>(&sticker_value(), &tasks, by_value(256, 500), 5, 3, Some(Instant::now()));
        assert!(none.is_empty() && evaluations == 0);
    }

    /// Records the inference worker of every batch, by the thread that evaluated it.
    struct WorkerLog(Mutex<HashSet<(std::thread::ThreadId, usize)>>);

    impl BatchEvaluator<INPUT_SIZE, POLICY_SIZE, 1> for WorkerLog {
        fn evaluate_batch(&self, worker: usize, states: &[[f32; INPUT_SIZE]], p: &mut [[f32; POLICY_SIZE]], v: &mut [[f32; 1]]) {
            self.0.lock().unwrap().insert((std::thread::current().id(), worker));
            sticker_value().evaluate_batch(worker, states, p, v);
        }
    }

    #[test]
    fn every_thread_evaluates_as_its_own_worker() {
        let mut rng = SmallRng::seed_from_u64(9);
        let tasks: Vec<BeamTask<NUM_STICKERS>> =
            (0..24).map(|i| BeamTask { stickers: RubiksState::scrambled(2 + i % 3, 0, &mut rng).stickers, budget: 8 }).collect();
        let log = WorkerLog(Mutex::new(HashSet::new()));
        beam_solve_many::<RubiksCube, _, _, _, _>(&log, &tasks, by_value(16, 64), 1, 3, None);
        let used = log.0.into_inner().unwrap();
        let workers: HashSet<usize> = used.iter().map(|&(_, w)| w).collect();
        let threads: HashSet<_> = used.iter().map(|&(t, _)| t).collect();
        // One worker per thread, a different one for each, all of them below the thread count.
        assert_eq!(workers.len(), used.len());
        assert_eq!(threads.len(), used.len());
        assert!(workers.iter().all(|&w| w < 3));
    }

    /// A beam of one by a weak value fails most scrambles; their views give it more tries, and what
    /// it finds in a view solves the cube itself. The value counts some stickers more than others:
    /// one that counts all alike would see every view as it sees the cube.
    #[test]
    fn a_cube_unsolved_is_tried_in_its_next_views() {
        let mut solved = [0.0f32; INPUT_SIZE];
        encode_one_hot(&RubiksState::solved(1), &mut solved);
        let value = move |states: &[[f32; INPUT_SIZE]], _p: &mut [[f32; POLICY_SIZE]], v: &mut [[f32; 1]]| {
            for (s, out) in states.iter().zip(v.iter_mut()) {
                let weighed = s.iter().zip(&solved).enumerate().map(|(i, (a, b))| a * b * (1 + i / 6 % 5) as f32);
                out[0] = weighed.sum::<f32>() / 162.0;
            }
        };
        let net = FnBatchEvaluator(value);
        let mut rng = SmallRng::seed_from_u64(8);
        let scrambled = |_| BeamTask { stickers: RubiksState::scrambled(4, 0, &mut rng).stickers, budget: 8 };
        let tasks: Vec<BeamTask<NUM_STICKERS>> = (0..24).map(scrambled).collect();
        let search = by_value(1, 64);
        let (once, evaluations) = beam_solve_views::<RubiksCube, _, _, _, _>(&net, &tasks, search, 1, 4, 2);
        let (first, _) = beam_solve_many::<RubiksCube, _, _, _, _>(&net, &tasks, search, 4, 2, None);
        assert!(once.iter().zip(&first).all(|((solution, views), (_, alone))| solution == alone && *views == 1));

        let (all, more) = beam_solve_views::<RubiksCube, _, _, _, _>(&net, &tasks, search, 24, 4, 2);
        let solved = |results: &[(Option<Solution>, usize)]| results.iter().filter(|(s, _)| s.is_some()).count();
        assert!(solved(&once) < tasks.len() && solved(&all) > solved(&once), "{} then {}", solved(&once), solved(&all));
        assert!(more > evaluations);
        for ((task, (solution, views)), (before, _)) in tasks.iter().zip(&all).zip(&once) {
            assert_eq!(*views == 1, before.is_some(), "only a cube unsolved is tried again");
            if let Some(moves) = solution {
                assert!(moves.len() <= task.budget && (1..=24).contains(views));
                assert_eq!(replay(task.stickers, moves), SOLVED_STICKERS);
            }
        }
    }

    #[test]
    fn solution_positions_are_labelled_with_the_discounted_moves_to_go() {
        let scramble = [0, 2, 5];
        let stickers = replay(SOLVED_STICKERS, &scramble);
        let solution: Vec<RubiksMove> = scramble.iter().rev().map(|&mv| inverse_move(mv)).collect();
        let positions = solution_positions::<RubiksCube, _, _, _>(stickers, &solution, Distance::Discount(0.9));
        assert_eq!(positions.len(), 3);
        let mut first = [0.0; INPUT_SIZE];
        encode_one_hot(&RubiksState { stickers, remaining_steps: 1, last_move: NO_MOVE }, &mut first);
        assert_eq!(positions[0].state, first);
        for (i, p) in positions.iter().enumerate() {
            assert_eq!(p.policy.iter().position(|&x| x == 1.0), Some(solution[i] as usize));
            assert_eq!(p.policy.iter().sum::<f32>(), 1.0);
        }
        // Three moves to go first, one (the last move) at the end: γ³ … γ.
        assert!((positions[0].value[0] - 0.729).abs() < 1e-6);
        assert!((positions[2].value[0] - 0.9).abs() < 1e-6);
    }
}
