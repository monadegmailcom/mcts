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

use std::collections::HashSet;
use std::fmt;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use super::ncube::StickerCube;
use crate::alphazero::TrainingPosition;
use crate::inference::BatchEvaluator;
use crate::mcts::Distance;

/// A cube to solve: its stickers and the most moves a solution may take.
#[derive(Clone, Copy, Debug)]
pub struct BeamTask<const S: usize> {
    pub stickers: [u8; S],
    pub budget: usize,
}

/// A solution: the moves from the task's cube to the solved cube.
pub type Solution = Vec<u8>;

/// No move: the start of a search.
const NO_MOVE: u8 = u8::MAX;

/// A fast hash for sticker arrays (the default SipHash dominated the search's CPU time).
#[derive(Clone, Copy, Default)]
struct StickerHasher(u64);

impl Hasher for StickerHasher {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0u8; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.0 = (self.0.rotate_left(5) ^ u64::from_le_bytes(word)).wrapping_mul(0x517c_c1b7_2722_0a95);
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

type StickerSet<const S: usize> = HashSet<[u8; S], BuildHasherDefault<StickerHasher>>;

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
}

impl BeamRanking {
    fn uses_policy(self) -> bool {
        self != Self::Value
    }
}

impl std::str::FromStr for BeamRanking {
    type Err = String;

    /// `value`, `policy`, `top<k>` (e.g. `top4`) or `mix<weight>` (e.g. `mix0.5`).
    fn from_str(s: &str) -> Result<Self, String> {
        let bad = || format!("beam ranking '{s}' is not value, policy, top<k> or mix<weight>");
        match s {
            "value" => Ok(Self::Value),
            "policy" => Ok(Self::Policy),
            _ => {
                if let Some(k) = s.strip_prefix("top") {
                    k.parse().ok().filter(|&k: &usize| k >= 1).map(Self::Top).ok_or_else(bad)
                } else if let Some(w) = s.strip_prefix("mix") {
                    w.parse().ok().filter(|w: &f32| w.is_finite() && *w >= 0.0).map(Self::Mix).ok_or_else(bad)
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
/// `distance` is how the network's values measure the moves to solved (as in its training).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BeamSearch {
    pub width: usize,
    pub ranking: BeamRanking,
    pub max_batch: usize,
    pub mass: f32,
    pub margin: f32,
    pub max_evaluations: u64,
    pub distance: Distance,
}

impl BeamSearch {
    /// `width` cubes per step by `ranking`, every move expanded, no margin, no evaluation limit,
    /// for a network trained on values `0.9^(moves to solved)` (the cube's default).
    pub const fn new(width: usize, ranking: BeamRanking, max_batch: usize) -> Self {
        Self {
            width,
            ranking,
            max_batch,
            mass: 1.0,
            margin: f32::INFINITY,
            max_evaluations: u64::MAX,
            distance: Distance::Discount(0.9),
        }
    }

    /// A network value as the beam weighs it against log-probabilities and margins: `ln value`
    /// for values `γ^(moves to solved)` (so `ln γ` per move), minus the moves to solved for a
    /// linear distance (so `1` per move).
    fn value_score(&self, value: f32) -> f32 {
        match self.distance {
            Distance::Discount(_) => value.max(1e-6).ln(),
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
            BeamRanking::Policy | BeamRanking::Mix(_) => score,
        }
    }
}

/// A cube of a beam: its stickers, the move that led to it, the log-probability of the path to
/// it, and the log-probabilities of its next moves (all 0 when the ranking doesn't use the
/// policy).
#[derive(Clone, Copy)]
struct Node<const S: usize, const P: usize> {
    stickers: [u8; S],
    last: u8,
    log_p: f32,
    priors: [f32; P],
}

/// One cube's search: its beam, the path back to the start of every cube of every step so far,
/// the cubes it has seen, and how it ended.
struct Beam<const S: usize, const P: usize> {
    /// The current step's cubes; `frontier[i]` is node `i` of the last level of `levels`.
    frontier: Vec<Node<S, P>>,
    /// Per step, per kept cube: its parent's index in the step before, and the move from there.
    levels: Vec<Vec<(u32, u8)>>,
    seen: StickerSet<S>,
    budget: usize,
    /// Cubes of this search the network has evaluated.
    evaluations: u64,
    solved: Option<Solution>,
    alive: bool,
}

impl<const S: usize, const P: usize> Beam<S, P> {
    /// The moves from the start to node `index` of the last level, then `last`.
    fn path(&self, mut index: usize, last: u8) -> Solution {
        let mut moves = vec![last];
        for level in self.levels.iter().skip(1).rev() {
            let (parent, mv) = level[index];
            moves.push(mv);
            index = parent as usize;
        }
        moves.reverse();
        moves
    }
}

/// A new cube of a step: its beam, stickers, the move from its parent, the parent's index in the
/// beam's frontier, and the log-probability of its path.
struct Child<const S: usize> {
    beam: usize,
    stickers: [u8; S],
    mv: u8,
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
            priors.extend(self.policies[..n].iter().map(log_softmax));
            self.evaluations += n as u64;
        }
    }
}

fn log_softmax<const P: usize>(logits: &[f32; P]) -> [f32; P] {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let log_sum = logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln() + max;
    logits.map(|l| l - log_sum)
}

/// Solves `tasks` by beam search as `search` says, evaluating cubes as inference worker `worker`
/// (a libtorch evaluator runs them on its model replica `worker % replicas`). Returns per task the
/// solution found (`None`: none within the budget), and the number of network evaluations.
///
/// Every step expands each live beam by all moves except undoing the last one ([`BeamRanking::Top`]:
/// its most likely ones). A beam ends with a solve as soon as one of its new cubes is solved;
/// cubes its search has seen before are dropped (so it never walks in circles); of the rest, the
/// `width` ranked highest form the next beam. A beam also ends when its budget is used up or
/// nothing new is left.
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
    let solved_stickers = C::solved();
    let BeamSearch { width, ranking, max_batch, mass, margin, max_evaluations, .. } = search;
    let width = width.max(1);
    let mut net = Net::<C, E, I, P> {
        cube: std::marker::PhantomData,
        evaluator,
        worker,
        max_batch: max_batch.max(1),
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
            Beam {
                frontier: vec![Node { stickers: t.stickers, last: NO_MOVE, log_p: 0.0, priors }],
                levels: vec![vec![(u32::MAX, NO_MOVE)]],
                seen: StickerSet::from_iter([t.stickers]),
                budget: t.budget,
                evaluations: u64::from(search.uses_priors()),
                solved: solved.then(Vec::new),
                alive: !solved && t.budget > 0,
            }
        })
        .collect();

    let mut children: Vec<Child<S>> = Vec::new();
    let mut scores: Vec<f32> = Vec::new();
    let mut moves: Vec<u8> = Vec::with_capacity(P);
    for step in 1.. {
        // Expand every live beam; children are grouped by beam, in beam order.
        children.clear();
        for (b, beam) in beams.iter_mut().enumerate() {
            if !beam.alive {
                continue;
            }
            if step > beam.budget {
                beam.alive = false;
                continue;
            }
            'expand: for (parent, node) in beam.frontier.iter().enumerate() {
                moves.clear();
                moves.extend((0..P as u8).filter(|&mv| node.last == NO_MOVE || mv != node.last ^ 1));
                if let BeamRanking::Top(k) = ranking {
                    moves.sort_unstable_by(|&x, &y| node.priors[y as usize].total_cmp(&node.priors[x as usize]));
                    moves.truncate(k);
                }
                if mass < 1.0 {
                    moves.sort_unstable_by(|&x, &y| node.priors[y as usize].total_cmp(&node.priors[x as usize]));
                    let p = |mv: u8| node.priors[mv as usize].exp();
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
                        beam.alive = false;
                        break 'expand;
                    }
                    if beam.seen.insert(stickers) {
                        let log_p = node.log_p + node.priors[mv as usize];
                        children.push(Child { beam: b, stickers, mv, parent: parent as u32, log_p });
                    }
                }
            }
        }
        children.retain(|c| beams[c.beam].alive);

        // Rank the new cubes; the policy ranks them before any evaluation, the others after it.
        if ranking != BeamRanking::Policy {
            children.iter().for_each(|c| beams[c.beam].evaluations += 1);
        }
        values.clear();
        priors.clear();
        if ranking == BeamRanking::Policy {
            scores.clear();
            scores.extend(children.iter().map(|c| c.log_p));
        } else {
            net.evaluate(children.iter().map(|c| c.stickers), &mut values, &mut priors);
            scores.clear();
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
        // The policy ranking evaluates only the cubes it keeps: their policies rank the next step.
        let kept_priors: Vec<[f32; P]> = if ranking == BeamRanking::Policy {
            kept.iter().for_each(|&i| beams[children[i].beam].evaluations += 1);
            net.evaluate(kept.iter().map(|&i| children[i].stickers), &mut values, &mut priors);
            std::mem::take(&mut priors)
        } else if search.uses_priors() {
            kept.iter().map(|&i| priors[i]).collect()
        } else {
            vec![[0.0; P]; kept.len()]
        };
        for beam in beams.iter_mut().filter(|b| b.alive) {
            beam.frontier.clear();
            beam.levels.push(Vec::new());
        }
        for (&i, &node_priors) in kept.iter().zip(&kept_priors) {
            let c = &children[i];
            let beam = &mut beams[c.beam];
            beam.frontier.push(Node { stickers: c.stickers, last: c.mv, log_p: c.log_p, priors: node_priors });
            beam.levels.last_mut().expect("a level per step").push((c.parent, c.mv));
        }
        for (beam, &got) in beams.iter_mut().zip(&got_children) {
            beam.alive &= got && beam.evaluations < max_evaluations;
        }
        if beams.iter().all(|b| !b.alive) {
            break;
        }
    }
    (beams.into_iter().map(|b| b.solved).collect(), net.evaluations)
}

/// [`beam_solve`] on `threads` threads, each solving groups of `group` tasks in lockstep. With a
/// `deadline`, no group starts after it (groups already started finish), so only some tasks may
/// be searched. Returns the searched tasks' indices with their solutions, in index order, and the
/// number of network evaluations.
///
/// Thread `i` evaluates as inference worker `i`, so the threads spread over the evaluator's model
/// replicas (one per GPU and worker). Threads on the same replica take turns on it, while the rest
/// of their search (moves, hashing, encoding, ranking) runs in parallel.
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
                    let (solutions, evaluations) = beam_solve::<C, E, S, I, P>(evaluator, worker, &tasks[start..end], search);
                    let mut r = results.lock().expect("beam results poisoned");
                    r.0.extend(solutions.into_iter().enumerate().map(|(i, s)| (start + i, s)));
                    r.1 += evaluations;
                }
            });
        }
    });
    let (mut solved, evaluations) = results.into_inner().expect("beam results poisoned");
    solved.sort_unstable_by_key(|&(i, _)| i);
    (solved, evaluations)
}

/// Training positions along `solution` from the cube `stickers`, labelled like a solved round of
/// self-play: the policy target is the solution's move, the value target `distance.value(k)`
/// (e.g. `γ^k`) for a cube `k` moves before the end (the self-play label of a round solved in the
/// same moves).
pub fn solution_positions<C, const S: usize, const I: usize, const P: usize>(
    stickers: [u8; S],
    solution: &[u8],
    distance: Distance,
) -> Vec<TrainingPosition<I, P, 1>>
where
    C: StickerCube<S, I, P>,
{
    let mut cube = stickers;
    let mut positions = Vec::with_capacity(solution.len());
    for (i, &mv) in solution.iter().enumerate() {
        let mut state = [0.0; I];
        C::encode_stickers(&cube, &mut state);
        let mut policy = [0.0; P];
        policy[mv as usize] = 1.0;
        let to_go = (solution.len() - i) as u32;
        positions.push(TrainingPosition { state, policy, value: [distance.value(to_go)] });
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
    fn every_ranking_returns_valid_solutions_and_the_policy_needs_fewer_evaluations() {
        let mut rng = SmallRng::seed_from_u64(7);
        let tasks: Vec<BeamTask<NUM_STICKERS>> =
            (0..8).map(|i| BeamTask { stickers: RubiksState::scrambled(2 + i % 3, 0, &mut rng).stickers, budget: 10 }).collect();
        let mut evaluations = Vec::new();
        for ranking in [BeamRanking::Value, BeamRanking::Policy, BeamRanking::Top(4), BeamRanking::Mix(0.5)] {
            let (solved, n) = beam_solve::<RubiksCube, _, _, _, _>(&lookahead(), 0, &tasks, BeamSearch::new(64, ranking, 1000));
            for (task, moves) in tasks.iter().zip(&solved) {
                let moves = moves.as_ref().unwrap_or_else(|| panic!("{ranking} solves a short scramble"));
                assert_eq!(replay(task.stickers, moves), SOLVED_STICKERS, "{ranking}: the path solves the cube");
            }
            evaluations.push(n);
        }
        // The policy ranking evaluates only the cubes it keeps, `top4` 4 of 11 moves per cube.
        assert!(evaluations[1] < evaluations[0] / 2 && evaluations[2] < evaluations[0] / 2, "{evaluations:?}");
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
    fn rankings_parse_and_print() {
        for s in ["value", "policy", "top4", "mix0.5"] {
            assert_eq!(s.parse::<BeamRanking>().map(|r| r.to_string()), Ok(s.to_string()));
        }
        for s in ["", "top0", "mix-1", "values"] {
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
