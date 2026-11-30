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
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

use super::rubiks_cube::{
    INPUT_SIZE, NO_MOVE, NUM_MOVES, NUM_STICKERS, POLICY_SIZE, RubiksMove, RubiksState, SOLVED_STICKERS, apply_move_stickers,
    encode_one_hot, inverse_move,
};
use crate::alphazero::TrainingPosition;
use crate::inference::BatchEvaluator;

/// A cube to solve: its stickers and the most moves a solution may take.
#[derive(Clone, Copy, Debug)]
pub struct BeamTask {
    pub stickers: [u8; NUM_STICKERS],
    pub budget: usize,
}

/// A solution: the moves from the task's cube to the solved cube.
pub type Solution = Vec<RubiksMove>;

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

type StickerSet = HashSet<[u8; NUM_STICKERS], BuildHasherDefault<StickerHasher>>;

/// One cube's search: its beam, the path back to the start of every cube of every step so far,
/// the cubes it has seen, and how it ended.
struct Beam {
    /// The current step's cubes and the moves that led to them; `frontier[i]` is node `i` of the
    /// last level of `levels`.
    frontier: Vec<([u8; NUM_STICKERS], RubiksMove)>,
    /// Per step, per kept cube: its parent's index in the step before, and the move from there.
    levels: Vec<Vec<(u32, RubiksMove)>>,
    seen: StickerSet,
    budget: usize,
    solved: Option<Solution>,
    alive: bool,
}

impl Beam {
    /// The moves from the start to node `index` of the last level, then `last`.
    fn path(&self, mut index: usize, last: RubiksMove) -> Solution {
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

/// Solves `tasks` by beam search with `width` cubes per step, ranked by `evaluator`'s value.
/// Returns per task the solution found (`None`: none within the budget), and the number of
/// network evaluations.
///
/// Every step expands each live beam by all moves except undoing the last one. A beam ends with a
/// solve as soon as one of its new cubes is solved; cubes its search has seen before are dropped
/// (so it never walks in circles); the rest are evaluated in batches of up to `max_batch`, and
/// the `width` with the highest value form the next beam. A beam also ends when its budget is
/// used up or nothing new is left.
pub fn beam_solve<E>(evaluator: &E, tasks: &[BeamTask], width: usize, max_batch: usize) -> (Vec<Option<Solution>>, u64)
where
    E: BatchEvaluator<INPUT_SIZE, POLICY_SIZE, 1>,
{
    let width = width.max(1);
    let max_batch = max_batch.max(1);
    let mut beams: Vec<Beam> = tasks
        .iter()
        .map(|t| {
            let solved = t.stickers == SOLVED_STICKERS;
            Beam {
                frontier: vec![(t.stickers, NO_MOVE)],
                levels: vec![vec![(u32::MAX, NO_MOVE)]],
                seen: StickerSet::from_iter([t.stickers]),
                budget: t.budget,
                solved: solved.then(Vec::new),
                alive: !solved && t.budget > 0,
            }
        })
        .collect();

    let mut evaluations = 0u64;
    // (beam, cube, move, parent index in the beam's frontier)
    let mut children: Vec<(usize, [u8; NUM_STICKERS], RubiksMove, u32)> = Vec::new();
    let mut values: Vec<f32> = Vec::new();
    let mut inputs: Vec<[f32; INPUT_SIZE]> = Vec::new();
    let mut policies: Vec<[f32; POLICY_SIZE]> = Vec::new();
    let mut outputs: Vec<[f32; 1]> = Vec::new();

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
            'expand: for (parent, &(stickers, last)) in beam.frontier.iter().enumerate() {
                for mv in 0..NUM_MOVES {
                    if last != NO_MOVE && mv == inverse_move(last) {
                        continue;
                    }
                    let child = apply_move_stickers(&stickers, mv);
                    if child == SOLVED_STICKERS {
                        beam.solved = Some(beam.path(parent, mv));
                        beam.alive = false;
                        break 'expand;
                    }
                    if beam.seen.insert(child) {
                        children.push((b, child, mv, parent as u32));
                    }
                }
            }
        }
        children.retain(|&(b, ..)| beams[b].alive);

        // Evaluate the new cubes.
        values.clear();
        for chunk in children.chunks(max_batch) {
            inputs.resize(chunk.len(), [0.0; INPUT_SIZE]);
            policies.resize(chunk.len(), [0.0; POLICY_SIZE]);
            outputs.resize(chunk.len(), [0.0; 1]);
            for (input, &(_, stickers, mv, _)) in inputs.iter_mut().zip(chunk) {
                encode_one_hot(&RubiksState { stickers, remaining_steps: 1, last_move: mv }, input);
            }
            evaluator.evaluate_batch(0, &inputs[..chunk.len()], &mut policies[..chunk.len()], &mut outputs[..chunk.len()]);
            values.extend(outputs[..chunk.len()].iter().map(|v| v[0]));
            evaluations += chunk.len() as u64;
        }

        // Each beam keeps its `width` best children; a live beam without any has nothing new left.
        let mut got_children = vec![false; beams.len()];
        let mut start = 0;
        while start < children.len() {
            let b = children[start].0;
            got_children[b] = true;
            let end = start + children[start..].iter().take_while(|c| c.0 == b).count();
            let mut order: Vec<usize> = (start..end).collect();
            if order.len() > width {
                order.select_nth_unstable_by(width - 1, |&x, &y| values[y].total_cmp(&values[x]));
                order.truncate(width);
            }
            let beam = &mut beams[b];
            beam.frontier = order.iter().map(|&i| (children[i].1, children[i].2)).collect();
            beam.levels.push(order.iter().map(|&i| (children[i].3, children[i].2)).collect());
            start = end;
        }
        for (beam, &got) in beams.iter_mut().zip(&got_children) {
            beam.alive &= got;
        }
        if beams.iter().all(|b| !b.alive) {
            break;
        }
    }
    (beams.into_iter().map(|b| b.solved).collect(), evaluations)
}

/// [`beam_solve`] on `threads` threads, each solving groups of `group` tasks in lockstep. With a
/// `deadline`, no group starts after it (groups already started finish), so only some tasks may
/// be searched. Returns the searched tasks' indices with their solutions, in index order, and the
/// number of network evaluations.
///
/// The threads share `evaluator`: the network runs one batch at a time, while the rest of the
/// search (moves, hashing, encoding, ranking) runs in parallel.
pub fn beam_solve_many<E>(
    evaluator: &E,
    tasks: &[BeamTask],
    width: usize,
    max_batch: usize,
    group: usize,
    threads: usize,
    deadline: Option<Instant>,
) -> (Vec<(usize, Option<Solution>)>, u64)
where
    E: BatchEvaluator<INPUT_SIZE, POLICY_SIZE, 1>,
{
    let group = group.max(1);
    let next = AtomicUsize::new(0);
    let results = Mutex::new((Vec::with_capacity(tasks.len()), 0u64));
    std::thread::scope(|scope| {
        for _ in 0..threads.max(1) {
            scope.spawn(|| {
                loop {
                    if deadline.is_some_and(|d| Instant::now() >= d) {
                        break;
                    }
                    let start = next.fetch_add(group, Ordering::Relaxed);
                    if start >= tasks.len() {
                        break;
                    }
                    let end = (start + group).min(tasks.len());
                    let (solutions, evaluations) = beam_solve(evaluator, &tasks[start..end], width, max_batch);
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
/// self-play: the policy target is the solution's move, the value target `discount^k` for a cube
/// `k` moves before the end (the self-play label of a round solved in the same moves).
pub fn solution_positions(
    stickers: [u8; NUM_STICKERS],
    solution: &[RubiksMove],
    discount: f32,
) -> Vec<TrainingPosition<INPUT_SIZE, POLICY_SIZE, 1>> {
    let mut cube = stickers;
    let mut positions = Vec::with_capacity(solution.len());
    for (i, &mv) in solution.iter().enumerate() {
        let mut state = [0.0; INPUT_SIZE];
        encode_one_hot(&RubiksState { stickers: cube, remaining_steps: 1, last_move: NO_MOVE }, &mut state);
        let mut policy = [0.0; POLICY_SIZE];
        policy[mv as usize] = 1.0;
        let to_go = (solution.len() - i) as i32;
        positions.push(TrainingPosition { state, policy, value: [discount.powi(to_go)] });
        cube = apply_move_stickers(&cube, mv);
    }
    debug_assert_eq!(cube, SOLVED_STICKERS, "the solution does not solve the cube");
    positions
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::FnBatchEvaluator;
    use rand::prelude::{SeedableRng, SmallRng};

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

    fn replay(stickers: [u8; NUM_STICKERS], moves: &[RubiksMove]) -> [u8; NUM_STICKERS] {
        moves.iter().fold(stickers, |s, &mv| apply_move_stickers(&s, mv))
    }

    #[test]
    fn beam_search_solves_short_scrambles_and_respects_the_budget() {
        let mut rng = SmallRng::seed_from_u64(3);
        let tasks: Vec<BeamTask> = (1..=4)
            .map(|d| BeamTask { stickers: RubiksState::scrambled(d, 0, &mut rng).stickers, budget: 2 * d as usize + 2 })
            .collect();
        let (solved, evaluations) = beam_solve(&sticker_value(), &tasks, 4096, 1000);
        assert!(evaluations > 0);
        for (task, moves) in tasks.iter().zip(&solved) {
            let moves = moves.as_ref().expect("a wide beam solves a short scramble");
            assert!(moves.len() <= task.budget);
            assert_eq!(replay(task.stickers, moves), SOLVED_STICKERS, "the returned path solves the cube");
        }
        // Without any budget nothing is solved, and an already solved cube needs no moves.
        let none = [BeamTask { stickers: tasks[3].stickers, budget: 0 }, BeamTask { stickers: SOLVED_STICKERS, budget: 5 }];
        assert_eq!(beam_solve(&sticker_value(), &none, 8, 8).0, vec![None, Some(Vec::new())]);
    }

    #[test]
    fn one_move_scrambles_are_solved_in_one_move_with_a_beam_of_one() {
        let tasks: Vec<BeamTask> =
            (0..NUM_MOVES).map(|mv| BeamTask { stickers: apply_move_stickers(&SOLVED_STICKERS, mv), budget: 3 }).collect();
        let (solved, _) = beam_solve(&sticker_value(), &tasks, 1, 7);
        for (mv, moves) in (0..NUM_MOVES).zip(&solved) {
            assert_eq!(moves.as_deref(), Some(&[inverse_move(mv)][..]));
        }
    }

    #[test]
    fn threads_find_the_same_solutions_and_a_past_deadline_starts_nothing() {
        let mut rng = SmallRng::seed_from_u64(5);
        let tasks: Vec<BeamTask> =
            (0..12).map(|i| BeamTask { stickers: RubiksState::scrambled(1 + i % 4, 0, &mut rng).stickers, budget: 12 }).collect();
        let (alone, _) = beam_solve(&sticker_value(), &tasks, 256, 500);
        let (many, _) = beam_solve_many(&sticker_value(), &tasks, 256, 500, 5, 3, None);
        assert_eq!(many.iter().map(|(i, _)| *i).collect::<Vec<_>>(), (0..12).collect::<Vec<_>>());
        assert_eq!(many.into_iter().map(|(_, s)| s).collect::<Vec<_>>(), alone);
        let (none, evaluations) = beam_solve_many(&sticker_value(), &tasks, 256, 500, 5, 3, Some(Instant::now()));
        assert!(none.is_empty() && evaluations == 0);
    }

    #[test]
    fn solution_positions_are_labelled_with_the_discounted_moves_to_go() {
        let scramble = [0, 2, 5];
        let stickers = replay(SOLVED_STICKERS, &scramble);
        let solution: Vec<RubiksMove> = scramble.iter().rev().map(|&mv| inverse_move(mv)).collect();
        let positions = solution_positions(stickers, &solution, 0.9);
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
