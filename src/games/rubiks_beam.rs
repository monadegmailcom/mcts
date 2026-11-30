//! Beam search over a cube network's value: a solver for the network that self-play trains.
//!
//! Self-play and the evaluation benchmark solve a cube with MCTS, one move at a time: search,
//! commit to a move, search again. A wrong move can't be taken back. Beam search keeps the `width`
//! most promising cubes of every step instead and expands all of them, so it can drop a path that
//! turns out badly. It ranks cubes by the network's value alone (the policy is not used), like
//! DeepCubeA ranks them by its learned cost-to-go.
//!
//! [`beam_solve`] searches many cubes in lockstep so that the network sees large batches.

use std::collections::HashSet;

use super::rubiks_cube::{
    INPUT_SIZE, NO_MOVE, NUM_MOVES, NUM_STICKERS, POLICY_SIZE, RubiksMove, RubiksState, SOLVED_STICKERS, apply_move_stickers,
    encode_one_hot, inverse_move,
};
use crate::inference::BatchEvaluator;

/// A cube to solve: its stickers and the most moves a solution may take.
#[derive(Clone, Copy, Debug)]
pub struct BeamTask {
    pub stickers: [u8; NUM_STICKERS],
    pub budget: usize,
}

/// One cube's search: its beam, the cubes it has seen, and how it ended.
struct Beam {
    frontier: Vec<([u8; NUM_STICKERS], RubiksMove)>,
    seen: HashSet<[u8; NUM_STICKERS]>,
    budget: usize,
    solved: Option<usize>,
    alive: bool,
}

/// Solves `tasks` by beam search with `width` cubes per step, ranked by `evaluator`'s value.
/// Returns per task the length of the solution found (`None`: none within the budget), and the
/// number of network evaluations.
///
/// Every step expands each live beam by all moves except undoing the last one. A beam ends with a
/// solve as soon as one of its new cubes is solved; cubes its search has seen before are dropped
/// (so it never walks in circles); the rest are evaluated in batches of up to `max_batch`, and
/// the `width` with the highest value form the next beam. A beam also ends when its budget is
/// used up or nothing new is left.
pub fn beam_solve<E>(evaluator: &E, tasks: &[BeamTask], width: usize, max_batch: usize) -> (Vec<Option<usize>>, u64)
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
                seen: HashSet::from([t.stickers]),
                budget: t.budget,
                solved: solved.then_some(0),
                alive: !solved && t.budget > 0,
            }
        })
        .collect();

    let mut evaluations = 0u64;
    let mut children: Vec<(usize, [u8; NUM_STICKERS], RubiksMove)> = Vec::new();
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
            'expand: for &(stickers, last) in &beam.frontier {
                for mv in 0..NUM_MOVES {
                    if last != NO_MOVE && mv == inverse_move(last) {
                        continue;
                    }
                    let child = apply_move_stickers(&stickers, mv);
                    if child == SOLVED_STICKERS {
                        beam.solved = Some(step);
                        beam.alive = false;
                        break 'expand;
                    }
                    if beam.seen.insert(child) {
                        children.push((b, child, mv));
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
            for (input, &(_, stickers, mv)) in inputs.iter_mut().zip(chunk) {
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
            beams[b].frontier = order.iter().map(|&i| (children[i].1, children[i].2)).collect();
            start = end;
        }
        for (beam, &got) in beams.iter_mut().zip(&got_children) {
            beam.alive &= got;
        }
        if beams.iter().all(|b| !b.alive) {
            break;
        }
    }
    (beams.iter().map(|b| b.solved).collect(), evaluations)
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

    #[test]
    fn beam_search_solves_short_scrambles_and_respects_the_budget() {
        let mut rng = SmallRng::seed_from_u64(3);
        let tasks: Vec<BeamTask> = (1..=4)
            .map(|d| BeamTask { stickers: RubiksState::scrambled(d, 0, &mut rng).stickers, budget: 2 * d as usize + 2 })
            .collect();
        let (solved, evaluations) = beam_solve(&sticker_value(), &tasks, 4096, 1000);
        assert!(evaluations > 0);
        for (task, moves) in tasks.iter().zip(&solved) {
            let moves = moves.expect("a wide beam solves a short scramble");
            assert!(moves <= task.budget);
        }
        // Without any budget nothing is solved, and an already solved cube needs no moves.
        let none = [BeamTask { stickers: tasks[3].stickers, budget: 0 }, BeamTask { stickers: SOLVED_STICKERS, budget: 5 }];
        assert_eq!(beam_solve(&sticker_value(), &none, 8, 8).0, vec![None, Some(0)]);
    }

    #[test]
    fn one_move_scrambles_are_solved_in_one_move_with_a_beam_of_one() {
        let tasks: Vec<BeamTask> =
            (0..NUM_MOVES).map(|mv| BeamTask { stickers: apply_move_stickers(&SOLVED_STICKERS, mv), budget: 3 }).collect();
        let (solved, _) = beam_solve(&sticker_value(), &tasks, 1, 7);
        assert!(solved.iter().all(|&m| m == Some(1)));
    }
}
