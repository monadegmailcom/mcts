//! The engine of [uttt.ai](https://www.uttt.ai) as an arena opponent for Ultimate Tic-Tac-Toe.
//!
//! uttt.ai (Arnold Nowaczyński, <https://github.com/arnowaczynski/utttai>, Apache-2.0) plays in the
//! browser with a 5M-parameter policy-value network and a plain sequential search. This module runs
//! the site's network (its ONNX file, evaluated on the CPU with tract) and ports the search from
//! `website/src/selfplay/NeuralMonteCarloTreeSearch.js` and the move choice from `App.js`:
//!
//! - **Input:** 4 planes of 9 × 9: the stones of the side to move, the opponent's stones, `+1`
//!   everywhere if X (the first player) is to move and `−1` if O is, and the legal moves.
//! - **Selection:** `−Q + c · max(0.01, P) · √N / (n + 1)` with `c = 2`; an unvisited child has
//!   `Q = 0`; ties are broken at random.
//! - **Simulation:** one leaf per simulation, expanded and evaluated by the network. A finished
//!   game scores 0 for a draw and −1 for the side to move otherwise (it has lost).
//! - **Move:** the argmax of `n + P · w` with `w = max(0, 100 − 0.1 · N)`, which blends the prior in
//!   below 1000 root visits; ties are broken as the site breaks them.
//! - **Budget:** search until the root has `sims` visits. The subtree of the played move is kept,
//!   so visits from earlier searches count, as on the site. Unlike the site, the engine does not
//!   search during the opponent's turn.
//!
//! The site plays 1000 simulations per move on desktops and 100 on phones.

use std::path::PathBuf;
use std::sync::Arc;

use rand::prelude::{RngExt, SeedableRng, SmallRng};
use tract_onnx::prelude::*;

use crate::game::{GameStatus, PlayerIndex};
use crate::games::tic_tac_toe::Symbol;
use crate::games::ultimate_ttt::{NO_MOVE, UltimateTicTacToe, UtttGame, UtttMove};
use crate::player::Player;

/// The site's exploration strength `c`.
pub const EXPLORATION: f64 = 2.0;
/// Where the site serves its network.
pub const MODEL_URL: &str = "https://www.uttt.ai/policy_value_net_stage2.onnx";

/// Input planes × 9 × 9.
const INPUT_LEN: usize = 4 * 81;

/// Local copy of the site's network: `checkpoints/external/utttai_stage2.onnx`.
pub fn model_path() -> PathBuf {
    crate::checkpoints::dir().join("external").join("utttai_stage2.onnx")
}

/// The site's policy-value network, ready to run; shared by all players of a match.
pub struct UtttAiNet {
    plan: Arc<TypedRunnableModel>,
}

impl UtttAiNet {
    /// Loads the network from [`model_path`].
    pub fn load() -> Result<Self, String> {
        let path = model_path();
        if !path.exists() {
            return Err(format!("uttt.ai's network is missing: download {MODEL_URL} to {}", path.display()));
        }
        let plan = tract_onnx::onnx()
            .model_for_path(&path)
            .and_then(|m| m.with_input_fact(0, f32::fact([1, 4, 9, 9]).into()))
            .and_then(|m| m.into_optimized())
            .and_then(|m| m.into_runnable())
            .map_err(|e| format!("cannot load {}: {e}", path.display()))?;
        Ok(Self { plan })
    }

    /// A player searching `sims` simulations per move from `game`.
    pub fn player(&self, game: UtttGame, sims: usize, seed: u64) -> UtttAiPlayer {
        UtttAiPlayer {
            session: self.plan.spawn().expect("uttt.ai network session"),
            game,
            nodes: vec![Node::new(NO_MOVE, 0.0)],
            spare: Vec::new(),
            sims: sims.max(1) as u32,
            rng: SmallRng::seed_from_u64(seed),
            path: Vec::new(),
            moves: Vec::new(),
            ties: Vec::new(),
        }
    }
}

/// The site's network input for `game` (`getStateArray324`), indexed `plane * 81 + 9 × 9 cell`.
pub fn encode(game: &UtttGame) -> [f32; INPUT_LEN] {
    let mut out = [0.0; INPUT_LEN];
    let me = game.current_player();
    let (my_sym, opp_sym) = (Symbol::from_player(me), Symbol::from_player(me.toggle()));
    for (big, board) in game.state().small_states.iter().enumerate() {
        for (small, &cell) in board.iter().enumerate() {
            let cell_index = UtttMove::new(big as u8, small as u8).to_policy_index();
            if cell == my_sym {
                out[cell_index] = 1.0;
            } else if cell == opp_sym {
                out[81 + cell_index] = 1.0;
            }
        }
    }
    out[2 * 81..3 * 81].fill(if me == PlayerIndex::PLAYER1 { 1.0 } else { -1.0 });
    for mv in game.valid_moves() {
        out[3 * 81 + mv.to_policy_index()] = 1.0;
    }
    out
}

/// A search-tree node; the children of an expanded node are contiguous in the arena.
#[derive(Clone, Copy, Debug)]
struct Node {
    /// The move that leads here.
    mv: UtttMove,
    /// The network's prior for `mv`.
    prior: f32,
    visits: u32,
    /// Sum of the backed-up values, seen by the side to move at this node.
    value_sum: f64,
    first_child: u32,
    num_children: u8,
}

impl Node {
    const fn new(mv: UtttMove, prior: f32) -> Self {
        Self { mv, prior, visits: 0, value_sum: 0.0, first_child: 0, num_children: 0 }
    }

    fn children(&self) -> std::ops::Range<usize> {
        self.first_child as usize..self.first_child as usize + self.num_children as usize
    }

    fn mean(&self) -> f64 {
        if self.visits == 0 { 0.0 } else { self.value_sum / f64::from(self.visits) }
    }
}

/// uttt.ai's search as a [`Player`]; see the module documentation.
pub struct UtttAiPlayer {
    session: TypedSimpleState,
    /// The position at the root.
    game: UtttGame,
    /// Arena; `nodes[0]` is the root.
    nodes: Vec<Node>,
    /// Second arena, reused when the tree is re-rooted.
    spare: Vec<Node>,
    sims: u32,
    rng: SmallRng,
    path: Vec<usize>,
    moves: Vec<UtttMove>,
    ties: Vec<usize>,
}

impl UtttAiPlayer {
    /// The network's policy logits (by 9 × 9 cell) and value for the side to move.
    fn evaluate(&mut self, game: &UtttGame) -> ([f32; 81], f32) {
        let input = Tensor::from_shape(&[1, 4, 9, 9], &encode(game)).expect("input shape");
        let outputs = self.session.run(tvec!(input.into())).expect("uttt.ai network evaluation");
        let read = |i: usize| outputs[i].try_as_plain_ram().and_then(|t| t.as_slice::<f32>().map(<[f32]>::to_vec));
        let (logits, value) = (read(0).expect("policy logits"), read(1).expect("state value"));
        (logits.try_into().expect("81 policy logits"), value[0])
    }

    /// One simulation: select a leaf, expand and evaluate it, back the value up.
    fn simulate(&mut self) {
        self.path.clear();
        self.path.push(0);
        let (mut node, mut game) = (0, self.game);
        while self.nodes[node].num_children > 0 {
            node = self.select_child(node);
            game = game.apply(self.nodes[node].mv);
            self.path.push(node);
        }
        let mut value = match game.status() {
            GameStatus::Terminal(payoffs) => {
                if payoffs[0] == payoffs[1] { 0.0 } else { -1.0 }
            }
            GameStatus::Ongoing => self.expand(node, &game),
        };
        for &i in self.path.iter().rev() {
            let n = &mut self.nodes[i];
            n.visits += 1;
            n.value_sum += value;
            value = -value;
        }
    }

    fn select_child(&mut self, parent: usize) -> usize {
        let p = self.nodes[parent];
        let sqrt_n = f64::from(p.visits).sqrt();
        let mut best = f64::NEG_INFINITY;
        self.ties.clear();
        for i in p.children() {
            let c = &self.nodes[i];
            let score =
                -c.mean() + EXPLORATION * f64::from(c.prior.max(0.01)) * sqrt_n / f64::from(c.visits + 1);
            if score > best {
                best = score;
                self.ties.clear();
            }
            if score >= best {
                self.ties.push(i);
            }
        }
        self.ties[self.rng.random_range(0..self.ties.len())]
    }

    /// Adds `node`'s children with the network's priors; returns the network's value.
    fn expand(&mut self, node: usize, game: &UtttGame) -> f64 {
        let (logits, value) = self.evaluate(game);
        game.write_valid_moves(&mut self.moves);
        let max = self.moves.iter().map(|m| logits[m.to_policy_index()]).fold(f32::NEG_INFINITY, f32::max);
        let weights: Vec<f64> = self.moves.iter().map(|m| f64::from(logits[m.to_policy_index()] - max).exp()).collect();
        let total: f64 = weights.iter().sum();
        let first = self.nodes.len();
        self.nodes.extend(self.moves.iter().zip(&weights).map(|(&mv, &w)| Node::new(mv, (w / total) as f32)));
        self.nodes[node].first_child = first as u32;
        self.nodes[node].num_children = self.moves.len() as u8;
        f64::from(value)
    }

    /// The site's move: the argmax of `visits + prior · w`; among ties (in board order) the one at
    /// index `sum of the tied cells' indices mod count`, cells numbered `sub-board · 9 + cell`.
    fn best_move(&mut self) -> UtttMove {
        let root = self.nodes[0];
        let w = (100.0 - 0.1 * f64::from(root.visits)).max(0.0);
        let mut best = 0.0;
        self.ties.clear();
        for i in root.children() {
            let c = &self.nodes[i];
            let p = f64::from(c.visits) + f64::from(c.prior) * w;
            if p > best {
                best = p;
                self.ties.clear();
            }
            if p == best {
                self.ties.push(i);
            }
        }
        let cell = |i: usize| {
            let mv = self.nodes[i].mv;
            usize::from(mv.big_move) * 9 + usize::from(mv.small_move)
        };
        let sum: usize = self.ties.iter().map(|&i| cell(i)).sum();
        self.nodes[self.ties[sum % self.ties.len()]].mv
    }

    /// Plays `mv` at the root and keeps its subtree.
    fn advance(&mut self, mv: UtttMove) {
        self.game = self.game.apply(mv);
        let child = self.nodes[0].children().find(|&i| self.nodes[i].mv == mv);
        self.spare.clear();
        match child {
            None => self.spare.push(Node::new(mv, 0.0)),
            Some(child) => {
                // Breadth-first copy: children stay contiguous; `first_child` is rewritten as each
                // node is reached, and until then still points into the old arena.
                self.spare.push(self.nodes[child]);
                let mut i = 0;
                while i < self.spare.len() {
                    let old = self.spare[i];
                    if old.num_children > 0 {
                        self.spare[i].first_child = self.spare.len() as u32;
                        self.spare.extend_from_slice(&self.nodes[old.children()]);
                    }
                    i += 1;
                }
            }
        }
        std::mem::swap(&mut self.nodes, &mut self.spare);
    }
}

impl Player<UltimateTicTacToe, 2> for UtttAiPlayer {
    fn choose_move(&mut self) -> UtttMove {
        while self.nodes[0].visits < self.sims {
            self.simulate();
        }
        let mv = self.best_move();
        self.advance(mv);
        mv
    }

    fn apply_external_move(&mut self, mv: UtttMove) {
        self.advance(mv);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::ultimate_ttt::EMPTY_STATE;

    /// The site's `FLAT_INDEX_0`: 9 × 9 cell of state index `sub-board · 9 + cell`.
    #[rustfmt::skip]
    const FLAT_INDEX_0: [usize; 81] = [
         0,  1,  2,  9, 10, 11, 18, 19, 20,
         3,  4,  5, 12, 13, 14, 21, 22, 23,
         6,  7,  8, 15, 16, 17, 24, 25, 26,
        27, 28, 29, 36, 37, 38, 45, 46, 47,
        30, 31, 32, 39, 40, 41, 48, 49, 50,
        33, 34, 35, 42, 43, 44, 51, 52, 53,
        54, 55, 56, 63, 64, 65, 72, 73, 74,
        57, 58, 59, 66, 67, 68, 75, 76, 77,
        60, 61, 62, 69, 70, 71, 78, 79, 80,
    ];

    fn start() -> UtttGame {
        UtttGame::new(PlayerIndex::PLAYER1, EMPTY_STATE)
    }

    #[test]
    fn cells_are_numbered_as_on_the_site() {
        for (state_index, &flat) in FLAT_INDEX_0.iter().enumerate() {
            let mv = UtttMove::new((state_index / 9) as u8, (state_index % 9) as u8);
            assert_eq!(mv.to_policy_index(), flat);
        }
    }

    #[test]
    fn encoding_is_relative_to_the_side_to_move() {
        let x_move = UtttMove::new(4, 0);
        let after_x = start().apply(x_move);
        let planes = encode(&after_x);
        let cell = x_move.to_policy_index();
        // O to move: X's stone is the opponent's, the side plane is -1, O is sent to sub-board 0.
        assert_eq!((planes[cell], planes[81 + cell]), (0.0, 1.0));
        assert!(planes[2 * 81..3 * 81].iter().all(|&v| v == -1.0));
        let legal: Vec<usize> = (0..81).filter(|&i| planes[3 * 81 + i] == 1.0).collect();
        let expected: Vec<usize> = (0..9).map(|s| UtttMove::new(0, s).to_policy_index()).collect();
        assert_eq!(legal, expected);

        let after_o = after_x.apply(UtttMove::new(0, 4));
        let planes = encode(&after_o);
        assert_eq!(planes[cell], 1.0, "X to move sees its own stone in plane 0");
        assert!(planes[2 * 81..3 * 81].iter().all(|&v| v == 1.0));
    }

    fn net() -> UtttAiNet {
        UtttAiNet::load().expect("uttt.ai network")
    }

    #[test]
    #[ignore = "needs uttt.ai's network in checkpoints/external"]
    fn network_reads_the_empty_board_symmetrically() {
        let mut player = net().player(start(), 1, 0);
        let (logits, value) = player.evaluate(&start());
        assert!(value.abs() < 0.3, "empty-board value {value}");
        // Mirroring the board left to right maps cell (r, c) to (r, 8 - c).
        for r in 0..9 {
            for c in 0..9 {
                let (a, b) = (logits[r * 9 + c], logits[r * 9 + 8 - c]);
                assert!((a - b).abs() < 0.5, "cells ({r},{c}) and ({r},{}) differ: {a} vs {b}", 8 - c);
            }
        }
    }

    #[test]
    #[ignore = "needs uttt.ai's network in checkpoints/external"]
    fn search_keeps_the_subtree_of_the_played_moves() {
        let net = net();
        let mut a = net.player(start(), 200, 1);
        let mut b = net.player(start(), 200, 2);
        let mut game = start();
        let mut kept = 0;
        while matches!(game.status(), GameStatus::Ongoing) {
            let (mover, other) =
                if game.current_player() == PlayerIndex::PLAYER1 { (&mut a, &mut b) } else { (&mut b, &mut a) };
            let mv = mover.choose_move();
            assert!(game.valid_moves().any(|m| m == mv), "illegal move {mv}");
            kept = kept.max(mover.nodes[0].visits);
            other.apply_external_move(mv);
            game = game.apply(mv);
            assert!(a.game == game && b.game == game);
        }
        assert!(kept > 0, "the played move's subtree keeps its visits");
    }
}
