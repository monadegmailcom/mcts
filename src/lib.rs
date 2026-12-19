//! `mcts` — High-performance generic `N`-player MCTS, AlphaZero, and Minimax engine.
//!
//! Designed as a clean, idiomatic Rust evolution of the C++ `beat-it` engine:
//! - Generalized to `const N: usize` players (`N = 1` puzzles, `N = 2` zero-sum games, `N > 2` multi-player).
//! - Unified single-threaded MCTS engine (`mcts`) shared between playout-based UCT and AlphaZero PUCT.
//! - Zero-`unsafe` two-generation compact arena (`tree`) with 20-byte nodes and root-to-leaf state reconstruction.

pub mod alphazero;
pub mod elo;
pub mod experiments;
pub mod backend;
pub mod checkpoints;
pub mod game;
pub mod games;
pub mod hyperparams;
pub mod inference;
pub mod matchup;
pub mod mcts;
pub mod minimax;
pub mod nn;
pub mod opponents;
pub mod play;
pub mod play_cube;
#[cfg(feature = "tch")]
pub mod nn_tch;
pub mod player;
pub mod root_parallel;
pub mod run_records;
pub mod statistics;
pub mod telemetry;
pub mod training;
pub mod tuning;
pub mod tree;
pub mod utilization;
pub mod utttai;
