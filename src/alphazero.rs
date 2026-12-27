//! Unified `N`-player AlphaZero adapter and Game-Parallel Self-Play engine
//! (port & architectural evolution of C++ `alphazero.h`).
//!
//! ### Architectural Evolution from C++ `beat-it`
//! 1. **AlphaZero = MCTS + `Puct` + `NnEvaluator`**:
//!    Instead of duplicating MCTS tree traversal, backpropagation, and root Dirichlet noise inside
//!    a separate AlphaZero engine, [`NnEvaluator`] implements [`crate::mcts::LeafEvaluator`]
//!    (via [`LeafEvaluator::poll_evaluate`]). As a result:
//!    - Single-tree AlphaZero, Root-Parallel AlphaZero ([`AlphaZeroPlayer`]), and Self-Play
//!      ([`SelfPlaySlot`]) all run the exact same [`MctsSearch::poll_simulations`] core from
//!      [`crate::mcts`].
//!    - [`AlphaZeroPlayer`] is literally [`RootParallelPlayer<R, N, Puct, NnEvaluator>`]
//!      (`num_trees = K > 1` for single-game root parallelism; `num_trees = 1` for multi-match).
//! 2. **Unified Dynamic Game Multiplexing (`run_parallel_games` + `PollableSlot`)**:
//!    Both [`crate::matchup::run_multi_match`] and [`run_self_play_with_initializer`] share the
//!    same on-demand slot-scaling engine ([`crate::matchup::run_parallel_games`]) and implement
//!    [`crate::matchup::PollableSlot`] via named struct methods instead of large stateful closures.
//! 3. **Fixed Move-1 Root Dirichlet Noise**:
//!    In C++ `alphazero.h` (lines 586–593), `prepare_root()` expanded `root` while `visits == 0`
//!    and blended Dirichlet noise into `0.0` priors; then Simulation #1 saw `visits == 0`,
//!    re-expanded `root`, and overwrote the priors with un-noised softmax. Here, Dirichlet noise
//!    `(1 - eps) * P(s, a) + eps * Dir(alpha)` is always mixed inside [`MctsSearch::poll_simulations`]
//!    *after* the root's neural network softmax priors `P(s, a)` have been evaluated.
//! 4. **Generalized to `const N: usize` Players & Curriculum Puzzles**:
//!    Supports `N = 1` single-player puzzles (e.g., 3x3x3 Rubik's Cube with curriculum scramble
//!    initializers), `N = 2` zero-sum games (Tic-Tac-Toe, Ultimate Tic-Tac-Toe), and `N >= 3`
//!    multi-player games via player-relative value vectors `[f32; N]`.

use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::task::Poll;

use rand::prelude::{Rng, SeedableRng, SmallRng};
use rand_distr::{Distribution, Gamma};

use crate::game::{Game, GameRules, GameStatus, PlayerIndex};
use crate::hyperparams::AlphaZeroHyperparams;
use crate::nn::AlphaZeroNetConfig;
use crate::training::Symmetry;
use crate::inference::{BatchEvaluator, InferenceClient, InferenceService};
use crate::matchup::{PollableSlot, run_parallel_games};
use crate::mcts::{
    Backup, Distance, Fpu, LeafEvaluator, MctsPayload, MctsSearch, Puct, QScale, assign_masked_softmax_priors,
};
use crate::player::Player;
use crate::root_parallel::{
    AggregatedRootChild, RootParallelBudget, RootParallelConfig, RootParallelPlayer,
};
use crate::statistics::Statistics;
use crate::tree::{Node, NodeId, TreeArena};

/// Trait bridging a [`GameRules<N>`] implementation to a neural network with flattened state
/// input size `G` and policy logit output size `P`.
///
/// A game implements the three required items (sentinel move, policy indexing, state encoding)
/// next to its rules in its own module (`crate::games::*`). Everything else has a generic default
/// that works for any game and may be overridden per game:
/// - [`Self::net_config`]: network architecture (default: residual MLP over the flat encoding);
/// - [`Self::symmetries`]: exact symmetries used for data augmentation (default: none);
/// - [`Self::hyperparams`]: self-play / training / evaluation defaults.
pub trait AlphaZeroGame<const G: usize, const P: usize, const N: usize>:
    GameRules<N> + Sized
{
    /// Sentinel dummy move stored at the root node before any move has been played.
    const SENTINEL_MOVE: Self::Move;

    /// Maps a legal move to its corresponding index `0..P` in the policy logit vector.
    fn move_to_policy_index(mv: Self::Move) -> usize;

    /// Encodes `game` from `game.current_player()`'s perspective into a flattened `[f32; G]` tensor.
    fn encode_state(game: &Game<Self, N>, out: &mut [f32; G]);

    /// Network architecture for this game.
    fn net_config() -> AlphaZeroNetConfig {
        AlphaZeroNetConfig::generic_mlp()
    }

    /// Exact symmetries of the encoding and policy (each must commute with the rules); the
    /// replay buffer applies a random one to every sampled position.
    fn symmetries() -> Vec<Symmetry> {
        Vec::new()
    }

    /// Recommended self-play, training and evaluation hyperparameters.
    fn hyperparams() -> AlphaZeroHyperparams {
        AlphaZeroHyperparams::GENERIC
    }

    /// Named alternative architectures offered for experiments (the first is the default).
    fn net_presets() -> Vec<(&'static str, AlphaZeroNetConfig)> {
        vec![("default", Self::net_config()), ("mlp", AlphaZeroNetConfig::generic_mlp())]
    }
}

/// Converts a player-relative value vector `rel` (where `rel[0]` is the expected return for `actor`,
/// `rel[1]` for `(actor + 1) % N`, etc.) into absolute player indexing (`abs[p]` for `PlayerIndex(p)`).
#[inline]
pub fn relative_to_absolute_values<const N: usize>(
    actor: PlayerIndex<N>,
    rel: &[f32; N],
) -> [f32; N] {
    let mut abs = [0.0f32; N];
    let base = actor.index();
    for (offset, &val) in rel.iter().enumerate() {
        abs[(base + offset) % N] = val;
    }
    abs
}

/// Converts an absolute payoff vector `abs` (`abs[p]` for `PlayerIndex(p)`) into a player-relative
/// value vector from `actor`'s perspective (`rel[0] = abs[actor]`, `rel[1] = abs[(actor + 1) % N]`, ...).
#[inline]
pub fn absolute_to_relative_values<const N: usize>(
    actor: PlayerIndex<N>,
    abs: &[f32; N],
) -> [f32; N] {
    let mut rel = [0.0f32; N];
    let base = actor.index();
    for (offset, slot) in rel.iter_mut().enumerate() {
        *slot = abs[(base + offset) % N];
    }
    rel
}

/// Blends symmetric `Dirichlet(alpha)` exploration noise into a slice of root child nodes:
/// `P'(s_root, a) = (1 - epsilon) * P(s_root, a) + epsilon * noise_a`.
///
/// Must be called *after* the root's children have been expanded and assigned their neural network
/// softmax priors `P(s_root, a)`.
pub fn apply_dirichlet_noise_to_children<M: Copy>(
    children: &mut [Node<M, MctsPayload>],
    alpha: f32,
    epsilon: f32,
    rng: &mut impl Rng,
) {
    if epsilon <= 0.0 || alpha <= 0.0 || children.len() <= 1 {
        return;
    }

    let gamma = Gamma::new(alpha as f64, 1.0).expect("Dirichlet alpha must be > 0 and finite");
    let mut samples = Vec::with_capacity(children.len());
    let mut sum = 0.0f64;
    for _ in 0..children.len() {
        let s = gamma.sample(rng);
        samples.push(s);
        sum += s;
    }

    if sum <= f64::EPSILON {
        return;
    }

    let inv_sum = 1.0 / sum;
    for (child, &sample) in children.iter_mut().zip(samples.iter()) {
        let noise = (sample * inv_sum) as f32;
        child.payload.prior = (1.0 - epsilon) * child.payload.prior + epsilon * noise;
    }
}

/// Blends symmetric `Dirichlet(alpha)` exploration noise into the root node's child priors in `arena`.
#[inline]
pub fn apply_root_dirichlet_noise<M: Copy>(
    arena: &mut TreeArena<M, MctsPayload>,
    alpha: f32,
    epsilon: f32,
    rng: &mut impl Rng,
) {
    apply_dirichlet_noise_to_children(arena.children_mut(NodeId::ROOT), alpha, epsilon, rng);
}

/// Asynchronous neural-network [`LeafEvaluator`] that submits encoded leaf positions to a
/// batched [`InferenceService`], assigns masked softmax policy priors when the batch response
/// arrives, and blends root Dirichlet exploration noise via [`LeafEvaluator::prepare_root`].
///
/// Pairing [`MctsSearch`] with [`Puct`] and [`NnEvaluator`] turns standard MCTS into AlphaZero
/// without polluting classical MCTS configs with neural network or Dirichlet noise parameters.
pub struct NnEvaluator<'a, E, const G: usize, const P: usize, const N: usize>
where
    E: BatchEvaluator<G, P, N> + 'static,
{
    client: InferenceClient<'a, E, G, P, N>,
    rng: SmallRng,
    dirichlet_alpha: f32,
    dirichlet_epsilon: f32,
    /// `1 / T` of the policy temperature `T` (see [`Self::with_policy_temperature`]).
    inverse_temperature: f32,
    /// Positions submitted for evaluation.
    evaluations: u64,
    waiting: bool,
    unnotified: bool,
}

impl<'a, E, const G: usize, const P: usize, const N: usize> NnEvaluator<'a, E, G, P, N>
where
    E: BatchEvaluator<G, P, N> + 'static,
{
    #[inline]
    pub fn new(service: &'a InferenceService<E, G, P, N>, seed: u64) -> Self {
        Self {
            client: service.client(1),
            rng: SmallRng::seed_from_u64(seed),
            dirichlet_alpha: 0.3,
            dirichlet_epsilon: 0.0,
            inverse_temperature: 1.0,
            evaluations: 0,
            waiting: false,
            unnotified: false,
        }
    }

    /// Priors `∝ P^(1/T)` of the network's policy `P` (default `T = 1`: the policy itself).
    /// `T < 1` sharpens them. PUCT shares a node's visits about in proportion to the priors, so a
    /// line `d` moves deep gets about the product of its `d` priors of the visits: sharper priors
    /// let the search follow its likely lines deeper (e.g. for puzzles that must be solved in
    /// one search, see [`SelfPlayConfig::give_up_unsolved`]), at the cost of trying fewer moves.
    #[inline]
    pub const fn with_policy_temperature(mut self, temperature: f32) -> Self {
        self.inverse_temperature = 1.0 / temperature;
        self
    }

    /// Configures root Dirichlet exploration noise `(alpha, epsilon)` blended into root child
    /// priors inside [`LeafEvaluator::prepare_root`].
    #[inline]
    pub const fn with_dirichlet(mut self, alpha: f32, epsilon: f32) -> Self {
        self.dirichlet_alpha = alpha;
        self.dirichlet_epsilon = epsilon;
        self
    }

    /// Positions this evaluator has submitted to the network.
    #[inline]
    pub const fn evaluations(&self) -> u64 {
        self.evaluations
    }

    /// Wakes an idle background inference worker if this evaluator has enqueued an unnotified request.
    #[inline]
    pub fn notify(&mut self) {
        if self.unnotified {
            self.client.notify_service();
            self.unnotified = false;
        }
    }
}

impl<R, E, const G: usize, const P: usize, const N: usize> LeafEvaluator<R, N>
    for NnEvaluator<'_, E, G, P, N>
where
    R: AlphaZeroGame<G, P, N>,
    E: BatchEvaluator<G, P, N> + 'static,
{
    const IS_ASYNC: bool = true;

    fn poll_evaluate(
        &mut self,
        game: &Game<R, N>,
        children: &mut [Node<R::Move, MctsPayload>],
    ) -> Poll<[f32; N]> {
        if !self.waiting {
            let mut state = [0.0f32; G];
            R::encode_state(game, &mut state);
            self.client.submit(0, state);
            self.evaluations += 1;
            self.waiting = true;
            self.unnotified = true;
        }

        if let Some(resp) = self.client.try_pop() {
            self.waiting = false;
            let inverse_temperature = self.inverse_temperature;
            assign_masked_softmax_priors(children, |mv| {
                resp.policy_logits[R::move_to_policy_index(mv)] * inverse_temperature
            });
            let mut value = resp.value;
            if let Some(standing) = R::standing(game.state()) {
                value[0] = value[0].max(standing);
            }
            Poll::Ready(relative_to_absolute_values(game.current_player(), &value))
        } else {
            Poll::Pending
        }
    }

    #[inline]
    fn notify_pending(&mut self) {
        self.notify();
    }

    #[inline]
    fn prepare_root(&mut self, root_children: &mut [Node<R::Move, MctsPayload>]) {
        apply_dirichlet_noise_to_children(
            root_children,
            self.dirichlet_alpha,
            self.dirichlet_epsilon,
            &mut self.rng,
        );
    }

    fn evaluate(
        &mut self,
        game: &Game<R, N>,
        children: &mut [Node<R::Move, MctsPayload>],
    ) -> [f32; N] {
        loop {
            if let Poll::Ready(payoffs) = self.poll_evaluate(game, children) {
                return payoffs;
            }
            self.notify();
            self.client.wait_for_response();
        }
    }
}

/// Configuration for [`AlphaZeroPlayer`].
#[derive(Clone, Copy, Debug)]
pub struct AlphaZeroConfig {
    /// Number of independent root-parallel trees `K` multiplexed concurrently per move
    /// (`0` defaults to `service.max_batch_size()`, saturating a full GPU batch in a single game;
    /// `1` uses a single tree per game, ideal when `MultiMatch` multiplexes many games in parallel).
    pub num_trees: usize,
    /// Number of PUCT simulations executed per tree on each move
    /// (total simulations per move = `num_trees * simulations_per_tree`).
    pub simulations_per_tree: usize,
    /// Number of initial moves sampled proportionally to aggregated root visits (`0` = always argmax).
    pub opening_moves: usize,
    /// PUCT exploration constant `c_base` (default `19_652.0`).
    pub c_base: f32,
    /// PUCT exploration constant `c_init` (default `1.25`).
    pub c_init: f32,
    /// PUCT first-play urgency: `Q` assumed for unvisited children (default `Absolute(0.0)`).
    pub fpu: Fpu,
    /// Symmetric Dirichlet parameter `alpha` for per-tree root exploration noise.
    pub dirichlet_alpha: f32,
    /// Weight `epsilon` of Dirichlet noise blended into each tree's root priors (`0.0` disables).
    pub dirichlet_epsilon: f32,
    /// Node capacity per tree's generational arena (`0` uses `(simulations_per_tree * 16).max(256)`).
    pub arena_capacity_per_tree: usize,
    /// Deterministic base seed.
    pub seed: u64,
}

impl AlphaZeroConfig {
    pub const fn new(num_trees: usize, simulations_per_tree: usize, seed: u64) -> Self {
        Self {
            num_trees,
            simulations_per_tree,
            opening_moves: 0,
            c_base: 19_652.0,
            c_init: 1.25,
            fpu: Fpu::Absolute(0.0),
            dirichlet_alpha: 0.3,
            dirichlet_epsilon: 0.15,
            arena_capacity_per_tree: 0,
            seed,
        }
    }

    pub const fn with_opening_moves(mut self, opening_moves: usize) -> Self {
        self.opening_moves = opening_moves;
        self
    }

    pub const fn with_dirichlet(mut self, alpha: f32, epsilon: f32) -> Self {
        self.dirichlet_alpha = alpha;
        self.dirichlet_epsilon = epsilon;
        self
    }

    pub const fn with_puct(mut self, c_base: f32, c_init: f32) -> Self {
        self.c_base = c_base;
        self.c_init = c_init;
        self
    }

    pub const fn with_fpu(mut self, fpu: Fpu) -> Self {
        self.fpu = fpu;
        self
    }

    pub const fn with_arena_capacity_per_tree(mut self, capacity: usize) -> Self {
        self.arena_capacity_per_tree = capacity;
        self
    }

    #[inline]
    fn resolved_arena_capacity(&self) -> usize {
        if self.arena_capacity_per_tree > 0 {
            self.arena_capacity_per_tree
        } else {
            (self.simulations_per_tree * 16).max(256)
        }
    }
}

/// Unified Single-Game and Multi-Match AlphaZero [`Player`] built by composing
/// [`RootParallelPlayer`] with [`Puct`] and [`NnEvaluator`].
///
/// - **In single-game play (`num_trees = K > 1`, Root Parallelism)**: Maintains `K` independent
///   [`MctsSearch`] trees rooted at the current position, steps all `K` trees cooperatively via
///   [`MctsSearch::poll_simulations`] so the GPU evaluates batches of up to `K` states at once,
///   sums the root visits across all `K` trees, and chooses the most visited move.
/// - **In multi-match evaluation ([`crate::matchup::run_multi_match`], `num_trees = 1` or `K`)**:
///   Implements [`Player::poll_choose_move`] so each worker thread can dynamically scale up to
///   `64` concurrent games and batch leaf evaluations across all active games automatically.
pub struct AlphaZeroPlayer<'a, R, E, const G: usize, const P: usize, const N: usize>
where
    R: AlphaZeroGame<G, P, N>,
    E: BatchEvaluator<G, P, N> + 'static,
{
    inner: RootParallelPlayer<R, N, Puct, NnEvaluator<'a, E, G, P, N>>,
}

impl<'a, R, E, const G: usize, const P: usize, const N: usize> AlphaZeroPlayer<'a, R, E, G, P, N>
where
    R: AlphaZeroGame<G, P, N>,
    E: BatchEvaluator<G, P, N> + 'static,
{
    pub fn new(
        game: Game<R, N>,
        service: &'a InferenceService<E, G, P, N>,
        config: AlphaZeroConfig,
    ) -> Self {
        assert!(
            config.simulations_per_tree > 0,
            "simulations_per_tree must be > 0"
        );
        let num_trees = if config.num_trees > 0 {
            config.num_trees
        } else {
            service.max_batch_size()
        }
        .max(1);

        let rp_config = RootParallelConfig::new(
            RootParallelBudget::SimulationsPerThread(config.simulations_per_tree),
            config.seed,
        )
        .with_opening_moves(config.opening_moves)
        .with_arena_capacity_per_thread(config.resolved_arena_capacity());

        Self {
            inner: RootParallelPlayer::new(
                game,
                R::SENTINEL_MOVE,
                Puct::new(config.c_base, config.c_init).with_fpu(config.fpu),
                num_trees,
                rp_config,
                |_t, eval_seed| {
                    NnEvaluator::new(service, eval_seed)
                        .with_dirichlet(config.dirichlet_alpha, config.dirichlet_epsilon)
                },
            ),
        }
    }

    #[inline]
    pub fn num_trees(&self) -> usize {
        self.inner.num_threads()
    }

    /// Aggregates `(mv, visits, value_sum)` across all `K` root-parallel trees.
    #[inline]
    pub fn aggregated_root_children(&self) -> Vec<AggregatedRootChild<R::Move>> {
        self.inner.aggregated_root_children()
    }

    /// Runs the configured simulation budget across all `K` trees without advancing the root,
    /// returning the aggregated `(mv, visits, value_sum)` statistics for each legal move.
    #[inline]
    pub fn evaluate_root(&mut self) -> Vec<AggregatedRootChild<R::Move>> {
        self.inner.evaluate_root()
    }
}

impl<R, E, const G: usize, const P: usize, const N: usize> Player<R, N>
    for AlphaZeroPlayer<'_, R, E, G, P, N>
where
    R: AlphaZeroGame<G, P, N>,
    E: BatchEvaluator<G, P, N> + 'static,
{
    #[inline]
    fn poll_choose_move(&mut self) -> Poll<R::Move> {
        self.inner.poll_choose_move()
    }

    #[inline]
    fn notify_pending(&mut self) {
        self.inner.notify_pending();
    }

    #[inline]
    fn choose_move(&mut self) -> R::Move {
        self.inner.choose_move()
    }

    #[inline]
    fn apply_external_move(&mut self, mv: R::Move) {
        self.inner.apply_external_move(mv);
    }
}

/// A single supervised training example `(state, policy_target, value_target)` produced by
/// AlphaZero self-play (generalized port of `alphazero::TrainingPosition<G, P>`).
#[derive(Clone, Debug)]
pub struct TrainingPosition<const G: usize, const P: usize, const N: usize> {
    /// Encoded game state `[f32; G]` from the acting player's perspective.
    pub state: [f32; G],
    /// Normalized MCTS root visit distribution `pi(a | s)` over all `0..P` actions.
    pub policy: [f32; P],
    /// Value target `[f32; N]` in the acting player's relative order (`value[0]` is the acting
    /// player's): the terminal outcome, optionally blended with the search value
    /// (see [`SelfPlayConfig::value_q_weight`]).
    pub value: [f32; N],
}

/// How the weight of the search value `q` in the value target varies over a game
/// (see [`SelfPlayConfig::value_q_weight`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueQSchedule {
    /// Every position uses the full weight.
    #[default]
    Constant,
    /// The full weight on the first position, falling linearly to `0` on the last. The outcome
    /// `z` is noisiest where many moves are still to come and nearly certain at the end; note
    /// that early-position `q` is also the most self-referential (the search rarely reaches
    /// terminal states from there), so whether this helps is an empirical question.
    LinearToEnd,
}

impl ValueQSchedule {
    /// Weight of `q` for position `index` (0-based) of a game with `len` recorded positions.
    pub fn weight(self, max_weight: f32, index: usize, len: usize) -> f32 {
        match self {
            Self::Constant => max_weight,
            Self::LinearToEnd => max_weight * len.saturating_sub(index + 1) as f32 / len.saturating_sub(1).max(1) as f32,
        }
    }
}

/// Hyperparameters for Game-Parallel AlphaZero Self-Play (combines `alphazero::params::Mcts`
/// and `alphazero::params::SelfPlay` from C++ `alphazero.h`).
#[derive(Clone, Copy, Debug)]
pub struct SelfPlayConfig {
    /// Total self-play games to complete across all worker threads.
    pub total_games: usize,
    /// Games played at once (`0` = auto: as many as keep the inference pipeline full,
    /// `2 × batch × inference workers`, at most `total_games`). Only continuous self-play
    /// ([`SelfPlayPool`]) plays more than `total_games` at once.
    pub games_in_flight: usize,
    /// Number of CPU self-play worker threads feeding the [`InferenceService`]
    /// (`0` automatically uses `std::thread::available_parallelism()`).
    pub num_workers: usize,
    /// Number of PUCT simulations executed per move in each game.
    pub simulations_per_move: usize,
    /// Number of initial moves per game sampled proportionally to root visit counts `N(s, a)`.
    pub opening_moves: usize,
    /// PUCT exploration constant `c_base` (default `19_652.0`).
    pub c_base: f32,
    /// PUCT exploration constant `c_init` (default `1.25`).
    pub c_init: f32,
    /// PUCT first-play urgency: `Q` assumed for unvisited children (default `Absolute(0.0)`).
    pub fpu: Fpu,
    /// Symmetric Dirichlet parameter `alpha` for root exploration noise.
    pub dirichlet_alpha: f32,
    /// Weight `epsilon` of Dirichlet noise blended into root priors (default `0.25`; `0.0` disables).
    pub dirichlet_epsilon: f32,
    /// Node capacity per game's generational arena (`0` uses `simulations_per_move * 16`).
    pub arena_capacity: usize,
    /// Weight `w` of the root search value `q` in the value target: `(1 - w) * z + w * q`
    /// (`z` = final game outcome). Early in training `z` is extremely noisy (near-random games),
    /// while `q` reflects the search's tactical findings; `0.0` (default) is pure AlphaZero.
    /// Only applied for `N <= 2` (for `N = 2` the opponent's target is `-q`).
    pub value_q_weight: f32,
    /// How `value_q_weight` varies over the positions of a game (default: constant).
    pub value_q_schedule: ValueQSchedule,
    /// How values change per move (default: no discount). The search backs up values this way,
    /// and a position `k` moves before the end of its episode gets `distance.back(outcome, k)` as
    /// value target. For puzzles (solved `1`, failed `0`) the network then learns the distance to
    /// the solution: `γ^(moves to solved)` under a discount `γ` ([`Self::with_discount`]), or
    /// `1 − (moves to solved) / H` with a linear horizon `H`.
    pub distance: Distance,
    /// How the search backs up values (default [`Backup::Mean`]; [`Backup::Max`] for puzzles).
    pub backup: Backup,
    /// The scale on which PUCT weighs `Q` against exploration (default [`QScale::Payoff`]).
    pub q_scale: QScale,
    /// Whether PUCT maps `Q` to `[0, 1]` by the values seen in the tree (MuZero, see
    /// [`Puct::with_min_max`]; default `false`).
    pub q_min_max: bool,
    /// Whether a game's search stops at the first solution it finds and plays it out (puzzles,
    /// see [`MctsSearch::with_stop_at_solution`]; default `false`).
    pub stop_at_solution: bool,
    /// Policy temperature `T` of the priors (default `1.0`, see [`NnEvaluator::with_policy_temperature`]).
    pub policy_temperature: f32,
    /// With [`Self::stop_at_solution`]: an episode whose first search ends without a solution
    /// ends there, unsolved (payoff `0`), instead of playing a move and searching again. Every
    /// episode is then one search of `simulations_per_move`, like a solver that plans the whole
    /// solution before its first move (default `false`).
    pub give_up_unsolved: bool,
    /// Deterministic base seed.
    pub seed: u64,
}

impl SelfPlayConfig {
    pub const fn new(total_games: usize, simulations_per_move: usize, seed: u64) -> Self {
        Self {
            total_games,
            games_in_flight: 0,
            num_workers: 0,
            simulations_per_move,
            opening_moves: 4,
            c_base: 19_652.0,
            c_init: 1.25,
            fpu: Fpu::Absolute(0.0),
            dirichlet_alpha: 0.3,
            dirichlet_epsilon: 0.25,
            arena_capacity: 0,
            value_q_weight: 0.0,
            value_q_schedule: ValueQSchedule::Constant,
            distance: Distance::Discount(1.0),
            backup: Backup::Mean,
            q_scale: QScale::Payoff,
            q_min_max: false,
            stop_at_solution: false,
            give_up_unsolved: false,
            policy_temperature: 1.0,
            seed,
        }
    }

    pub const fn with_discount(mut self, discount: f32) -> Self {
        self.distance = Distance::Discount(discount);
        self
    }

    pub const fn with_distance(mut self, distance: Distance) -> Self {
        self.distance = distance;
        self
    }

    pub const fn with_backup(mut self, backup: Backup) -> Self {
        self.backup = backup;
        self
    }

    pub const fn with_q_scale(mut self, q_scale: QScale) -> Self {
        self.q_scale = q_scale;
        self
    }

    pub const fn with_q_min_max(mut self, min_max: bool) -> Self {
        self.q_min_max = min_max;
        self
    }

    pub const fn with_stop_at_solution(mut self, stop: bool) -> Self {
        self.stop_at_solution = stop;
        self
    }

    pub const fn with_give_up_unsolved(mut self, give_up: bool) -> Self {
        self.give_up_unsolved = give_up;
        self
    }

    pub const fn with_policy_temperature(mut self, temperature: f32) -> Self {
        self.policy_temperature = temperature;
        self
    }

    pub const fn with_value_q_weight(mut self, weight: f32) -> Self {
        self.value_q_weight = weight;
        self
    }

    pub const fn with_value_q_schedule(mut self, schedule: ValueQSchedule) -> Self {
        self.value_q_schedule = schedule;
        self
    }

    pub const fn with_games_in_flight(mut self, games_in_flight: usize) -> Self {
        self.games_in_flight = games_in_flight;
        self
    }

    /// [`Self::games_in_flight`] on `service`: auto keeps its pipeline full (two batches per
    /// inference worker); never more than its request queue holds.
    pub fn resolved_games_in_flight<E, const G: usize, const P: usize, const N: usize>(
        &self,
        service: &InferenceService<E, G, P, N>,
    ) -> usize
    where
        E: BatchEvaluator<G, P, N> + 'static,
    {
        let pipeline = 2 * service.max_batch_size() * service.num_workers();
        let requested = if self.games_in_flight > 0 { self.games_in_flight } else { pipeline.min(self.total_games) };
        requested.min(service.queue_capacity())
    }

    pub const fn with_workers(mut self, num_workers: usize) -> Self {
        self.num_workers = num_workers;
        self
    }

    pub const fn with_opening_moves(mut self, opening_moves: usize) -> Self {
        self.opening_moves = opening_moves;
        self
    }

    pub const fn with_dirichlet(mut self, alpha: f32, epsilon: f32) -> Self {
        self.dirichlet_alpha = alpha;
        self.dirichlet_epsilon = epsilon;
        self
    }

    pub const fn with_puct(mut self, c_base: f32, c_init: f32) -> Self {
        self.c_base = c_base;
        self.c_init = c_init;
        self
    }

    pub const fn with_arena_capacity(mut self, arena_capacity: usize) -> Self {
        self.arena_capacity = arena_capacity;
        self
    }

    pub const fn with_fpu(mut self, fpu: Fpu) -> Self {
        self.fpu = fpu;
        self
    }

    #[inline]
    fn resolved_arena_capacity(&self) -> usize {
        if self.arena_capacity > 0 {
            self.arena_capacity
        } else {
            (self.simulations_per_move * 16).max(256)
        }
    }
}

/// Summary statistics and training dataset produced by a self-play run
/// (port of `alphazero::GameStats` + `SelfPlay::new_positions` in `alphazero.h`).
#[derive(Clone, Debug)]
pub struct SelfPlayResult<const G: usize, const P: usize, const N: usize> {
    pub positions: Vec<TrainingPosition<G, P, N>>,
    /// How the episodes of each game ended (one episode per game, except in
    /// [`run_chained_self_play`]), in game order: `episodes[i]` is the game the initializer
    /// started with index `i` (in a [`SelfPlayPool`], the games carried over come first).
    /// [`Self::positions`] are in the same order.
    pub episodes: Vec<Vec<Episode<N>>>,
    /// Games won by each player, judged by the last episode of each game.
    pub wins: [usize; N],
    pub draws: usize,
    pub total_games: usize,
    pub game_moves_stats: Statistics,
    pub root_entropy_stats: Statistics,
    /// Moves searched during the run. With [`SelfPlayPool`] some of them belong to games still in
    /// progress, and the returned games include moves searched in earlier runs.
    pub searched_moves: usize,
}

impl<const G: usize, const P: usize, const N: usize> SelfPlayResult<G, P, N> {
    /// No games played.
    pub fn empty() -> Self {
        Self {
            positions: Vec::new(),
            episodes: Vec::new(),
            wins: [0; N],
            draws: 0,
            total_games: 0,
            game_moves_stats: Statistics::new(),
            root_entropy_stats: Statistics::new(),
            searched_moves: 0,
        }
    }

    fn record_game(&mut self, completed: CompletedSelfPlayGame<G, P, N>) {
        self.positions.extend(completed.positions);
        let last = completed.episodes.last().expect("a finished game has played an episode");
        if let Some(winner_idx) = unique_winner_index(&last.payoffs) {
            self.wins[winner_idx] += 1;
        } else {
            self.draws += 1;
        }
        self.total_games += 1;
        self.game_moves_stats.update(completed.episodes.iter().map(|e| e.moves).sum::<usize>() as f32);
        self.root_entropy_stats.join(&completed.root_entropy_stats);
        self.episodes.push(completed.episodes);
    }
}

struct PendingTurn<const G: usize, const P: usize, const N: usize> {
    actor: PlayerIndex<N>,
    state: [f32; G],
    policy: [f32; P],
    /// Visit-weighted root value estimate for `actor` after the search.
    root_q: f32,
    /// What the state is worth to `actor` at least ([`GameRules::standing`]).
    standing: Option<f32>,
}

struct CompletedSelfPlayGame<const G: usize, const P: usize, const N: usize> {
    positions: Vec<TrainingPosition<G, P, N>>,
    episodes: Vec<Episode<N>>,
    root_entropy_stats: Statistics,
}

/// How one episode of a self-play game ended.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Episode<const N: usize> {
    /// Terminal payoffs (absolute player order).
    pub payoffs: [f32; N],
    /// Moves played in the episode.
    pub moves: usize,
}

/// How a self-play game continues after an episode: given the episodes played so far (none
/// before the first), the start of the next episode, or `None` to end the game. A returned game
/// must not be terminal already.
pub type NextEpisode<'a, R, const N: usize> =
    dyn Fn(&[Episode<N>], &mut SmallRng) -> Option<Game<R, N>> + Sync + 'a;

/// What a self-play game has recorded so far: the labelled positions of its finished episodes
/// and the searched turns of the current one.
#[derive(Default)]
struct GameRecord<const G: usize, const P: usize, const N: usize> {
    /// Moves played in the current episode.
    episode_moves: usize,
    /// Searched turns of the current episode, labelled when it ends.
    pending_turns: Vec<PendingTurn<G, P, N>>,
    /// Labelled positions and outcomes of the finished episodes.
    positions: Vec<TrainingPosition<G, P, N>>,
    episodes: Vec<Episode<N>>,
    root_entropy_stats: Statistics,
}

/// A self-play game between two moves: its position and its record. The search tree is not
/// kept; the game continues with a fresh one.
struct UnfinishedGame<R: GameRules<N>, const G: usize, const P: usize, const N: usize> {
    game: Game<R, N>,
    record: GameRecord<G, P, N>,
}

impl<R: GameRules<N>, const G: usize, const P: usize, const N: usize> UnfinishedGame<R, G, P, N> {
    fn new(game: Game<R, N>) -> Self {
        Self { game, record: GameRecord::default() }
    }
}

/// How a game left its slot.
enum SlotExit<R: GameRules<N>, const G: usize, const P: usize, const N: usize> {
    Finished(CompletedSelfPlayGame<G, P, N>),
    /// Stopped between two moves because enough games have finished (see [`SelfPlayPool`]).
    Paused(UnfinishedGame<R, G, P, N>),
}

struct SlotOutput<R: GameRules<N>, const G: usize, const P: usize, const N: usize> {
    /// Moves searched since the game entered the slot.
    searched_moves: usize,
    exit: SlotExit<R, G, P, N>,
}

/// A single self-play game slot pairing [`MctsSearch`] with [`NnEvaluator`] and recording
/// `(state, policy_target)` training examples at every turn.
struct SelfPlaySlot<'a, R, E, const G: usize, const P: usize, const N: usize>
where
    R: AlphaZeroGame<G, P, N>,
    E: BatchEvaluator<G, P, N> + 'static,
{
    search: MctsSearch<R, N, Puct>,
    evaluator: NnEvaluator<'a, E, G, P, N>,
    simulations_per_move: usize,
    opening_moves: usize,
    value_q_weight: f32,
    value_q_schedule: ValueQSchedule,
    distance: Distance,
    /// See [`SelfPlayConfig::give_up_unsolved`].
    give_up_unsolved: bool,
    /// Starts the next episode of a chained game (`None`: every game is a single episode).
    next_episode: Option<&'a NextEpisode<'a, R, N>>,
    /// Once set, the game pauses after its current move (continuous self-play).
    pause: Option<&'a AtomicBool>,
    rng: SmallRng,
    record: GameRecord<G, P, N>,
    searched_moves: usize,
}

impl<'a, R, E, const G: usize, const P: usize, const N: usize> SelfPlaySlot<'a, R, E, G, P, N>
where
    R: AlphaZeroGame<G, P, N>,
    E: BatchEvaluator<G, P, N> + 'static,
{
    fn new(
        start: UnfinishedGame<R, G, P, N>,
        service: &'a InferenceService<E, G, P, N>,
        config: &SelfPlayConfig,
        next_episode: Option<&'a NextEpisode<'a, R, N>>,
        pause: Option<&'a AtomicBool>,
        slot_seed: u64,
    ) -> Self {
        let puct = Puct::new(config.c_base, config.c_init).with_fpu(config.fpu).with_q_scale(config.q_scale).with_min_max(config.q_min_max);
        let search = MctsSearch::new(
            start.game,
            R::SENTINEL_MOVE,
            puct,
            config.resolved_arena_capacity(),
            slot_seed,
        )
        .with_distance(config.distance)
        .with_backup(config.backup)
        .with_stop_at_solution(config.stop_at_solution);
        let evaluator = NnEvaluator::new(service, slot_seed ^ 0xBF58_476D_1CE4_E5B9)
            .with_dirichlet(config.dirichlet_alpha, config.dirichlet_epsilon)
            .with_policy_temperature(config.policy_temperature);

        Self {
            search,
            evaluator,
            simulations_per_move: config.simulations_per_move,
            opening_moves: config.opening_moves,
            value_q_weight: if N <= 2 { config.value_q_weight.clamp(0.0, 1.0) } else { 0.0 },
            value_q_schedule: config.value_q_schedule,
            distance: config.distance,
            give_up_unsolved: config.stop_at_solution && config.give_up_unsolved && N == 1,
            next_episode,
            pause,
            rng: SmallRng::seed_from_u64(slot_seed ^ 0x94D0_49BB_1331_11EB),
            record: start.record,
            searched_moves: 0,
        }
    }

    /// Continues `start` in this slot, reusing its generational tree arena allocation in-place.
    fn begin(&mut self, start: UnfinishedGame<R, G, P, N>) {
        self.search.reset(start.game, R::SENTINEL_MOVE);
        self.record = start.record;
        self.searched_moves = 0;
    }

    fn start_episode(&mut self, game: Game<R, N>) {
        self.search.reset(game, R::SENTINEL_MOVE);
        self.record.episode_moves = 0;
        self.record.pending_turns.clear();
    }

    /// Labels the positions of the finished episode with its outcome `payoffs`: a position `k`
    /// moves before the end gets `payoffs` taken back `k` moves ([`SelfPlayConfig::distance`]),
    /// blended with the search value by `value_q_weight`. Where states have a standing
    /// ([`GameRules::standing`]), a position is worth at least the best standing from it on,
    /// each taken back the moves to it.
    fn finish_episode(&mut self, payoffs: [f32; N]) {
        let record = &mut self.record;
        let len = record.pending_turns.len();
        let (max_w, schedule, distance) = (self.value_q_weight, self.value_q_schedule, self.distance);
        let mut in_hand = vec![f32::NEG_INFINITY; len];
        for index in (0..len).rev() {
            let later = in_hand.get(index + 1).map_or(f32::NEG_INFINITY, |&v| distance.back(v, 1));
            in_hand[index] = record.pending_turns[index].standing.map_or(later, |own| own.max(later));
        }
        record.positions.extend(record.pending_turns.drain(..).enumerate().map(|(index, turn)| {
            let mut value = absolute_to_relative_values(turn.actor, &payoffs).map(|v| distance.back(v, (len - index) as u32));
            value[0] = value[0].max(in_hand[index]);
            let w = schedule.weight(max_w, index, len);
            if w > 0.0 {
                // `root_q` is the value of the positions one move later.
                let q = distance.back(turn.root_q, 1);
                for (k, v) in value.iter_mut().enumerate() {
                    *v = (1.0 - w) * *v + w * if k == 0 { q } else { -q };
                }
            }
            TrainingPosition { state: turn.state, policy: turn.policy, value }
        }));
        record.episodes.push(Episode { payoffs, moves: len });
    }

    /// Records `(encoded_root_state, visit_distribution_policy)` for the current turn, chooses a
    /// move (proportional sampling during `opening_moves`, argmax thereafter), and advances the
    /// tree to the chosen child.
    fn record_turn_and_advance(&mut self) {
        self.record.root_entropy_stats.update(self.search.root_visit_entropy());

        let mut policy_target = [0.0f32; P];
        {
            let children = self.search.tree().active().children(NodeId::ROOT);
            let total_visits: u64 = children.iter().map(|c| c.payload.visits as u64).sum();
            if total_visits > 0 {
                let inv = 1.0 / (total_visits as f32);
                for child in children {
                    let idx = R::move_to_policy_index(child.mv);
                    policy_target[idx] = (child.payload.visits as f32) * inv;
                }
            }
        }

        let mut encoded_root = [0.0f32; G];
        R::encode_state(self.search.root_game(), &mut encoded_root);
        self.record.pending_turns.push(PendingTurn {
            actor: self.search.root_game().current_player(),
            state: encoded_root,
            policy: policy_target,
            root_q: self.search.root_value_estimate(),
            standing: R::standing(self.search.root_game().state()),
        });

        self.record.episode_moves += 1;
        self.searched_moves += 1;
        let (chosen_id, chosen_mv) = if self.record.episode_moves <= self.opening_moves {
            self.search.sample_root_child_by_visits()
        } else {
            self.search.best_root_child()
        };
        self.search.advance_to_child(chosen_id, chosen_mv);
    }

    /// Labels the finished episode with `payoffs` and starts the next one of a chained game;
    /// returns the slot's exit once the game is over.
    fn end_episode(&mut self, payoffs: [f32; N]) -> Option<Poll<SlotOutput<R, G, P, N>>> {
        self.finish_episode(payoffs);
        if let Some(next) = self.next_episode.and_then(|next| next(&self.record.episodes, &mut self.rng)) {
            self.start_episode(next);
            return None;
        }
        let record = std::mem::take(&mut self.record);
        Some(self.exit(SlotExit::Finished(CompletedSelfPlayGame {
            positions: record.positions,
            episodes: record.episodes,
            root_entropy_stats: record.root_entropy_stats,
        })))
    }

    fn exit(&mut self, exit: SlotExit<R, G, P, N>) -> Poll<SlotOutput<R, G, P, N>> {
        Poll::Ready(SlotOutput { searched_moves: self.searched_moves, exit })
    }
}

impl<R, E, const G: usize, const P: usize, const N: usize> PollableSlot
    for SelfPlaySlot<'_, R, E, G, P, N>
where
    R: AlphaZeroGame<G, P, N>,
    E: BatchEvaluator<G, P, N> + 'static,
{
    type Output = SlotOutput<R, G, P, N>;

    fn poll_step(&mut self) -> Poll<Self::Output> {
        loop {
            if let GameStatus::Terminal(payoffs) = self.search.root_game().status() {
                if let Some(exit) = self.end_episode(payoffs) {
                    return exit;
                }
                continue;
            }

            if self
                .search
                .poll_simulations(self.simulations_per_move, &mut self.evaluator)
                .is_pending()
            {
                return Poll::Pending;
            }

            let unsolved = self.give_up_unsolved && self.search.solution().len() == 0;
            self.record_turn_and_advance();
            if unsolved {
                if let Some(exit) = self.end_episode([0.0; N]) {
                    return exit;
                }
                continue;
            }
            let paused = self.pause.is_some_and(|pause| pause.load(Ordering::Relaxed));
            if paused && self.search.root_game().status().is_ongoing() {
                let game = self.search.root_game().clone();
                let record = std::mem::take(&mut self.record);
                return self.exit(SlotExit::Paused(UnfinishedGame { game, record }));
            }
        }
    }

    #[inline]
    fn notify_pending(&mut self) {
        self.evaluator.notify();
    }
}

struct SelfPlayWorkerState<R: GameRules<N>, const G: usize, const P: usize, const N: usize> {
    worker_id: usize,
    rng: SmallRng,
    /// Finished games with their claim index (the game index for games started in this call).
    finished: Vec<(usize, CompletedSelfPlayGame<G, P, N>)>,
    paused: Vec<UnfinishedGame<R, G, P, N>>,
    new_games: usize,
    searched_moves: usize,
}

/// Continuous self-play: games run on across calls of [`Self::play`] instead of all starting
/// and ending within one call.
///
/// - Each call returns exactly `total_games` finished games. Once enough games have finished,
///   the others pause after their current move; the next call continues them before it starts
///   new games. Games that finish beyond the count go to the next call.
/// - So the network calls stay full until the end of a call, instead of shrinking while the
///   last, longest games finish; and [`SelfPlayConfig::games_in_flight`] may exceed
///   `total_games`.
/// - A continued game searches with a fresh tree: after a weight update between two calls its
///   search uses only the new network. Its earlier positions keep the targets they were searched
///   with.
pub struct SelfPlayPool<R: GameRules<N>, const G: usize, const P: usize, const N: usize> {
    unfinished: Vec<UnfinishedGame<R, G, P, N>>,
    finished: Vec<CompletedSelfPlayGame<G, P, N>>,
    /// Games started so far, for the rotation of the starting player.
    games_started: usize,
}

impl<R: GameRules<N>, const G: usize, const P: usize, const N: usize> Default for SelfPlayPool<R, G, P, N> {
    fn default() -> Self {
        Self { unfinished: Vec::new(), finished: Vec::new(), games_started: 0 }
    }
}

impl<R, const G: usize, const P: usize, const N: usize> SelfPlayPool<R, G, P, N>
where
    R: AlphaZeroGame<G, P, N>,
{
    /// Games started but not returned yet: paused, or finished beyond a call's count.
    pub fn games_in_progress(&self) -> usize {
        self.unfinished.len() + self.finished.len()
    }

    /// Drops the games in progress, e.g. when the network is replaced.
    pub fn clear(&mut self) {
        self.unfinished.clear();
        self.finished.clear();
    }

    /// Plays until `config.total_games` games have finished, continuing the paused games first.
    /// New games start from `initial_game` with the starting player rotating as in
    /// [`run_self_play`].
    pub fn play<E>(
        &mut self,
        initial_game: &Game<R, N>,
        service: &InferenceService<E, G, P, N>,
        config: &SelfPlayConfig,
    ) -> SelfPlayResult<G, P, N>
    where
        E: BatchEvaluator<G, P, N> + 'static,
    {
        run_self_play_games(service, config, rotating_start(initial_game), None, Some(self))
    }

    /// [`Self::play`] for games made of episodes (see [`run_chained_self_play`]). A paused game
    /// keeps its finished episodes and continues the current one.
    pub fn play_chained<E>(
        &mut self,
        service: &InferenceService<E, G, P, N>,
        config: &SelfPlayConfig,
        next_episode: &NextEpisode<'_, R, N>,
    ) -> SelfPlayResult<G, P, N>
    where
        E: BatchEvaluator<G, P, N> + 'static,
    {
        let first = |_: usize, rng: &mut SmallRng| next_episode(&[], rng).expect("every game has a first episode");
        run_self_play_games(service, config, first, Some(next_episode), Some(self))
    }
}

/// New games from `initial_game`, the starting player rotating with the game index.
fn rotating_start<R: GameRules<N>, const N: usize>(
    initial_game: &Game<R, N>,
) -> impl Fn(usize, &mut SmallRng) -> Game<R, N> + Sync + '_ {
    let base_player = initial_game.current_player().index();
    move |game_idx, _rng| {
        let start_player = PlayerIndex::<N>::new(((base_player + game_idx) % N) as u8);
        Game::<R, N>::new(start_player, initial_game.state().clone())
    }
}

/// Runs Game-Parallel AlphaZero Self-Play starting from `initial_game` (rotating the starting
/// player `PlayerIndex::new((initial_game.current_player().raw() + game_idx) % N)` across games).
pub fn run_self_play<R, E, const G: usize, const P: usize, const N: usize>(
    initial_game: &Game<R, N>,
    service: &InferenceService<E, G, P, N>,
    config: &SelfPlayConfig,
) -> SelfPlayResult<G, P, N>
where
    R: AlphaZeroGame<G, P, N>,
    E: BatchEvaluator<G, P, N> + 'static,
{
    run_self_play_games(service, config, rotating_start(initial_game), None, None)
}

/// Runs Game-Parallel AlphaZero Self-Play using a custom `init_game(game_idx, &mut rng)` closure.
///
/// Powered by [`run_parallel_games`] and [`SelfPlaySlot`]: dynamically scales active game slots
/// up to [`SelfPlayConfig::games_in_flight`] on demand and reuses each slot's tree arena across
/// games.
pub fn run_self_play_with_initializer<R, E, F, const G: usize, const P: usize, const N: usize>(
    service: &InferenceService<E, G, P, N>,
    config: &SelfPlayConfig,
    init_game: F,
) -> SelfPlayResult<G, P, N>
where
    R: AlphaZeroGame<G, P, N>,
    E: BatchEvaluator<G, P, N> + 'static,
    F: Fn(usize, &mut SmallRng) -> Game<R, N> + Sync,
{
    run_self_play_games(service, config, init_game, None, None)
}

/// Runs self-play games made of consecutive episodes, e.g. puzzle rounds of rising difficulty:
/// `next_episode` starts each game and decides after every episode how it continues (see
/// [`NextEpisode`]). Each episode is searched and labelled on its own (the search cannot look
/// past an episode's end, whose continuation may be random); [`SelfPlayResult::episodes`]
/// reports how the episodes of every game ended.
pub fn run_chained_self_play<R, E, const G: usize, const P: usize, const N: usize>(
    service: &InferenceService<E, G, P, N>,
    config: &SelfPlayConfig,
    next_episode: &NextEpisode<'_, R, N>,
) -> SelfPlayResult<G, P, N>
where
    R: AlphaZeroGame<G, P, N>,
    E: BatchEvaluator<G, P, N> + 'static,
{
    let first = |_: usize, rng: &mut SmallRng| next_episode(&[], rng).expect("every game has a first episode");
    run_self_play_games(service, config, first, Some(next_episode), None)
}

/// Plays `config.total_games` games: all of them within this call (`pool` = `None`), or
/// continuing and leaving games in `pool` (see [`SelfPlayPool`]).
fn run_self_play_games<R, E, F, const G: usize, const P: usize, const N: usize>(
    service: &InferenceService<E, G, P, N>,
    config: &SelfPlayConfig,
    init_game: F,
    next_episode: Option<&NextEpisode<'_, R, N>>,
    pool: Option<&mut SelfPlayPool<R, G, P, N>>,
) -> SelfPlayResult<G, P, N>
where
    R: AlphaZeroGame<G, P, N>,
    E: BatchEvaluator<G, P, N> + 'static,
    F: Fn(usize, &mut SmallRng) -> Game<R, N> + Sync,
{
    assert!(
        config.simulations_per_move > 0,
        "simulations_per_move must be > 0"
    );
    let continuous = pool.is_some();
    let mut one_shot = SelfPlayPool::default();
    let pool = pool.unwrap_or(&mut one_shot);
    let mut finished = std::mem::take(&mut pool.finished);
    let needed = config.total_games.saturating_sub(finished.len());
    let mut searched_moves = 0;

    if needed > 0 {
        let mut in_flight = config.resolved_games_in_flight(service);
        if !continuous {
            in_flight = in_flight.min(needed);
        }
        let threads = if config.num_workers > 0 {
            config.num_workers
        } else {
            std::thread::available_parallelism().map_or(1, |n| n.get())
        };
        let num_workers = threads.min(in_flight).max(1);
        let slots_per_worker = in_flight.div_ceil(num_workers);

        // Claims `0..num_resumed` continue the paused games; later claims start new ones.
        let resumed = std::mem::take(&mut pool.unfinished);
        let num_resumed = resumed.len();
        let resumed = Mutex::new(resumed);
        let first_new_game = pool.games_started;
        let start_game = |w: &mut SelfPlayWorkerState<R, G, P, N>, game_idx: usize| {
            if game_idx < num_resumed {
                return resumed.lock().unwrap().pop().expect("one paused game per claim below num_resumed");
            }
            w.new_games += 1;
            let idx = first_new_game + game_idx - num_resumed;
            let mut game = init_game(idx, &mut w.rng);
            while !game.status().is_ongoing() {
                game = init_game(idx, &mut w.rng);
            }
            UnfinishedGame::new(game)
        };
        let stop = AtomicBool::new(false);
        let finished_now = AtomicUsize::new(0);

        let worker_states = run_parallel_games(
            if continuous { usize::MAX } else { needed },
            continuous.then_some(&stop),
            num_workers,
            slots_per_worker,
            |worker_id| SelfPlayWorkerState {
                worker_id,
                rng: SmallRng::seed_from_u64(
                    config
                        .seed
                        .wrapping_add((worker_id as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                ),
                finished: Vec::new(),
                paused: Vec::new(),
                new_games: 0,
                searched_moves: 0,
            },
            |w, slot_idx, game_idx| {
                let start = start_game(w, game_idx);
                let slot_seed = config.seed.wrapping_add(
                    ((w.worker_id * 4096 + slot_idx) as u64).wrapping_mul(0xBF58_476D_1CE4_E5B9),
                );
                SelfPlaySlot::new(start, service, config, next_episode, continuous.then_some(&stop), slot_seed)
            },
            |w, slot, game_idx| slot.begin(start_game(w, game_idx)),
            |w, game_idx, output| {
                w.searched_moves += output.searched_moves;
                match output.exit {
                    SlotExit::Finished(game) => {
                        w.finished.push((game_idx, game));
                        if finished_now.fetch_add(1, Ordering::Relaxed) + 1 >= needed {
                            stop.store(true, Ordering::Relaxed);
                        }
                    }
                    SlotExit::Paused(game) => w.paused.push(game),
                }
            },
        );

        pool.unfinished = resumed.into_inner().unwrap();
        let mut played = Vec::new();
        for w in worker_states {
            played.extend(w.finished);
            pool.unfinished.extend(w.paused);
            pool.games_started += w.new_games;
            searched_moves += w.searched_moves;
        }
        // In game order, so that a game's index tells what it played (e.g. a benchmark's depth).
        played.sort_unstable_by_key(|&(game_idx, _)| game_idx);
        finished.extend(played.into_iter().map(|(_, game)| game));
    }

    pool.finished = finished.split_off(config.total_games.min(finished.len()));
    let mut result = SelfPlayResult::empty();
    result.searched_moves = searched_moves;
    for game in finished {
        result.record_game(game);
    }
    result
}

#[inline]
fn unique_winner_index<const N: usize>(payoffs: &[f32; N]) -> Option<usize> {
    if N == 1 {
        return (payoffs[0] > 0.0).then_some(0);
    }
    let mut best_val = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    let mut count = 0usize;
    for (idx, &v) in payoffs.iter().enumerate() {
        if v > best_val + 1e-6 {
            best_val = v;
            best_idx = idx;
            count = 1;
        } else if (v - best_val).abs() <= 1e-6 {
            count += 1;
        }
    }
    (count == 1).then_some(best_idx)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::rubiks_cube::{RubiksGame, RubiksState};

    #[test]
    fn value_q_schedule_weights() {
        let w = |schedule: ValueQSchedule, i| schedule.weight(0.8, i, 5);
        assert_eq!((0..5).map(|i| w(ValueQSchedule::Constant, i)).collect::<Vec<_>>(), [0.8; 5]);
        assert_eq!((0..5).map(|i| w(ValueQSchedule::LinearToEnd, i)).collect::<Vec<_>>(), [0.8, 0.6, 0.4, 0.2, 0.0]);
        // A one-position game: that position is the last one.
        assert_eq!(ValueQSchedule::LinearToEnd.weight(0.8, 0, 1), 0.0);
        // JSON form, and hyperparameters saved before the schedule existed load as constant.
        assert_eq!(serde_json::to_string(&ValueQSchedule::LinearToEnd).unwrap(), r#""linear_to_end""#);
        let hp: AlphaZeroHyperparams = serde_json::from_str(r#"{"value_q_weight":0.5}"#).unwrap();
        assert_eq!((hp.value_q_weight, hp.value_q_schedule), (0.5, ValueQSchedule::Constant));
    }
    use crate::games::tic_tac_toe::{EMPTY_STATE, TttGame, TttHeuristic};
    use crate::inference::FnBatchEvaluator;
    use crate::mcts::LeafStep;

    #[test]
    fn move_1_dirichlet_noise_perturbs_root_priors_without_being_overwritten() {
        // Uniform model returning identical 0.0 logits for all 9 Tic-Tac-Toe moves.
        let uniform_eval = FnBatchEvaluator(
            |_states: &[[f32; 27]], policies: &mut [[f32; 9]], values: &mut [[f32; 2]]| {
                for p in policies.iter_mut() {
                    *p = [0.0; 9];
                }
                for v in values.iter_mut() {
                    *v = [0.0, 0.0];
                }
            },
        );
        let service = InferenceService::new(uniform_eval, 16, 1);
        let game = TttGame::new(PlayerIndex::PLAYER1, EMPTY_STATE);

        // Run a single game with 32 simulations per move and epsilon = 0.25.
        let cfg = SelfPlayConfig::new(1, 32, 42)
            .with_workers(1)
            .with_dirichlet(0.3, 0.25);
        let res = run_self_play(&game, &service, &cfg);
        assert_eq!(res.total_games, 1);
        assert!(!res.positions.is_empty());

        // Also directly test that after 1 simulation + Dirichlet noise via `poll_simulations`,
        // priors are non-uniform and sum to 1.0 (catching the C++ Move-1 overwrite bug).
        let mut search = MctsSearch::new(game, crate::games::tic_tac_toe::NO_MOVE, Puct::default(), 512, 99);
        let mut nn_eval = NnEvaluator::new(&service, 99).with_dirichlet(0.3, 0.25);
        search.run_simulations(1, &mut nn_eval);

        // Run simulation 2: must NOT overwrite the root's Dirichlet-perturbed priors!
        let priors_after_sim1: Vec<f32> = search
            .tree()
            .active()
            .children(NodeId::ROOT)
            .iter()
            .map(|c| c.payload.prior)
            .collect();
        let sum: f32 = priors_after_sim1.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
        assert!(
            priors_after_sim1
                .iter()
                .any(|&p| (p - 1.0 / 9.0).abs() > 1e-3),
            "expected Dirichlet noise to perturb uniform priors, got {priors_after_sim1:?}"
        );

        if let LeafStep::NeedsEvaluation { leaf_id, .. } = search.select_to_leaf() {
            assert_ne!(leaf_id, NodeId::ROOT);
            let children = search.tree_mut().active_mut().children_mut(leaf_id);
            assign_masked_softmax_priors(children, |_mv| 0.0);
            search.backpropagate([0.0, 0.0]);
        }
        let priors_after_sim2: Vec<f32> = search
            .tree()
            .active()
            .children(NodeId::ROOT)
            .iter()
            .map(|c| c.payload.prior)
            .collect();
        assert_eq!(priors_after_sim1, priors_after_sim2);

        // Also verify single-game Root-Parallel `AlphaZeroPlayer` batches across its `K` trees
        // without needing single-state evaluation.
        service.reset_stats();
        let mut az_player = AlphaZeroPlayer::new(
            game,
            &service,
            AlphaZeroConfig::new(16, 10, 123),
        );
        let mv = az_player.choose_move();
        assert!((0..9).contains(&mv));
        assert!(
            service.batch_size_stats().mean() >= 8.0,
            "expected single-game AlphaZeroPlayer to batch across 16 root trees, got {}",
            service.batch_size_stats()
        );
    }

    #[test]
    fn game_parallel_self_play_multiplexes_64_games_with_high_batch_utilization() {
        // Heuristic-backed mock NN for Tic-Tac-Toe.
        let evaluator = FnBatchEvaluator(
            |states: &[[f32; 27]], policies: &mut [[f32; 9]], values: &mut [[f32; 2]]| {
                for ((s, p), v) in states.iter().zip(policies.iter_mut()).zip(values.iter_mut()) {
                    // Slight center & corner logit preference.
                    *p = [0.2, 0.0, 0.2, 0.0, 0.5, 0.0, 0.2, 0.0, 0.2];
                    let my_pieces: f32 = s[0..9].iter().sum();
                    let opp_pieces: f32 = s[9..18].iter().sum();
                    let adv = ((my_pieces - opp_pieces) * 0.1).clamp(-0.9, 0.9);
                    *v = [adv, -adv];
                }
            },
        );

        let service = InferenceService::new(evaluator, 64, 1);
        let game = TttGame::new(PlayerIndex::PLAYER1, EMPTY_STATE);
        let cfg = SelfPlayConfig::new(64, 24, 2026)
            .with_workers(2)
            .with_opening_moves(2);

        let result = run_self_play(&game, &service, &cfg);
        assert_eq!(result.total_games, 64);
        assert_eq!(result.wins[0] + result.wins[1] + result.draws, 64);
        assert!(result.positions.len() >= 64 * 5);

        // Verify every generated training position has a normalized policy distribution and valid value.
        for pos in &result.positions {
            let pol_sum: f32 = pos.policy.iter().sum();
            assert!(
                (pol_sum - 1.0).abs() < 1e-4,
                "policy target must sum to 1.0, got {pol_sum}"
            );
            assert!(
                (pos.value[0] + pos.value[1]).abs() < 1e-5,
                "2-player zero-sum terminal values must sum to 0, got {:?}",
                pos.value
            );
        }

        // Verify Game Parallelism achieved large batch sizes without virtual loss!
        let batch_stats = service.batch_size_stats();
        assert!(
            batch_stats.mean() >= 16.0,
            "expected wave batching across 64 concurrent games to produce large batches, got {batch_stats}"
        );
        let _ = TttHeuristic;
    }

    #[test]
    fn continuous_self_play_returns_exact_counts_and_loses_no_game() {
        let uniform = FnBatchEvaluator(|_: &[[f32; 27]], policies: &mut [[f32; 9]], values: &mut [[f32; 2]]| {
            policies.fill([0.0; 9]);
            values.fill([0.0; 2]);
        });
        let service = InferenceService::new(uniform, 16, 1);
        let game = TttGame::new(PlayerIndex::PLAYER1, EMPTY_STATE);
        let mut pool = SelfPlayPool::default();
        let (mut returned_games, mut returned_moves, mut searched_moves) = (0, 0, 0);
        // More games in flight than per call, fewer than paused (resumed over several rounds), auto.
        for (round, in_flight) in [40, 40, 8, 0].into_iter().enumerate() {
            let cfg = SelfPlayConfig::new(12, 16, 7 + round as u64).with_workers(2).with_games_in_flight(in_flight);
            let res = pool.play(&game, &service, &cfg);
            assert_eq!((res.total_games, res.episodes.len()), (12, 12));
            let moves: usize = res.episodes.iter().flatten().map(|e| e.moves).sum();
            assert_eq!(res.positions.len(), moves, "positions line up with the games' moves");
            if in_flight > 12 {
                assert!(pool.games_in_progress() > 0, "the games beyond the count wait for the next call");
            }
            returned_games += res.total_games;
            returned_moves += moves;
            searched_moves += res.searched_moves;
        }
        let pending_moves: usize = pool.unfinished.iter().map(|g| g.record.pending_turns.len()).sum::<usize>()
            + pool.finished.iter().map(|g| g.positions.len()).sum::<usize>();
        assert_eq!(pool.games_started, returned_games + pool.games_in_progress(), "every started game is returned or in the pool");
        assert_eq!(searched_moves, returned_moves + pending_moves, "every searched move is counted once");
        pool.clear();
        assert_eq!(pool.games_in_progress(), 0);
    }

    #[test]
    fn single_player_rubiks_cube_curriculum_self_play_solves_short_scrambles() {
        // Untrained uniform-prior + sticker-count value estimator for 3x3x3 Rubik's Cube (N = 1).
        let cube_eval = FnBatchEvaluator(
            |states: &[[f32; 324]], policies: &mut [[f32; 12]], values: &mut [[f32; 1]]| {
                for ((s, p), v) in states.iter().zip(policies.iter_mut()).zip(values.iter_mut()) {
                    *p = [0.0; 12];
                    // Count how many stickers match their face color in the 324 one-hot encoding:
                    // For face `f in 0..6`, stickers `f*9 .. (f+1)*9` are solved when channel `f == 1.0`.
                    let mut solved_stickers = 0usize;
                    for face in 0..6 {
                        for idx in (face * 9)..((face + 1) * 9) {
                            if s[idx * 6 + face] > 0.5 {
                                solved_stickers += 1;
                            }
                        }
                    }
                    let score = ((solved_stickers as f32) / 54.0) * 2.0 - 1.0;
                    *v = [score];
                }
            },
        );

        let service = InferenceService::new(cube_eval, 32, 1);
        // 16 curriculum games at scramble depth 2 with step budget 2 and 200 simulations/move.
        let cfg = SelfPlayConfig::new(16, 200, 777)
            .with_workers(2)
            .with_opening_moves(0)
            .with_dirichlet(0.3, 0.0);

        let result = run_self_play_with_initializer(&service, &cfg, |_idx, rng| {
            RubiksGame::new(PlayerIndex::P0, RubiksState::scrambled(2, 2, rng))
        });

        assert_eq!(result.total_games, 16);
        assert_eq!(
            result.wins[0], 16,
            "expected all 16 depth-2 Rubik's Cube scrambles to be solved, wins={:?}",
            result.wins
        );
        for pos in &result.positions {
            assert_eq!(pos.value, [1.0]);
        }
    }

    #[test]
    fn self_play_reports_games_in_game_order() {
        let blind = FnBatchEvaluator(|_: &[[f32; 324]], policies: &mut [[f32; 12]], values: &mut [[f32; 1]]| {
            policies.fill([0.0; 12]);
            values.fill([0.0]);
        });
        let service = InferenceService::new(blind, 32, 1);
        // Game `i` fails a deep scramble after `i % 5 + 1` moves, so games end out of order.
        let cfg = SelfPlayConfig::new(40, 8, 3).with_workers(4).with_opening_moves(0);
        let result = run_self_play_with_initializer(&service, &cfg, |i, rng| {
            RubiksGame::new(PlayerIndex::P0, RubiksState::scrambled(20, (i % 5 + 1) as u8, rng))
        });

        let moves: Vec<usize> = result.episodes.iter().map(|game| game[0].moves).collect();
        assert_eq!(moves, (0..40).map(|i| i % 5 + 1).collect::<Vec<_>>());
        assert_eq!(result.positions.len(), moves.iter().sum::<usize>());
    }

    #[test]
    fn continuous_chained_self_play_resumes_games_within_their_round() {
        use crate::games::rubiks_cube::{INPUT_SIZE, NUM_STICKERS, POLICY_SIZE, RoundGame, RubiksCube};
        let blind = FnBatchEvaluator(|_: &[[f32; 324]], policies: &mut [[f32; 12]], values: &mut [[f32; 1]]| {
            policies.fill([0.0; 12]);
            values.fill([0.0]);
        });
        let service = InferenceService::new(blind, 16, 1);
        let rounds = RoundGame { max_rounds: 5, moves_per_turn: 1, extra_moves: 2, max_moves: 8, ..RoundGame::default() };
        let mut pool = SelfPlayPool::default();
        for call in 0..3 {
            let cfg = SelfPlayConfig::new(8, 40, 11 + call).with_workers(2).with_games_in_flight(24).with_discount(0.9);
            let res = pool.play_chained(&service, &cfg, &|played, rng| rounds.next_round::<RubiksCube, NUM_STICKERS, INPUT_SIZE, POLICY_SIZE>(played, rng));
            assert_eq!(res.episodes.len(), 8);
            assert!(pool.games_in_progress() > 0, "the games beyond the count wait for the next call");
            for game in &res.episodes {
                assert!((1..=5).contains(&game.len()));
                assert!(game[..game.len() - 1].iter().all(|r| r.payoffs[0] > 0.0), "only the last round can fail: {game:?}");
            }
            let moves: usize = res.episodes.iter().flatten().map(|e| e.moves).sum();
            assert_eq!(res.positions.len(), moves, "a resumed round keeps the positions searched before the pause");
        }
    }

    #[test]
    fn chained_round_game_labels_each_round_with_discounted_moves_to_go() {
        use crate::games::rubiks_cube::{INPUT_SIZE, NUM_STICKERS, POLICY_SIZE, RoundGame, RubiksCube};
        // Uniform priors, no value knowledge: the search alone solves the shallow rounds.
        let blind = FnBatchEvaluator(|_: &[[f32; 324]], policies: &mut [[f32; 12]], values: &mut [[f32; 1]]| {
            policies.fill([0.0; 12]);
            values.fill([0.0]);
        });
        let service = InferenceService::new(blind, 32, 1);
        let rounds = RoundGame { max_rounds: 4, moves_per_turn: 0, extra_moves: 3, max_moves: 3, ..RoundGame::default() };
        let cfg = SelfPlayConfig::new(1, 300, 5).with_workers(1).with_opening_moves(0).with_dirichlet(0.3, 0.0).with_discount(0.9);
        let result = run_chained_self_play(&service, &cfg, &|played, rng| rounds.next_round::<RubiksCube, NUM_STICKERS, INPUT_SIZE, POLICY_SIZE>(played, rng));

        let game = &result.episodes[0];
        assert!(game.len() >= 2, "rounds 1 and 2 are solved by search alone: {game:?}");
        assert!(game[..game.len() - 1].iter().all(|r| r.payoffs[0] > 0.0), "only the last round can fail");
        assert_eq!(result.positions.len(), game.iter().map(|r| r.moves).sum::<usize>());
        // Positions in order: `γ^k` for a solve `k` moves later, `0` in a failed round.
        let mut positions = result.positions.iter();
        for round in game {
            for k in (1..=round.moves).rev() {
                let expected = if round.payoffs[0] > 0.0 { 0.9f32.powi(k as i32) } else { 0.0 };
                assert!((positions.next().unwrap().value[0] - expected).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn solving_in_one_search_plays_the_solution_or_gives_the_round_up() {
        use crate::games::rubiks_cube::{INPUT_SIZE, NUM_STICKERS, POLICY_SIZE, RoundGame, RubiksCube};
        let blind = FnBatchEvaluator(|_: &[[f32; 324]], policies: &mut [[f32; 12]], values: &mut [[f32; 1]]| {
            policies.fill([0.0; 12]);
            values.fill([0.0]);
        });
        let service = InferenceService::new(blind, 32, 1);
        let rounds = RoundGame { max_rounds: 6, moves_per_turn: 0, extra_moves: 3, max_moves: 3, ..RoundGame::default() };
        let cfg = SelfPlayConfig::new(1, 2000, 5)
            .with_workers(1)
            .with_opening_moves(0)
            .with_dirichlet(0.3, 0.0)
            .with_discount(0.9)
            .with_stop_at_solution(true)
            .with_give_up_unsolved(true);
        let result = run_chained_self_play(&service, &cfg, &|played, rng| rounds.next_round::<RubiksCube, NUM_STICKERS, INPUT_SIZE, POLICY_SIZE>(played, rng));

        let game = &result.episodes[0];
        let (last, solved) = game.split_last().unwrap();
        assert!(!solved.is_empty() && solved.iter().all(|r| r.payoffs[0] > 0.0), "rounds 1 and 2 are found by search alone: {game:?}");
        // A solved round plays its solution, one position per move; a failed one ends after its
        // first search, with that one position.
        assert!(last.payoffs[0] > 0.0 || last.moves == 1, "{last:?}");
        assert_eq!(result.positions.len(), game.iter().map(|r| r.moves).sum::<usize>());
    }
}
