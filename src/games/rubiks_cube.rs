//! Single-player (`N = 1`) 3x3x3 Rubik's Cube in the Quarter-Turn Metric (`12` moves).
//!
//! Designed for curriculum-trained AlphaZero / *DeepCubeA*-style neural solvers:
//! - **56-Byte Single-Cache-Line State**: [`RubiksState`] stores all `54` facelets (`[Color; 54]`),
//!   `remaining_steps: u8`, and `last_move: u8` in **56 bytes** (`Copy`, zero heap allocation).
//! - **Compile-Time 3D Geometry (`const fn`)**: All 12 face-turn permutations (`MOVE_PERMS`) are
//!   synthesized at compile time from 3D right-hand-rule cross-product rotations on `(pos, normal)`
//!   coordinates—making manual sticker-index transcription bugs impossible and allowing LLVM to
//!   vectorize each cube turn into a handful of SIMD byte-shuffle instructions.
//! - **Curriculum Scrambler**: [`RubiksState::scrambled`] generates scrambles at controlled depths
//!   `k = 1, 2, ...` from the solved cube while avoiding redundant same-axis cancellations.
//! - **324-Float One-Hot Neural Encoding**: [`encode_one_hot`] serializes the 54 stickers x 6
//!   colors into `[f32; 324]` (matching *DeepCubeA* and sharing the exact `324` input width of
//!   [`crate::games::ultimate_ttt::INPUT_SIZE`]).
//! - **Round Game**: [`RoundGame`] chains scrambles of rising depth into one game, a curriculum
//!   that follows the network's skill (trained by `examples/train_rubiks.rs`).
//!
//! Solving the cube pays `1`; running out of moves pays `0` (not `-1`), so that with a discounted
//! search ([`RubiksSettings::distance`]) the value of a cube is `γ^(moves to solved)` and an
//! unsolved cube is simply worth nothing.

use std::fmt;

use rand::prelude::{Rng, RngExt};
use serde::{Deserialize, Serialize};

use crate::alphazero::{
    AlphaZeroGame, Episode, SelfPlayConfig, SelfPlayPool, SelfPlayResult, run_self_play_with_initializer,
};
use crate::hyperparams::AlphaZeroHyperparams;
use crate::inference::{BatchEvaluator, InferenceService};
use crate::mcts::{Distance, Fpu};
use crate::game::{Game, GameRules, GameStatus, PlayerIndex};
use crate::games::ncube::StickerCube;
use crate::minimax::HeuristicEvaluator;
use crate::nn::AlphaZeroNetConfig;

/// Quarter-turn move index `0..12`:
/// `0: U, 1: U', 2: D, 3: D', 4: L, 5: L', 6: R, 7: R', 8: F, 9: F', 10: B, 11: B'`.
pub type RubiksMove = super::ncube::CubeMove;

/// Number of legal quarter-turn actions (`6` faces x `{CW, CCW}` = `12`).
pub const NUM_MOVES: RubiksMove = 12;
pub const POLICY_SIZE: usize = 12;
pub const NUM_STICKERS: usize = 54;
pub const NUM_FACES: usize = 6;
/// One-hot neural network input size (`54` stickers x `6` colors = `324`).
pub const INPUT_SIZE: usize = NUM_STICKERS * NUM_FACES;

/// Sentinel indicating no prior move (all 12 quarter-turns are allowed at the root of a scramble).
pub const NO_MOVE: RubiksMove = 12;

/// Standard Singmaster notation names for moves `0..12`.
pub const MOVE_NAMES: [&str; 12] = [
    "U", "U'", "D", "D'", "L", "L'", "R", "R'", "F", "F'", "B", "B'",
];

/// Returns the exact inverse quarter-turn (`U <-> U'`, `R <-> R'`, etc.).
#[inline]
pub const fn inverse_move(mv: RubiksMove) -> RubiksMove {
    debug_assert!(mv < NUM_MOVES);
    mv ^ 1
}

/// Face / sticker color (`0..6`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Color {
    Up = 0,    // White
    Down = 1,  // Yellow
    Left = 2,  // Orange
    Right = 3, // Red
    Front = 4, // Green
    Back = 5,  // Blue
}

impl Color {
    #[inline]
    pub const fn from_u8(val: u8) -> Self {
        match val {
            0 => Self::Up,
            1 => Self::Down,
            2 => Self::Left,
            3 => Self::Right,
            4 => Self::Front,
            5 => Self::Back,
            _ => panic!("invalid Rubik's Color index"),
        }
    }

    #[inline]
    pub const fn as_char(self) -> char {
        match self {
            Self::Up => 'W',
            Self::Down => 'Y',
            Self::Left => 'O',
            Self::Right => 'R',
            Self::Front => 'G',
            Self::Back => 'B',
        }
    }
}

/// Solved 54-sticker array (`stickers[face * 9 .. (face + 1) * 9] == face`).
pub const SOLVED_STICKERS: [u8; NUM_STICKERS] = {
    let mut arr = [0u8; NUM_STICKERS];
    let mut i = 0;
    while i < NUM_STICKERS {
        arr[i] = (i / 9) as u8;
        i += 1;
    }
    arr
};

// ---------------------------------------------------------------------------
// Compile-time 3D geometry synthesis of all 12 quarter-turn permutations
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct Sticker3D {
    pos: [i8; 3],
    normal: [i8; 3],
}

const FACE_NORMALS: [[i8; 3]; 6] = [
    [0, 1, 0],  // 0: U (+y)
    [0, -1, 0], // 1: D (-y)
    [-1, 0, 0], // 2: L (-x)
    [1, 0, 0],  // 3: R (+x)
    [0, 0, 1],  // 4: F (+z)
    [0, 0, -1], // 5: B (-z)
];

const fn sticker_3d(idx: usize) -> Sticker3D {
    let face = idx / 9;
    let cell = idx % 9;
    let row = (cell / 3) as i8;
    let col = (cell % 3) as i8;

    let pos = match face {
        // U (+y): viewed from above, Back (-z) at top, Front (+z) at bottom, Left (-x) to Right (+x)
        0 => [-1 + col, 1, -1 + row],
        // D (-y): viewed from below, Front (+z) at top, Back (-z) at bottom, Left (-x) to Right (+x)
        1 => [-1 + col, -1, 1 - row],
        // L (-x): viewed from left, Up (+y) at top, Back (-z) at left, Front (+z) at right
        2 => [-1, 1 - row, -1 + col],
        // R (+x): viewed from right, Up (+y) at top, Front (+z) at left, Back (-z) at right
        3 => [1, 1 - row, 1 - col],
        // F (+z): viewed from front, Up (+y) at top, Left (-x) at left, Right (+x) at right
        4 => [-1 + col, 1 - row, 1],
        // B (-z): viewed from behind, Up (+y) at top, Right (+x) at left, Left (-x) at right
        5 => [1 - col, 1 - row, -1],
        _ => panic!("invalid face"),
    };

    Sticker3D {
        pos,
        normal: FACE_NORMALS[face],
    }
}

/// Where sticker `idx` sits: the position of its cubie (`x` right, `y` up, `z` front; each in
/// `-1..=1`) and the outward normal of its face. For drawing the cube.
pub const fn sticker_geometry(idx: usize) -> ([i8; 3], [i8; 3]) {
    let s = sticker_3d(idx);
    (s.pos, s.normal)
}

/// The face turned by `mv`, as its outward normal: the move turns the layer of cubies on that
/// side by 90°, clockwise as seen from outside for even moves (`U`, `D`, ...) and
/// counter-clockwise for the primed ones.
pub const fn move_axis(mv: RubiksMove) -> [i8; 3] {
    FACE_NORMALS[(mv / 2) as usize]
}

#[inline]
const fn dot3(a: [i8; 3], b: [i8; 3]) -> i8 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

/// Rodrigues' 90-degree clockwise rotation `(v . n) * n + (v x n)` when looking against outward
/// unit normal `n` in our right-handed `(+x = Right, +y = Up, +z = Front)` basis.
#[inline]
const fn rotate_cw_90(v: [i8; 3], n: [i8; 3]) -> [i8; 3] {
    let parallel = dot3(v, n);
    [
        parallel * n[0] + (v[1] * n[2] - v[2] * n[1]),
        parallel * n[1] + (v[2] * n[0] - v[0] * n[2]),
        parallel * n[2] + (v[0] * n[1] - v[1] * n[0]),
    ]
}

#[inline]
const fn eq3(a: [i8; 3], b: [i8; 3]) -> bool {
    a[0] == b[0] && a[1] == b[1] && a[2] == b[2]
}

/// Pull-gather permutation table: `next[i] = current[MOVE_PERMS[mv][i] as usize]`.
const MOVE_PERMS: [[u8; NUM_STICKERS]; 12] = {
    let mut coords = [Sticker3D {
        pos: [0, 0, 0],
        normal: [0, 0, 0],
    }; NUM_STICKERS];
    let mut idx = 0;
    while idx < NUM_STICKERS {
        coords[idx] = sticker_3d(idx);
        idx += 1;
    }

    let mut perms = [[0u8; NUM_STICKERS]; 12];
    let mut face = 0;
    while face < 6 {
        let axis = FACE_NORMALS[face];
        let mut cw = [0u8; NUM_STICKERS];
        let mut ccw = [0u8; NUM_STICKERS];

        let mut src = 0;
        while src < NUM_STICKERS {
            let s = coords[src];
            let dst = if dot3(s.pos, axis) == 1 {
                let new_pos = rotate_cw_90(s.pos, axis);
                let new_norm = rotate_cw_90(s.normal, axis);
                let mut found = NUM_STICKERS;
                let mut k = 0;
                while k < NUM_STICKERS {
                    if eq3(coords[k].pos, new_pos) && eq3(coords[k].normal, new_norm) {
                        found = k;
                        break;
                    }
                    k += 1;
                }
                assert!(found < NUM_STICKERS, "3D rotation did not map to a valid sticker");
                found
            } else {
                src
            };

            // Sticker at `src` moves to `dst` under CW, and `dst` moves to `src` under CCW.
            cw[dst] = src as u8;
            ccw[src] = dst as u8;
            src += 1;
        }

        perms[face * 2] = cw;
        perms[face * 2 + 1] = ccw;
        face += 1;
    }
    perms
};

/// Applies a single quarter-turn `mv` (`0..12`) to a 54-sticker array.
#[inline]
pub fn apply_move_stickers(stickers: &[u8; NUM_STICKERS], mv: RubiksMove) -> [u8; NUM_STICKERS] {
    assert!(mv < NUM_MOVES, "invalid Rubik's Cube move {mv}");
    let perm = &MOVE_PERMS[mv as usize];
    let mut next = [0u8; NUM_STICKERS];
    for i in 0..NUM_STICKERS {
        next[i] = stickers[perm[i] as usize];
    }
    next
}

/// Parses a space-separated Singmaster move sequence (including `2` half-turns such as
/// `"R U R' U'"` or `"U R2 F B'"`) into quarter-turn [`RubiksMove`] steps.
pub fn parse_singmaster(seq: &str) -> Result<Vec<RubiksMove>, String> {
    let mut out: Vec<RubiksMove> = Vec::new();
    for token in seq.split_whitespace() {
        let mut chars = token.chars();
        let base_face = match chars.next() {
            Some('U') => 0,
            Some('D') => 2,
            Some('L') => 4,
            Some('R') => 6,
            Some('F') => 8,
            Some('B') => 10,
            _ => return Err(format!("unknown Rubik's face in token '{token}'")),
        };
        match chars.as_str() {
            "" => out.push(base_face),
            "'" => out.push(base_face + 1),
            "2" => {
                out.push(base_face);
                out.push(base_face);
            }
            _ => return Err(format!("invalid Rubik's modifier in token '{token}'")),
        }
    }
    Ok(out)
}

/// Complete single-player (`N = 1`) 3x3x3 Rubik's Cube game state (`56` bytes, `Copy`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RubiksState {
    pub stickers: [u8; NUM_STICKERS],
    pub remaining_steps: u8,
    pub last_move: RubiksMove,
}

impl RubiksState {
    #[inline]
    pub const fn solved(remaining_steps: u8) -> Self {
        Self {
            stickers: SOLVED_STICKERS,
            remaining_steps,
            last_move: NO_MOVE,
        }
    }

    #[inline]
    pub fn is_solved(&self) -> bool {
        self.stickers == SOLVED_STICKERS
    }

    /// The cube after `moves` from solved, with `remaining_steps` moves left and every move
    /// allowed next (like a fresh scramble).
    pub fn after_moves(moves: &[RubiksMove], remaining_steps: u8) -> Self {
        let stickers = moves.iter().fold(SOLVED_STICKERS, |s, &mv| apply_move_stickers(&s, mv));
        Self { stickers, remaining_steps, last_move: NO_MOVE }
    }

    /// Generates a curriculum scramble `scramble_depth` quarter-turns away from solved,
    /// avoiding immediate inverse cancellations (`X X'`) and 3-turn same-face loops (`X X X`),
    /// then resets `last_move = NO_MOVE` so the solver sees only the scrambled cube and budget.
    pub fn scrambled(scramble_depth: u8, step_budget: u8, rng: &mut impl Rng) -> Self {
        let mut stickers = SOLVED_STICKERS;
        let mut prev_mv: Option<RubiksMove> = None;
        let mut prev_prev_mv: Option<RubiksMove> = None;

        for _ in 0..scramble_depth {
            let mv = loop {
                let candidate = rng.random_range(0..NUM_MOVES);
                // Never immediately undo the previous quarter-turn (`X` followed by `X'`).
                if prev_mv == Some(candidate ^ 1) {
                    continue;
                }
                // Never apply three identical quarter-turns (`X X X` == `X'`, shorter as 1 turn).
                if prev_mv == Some(candidate) && prev_prev_mv == Some(candidate) {
                    continue;
                }
                break candidate;
            };
            stickers = apply_move_stickers(&stickers, mv);
            prev_prev_mv = prev_mv;
            prev_mv = Some(mv);
        }

        Self {
            stickers,
            remaining_steps: step_budget,
            last_move: NO_MOVE,
        }
    }
}

impl fmt::Display for RubiksState {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let c = |face: usize, row: usize, col: usize| -> char {
            Color::from_u8(self.stickers[face * 9 + row * 3 + col]).as_char()
        };
        // Unfolded net:
        //       [U]
        // [L] [F] [R] [B]
        //       [D]
        for r in 0..3 {
            writeln!(f, "      {} {} {}", c(0, r, 0), c(0, r, 1), c(0, r, 2))?;
        }
        for r in 0..3 {
            writeln!(
                f,
                "{} {} {}  {} {} {}  {} {} {}  {} {} {}",
                c(2, r, 0),
                c(2, r, 1),
                c(2, r, 2),
                c(4, r, 0),
                c(4, r, 1),
                c(4, r, 2),
                c(3, r, 0),
                c(3, r, 1),
                c(3, r, 2),
                c(5, r, 0),
                c(5, r, 1),
                c(5, r, 2),
            )?;
        }
        for r in 0..3 {
            writeln!(f, "      {} {} {}", c(1, r, 0), c(1, r, 1), c(1, r, 2))?;
        }
        Ok(())
    }
}

/// Zero-sized game rules marker for the single-player (`N = 1`) 3x3x3 Rubik's Cube.
#[derive(Clone, Copy, Debug)]
pub struct RubiksCube;

pub type RubiksGame = Game<RubiksCube, 1>;

/// Zero-allocation iterator over legal quarter-turns (`0..12`, skipping `last_move ^ 1` when set).
pub struct RubiksMoveIter {
    cursor: RubiksMove,
    end: RubiksMove,
    forbidden: RubiksMove,
}

impl Iterator for RubiksMoveIter {
    type Item = RubiksMove;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.cursor < self.end {
            let mv = self.cursor;
            self.cursor += 1;
            if mv != self.forbidden {
                return Some(mv);
            }
        }
        None
    }
}

impl GameRules<1> for RubiksCube {
    type Move = RubiksMove;
    type State = RubiksState;
    type MoveIter<'a> = RubiksMoveIter;

    #[inline]
    fn valid_moves<'a>(state: &'a Self::State, _player: PlayerIndex<1>) -> Self::MoveIter<'a> {
        if state.is_solved() || state.remaining_steps == 0 {
            return RubiksMoveIter {
                cursor: 0,
                end: 0,
                forbidden: NO_MOVE,
            };
        }
        let forbidden = if state.last_move < NUM_MOVES {
            state.last_move ^ 1
        } else {
            NO_MOVE
        };
        RubiksMoveIter {
            cursor: 0,
            end: NUM_MOVES,
            forbidden,
        }
    }

    #[inline]
    fn write_valid_moves(
        state: &Self::State,
        _player: PlayerIndex<1>,
        out: &mut Vec<Self::Move>,
    ) {
        out.clear();
        if state.is_solved() || state.remaining_steps == 0 {
            return;
        }
        let forbidden = if state.last_move < NUM_MOVES {
            state.last_move ^ 1
        } else {
            NO_MOVE
        };
        for mv in 0..NUM_MOVES {
            if mv != forbidden {
                out.push(mv);
            }
        }
    }

    #[inline]
    fn apply(state: &Self::State, _player: PlayerIndex<1>, mv: Self::Move) -> Self::State {
        assert!(
            state.remaining_steps > 0,
            "cannot apply Rubik's move when remaining_steps == 0"
        );
        RubiksState {
            stickers: apply_move_stickers(&state.stickers, mv),
            remaining_steps: state.remaining_steps - 1,
            last_move: mv,
        }
    }

    #[inline]
    fn status(state: &Self::State, _current_player: PlayerIndex<1>) -> GameStatus<1> {
        if state.is_solved() {
            GameStatus::Terminal([1.0])
        } else if state.remaining_steps == 0 {
            GameStatus::Terminal([0.0])
        } else {
            GameStatus::Ongoing
        }
    }
}

/// Lightweight sticker-alignment heuristic in `[-1.0, +1.0]` for baseline `Max^1` / MCTS tests
/// prior to neural network training (counts the fraction of the 48 non-center stickers matching
/// their solved face color, mapped to `[-1.0, +1.0]`).
#[derive(Clone, Copy, Debug, Default)]
pub struct StickerMatchHeuristic;

impl HeuristicEvaluator<RubiksCube, 1> for StickerMatchHeuristic {
    #[inline]
    fn evaluate_heuristic(&self, game: &RubiksGame) -> [f32; 1] {
        let s = &game.state().stickers;
        let mut matched = 0u32;
        for (i, &color) in s.iter().enumerate() {
            // Skip the 6 fixed face centers (`i % 9 == 4`).
            if i % 9 != 4 && color == SOLVED_STICKERS[i] {
                matched += 1;
            }
        }
        // Map `0..=48` into `[-1.0, +1.0]` (`< 1.0` for all unsolved states so `TERMINAL_SCORE_BASE` dominates).
        [(matched as f32) / 24.0 - 1.0]
    }
}

/// Encodes the 54 stickers into a `[f32; 324]` one-hot vector (`54 x 6`) for AlphaZero / DeepCubeA.
#[inline]
pub fn encode_one_hot(state: &RubiksState, out: &mut [f32; INPUT_SIZE]) {
    out.fill(0.0);
    for (idx, &color) in state.stickers.iter().enumerate() {
        out[idx * NUM_FACES + (color as usize)] = 1.0;
    }
}

// ---------------------------------------------------------------------------------------------
// AlphaZero integration
// ---------------------------------------------------------------------------------------------

impl AlphaZeroGame<INPUT_SIZE, POLICY_SIZE, 1> for RubiksCube {
    const SENTINEL_MOVE: Self::Move = NO_MOVE;

    #[inline]
    fn move_to_policy_index(mv: Self::Move) -> usize {
        mv as usize
    }

    #[inline]
    fn encode_state(game: &Game<Self, 1>, out: &mut [f32; INPUT_SIZE]) {
        encode_one_hot(game.state(), out);
    }

    /// Residual MLP over the one-hot stickers, sized like DeepCubeA's network (~15M parameters)
    /// so that it can learn to solve any cube: 1024 wide, 6 residual blocks (~13M parameters).
    /// Convolutions do not fit: neighbouring stickers lie on different faces.
    fn net_config() -> AlphaZeroNetConfig {
        AlphaZeroNetConfig::ResMlp {
            hidden_dim: 1024,
            num_res_blocks: 6,
            head_hidden: 256,
        }
    }

    fn net_presets() -> Vec<(&'static str, AlphaZeroNetConfig)> {
        vec![("default", Self::net_config()), ("bricks", AlphaZeroNetConfig::bricks(3))]
    }

    /// Settings for the [`RoundGame`] (the cube-specific ones are in [`RubiksSettings`]):
    /// - search: 200 simulations per move, no temperature moves (a wrong move only costs moves)
    ///   and root noise for exploration;
    /// - `fpu` 0: an untried move is assumed to lead nowhere (worth what an unsolved cube is worth);
    /// - training: 500 steps of 512 positions; a game yields about 20 positions at first and about
    ///   90 once the network reaches round 11, so SGD sees each new position about 25 times in the
    ///   first iteration and about 6 times later; the buffer holds about 11 iterations of 44k
    ///   positions (see `docs/playbooks/rubiks-cube.md`).
    fn hyperparams() -> AlphaZeroHyperparams {
        AlphaZeroHyperparams {
            games_per_iteration: 512,
            simulations_per_move: 200,
            opening_moves: 0,
            dirichlet_alpha: 0.5,
            dirichlet_epsilon: 0.25,
            fpu: Fpu::Absolute(0.0),
            value_q_weight: 0.0,
            train_steps: 500,
            batch_size: 512,
            learning_rate: 1e-3,
            buffer_capacity: 500_000,
            // Cubes per scramble depth (see `RubiksSettings::evaluate`).
            eval_games: 32,
            eval_sims: 400,
            ..AlphaZeroHyperparams::GENERIC
        }
    }
}

impl StickerCube<NUM_STICKERS, INPUT_SIZE, POLICY_SIZE> for RubiksCube {
    const SIZE: usize = 3;

    fn solved() -> [u8; NUM_STICKERS] {
        SOLVED_STICKERS
    }

    fn turn(stickers: &[u8; NUM_STICKERS], mv: RubiksMove) -> [u8; NUM_STICKERS] {
        apply_move_stickers(stickers, mv)
    }

    fn move_name(mv: RubiksMove) -> String {
        MOVE_NAMES[mv as usize].to_string()
    }

    fn parse_moves(text: &str) -> Result<Vec<RubiksMove>, String> {
        parse_singmaster(text)
    }

    fn stickers(game: &RubiksGame) -> [u8; NUM_STICKERS] {
        game.state().stickers
    }

    fn game(stickers: [u8; NUM_STICKERS], budget: usize) -> RubiksGame {
        let remaining_steps = budget.min(u8::MAX as usize) as u8;
        RubiksGame::new(PlayerIndex::P0, RubiksState { stickers, remaining_steps, last_move: NO_MOVE })
    }

    /// Not for this cube: tidy-up games are played with every layer turning
    /// ([`SliceCube3`](super::ncube::SliceCube3)).
    fn tidy_game(_stickers: [u8; NUM_STICKERS], _budget: usize) -> RubiksGame {
        unimplemented!("the 12-turn 3×3×3 has no tidy-up game")
    }

    fn scramble(depth: usize, rng: &mut impl Rng) -> [u8; NUM_STICKERS] {
        RubiksState::scrambled(depth as u8, 0, rng).stickers
    }
}

// ---------------------------------------------------------------------------------------------
// Round game
// ---------------------------------------------------------------------------------------------

/// Cube-specific training settings, on top of the shared [`AlphaZeroHyperparams`]. In JSON the
/// round rules sit next to `discount` (`{"discount": 0.9, "max_rounds": 26, ...}`).
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RubiksSettings {
    /// Per-move discount `γ` of search values and value targets
    /// ([`crate::alphazero::SelfPlayConfig::discount`]): the network learns `γ^(moves to solved)`,
    /// so `0.9` values a cube solved in 5 moves at `0.59` and one solved in 20 moves at `0.12`.
    pub discount: f32,
    /// `0` (the default): values are `γ^(moves to solved)` by [`Self::discount`]. Otherwise they
    /// fall linearly over this many moves, `1 − (moves to solved) / horizon`, every move worth the
    /// same at any distance ([`Distance::Linear`]); the discount is then not used.
    pub horizon: f32,
    /// PUCT maps `Q` to `[0, 1]` by the values seen in the tree ([`crate::mcts::Puct::with_min_max`]),
    /// so that exploration meets value differences of the same size whatever the value scale.
    pub min_max: bool,
    /// Solve each round in one search: the search runs until its tree reaches the solved cube,
    /// which it then plays out, or until it has run its simulations (`sims` / `eval_sims` are
    /// then per round, not per move), which fails the round. The MCTS plans the whole solution
    /// before its first move, as a solver may, where a game engine must move after every search.
    /// Off: every move gets its own search, and the moves are played as they are chosen.
    pub solve: bool,
    /// Rules of the game played in self-play and evaluation.
    #[serde(flatten)]
    pub rounds: RoundGame,
}

impl Default for RubiksSettings {
    fn default() -> Self {
        Self { discount: 0.9, horizon: 0.0, min_max: false, solve: false, rounds: RoundGame::default() }
    }
}

impl RubiksSettings {
    /// How the values of search and network measure the moves to solved ([`Self::horizon`]); with
    /// tidy-up scoring ([`RoundGame::tidy`]) in the upper of two bands under the discount, above
    /// the tidiness of the cubes no way to solved is known from.
    pub fn distance(&self) -> Distance {
        if self.rounds.tidy {
            Distance::Bands(self.discount)
        } else if self.horizon > 0.0 {
            Distance::Linear { horizon: self.horizon }
        } else {
            Distance::Discount(self.discount)
        }
    }

    /// Clamps the settings to sane ranges.
    pub fn sanitized(self) -> Self {
        let r = self.rounds;
        let max_rounds = r.max_rounds.clamp(1, 100);
        Self {
            discount: self.discount.clamp(0.5, 1.0),
            horizon: self.horizon.max(0.0),
            min_max: self.min_max,
            solve: self.solve,
            rounds: RoundGame {
                first_round: r.first_round.min(max_rounds),
                max_rounds,
                moves_per_turn: r.moves_per_turn.min(10),
                extra_moves: r.extra_moves,
                max_moves: r.max_moves.max(1),
                free_scrambles: r.free_scrambles,
                tidy: r.tidy,
            },
        }
    }

    /// These settings with an automatic first round ([`RoundGame::first_round`] `0`) resolved from
    /// the last evaluation by [`RoundStats::auto_first_round`]: round 1 before the first one.
    pub fn resolved(self, last_eval: Option<&RoundStats>) -> Self {
        if self.rounds.first_round > 0 {
            return self;
        }
        let first_round = last_eval.map_or(1, RoundStats::auto_first_round).min(self.rounds.max_rounds as usize);
        Self { rounds: RoundGame { first_round: first_round as u8, ..self.rounds }, ..self }
    }

    /// The self-play games of one iteration: [`Self::rounds`] with `hp`'s search settings, root
    /// noise and [`Self::distance`]. Games paused in `pool` continue first (see [`SelfPlayPool`]).
    pub fn self_play<C, E, const S: usize, const I: usize, const P: usize>(
        &self,
        service: &InferenceService<E, I, P, 1>,
        hp: &AlphaZeroHyperparams,
        seed: u64,
        pool: &mut SelfPlayPool<C, I, P, 1>,
    ) -> SelfPlayResult<I, P, 1>
    where
        C: StickerCube<S, I, P>,
        E: BatchEvaluator<I, P, 1> + 'static,
    {
        let rounds = self.rounds;
        let config = self.puzzle_search(hp.self_play_config(seed).with_distance(self.distance()));
        pool.play_chained(service, &config, &|played, rng| rounds.next_round::<C, S, I, P>(played, rng))
    }

    /// The tidy-up games of one iteration ([`RoundGame::tidy_up`]), `hp.games_per_iteration` of
    /// them, searched as [`Self::self_play`] searches its rounds.
    pub fn tidy_up<C, E, const S: usize, const I: usize, const P: usize>(
        &self,
        service: &InferenceService<E, I, P, 1>,
        hp: &AlphaZeroHyperparams,
        seed: u64,
        pool: &mut SelfPlayPool<C, I, P, 1>,
    ) -> SelfPlayResult<I, P, 1>
    where
        C: StickerCube<S, I, P>,
        E: BatchEvaluator<I, P, 1> + 'static,
    {
        let rounds = self.rounds;
        let config = self.puzzle_search(hp.self_play_config(seed).with_distance(self.distance()));
        pool.play_chained(service, &config, &|played, rng| played.is_empty().then(|| rounds.tidy_up::<C, S, I, P>(rng)))
    }

    /// The evaluation: `hp.eval_games` cubes at every scramble depth from 1 to `max_rounds`, each
    /// to be solved within its round's move budget, at `hp.eval_simulations()` per move without
    /// noise. Unlike a round game, it measures every depth, also those beyond the first failure.
    pub fn evaluate<C, E, const S: usize, const I: usize, const P: usize>(
        &self,
        service: &InferenceService<E, I, P, 1>,
        hp: &AlphaZeroHyperparams,
        seed: u64,
    ) -> RoundStats
    where
        C: StickerCube<S, I, P>,
        E: BatchEvaluator<I, P, 1> + 'static,
    {
        let (rounds, depths) = (self.rounds, self.rounds.max_rounds as usize);
        let config = self.eval_config(hp, seed);
        let games = run_self_play_with_initializer(service, &config, |game, rng| rounds.round::<C, S, I, P>(game % depths + 1, rng));
        RoundStats::benchmark(&games.episodes, depths)
    }

    /// The search of [`Self::evaluate`]: `hp.eval_games` cubes per depth at `hp.eval_simulations()`
    /// per move, without noise.
    pub fn eval_config(&self, hp: &AlphaZeroHyperparams, seed: u64) -> SelfPlayConfig {
        self.puzzle_search(
            SelfPlayConfig::new(hp.eval_games * self.rounds.max_rounds as usize, hp.eval_simulations(), seed)
                .with_workers(hp.eval_thread_count())
                .with_opening_moves(0)
                .with_puct(hp.c_base, hp.c_init)
                .with_fpu(hp.fpu)
                .with_dirichlet(0.3, 0.0)
                .with_distance(self.distance()),
        )
    }

    /// `config` searching as [`Self::solve`] and [`Self::min_max`] say. With tidy-up scoring an
    /// untried move counts as the least value of the two bands, `-1`, as it counts `0` without.
    fn puzzle_search(&self, config: SelfPlayConfig) -> SelfPlayConfig {
        let config = if self.rounds.tidy { config.with_fpu(Fpu::Absolute(-1.0)) } else { config };
        config.with_stop_at_solution(self.solve).with_give_up_unsolved(self.solve).with_q_min_max(self.min_max)
    }

    /// [`Self::evaluate`] on given cubes, cube `i` at depth `i % max_rounds + 1` (as
    /// [`RoundStats::benchmark`] counts them), with `config`'s search (`total_games` is ignored).
    pub fn evaluate_cubes<C, E, const S: usize, const I: usize, const P: usize>(
        &self,
        service: &InferenceService<E, I, P, 1>,
        config: &SelfPlayConfig,
        cubes: &[Game<C, 1>],
    ) -> RoundStats
    where
        C: StickerCube<S, I, P>,
        E: BatchEvaluator<I, P, 1> + 'static,
    {
        let config = SelfPlayConfig { total_games: cubes.len(), ..*config };
        let games = run_self_play_with_initializer(service, &config, |game, _| cubes[game].clone());
        RoundStats::benchmark(&games.episodes, self.rounds.max_rounds as usize)
    }
}

/// How a set of round games went ([`Self::new`]), or the evaluation benchmark
/// ([`Self::benchmark`]).
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct RoundStats {
    /// Games played (benchmark: cubes per depth).
    pub games: usize,
    /// Mean game score and its standard error (benchmark: the expected score of a round game).
    pub score: f64,
    pub score_stderr: f64,
    /// Highest round solved in any game.
    pub best_round: usize,
    /// Per round, from round 1 to the highest one played: games that played it, solved it, and
    /// the total moves of those solves. Rounds below [`RoundGame::first_round`] count as not
    /// reached.
    pub reached: Vec<usize>,
    pub solved: Vec<usize>,
    pub solve_moves: Vec<usize>,
}

impl RoundStats {
    /// Statistics of round games played by `rules`, whose rounds ended as `games`
    /// ([`SelfPlayResult::episodes`]).
    pub fn new(rules: &RoundGame, games: &[Vec<Episode<1>>]) -> Self {
        let skipped = rules.first() - 1;
        let rounds = skipped + games.iter().map(Vec::len).max().unwrap_or(0);
        let mut stats = Self {
            games: games.len(),
            reached: vec![0; rounds],
            solved: vec![0; rounds],
            solve_moves: vec![0; rounds],
            ..Self::default()
        };
        let scores: Vec<f64> = games.iter().map(|g| rules.score(g)).collect();
        let n = scores.len() as f64;
        stats.score = scores.iter().sum::<f64>() / n.max(1.0);
        stats.score_stderr =
            (scores.iter().map(|s| (s - stats.score).powi(2)).sum::<f64>() / (n - 1.0).max(1.0) / n.max(1.0)).sqrt();
        for game in games {
            for (i, round) in game.iter().enumerate().map(|(i, round)| (skipped + i, round)) {
                stats.reached[i] += 1;
                if solved(round) {
                    stats.solved[i] += 1;
                    stats.solve_moves[i] += round.moves;
                }
            }
        }
        stats.best_round = stats.solved.iter().rposition(|&s| s > 0).map_or(0, |i| i + 1);
        stats
    }

    /// Statistics of the evaluation benchmark ([`RubiksSettings::evaluate`]), whose game `i` was
    /// one cube scrambled with `i % depths + 1` quarter turns.
    ///
    /// The score is what a round game from round 1 scores on average without the move bonus:
    /// `Σₙ p₁⋯pₙ` for the solve rates `pₖ` at depth `k`, the expected number of rounds solved in a
    /// row. Its standard error comes from the delta method.
    pub fn benchmark(games: &[Vec<Episode<1>>], depths: usize) -> Self {
        let (mut reached, mut solved_, mut solve_moves) = (vec![0; depths], vec![0; depths], vec![0; depths]);
        for (i, cube) in games.iter().enumerate().filter_map(|(i, game)| game.first().map(|cube| (i % depths, cube))) {
            reached[i] += 1;
            if solved(cube) {
                solved_[i] += 1;
                solve_moves[i] += cube.moves;
            }
        }
        Self::from_counts(games.len() / depths.max(1), reached, solved_, solve_moves)
    }

    /// Benchmark statistics (score as in [`Self::benchmark`]) from per-depth counts, depth 1
    /// first: cubes tried, cubes solved and the total moves of those solves. For solvers other
    /// than the self-play search, e.g. `examples/bench_rubiks.rs`.
    pub fn from_counts(games: usize, reached: Vec<usize>, solved: Vec<usize>, solve_moves: Vec<usize>) -> Self {
        let depths = reached.len();
        let mut stats = Self { games, reached, solved, solve_moves, ..Self::default() };
        let p = stats.solve_rates();
        // ∂score/∂pⱼ = p₁⋯pⱼ₋₁ × (1 + pⱼ₊₁ + pⱼ₊₁pⱼ₊₂ + …), from the tail backwards.
        let mut tail = vec![1.0; depths];
        for j in (0..depths.saturating_sub(1)).rev() {
            tail[j] = 1.0 + p[j + 1] * tail[j + 1];
        }
        let (mut head, mut variance) = (1.0, 0.0);
        for j in 0..depths {
            let n = stats.reached[j].max(1) as f64;
            variance += (head * tail[j]).powi(2) * p[j] * (1.0 - p[j]) / n;
            head *= p[j];
            stats.score += head;
        }
        stats.score_stderr = variance.sqrt();
        stats.best_round = stats.solved.iter().rposition(|&s| s > 0).map_or(0, |i| i + 1);
        stats
    }

    /// Solve rate per round (`0` for rounds no game reached).
    pub fn solve_rates(&self) -> Vec<f64> {
        self.reached.iter().zip(&self.solved).map(|(&r, &s)| if r == 0 { 0.0 } else { s as f64 / r as f64 }).collect()
    }

    /// The first round for self-play that these results suggest: three rounds below the first
    /// round solved in fewer than 95% of the games. Mastered rounds are skipped (their cubes still
    /// come up on the way to solving deeper ones), while the imperfect rounds below the frontier
    /// stay in.
    pub fn auto_first_round(&self) -> usize {
        self.frontier().saturating_sub(3).max(1)
    }

    /// The first round solved in fewer than 95% of the games (one past the last round if none).
    pub fn frontier(&self) -> usize {
        let rates = self.solve_rates();
        rates.iter().position(|&p| p < 0.95).unwrap_or(rates.len()) + 1
    }

    /// One line per round played: games that reached it, solve rate and average moves of the solves.
    pub fn table(&self) -> String {
        let mut out = String::from("      round | reached | solved | moves (avg)\n");
        for (i, (&reached, &solved)) in self.reached.iter().zip(&self.solved).enumerate() {
            if reached == 0 {
                continue;
            }
            let moves = if solved > 0 { format!("{:.1}", self.solve_moves[i] as f64 / solved as f64) } else { "-".into() };
            let rate = 100.0 * solved as f64 / reached.max(1) as f64;
            out += &format!("      {:>5} | {reached:>7} | {rate:>5.0}% | {moves:>6}\n", i + 1);
        }
        out
    }
}

/// A game of rounds of rising difficulty: round `n` is a cube scrambled with `n` quarter turns
/// ([`RubiksState::scrambled`]) to be solved within [`Self::move_budget`] moves. The game starts
/// at `first_round`; solving round `n` leads to round `n + 1`, up to `max_rounds`; failing ends
/// the game.
///
/// Solving round `n` in `r` moves scores `n + 1/r`, and a game scores what its last solved round
/// scored: a higher round always scores more, and fewer moves earn a bonus. Rounds below
/// `first_round` count as solved, so a game that fails its first round scores `first_round - 1`.
///
/// Each round is one episode of [`crate::alphazero::run_chained_self_play`]. The next scramble is
/// random, so rounds are searched and learned on their own; the game decides *which* cubes are
/// played, moving on to deeper scrambles as the network improves.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct RoundGame {
    /// First round played, `0` (the default) for automatic: from the last evaluation
    /// ([`RubiksSettings::resolved`]); a game played with `0` starts at round 1. Self-play can skip
    /// the rounds the network has mastered, since their cubes still come up on the way to solving
    /// deeper scrambles (a cube `k` moves from solved is a round-`k` cube).
    pub first_round: u8,
    /// Last round (26 quarter turns reach every cube).
    pub max_rounds: u8,
    /// Round `n` allows `moves_per_turn × n + extra_moves` moves, at most `max_moves`: room for
    /// detours that grows with the scramble, while a failed round (which ends every game) stays
    /// cheap and does not swamp the training data with unsolved positions.
    pub moves_per_turn: u8,
    pub extra_moves: u8,
    pub max_moves: u8,
    /// Scramble with [`StickerCube::free_moves`] only: a cube that also turns the layers which
    /// otherwise never turn then plays the same cubes as the one that leaves those turns out.
    pub free_scrambles: bool,
    /// Tidy-up scoring: the cubes are tidy-up games ([`StickerCube::tidy_game`]), so a cube left
    /// unsolved is worth the tidiest cube reached from it, minus 1, where a failed round is
    /// otherwise worth nothing; and a run also plays [`Self::tidy_up`] games.
    pub tidy: bool,
}

impl Default for RoundGame {
    fn default() -> Self {
        Self {
            first_round: 0,
            max_rounds: 26,
            moves_per_turn: 2,
            extra_moves: 10,
            max_moves: 100,
            free_scrambles: false,
            tidy: false,
        }
    }
}

/// Quarter turns of the scramble a tidy-up game starts from: far more than mix any cube.
pub const FULL_SCRAMBLE: usize = 100;

impl RoundGame {
    /// Moves allowed in round `round` (1-based).
    pub fn move_budget(&self, round: usize) -> u8 {
        (self.moves_per_turn as usize * round + self.extra_moves as usize).min(self.max_moves as usize) as u8
    }

    /// The first round played (`first_round`, round 1 for automatic).
    pub fn first(&self) -> usize {
        self.first_round.max(1) as usize
    }

    /// The cube of the round after `played` (the first round if `played` is empty), or `None` when
    /// the game is over: the last round failed or `max_rounds` were solved.
    pub fn next_round<C, const S: usize, const I: usize, const P: usize>(
        &self,
        played: &[Episode<1>],
        rng: &mut impl Rng,
    ) -> Option<Game<C, 1>>
    where
        C: StickerCube<S, I, P>,
    {
        let round = self.first() + played.len();
        if played.last().is_some_and(|r| !solved(r)) || round > self.max_rounds as usize {
            return None;
        }
        Some(self.round::<C, S, I, P>(round, rng))
    }

    /// A cube of round `round`: scrambled with `round` quarter turns, with the round's move budget.
    pub fn round<C, const S: usize, const I: usize, const P: usize>(&self, round: usize, rng: &mut impl Rng) -> Game<C, 1>
    where
        C: StickerCube<S, I, P>,
    {
        // Scrambles that cancel out (e.g. `U D U' D'`) are drawn again.
        loop {
            let stickers = self.scramble::<C, S, I, P>(round, rng);
            if stickers != C::solved() {
                return self.game(stickers, self.move_budget(round) as usize);
            }
        }
    }

    /// A tidy-up game: a cube scrambled with [`FULL_SCRAMBLE`] quarter turns, to be tidied up as
    /// far as the search can within half to all of the move budget of the last round (games
    /// started together then do not all end together, see [`SelfPlayPool`]). It has no round to
    /// reach: it shows the network the cubes far from solved, which the rounds come to last.
    pub fn tidy_up<C, const S: usize, const I: usize, const P: usize>(&self, rng: &mut impl Rng) -> Game<C, 1>
    where
        C: StickerCube<S, I, P>,
    {
        let stickers = self.scramble::<C, S, I, P>(FULL_SCRAMBLE, rng);
        let most = self.move_budget(self.max_rounds as usize) as usize;
        C::tidy_game(stickers, rng.random_range(most.div_ceil(2)..=most))
    }

    fn scramble<C, const S: usize, const I: usize, const P: usize>(&self, depth: usize, rng: &mut impl Rng) -> [u8; S]
    where
        C: StickerCube<S, I, P>,
    {
        if self.free_scrambles { C::scramble_with(&C::free_moves(), depth, rng) } else { C::scramble(depth, rng) }
    }

    fn game<C, const S: usize, const I: usize, const P: usize>(&self, stickers: [u8; S], budget: usize) -> Game<C, 1>
    where
        C: StickerCube<S, I, P>,
    {
        if self.tidy { C::tidy_game(stickers, budget) } else { C::game(stickers, budget) }
    }

    /// Score of a game whose rounds ended as `played`: `n + 1/r` of its last solved round `n`,
    /// or `first_round - 1` if it solved none.
    pub fn score(&self, played: &[Episode<1>]) -> f64 {
        let skipped = self.first() - 1;
        played
            .iter()
            .rposition(solved)
            .map_or(skipped as f64, |i| (skipped + i + 1) as f64 + 1.0 / played[i].moves as f64)
    }
}

fn solved(round: &Episode<1>) -> bool {
    round.payoffs[0] > 0.0
}

/// How the tidy-up games of an iteration went ([`RubiksSettings::tidy_up`]): how tidy the search
/// gets fully scrambled cubes, the progress of these games long before they solve one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct TidyStats {
    pub games: usize,
    pub solved: usize,
    /// Mean tidiness of the cubes the games started from.
    pub start: f64,
    /// Mean tidiness of the tidiest cube of each game (`1` for a solved game).
    pub best: f64,
}

impl TidyStats {
    /// The statistics of the tidy-up games `played`, and of each game left unsolved the tidiest
    /// cube it had to move from, with its tidiness: where the search rests, and so the cubes
    /// that need a way to solved from elsewhere (e.g. [`crate::games::rubiks_beam`]).
    pub fn new<C, const S: usize, const I: usize, const P: usize>(
        played: &SelfPlayResult<I, P, 1>,
    ) -> (Self, Vec<([u8; S], f32)>)
    where
        C: StickerCube<S, I, P>,
    {
        let mut stats = Self { games: played.episodes.len(), ..Self::default() };
        let (mut rests, mut start) = (Vec::new(), 0);
        for game in played.episodes.iter().flatten() {
            let positions = &played.positions[start..start + game.moves];
            let cubes = positions.iter().map(|position| C::decode_stickers(&position.state));
            let cubes: Vec<([u8; S], f32)> = cubes.map(|cube| (cube, C::tidiness(&cube))).collect();
            start += game.moves;
            stats.start += cubes.first().map_or(1.0, |&(_, tidiness)| f64::from(tidiness));
            if solved(game) {
                stats.solved += 1;
                stats.best += 1.0;
            } else {
                // The first of the tidiest; the cube the game ended on is in its payoff alone.
                let rest = *cubes.iter().rev().max_by(|a, b| a.1.total_cmp(&b.1)).expect("an unsolved game has moves");
                stats.best += f64::from(rest.1.max(game.payoffs[0] + 1.0));
                rests.push(rest);
            }
        }
        debug_assert_eq!(start, played.positions.len(), "positions do not match the games' moves");
        let games = stats.games.max(1) as f64;
        (Self { start: stats.start / games, best: stats.best / games, ..stats }, rests)
    }
}

/// Removes the value targets of the positions of failed rounds in `result` (round games of
/// [`RubiksSettings::self_play`]): they become NaN, which the trainers' value loss leaves out, so
/// these positions only train the policy. Returns how many positions it changed.
///
/// A failed round labels its cubes `0`, "can't be solved", although they only lay beyond what the
/// search could solve; solutions from a stronger search (e.g. [`crate::games::rubiks_beam`]) label
/// the same kind of cube with a clearly positive value, and the two labels would fight.
pub fn forget_failed_values<const I: usize, const P: usize>(result: &mut SelfPlayResult<I, P, 1>) -> usize {
    let (mut start, mut changed) = (0, 0);
    for round in result.episodes.iter().flatten() {
        let end = start + round.moves;
        if !solved(round) {
            for position in &mut result.positions[start..end] {
                position.value = [f32::NAN];
            }
            changed += round.moves;
        }
        start = end;
    }
    debug_assert_eq!(start, result.positions.len(), "positions do not match the rounds' moves");
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::prelude::{SeedableRng, SmallRng};

    use crate::matchup::play_match;
    use crate::mcts::{MctsConfig, MctsPlayer, PlayoutEvaluator, Uct};
    use crate::minimax::MinimaxPlayer;

    #[test]
    fn round_game_continues_after_solves_and_scores_the_last_solved_round() {
        let game = RoundGame { max_rounds: 3, ..RoundGame::default() };
        let mut rng = SmallRng::seed_from_u64(1);
        let solved = |moves| Episode { payoffs: [1.0], moves };
        let failed = Episode { payoffs: [0.0], moves: 10 };

        let first = game.next_round::<RubiksCube, NUM_STICKERS, INPUT_SIZE, POLICY_SIZE>(&[], &mut rng).unwrap();
        assert!(!first.state().is_solved());
        assert_eq!(first.state().remaining_steps, 12);
        assert_eq!([2, 20, 45, 50].map(|n| game.move_budget(n)), [14, 50, 100, 100]);
        assert!(game.next_round::<RubiksCube, NUM_STICKERS, INPUT_SIZE, POLICY_SIZE>(&[solved(1), solved(4)], &mut rng).is_some(), "round 3 follows");
        assert!(game.next_round::<RubiksCube, NUM_STICKERS, INPUT_SIZE, POLICY_SIZE>(&[solved(1), failed], &mut rng).is_none(), "a failed round ends the game");
        assert!(game.next_round::<RubiksCube, NUM_STICKERS, INPUT_SIZE, POLICY_SIZE>(&[solved(1), solved(2), solved(3)], &mut rng).is_none(), "max_rounds reached");

        assert_eq!(game.score(&[]), 0.0);
        assert_eq!(game.score(&[failed]), 0.0);
        assert_eq!(game.score(&[solved(1), solved(4), failed]), 2.25);
        assert_eq!(game.score(&[solved(1), solved(2), solved(3)]), 3.0 + 1.0 / 3.0);
    }

    #[test]
    fn round_game_can_start_at_a_later_round_and_counts_the_skipped_rounds() {
        let game = RoundGame { first_round: 5, max_rounds: 7, ..RoundGame::default() };
        let mut rng = SmallRng::seed_from_u64(2);
        let solved = |moves| Episode { payoffs: [1.0], moves };
        let failed = Episode { payoffs: [0.0], moves: 20 };

        let first = game.next_round::<RubiksCube, NUM_STICKERS, INPUT_SIZE, POLICY_SIZE>(&[], &mut rng).unwrap();
        assert_eq!(first.state().remaining_steps, game.move_budget(5), "the game starts with round 5");
        assert!(game.next_round::<RubiksCube, NUM_STICKERS, INPUT_SIZE, POLICY_SIZE>(&[solved(5), solved(6), solved(7)], &mut rng).is_none(), "max_rounds reached");
        assert_eq!(game.score(&[failed]), 4.0, "rounds 1-4 count as solved");
        assert!((game.score(&[solved(5), failed]) - 5.2).abs() < 1e-12);

        let stats = RoundStats::new(&game, &[vec![solved(5), failed], vec![failed]]);
        assert_eq!(stats.reached, [0, 0, 0, 0, 2, 1]);
        assert_eq!(stats.solved, [0, 0, 0, 0, 1, 0]);
        assert_eq!(stats.best_round, 5);
        assert!((stats.score - 4.6).abs() < 1e-12);
        assert_eq!(stats.table().lines().count(), 3, "a header and rounds 5 and 6:\n{}", stats.table());
    }

    #[test]
    fn benchmark_scores_the_expected_round_game_and_suggests_the_first_round() {
        let cube = |solved: bool| vec![Episode { payoffs: [if solved { 1.0 } else { 0.0 }], moves: 4 }];
        // Two cubes at each of depths 1 to 3, game `i` at depth `i % 3 + 1`: solve rates 1, ½, 0.
        let games = [true, true, false, true, false, false].map(cube);
        let stats = RoundStats::benchmark(&games, 3);
        assert_eq!((stats.games, stats.best_round), (2, 2));
        assert_eq!((&stats.reached[..], &stats.solved[..]), (&[2; 3][..], &[2, 1, 0][..]));
        // 1 + 1·½ + 1·½·0; only depth 2 is uncertain: ∂score/∂p₂ = p₁(1 + p₃) = 1, Var p₂ = ¼ / 2.
        assert!((stats.score - 1.5).abs() < 1e-9);
        assert!((stats.score_stderr - 0.125f64.sqrt()).abs() < 1e-9);
        assert_eq!(stats.auto_first_round(), 1);

        // Mastered up to round 9, 89% at round 10: self-play starts at round 7.
        let stats = RoundStats { reached: vec![100; 12], solved: [vec![100; 9], vec![89, 50, 10]].concat(), ..RoundStats::default() };
        assert_eq!(stats.auto_first_round(), 7);
        let auto = RubiksSettings::default();
        assert_eq!(auto.resolved(None).rounds.first_round, 1);
        assert_eq!(auto.resolved(Some(&stats)).rounds.first_round, 7);
        let fixed = RubiksSettings { rounds: RoundGame { first_round: 4, ..RoundGame::default() }, ..auto };
        assert_eq!(fixed.resolved(Some(&stats)), fixed);
    }

    #[test]
    fn tidy_up_games_are_worth_the_tidiest_cube_ahead() {
        use crate::games::ncube::SliceCube3;
        let rounds = RoundGame { max_rounds: 3, tidy: true, ..RoundGame::default() };
        let settings = RubiksSettings { rounds, ..RubiksSettings::default() };
        // A network that knows nothing: every cube is worth what it has in hand, its tidiness.
        let blind = crate::inference::FnBatchEvaluator(|_: &[[f32; 324]], p: &mut [[f32; 18]], v: &mut [[f32; 1]]| {
            p.fill([0.0; 18]);
            v.fill([-1.0]);
        });
        let service = InferenceService::new(blind, 64, 1);
        let hp = AlphaZeroHyperparams {
            games_per_iteration: 6,
            simulations_per_move: 60,
            self_play_threads: 1,
            ..RubiksCube::hyperparams()
        };
        let played = settings.tidy_up::<SliceCube3, _, 54, 324, 18>(&service, &hp, 1, &mut SelfPlayPool::default());
        let (stats, rests) = TidyStats::new::<SliceCube3, 54, 324, 18>(&played);
        assert_eq!((stats.games, stats.solved, rests.len()), (6, 0, 6));
        assert!(stats.best > stats.start + 0.05, "the search tidies up by the cubes' tidiness alone: {stats:?}");

        let (distance, mut positions) = (settings.distance(), played.positions.iter());
        for (game, rest) in played.episodes.iter().flatten().zip(&rests) {
            assert!((8..=16).contains(&game.moves), "half to all of the last round's 16 moves: {}", game.moves);
            let (moves, end) = (game.moves, game.payoffs[0]);
            let game: Vec<_> = positions.by_ref().take(moves).collect();
            let cubes = game.iter().map(|position| SliceCube3::decode_stickers(&position.state));
            let tidiness: Vec<f32> = cubes.map(|cube| SliceCube3::tidiness(&cube)).collect();
            assert_eq!(rest.1, tidiness.iter().copied().fold(0.0, f32::max));
            for (i, position) in game.iter().enumerate() {
                // The tidiest of its own cube, every cube after it and the one the game ended
                // on, each taken back the moves to it: all in the lower band.
                let ahead = (i..moves).map(|j| distance.back(tidiness[j] - 1.0, (j - i) as u32));
                let best = ahead.fold(distance.back(end, (moves - i) as u32), f32::max);
                assert!((-1.0..0.0).contains(&best) && (position.value[0] - best).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn failed_rounds_lose_their_value_targets_and_keep_their_policies() {
        let rules = RoundGame { max_rounds: 6, ..RoundGame::default() };
        let config = SelfPlayConfig::new(24, 4, 3).with_workers(1).with_opening_moves(0).with_discount(0.9);
        let service = crate::inference::InferenceService::new(
            crate::inference::FnBatchEvaluator(|_s: &[[f32; INPUT_SIZE]], p: &mut [[f32; POLICY_SIZE]], v: &mut [[f32; 1]]| {
                p.iter_mut().for_each(|p| p.fill(1.0 / POLICY_SIZE as f32));
                v.iter_mut().for_each(|v| v[0] = 0.0);
            }),
            64,
            1,
        );
        let mut result = crate::alphazero::run_chained_self_play(&service, &config, &|played: &[Episode<1>], rng: &mut SmallRng| {
            rules.next_round::<RubiksCube, NUM_STICKERS, INPUT_SIZE, POLICY_SIZE>(played, rng)
        });
        let failed: usize = result.episodes.iter().flatten().filter(|r| !solved(r)).map(|r| r.moves).sum();
        assert!(failed > 0 && failed < result.positions.len(), "needs solved and failed rounds");
        let policies: Vec<_> = result.positions.iter().map(|p| p.policy).collect();
        assert_eq!(forget_failed_values(&mut result), failed);
        assert_eq!(result.positions.iter().filter(|p| p.value[0].is_nan()).count(), failed);
        assert!(result.positions.iter().filter(|p| !p.value[0].is_nan()).all(|p| p.value[0] > 0.0), "solved rounds keep γ^k");
        assert!(result.positions.iter().map(|p| p.policy).eq(policies));
    }

    #[test]
    fn rubiks_state_fits_in_single_64_byte_cache_line() {
        assert_eq!(std::mem::size_of::<RubiksState>(), 58);
    }

    #[test]
    fn every_quarter_turn_has_order_4_and_exact_inverse() {
        for mv in 0..NUM_MOVES {
            let once = apply_move_stickers(&SOLVED_STICKERS, mv);
            assert_ne!(once, SOLVED_STICKERS, "move {} left cube unchanged", MOVE_NAMES[mv as usize]);

            let back = apply_move_stickers(&once, inverse_move(mv));
            assert_eq!(back, SOLVED_STICKERS);

            let mut cur = SOLVED_STICKERS;
            for step in 1..=4 {
                cur = apply_move_stickers(&cur, mv);
                if step < 4 {
                    assert_ne!(cur, SOLVED_STICKERS);
                } else {
                    assert_eq!(cur, SOLVED_STICKERS);
                }
            }
        }
    }

    #[test]
    fn group_theory_identities_sexy_move_order_6_ru_order_105_and_superflip_involution() {
        // 1. `[R, U, R', U']` ("Sexy Move") has exact order 6 in the 3x3x3 Rubik's group.
        let sexy = parse_singmaster("R U R' U'").unwrap();
        let mut s = SOLVED_STICKERS;
        for rep in 1..=6 {
            for &mv in &sexy {
                s = apply_move_stickers(&s, mv);
            }
            if rep < 6 {
                assert_ne!(s, SOLVED_STICKERS, "R U R' U' returned to solved early at rep {rep}");
            } else {
                assert_eq!(s, SOLVED_STICKERS, "R U R' U' failed order-6 identity");
            }
        }

        // 2. `R U` has exact order 105 (LCM(3, 5, 7) from corner/edge permutation + orientation!).
        let ru = parse_singmaster("R U").unwrap();
        let mut s_ru = SOLVED_STICKERS;
        for rep in 1..=105 {
            for &mv in &ru {
                s_ru = apply_move_stickers(&s_ru, mv);
            }
            if rep < 105 {
                assert_ne!(s_ru, SOLVED_STICKERS, "R U returned to solved early at rep {rep}");
            } else {
                assert_eq!(s_ru, SOLVED_STICKERS, "R U failed order-105 identity");
            }
        }

        // 3. Michael Reid's 20-HTM Superflip (`U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2`)
        // is an involution (order 2): applying it once flips all 12 edges (leaving centers + corners
        // in place), and applying it a second time restores `SOLVED_STICKERS`!
        let superflip =
            parse_singmaster("U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2").unwrap();
        let mut flipped = SOLVED_STICKERS;
        for &mv in &superflip {
            flipped = apply_move_stickers(&flipped, mv);
        }
        assert_ne!(flipped, SOLVED_STICKERS);
        // Verify all 8 corners (the 4 even indices `0, 2, 6, 8` on every face!) match solved colors!
        for face in 0..6 {
            for &corner_cell in &[0usize, 2, 6, 8] {
                assert_eq!(
                    flipped[face * 9 + corner_cell],
                    face as u8,
                    "superflip disturbed corner ({face}, {corner_cell})"
                );
            }
        }
        // Apply Superflip a second time -> exact solved cube!
        for &mv in &superflip {
            flipped = apply_move_stickers(&flipped, mv);
        }
        assert_eq!(flipped, SOLVED_STICKERS);
    }

    #[test]
    fn single_player_maxn_and_mcts_solve_3_move_rubiks_cube_scrambles() {
        let mut rng = SmallRng::seed_from_u64(2026);

        // 1. `Max^1` (`MinimaxPlayer` with `N = 1`) finds exact shortest <= 3-move solutions!
        for trial in 0..10 {
            let state = RubiksState::scrambled(3, 5, &mut rng);
            if state.is_solved() {
                continue;
            }
            let game = RubiksGame::new(PlayerIndex::P0, state);
            let solver = MinimaxPlayer::new(game, StickerMatchHeuristic, 2, trial);
            let outcome = play_match(game, &mut [solver]);
            assert_eq!(outcome.payoffs, [1.0]);
            assert!(outcome.moves_played <= 3);
        }

        // 2. Pure single-threaded UCT MCTS (`N = 1`, zero neural network yet!) solves 3-move scrambles!
        let scramble_3 = RubiksState::scrambled(3, 4, &mut rng);
        let game = RubiksGame::new(PlayerIndex::P0, scramble_3);
        let mcts_solver = MctsPlayer::new(
            game,
            NO_MOVE,
            Uct::new(1.4),
            PlayoutEvaluator::new(101),
            MctsConfig::new(2_500, 202).with_arena_capacity(32_768),
        );
        let outcome = play_match(game, &mut [mcts_solver]);
        assert_eq!(
            outcome.payoffs,
            [1.0],
            "expected N=1 MCTS to solve 3-move 3x3x3 Rubik's scramble"
        );
    }
}
