//! The n×n×n cube for any `n` from 2 to 15, and [`StickerCube`]: what the round game, the beam
//! search and the cube trainer need of a cube, implemented by this one and by the 3×3×3
//! [`RubiksCube`](super::rubiks_cube::RubiksCube).
//!
//! ### Stickers
//! `6 n²` stickers, face by face in the order `U D L R F B`, each face row by row as the 3×3×3 lays
//! them out (`face × n² + row × n + col`); colour `f` is face `f`'s colour, so the solved cube has
//! sticker `i` coloured `i / n²`. The network sees them one-hot (`6 n² × 6` inputs).
//!
//! ### Bricks
//! The 2×2×2 and 3×3×3 can instead be shown to the network brick by brick (`BRICKS`): one input per
//! corner or edge brick and placement, a placement being a place and an orientation in it. Each
//! brick has 24 placements, so that is `24 × 8` or `24 × 20` inputs, of which one per brick is 1.
//! Stickers on one brick move together; this input says so, the stickers' leaves it to be learnt.
//!
//! ### Moves
//! A move turns one layer by a quarter turn, clockwise as seen from the face it is counted from
//! (`2R` is the second layer from `R`, primed: counter-clockwise). One layer per axis never turns,
//! so that no sequence of moves turns the whole cube and the solved cube is one sticker array: the
//! middle layer for odd `n`, the `D`, `L` or `B` face for even `n`. Turning that layer amounts to
//! turning all others on its axis the other way:
//! - for `n >= 4` this is one move, so that every layer turns in one: `6 n` moves;
//! - the 3×3×3 leaves its middle layers out, as is customary: the 12 face turns, in the order of
//!   the [`RubiksCube`](super::rubiks_cube::RubiksCube). [`SliceCube3`] turns them too, 18 moves,
//!   as practice for bigger cubes;
//! - on the 2×2×2 it is the opposite face's move: `U`, `R` and `F` turn, 6 moves.
//!
//! Moves are numbered face by face (`U D L R F B`), outer layer first (a middle layer is counted
//! from `U`, `R` or `F`), each clockwise then counter-clockwise: move `m`'s inverse is `m ^ 1`.

use std::cmp::Ordering;
use std::fmt;
use std::sync::OnceLock;

use rand::prelude::{Rng, RngExt};

use crate::alphazero::AlphaZeroGame;
use crate::game::{Game, GameRules, GameStatus, PlayerIndex};
use crate::hyperparams::AlphaZeroHyperparams;
use crate::nn::AlphaZeroNetConfig;

/// Face letters in sticker order.
pub const FACE_LETTERS: [char; 6] = ['U', 'D', 'L', 'R', 'F', 'B'];

/// Outward normals of the faces (`x` right, `y` up, `z` front).
const FACE_NORMALS: [[i8; 3]; 6] = [[0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, -1]];

/// The largest cube supported.
pub const MAX_SIZE: usize = 15;

/// Where sticker `index` of the `n`-cube sits: the position of its cubie in doubled coordinates
/// (each in `-(n-1)..=n-1` in steps of 2, so that they are integers for even `n` too) and the
/// outward normal of its face.
pub fn sticker_geometry(n: usize, index: usize) -> ([i8; 3], [i8; 3]) {
    let (face, cell) = (index / (n * n), index % (n * n));
    let (row, col, m) = ((cell / n) as i8, (cell % n) as i8, n as i8 - 1);
    let (across, down) = (2 * col - m, m - 2 * row);
    let pos = match face {
        0 => [across, m, -down],
        1 => [across, -m, down],
        2 => [-m, down, across],
        3 => [m, down, -across],
        4 => [across, down, m],
        5 => [-across, down, -m],
        _ => panic!("sticker {index} out of range for n = {n}"),
    };
    (pos, FACE_NORMALS[face])
}

/// The index of the sticker at `pos` facing `normal` (the inverse of [`sticker_geometry`]).
fn sticker_index(n: usize, pos: [i8; 3], normal: [i8; 3]) -> usize {
    let face = FACE_NORMALS.iter().position(|&f| f == normal).expect("a face normal");
    let m = n as i8 - 1;
    let (across, down) = match face {
        0 => (pos[0], -pos[2]),
        1 => (pos[0], pos[2]),
        2 => (pos[2], pos[1]),
        3 => (-pos[2], pos[1]),
        4 => (pos[0], pos[1]),
        _ => (-pos[0], pos[1]),
    };
    let (row, col) = ((m - down) / 2, (across + m) / 2);
    face * n * n + row as usize * n + col as usize
}

/// `v` turned a quarter turn clockwise as seen from outside along `axis` (a unit axis vector).
fn rotate_cw(v: [i8; 3], axis: [i8; 3]) -> [i8; 3] {
    let along = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2];
    [
        along * axis[0] + (v[1] * axis[2] - v[2] * axis[1]),
        along * axis[1] + (v[2] * axis[0] - v[0] * axis[2]),
        along * axis[2] + (v[0] * axis[1] - v[1] * axis[0]),
    ]
}

/// An `n`-cube's moves: each one's face, depth (0: the face's own layer) and gather permutation
/// (`next[i] = current[perm[i]]`).
pub struct CubeTables {
    pub n: usize,
    pub layers: Vec<(usize, usize)>,
    perms: Vec<Vec<u16>>,
}

impl CubeTables {
    fn new(n: usize, moves: usize) -> Self {
        let layers: Vec<(usize, usize)> = (0..6)
            .flat_map(|face| {
                let depths = match moves {
                    6 => usize::from(matches!(face, 0 | 3 | 4)),
                    12 => 1,
                    _ => n / 2 + usize::from(n % 2 == 1 && matches!(face, 0 | 3 | 4)),
                };
                (0..depths).map(move |depth| (face, depth))
            })
            .collect();
        let stickers = 6 * n * n;
        let mut perms = Vec::with_capacity(2 * layers.len());
        for &(face, depth) in &layers {
            let axis = FACE_NORMALS[face];
            let level = n as i8 - 1 - 2 * depth as i8;
            // The layer that never turns: all others turn the other way.
            let fixed = if n % 2 == 1 { level == 0 } else { depth == 0 && matches!(face, 1 | 2 | 5) };
            let turn_axis = if fixed { axis.map(|a| -a) } else { axis };
            let mut cw = vec![0u16; stickers];
            let mut ccw = vec![0u16; stickers];
            for (from, back) in ccw.iter_mut().enumerate() {
                let (pos, normal) = sticker_geometry(n, from);
                let in_layer = pos[0] * axis[0] + pos[1] * axis[1] + pos[2] * axis[2] == level;
                let to = if in_layer != fixed {
                    sticker_index(n, rotate_cw(pos, turn_axis), rotate_cw(normal, turn_axis))
                } else {
                    from
                };
                cw[to] = from as u16;
                *back = to as u16;
            }
            perms.push(cw);
            perms.push(ccw);
        }
        Self { n, layers, perms }
    }

    /// The tables of the `n`-cube with [`move_count`]`(n)` moves, built on first use.
    pub fn get(n: usize) -> &'static Self {
        Self::with_moves(n, move_count(n))
    }

    /// The tables of the `n`-cube with one of its [`move_sets`], built on first use.
    pub fn with_moves(n: usize, moves: usize) -> &'static Self {
        static TABLES: [[OnceLock<CubeTables>; 2]; MAX_SIZE + 1] = [const { [const { OnceLock::new() }; 2] }; MAX_SIZE + 1];
        assert!((2..=MAX_SIZE).contains(&n), "cube size {n} not in 2..={MAX_SIZE}");
        let set = move_sets(n).iter().position(|&m| m == moves).unwrap_or_else(|| panic!("no {moves} moves on the {n}-cube"));
        TABLES[n][set].get_or_init(|| Self::new(n, moves))
    }

    pub fn moves(&self) -> usize {
        self.perms.len()
    }

    /// `stickers` after move `mv`.
    pub fn turn<const S: usize>(&self, stickers: &[u8; S], mv: u8) -> [u8; S] {
        let perm = &self.perms[mv as usize];
        std::array::from_fn(|i| stickers[perm[i] as usize])
    }

    /// Move `mv` in notation: the layer's depth from its face (when not the face itself), the
    /// face, and `'` for counter-clockwise (`U`, `2R'`).
    pub fn move_name(&self, mv: u8) -> String {
        let (face, depth) = self.layers[mv as usize / 2];
        let layer = if depth > 0 { (depth + 1).to_string() } else { String::new() };
        format!("{layer}{}{}", FACE_LETTERS[face], if mv % 2 == 1 { "'" } else { "" })
    }

    /// Parses moves separated by spaces: an optional layer number, a face letter, then `2` for a
    /// half turn (two quarter turns) and/or `'` for counter-clockwise (`R`, `2U'`, `F2`).
    pub fn parse(&self, text: &str) -> Result<Vec<u8>, String> {
        let mut moves = Vec::new();
        for token in text.split_whitespace() {
            let digits = token.chars().take_while(char::is_ascii_digit).count();
            let depth = if digits == 0 {
                0
            } else {
                token[..digits].parse::<usize>().map_err(|e| format!("{token}: {e}"))? - 1
            };
            let mut rest = token[digits..].chars();
            let face = rest
                .next()
                .and_then(|c| FACE_LETTERS.iter().position(|&f| f == c.to_ascii_uppercase()))
                .ok_or_else(|| format!("{token}: expected a face letter (U D L R F B)"))?;
            let layer = self.layers.iter().position(|&l| l == (face, depth)).ok_or_else(|| {
                format!(
                    "{token}: layer {} of {} does not turn on the {n}x{n}x{n}",
                    depth + 1,
                    FACE_LETTERS[face],
                    n = self.n
                )
            })?;
            let suffix: String = rest.collect();
            let (turns, prime) = match suffix.as_str() {
                "" => (1, false),
                "'" | "’" => (1, true),
                "2" | "2'" | "2’" => (2, false),
                _ => return Err(format!("{token}: unexpected suffix {suffix:?}")),
            };
            moves.extend(std::iter::repeat_n((2 * layer + usize::from(prime)) as u8, turns));
        }
        Ok(moves)
    }
}

/// Where the bricks of an `n`-cube are, read from its stickers (`n` 2 or 3, whose bricks all
/// differ in their colours). A brick's placement is given by where its lead sticker sits, the one
/// with its lowest colour.
struct BrickTables {
    /// The stickers of each corner and edge place, corners first.
    places: Vec<Vec<usize>>,
    /// The brick with these colours (a bit per colour), numbered as the places of the solved cube.
    brick_of_colors: [usize; 64],
    /// Each corner or edge sticker's number among those of its kind (`0..24`).
    placement: Vec<usize>,
}

impl BrickTables {
    fn new(n: usize) -> Self {
        let mut at = std::collections::BTreeMap::<[i8; 3], Vec<usize>>::new();
        for i in 0..6 * n * n {
            at.entry(sticker_geometry(n, i).0).or_default().push(i);
        }
        let mut places: Vec<Vec<usize>> = at.into_values().filter(|place| place.len() > 1).collect();
        places.sort_by_key(|place| std::cmp::Reverse(place.len()));
        let mut brick_of_colors = [usize::MAX; 64];
        let mut placement = vec![usize::MAX; 6 * n * n];
        let mut numbered = [0; 4];
        for (brick, place) in places.iter().enumerate() {
            brick_of_colors[place.iter().fold(0, |colors, &i| colors | 1 << (i / (n * n)))] = brick;
            for &i in place {
                placement[i] = numbered[place.len()];
                numbered[place.len()] += 1;
            }
        }
        Self { places, brick_of_colors, placement }
    }

    /// The tables of the 2- or 3-cube, built on first use.
    fn get(n: usize) -> &'static Self {
        static TABLES: [OnceLock<BrickTables>; 2] = [const { OnceLock::new() }; 2];
        TABLES[n - 2].get_or_init(|| Self::new(n))
    }

    /// Every brick's number and placement on the cube `stickers`.
    fn bricks(&self, stickers: &[u8]) -> impl Iterator<Item = (usize, usize)> {
        self.places.iter().map(|place| {
            let colors = place.iter().fold(0, |colors, &i| colors | 1 << stickers[i]);
            let lead = *place.iter().min_by_key(|&&i| stickers[i]).expect("a brick has stickers");
            (self.brick_of_colors[colors], self.placement[lead])
        })
    }
}

/// Depths that [`POSITION_FEATURES`] tells apart at each end of an axis.
const END_DEPTHS: usize = MAX_SIZE.div_ceil(2);

/// Position features per brick or layer, one-hot per axis: the layer's depth from the low end if
/// that is nearer, from the high end if that is, or "the middle layer". So the outer layers and the
/// middle one have the same features at every `n`.
pub(crate) const POSITION_FEATURES: usize = 3 * (2 * END_DEPTHS + 1);

/// The geometry [`AlphaZeroNetConfig::BrickNet`] needs of the `n`-cube, as flat row-major arrays.
/// A brick is any small cube one can see, the centres included.
pub(crate) struct CubeLayout {
    pub bricks: usize,
    /// `[bricks, 6]`: the sticker of each brick on each face, `6 n²` where it has none.
    pub stickers: Vec<i64>,
    /// `[bricks, POSITION_FEATURES]`.
    pub brick_position: Vec<f32>,
    /// `[3 n, POSITION_FEATURES]`.
    pub layer_position: Vec<f32>,
    /// `[moves]`: `2 × layer + (0: clockwise, 1: counter-clockwise as seen from the axis' high end)`.
    pub moves: Vec<i64>,
}

impl CubeLayout {
    /// The `n`-cube with `moves` moves, one of its [`move_sets`].
    pub fn new(n: usize, moves: usize) -> Self {
        let mut at = std::collections::BTreeMap::<[usize; 3], [i64; 6]>::new();
        for i in 0..6 * n * n {
            let levels = sticker_geometry(n, i).0.map(|c| (c + n as i8 - 1) as usize / 2);
            at.entry(levels).or_insert([(6 * n * n) as i64; 6])[i / (n * n)] = i as i64;
        }
        let levels: Vec<[usize; 3]> = at.keys().copied().collect();
        let mark = |features: &mut [f32], axis: usize, level: usize| {
            let (low, high) = (level, n - 1 - level);
            let feature = match low.cmp(&high) {
                Ordering::Less => low,
                Ordering::Greater => END_DEPTHS + high,
                Ordering::Equal => 2 * END_DEPTHS,
            };
            features[axis * (POSITION_FEATURES / 3) + feature] = 1.0;
        };
        let mut brick_position = vec![0.0; levels.len() * POSITION_FEATURES];
        for (features, brick) in brick_position.chunks_mut(POSITION_FEATURES).zip(&levels) {
            for (axis, &level) in brick.iter().enumerate() {
                mark(features, axis, level);
            }
        }
        let mut layer_position = vec![0.0; 3 * n * POSITION_FEATURES];
        for (layer, features) in layer_position.chunks_mut(POSITION_FEATURES).enumerate() {
            mark(features, layer / n, layer % n);
        }
        let moves = CubeTables::with_moves(n, moves).layers.iter().flat_map(|&(face, depth)| {
            let axis = FACE_NORMALS[face].iter().position(|&c| c != 0).expect("a unit vector");
            let high = FACE_NORMALS[face][axis] > 0;
            let layer = axis * n + if high { n - 1 - depth } else { depth };
            [!high, high].map(|counter| (2 * layer + usize::from(counter)) as i64)
        });
        Self {
            bricks: levels.len(),
            stickers: at.into_values().flatten().collect(),
            brick_position,
            layer_position,
            moves: moves.collect(),
        }
    }
}

/// A cube that the round game ([`super::rubiks_cube::RoundGame`]), the beam search
/// ([`super::rubiks_beam`]) and `train_rubiks` work with: `S` stickers coloured `0..6`, `P`
/// quarter-turn moves (move `m`'s inverse is `m ^ 1`) and a one-hot input of `I` floats.
pub trait StickerCube<const S: usize, const I: usize, const P: usize>:
    AlphaZeroGame<I, P, 1, Move = u8> + Copy + Send + Sync + 'static
{
    /// Edge length: the cube is `SIZE`×`SIZE`×`SIZE`.
    const SIZE: usize;

    /// The solved cube's stickers.
    fn solved() -> [u8; S];

    /// `stickers` after move `mv`.
    fn turn(stickers: &[u8; S], mv: u8) -> [u8; S];

    /// Move `mv` in notation.
    fn move_name(mv: u8) -> String;

    /// Moves in notation, separated by spaces.
    fn parse_moves(text: &str) -> Result<Vec<u8>, String>;

    /// The cube of `game`.
    fn stickers(game: &Game<Self, 1>) -> [u8; S];

    /// A game on the cube `stickers` with `budget` moves left and every move allowed next.
    fn game(stickers: [u8; S], budget: usize) -> Game<Self, 1>;

    /// The network input of the cube `stickers`: one-hot colours, sticker by sticker (`I = 6 S`),
    /// unless the cube has another.
    fn encode_stickers(stickers: &[u8; S], out: &mut [f32; I]) {
        out.fill(0.0);
        for (i, &color) in stickers.iter().enumerate() {
            out[i * 6 + color as usize] = 1.0;
        }
    }

    /// The solved cube after `depth` random quarter turns, never undoing the last one nor turning
    /// one layer three times in a row (both shorter another way).
    fn scramble(depth: usize, rng: &mut impl Rng) -> [u8; S] {
        let (mut stickers, mut last, mut before) = (Self::solved(), None, None);
        for _ in 0..depth {
            let mv = loop {
                let mv = rng.random_range(0..P as u8);
                if last != Some(mv ^ 1) && !(last == Some(mv) && before == Some(mv)) {
                    break mv;
                }
            };
            stickers = Self::turn(&stickers, mv);
            (before, last) = (last, Some(mv));
        }
        stickers
    }

    /// `moves` in notation, separated by spaces.
    fn format_moves(moves: &[u8]) -> String {
        moves.iter().map(|&mv| Self::move_name(mv)).collect::<Vec<_>>().join(" ")
    }
}

/// Every 2×2×2 position's distance from the solved cube in quarter turns, by breadth-first search
/// (3,674,160 positions, a few seconds).
pub fn cube2_distances() -> std::collections::HashMap<[u8; 24], u8> {
    let mut depth = std::collections::HashMap::from([(Cube2::solved(), 0)]);
    let mut queue = std::collections::VecDeque::from([Cube2::solved()]);
    while let Some(cube) = queue.pop_front() {
        let d = depth[&cube];
        for mv in 0..6 {
            let next = Cube2::turn(&cube, mv);
            depth.entry(next).or_insert_with(|| {
                queue.push_back(next);
                d + 1
            });
        }
    }
    depth
}

/// No move played yet.
pub const NO_MOVE: u8 = u8::MAX;

/// A position of the `N`-cube: its stickers, the moves left, and the last move (not undone next).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NCubeState<const S: usize> {
    pub stickers: [u8; S],
    pub remaining_steps: u16,
    pub last_move: u8,
}

/// The numbers of moves the `n`-cube can have (see the module's notes on moves), the usual one first.
pub const fn move_sets(n: usize) -> [usize; 2] {
    match n {
        2 => [6, 6],
        3 => [12, 18],
        _ => [6 * n, 6 * n],
    }
}

/// The usual number of moves of the `n`-cube.
pub const fn move_count(n: usize) -> usize {
    move_sets(n)[0]
}

/// The `N`×`N`×`N` cube with `S = 6 N²` stickers, `P` moves (one of its [`move_sets`]) and `I` inputs: `6 S` for
/// the stickers, or 24 per brick with `BRICKS` (Rust cannot compute these from `N` in a type, so
/// the aliases below spell them out).
#[derive(Clone, Copy, Debug)]
pub struct NCube<const N: usize, const S: usize, const I: usize, const P: usize, const BRICKS: bool = false>;

pub type Cube2 = NCube<2, 24, 144, 6>;
/// The 2×2×2 shown to the network brick by brick.
pub type BrickCube2 = NCube<2, 24, 192, 6, true>;
/// The 3×3×3 whose middle layers turn in one move too.
pub type SliceCube3 = NCube<3, 54, 324, 18>;
pub type Cube4 = NCube<4, 96, 576, 24>;
pub type Cube5 = NCube<5, 150, 900, 30>;

impl<const N: usize, const S: usize, const I: usize, const P: usize, const BRICKS: bool> NCube<N, S, I, P, BRICKS> {
    const SIZES_MATCH: () = {
        assert!(S == 6 * N * N && (P == move_sets(N)[0] || P == move_sets(N)[1]) && P < NO_MOVE as usize);
        assert!(if BRICKS { (N == 2 && I == 24 * 8) || (N == 3 && I == 24 * 20) } else { I == 6 * S });
    };

    fn tables() -> &'static CubeTables {
        let () = Self::SIZES_MATCH;
        CubeTables::with_moves(N, P)
    }
}

/// Legal moves: all but the inverse of the last one, none once solved or out of moves.
pub struct NCubeMoves {
    next: u8,
    end: u8,
    skip: u8,
}

impl Iterator for NCubeMoves {
    type Item = u8;

    fn next(&mut self) -> Option<u8> {
        while self.next < self.end {
            let mv = self.next;
            self.next += 1;
            if mv != self.skip {
                return Some(mv);
            }
        }
        None
    }
}

impl<const N: usize, const S: usize, const I: usize, const P: usize, const BRICKS: bool> GameRules<1> for NCube<N, S, I, P, BRICKS> {
    type Move = u8;
    type State = NCubeState<S>;
    type MoveIter<'a> = NCubeMoves;

    fn valid_moves(state: &Self::State, _player: PlayerIndex<1>) -> NCubeMoves {
        let over = state.remaining_steps == 0 || state.stickers == Self::solved();
        let skip = if state.last_move == NO_MOVE { NO_MOVE } else { state.last_move ^ 1 };
        NCubeMoves { next: 0, end: if over { 0 } else { P as u8 }, skip }
    }

    fn apply(state: &Self::State, _player: PlayerIndex<1>, mv: u8) -> Self::State {
        assert!(state.remaining_steps > 0, "no moves left");
        NCubeState {
            stickers: Self::turn(&state.stickers, mv),
            remaining_steps: state.remaining_steps - 1,
            last_move: mv,
        }
    }

    fn status(state: &Self::State, _current_player: PlayerIndex<1>) -> GameStatus<1> {
        if state.stickers == Self::solved() {
            GameStatus::Terminal([1.0])
        } else if state.remaining_steps == 0 {
            GameStatus::Terminal([0.0])
        } else {
            GameStatus::Ongoing
        }
    }
}

impl<const N: usize, const S: usize, const I: usize, const P: usize, const BRICKS: bool> AlphaZeroGame<I, P, 1> for NCube<N, S, I, P, BRICKS> {
    const SENTINEL_MOVE: u8 = NO_MOVE;

    fn move_to_policy_index(mv: u8) -> usize {
        mv as usize
    }

    fn encode_state(game: &Game<Self, 1>, out: &mut [f32; I]) {
        Self::encode_stickers(&game.state().stickers, out);
    }

    /// The 3×3×3's residual MLP, narrower for the 2×2×2 (3.7 million positions).
    fn net_config() -> AlphaZeroNetConfig {
        if N == 2 {
            AlphaZeroNetConfig::ResMlp { hidden_dim: 512, num_res_blocks: 4, head_hidden: 128 }
        } else {
            AlphaZeroNetConfig::ResMlp { hidden_dim: 1024, num_res_blocks: 6, head_hidden: 256 }
        }
    }

    fn net_presets() -> Vec<(&'static str, AlphaZeroNetConfig)> {
        vec![("default", Self::net_config()), ("bricks", AlphaZeroNetConfig::bricks(N))]
    }

    /// The 3×3×3's settings (see [`super::rubiks_cube::RubiksCube`]).
    fn hyperparams() -> AlphaZeroHyperparams {
        super::rubiks_cube::RubiksCube::hyperparams()
    }
}

impl<const N: usize, const S: usize, const I: usize, const P: usize, const BRICKS: bool> StickerCube<S, I, P> for NCube<N, S, I, P, BRICKS> {
    const SIZE: usize = N;

    fn solved() -> [u8; S] {
        let () = Self::SIZES_MATCH;
        std::array::from_fn(|i| (i / (N * N)) as u8)
    }

    fn turn(stickers: &[u8; S], mv: u8) -> [u8; S] {
        Self::tables().turn(stickers, mv)
    }

    fn encode_stickers(stickers: &[u8; S], out: &mut [f32; I]) {
        out.fill(0.0);
        if BRICKS {
            for (brick, placement) in BrickTables::get(N).bricks(stickers) {
                out[brick * 24 + placement] = 1.0;
            }
        } else {
            for (i, &color) in stickers.iter().enumerate() {
                out[i * 6 + color as usize] = 1.0;
            }
        }
    }

    fn move_name(mv: u8) -> String {
        Self::tables().move_name(mv)
    }

    fn parse_moves(text: &str) -> Result<Vec<u8>, String> {
        Self::tables().parse(text)
    }

    fn stickers(game: &Game<Self, 1>) -> [u8; S] {
        game.state().stickers
    }

    fn game(stickers: [u8; S], budget: usize) -> Game<Self, 1> {
        let remaining_steps = budget.min(u16::MAX as usize) as u16;
        Game::new(PlayerIndex::P0, NCubeState { stickers, remaining_steps, last_move: NO_MOVE })
    }
}

impl<const S: usize> fmt::Display for NCubeState<S> {
    /// The unfolded cube: `U` above `L F R B`, `D` below.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let n = (1..=MAX_SIZE).find(|n| 6 * n * n == S).expect("a cube's sticker count");
        let row = |face: usize, r: usize| -> String {
            (0..n).map(|c| ['W', 'Y', 'O', 'R', 'G', 'B'][self.stickers[face * n * n + r * n + c] as usize]).collect()
        };
        let pad = " ".repeat(n + 1);
        for r in 0..n {
            writeln!(f, "{pad}{}", row(0, r))?;
        }
        for r in 0..n {
            writeln!(f, "{} {} {} {}", row(2, r), row(4, r), row(3, r), row(5, r))?;
        }
        for r in 0..n {
            writeln!(f, "{pad}{}", row(1, r))?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::rubiks_cube::{MOVE_NAMES, NUM_STICKERS, apply_move_stickers};
    use rand::prelude::{SeedableRng, SmallRng};

    #[test]
    fn three_by_three_matches_the_rubiks_cube() {
        let tables = CubeTables::get(3);
        assert_eq!(tables.moves(), 12);
        let identity: [u8; NUM_STICKERS] = std::array::from_fn(|i| i as u8);
        for mv in 0..12u8 {
            assert_eq!(tables.turn(&identity, mv), apply_move_stickers(&identity, mv), "move {mv}");
            assert_eq!(tables.move_name(mv), MOVE_NAMES[mv as usize]);
        }
    }

    #[test]
    fn geometry_round_trips() {
        for n in 2..=MAX_SIZE {
            for i in 0..6 * n * n {
                let (pos, normal) = sticker_geometry(n, i);
                assert_eq!(sticker_index(n, pos, normal), i, "n = {n}, sticker {i}");
            }
        }
    }

    #[test]
    fn moves_are_permutations_with_inverses_and_order_four() {
        for n in 2..=7 {
            let tables = CubeTables::get(n);
            assert_eq!(tables.moves(), move_count(n), "n = {n}");
            let identity: Vec<u16> = (0..(6 * n * n) as u16).collect();
            for mv in 0..tables.moves() as u8 {
                let perm = &tables.perms[mv as usize];
                let mut sorted = perm.clone();
                sorted.sort_unstable();
                assert_eq!(sorted, identity, "n = {n}: move {mv} is not a permutation");
                let after = |moves: &[u8]| {
                    moves.iter().fold(identity.clone(), |s, &m| {
                        tables.perms[m as usize].iter().map(|&p| s[p as usize]).collect()
                    })
                };
                assert_eq!(after(&[mv, mv ^ 1]), identity, "n = {n}: {} undone", tables.move_name(mv));
                assert_eq!(after(&[mv; 4]), identity, "n = {n}: four {}", tables.move_name(mv));
                assert_ne!(after(&[mv]), identity, "n = {n}: {} moves nothing", tables.move_name(mv));
            }
        }
    }

    #[test]
    fn notation_round_trips() {
        let tables = CubeTables::get(5);
        let moves: Vec<u8> = (0..tables.moves() as u8).collect();
        let text = moves.iter().map(|&m| tables.move_name(m)).collect::<Vec<_>>().join(" ");
        assert!(text.starts_with("U U' 2U 2U' 3U 3U' D D'"), "{text}");
        assert_eq!(tables.parse(&text).unwrap(), moves);
        assert_eq!(tables.parse("R2 2F’").unwrap(), vec![14, 14, 23]);
        assert!(tables.parse("3D").is_err(), "the 5x5x5's middle layer is counted from U");
        assert!(CubeTables::get(2).parse("D").is_err(), "the 2x2x2's D layer is held still");
    }

    #[test]
    fn solved_cube_and_game_rules() {
        let mut rng = SmallRng::seed_from_u64(1);
        let stickers = Cube4::scramble(30, &mut rng);
        assert_ne!(stickers, Cube4::solved());
        let game = Cube4::game(stickers, 5);
        assert_eq!(Cube4::valid_moves(game.state(), PlayerIndex::P0).count(), 24);
        let solved = Cube4::game(Cube4::solved(), 5);
        assert!(matches!(Cube4::status(solved.state(), PlayerIndex::P0), GameStatus::Terminal([1.0])));
        assert_eq!(Cube4::valid_moves(solved.state(), PlayerIndex::P0).count(), 0);
    }

    /// The 2×2×2's size and longest optimal solution are known: 3,674,160 positions, 14 quarter turns.
    #[test]
    #[ignore = "a few seconds in release mode: cargo test --release -- --ignored"]
    fn two_by_two_has_known_size_and_diameter() {
        let depth = cube2_distances();
        assert_eq!(depth.len(), 3_674_160);
        assert_eq!(depth.values().max(), Some(&14));
    }

    /// Two bricks can take each other's place unseen only if one reaches the other's place with
    /// the same colours facing the same ways. Same-coloured edge bricks of a big cube cannot: each
    /// shows its colours the other way round in the other's place.
    #[test]
    fn only_centre_bricks_are_interchangeable() {
        for n in 2..=7 {
            let tables = CubeTables::get(n);
            let mut places = std::collections::BTreeMap::<[i8; 3], Vec<usize>>::new();
            for i in 0..6 * n * n {
                places.entry(sticker_geometry(n, i).0).or_default().push(i);
            }
            let colors = |place: &[usize]| -> Vec<usize> { place.iter().map(|i| i / (n * n)).collect() };
            let mut lookalikes = [0; 4];
            for home in places.values() {
                let (mut seen, mut queue) = (std::collections::HashSet::from([home.clone()]), vec![home.clone()]);
                while let Some(place) = queue.pop() {
                    for perm in &tables.perms {
                        let next: Vec<usize> = place.iter().map(|&i| perm[i] as usize).collect();
                        if seen.insert(next.clone()) {
                            queue.push(next);
                        }
                    }
                }
                lookalikes[home.len()] += seen.iter().filter(|&p| p != home && colors(p) == colors(home)).count();
            }
            assert_eq!(lookalikes[2..], [0, 0], "n = {n}: edges or corners");
            assert_eq!(lookalikes[1] > 0, n > 3, "n = {n}: centres");
        }
    }

    #[test]
    fn brick_inputs_tell_all_cubes_apart_and_place_every_brick_once() {
        type BrickCube3 = NCube<3, 54, 480, 12, true>;
        let mut inputs = std::collections::HashSet::new();
        for cube in cube2_distances().into_keys() {
            let mut out = [0.0; 192];
            BrickCube2::encode_stickers(&cube, &mut out);
            let bricks: Vec<usize> = (0..192).filter(|&i| out[i] == 1.0).collect();
            assert!(bricks.iter().enumerate().all(|(b, i)| i / 24 == b) && bricks.len() == 8);
            assert!(inputs.insert(bricks), "two cubes with one input");
        }
        let mut rng = SmallRng::seed_from_u64(1);
        for depth in 0..200 {
            let mut out = [0.0; 480];
            BrickCube3::encode_stickers(&BrickCube3::scramble(depth, &mut rng), &mut out);
            assert!(out.chunks(24).all(|brick| brick.iter().sum::<f32>() == 1.0));
        }
    }

    #[test]
    fn turning_the_fixed_layer_turns_all_others_the_other_way() {
        for (n, turn, others) in [(4, "D", "U 2U 2D'"), (4, "L'", "R' 2R' 2L"), (5, "3F", "F' 2F' B 2B")] {
            let tables = CubeTables::get(n);
            let after = |text: &str| {
                tables.parse(text).unwrap().iter().fold((0..(6 * n * n) as u16).collect(), |s: Vec<u16>, &m| {
                    tables.perms[m as usize].iter().map(|&p| s[p as usize]).collect()
                })
            };
            assert_eq!(after(turn), after(others), "n = {n}: {turn}");
        }
    }

    /// The 3×3×3 with its middle layers turning has the face turns unchanged, and its middle layers
    /// are to the network what those of the 5×5×5 are.
    #[test]
    fn middle_layers_of_the_three_by_three_turn_as_on_bigger_cubes() {
        let (faces, slices) = (CubeTables::get(3), CubeTables::with_moves(3, 18));
        let solved = SliceCube3::solved();
        for mv in 0..12 {
            let same = slices.parse(&faces.move_name(mv)).unwrap()[0];
            assert_eq!(slices.perms[same as usize], faces.perms[mv as usize]);
        }
        let after = |text: &str| slices.parse(text).unwrap().iter().fold(solved, |cube, &mv| SliceCube3::turn(&cube, mv));
        for (slice, turns) in [("2U", "U' D"), ("2R", "R' L"), ("2F'", "F B'")] {
            assert_eq!(after(slice), after(turns), "{slice}");
        }
        let middle_turns = |n, moves, names: &str| -> Vec<Vec<f32>> {
            let layout = CubeLayout::new(n, moves);
            let turn = |mv: u8| {
                let [layer, direction] = [layout.moves[mv as usize] / 2, layout.moves[mv as usize] % 2].map(|x| x as usize);
                let position = &layout.layer_position[layer * POSITION_FEATURES..][..POSITION_FEATURES];
                position.iter().copied().chain([direction as f32]).collect()
            };
            CubeTables::with_moves(n, moves).parse(names).unwrap().into_iter().map(turn).collect()
        };
        assert_eq!(middle_turns(3, 18, "2U 2U' 2R 2F'"), middle_turns(5, 30, "3U 3U' 3R 3F'"));
    }

    #[test]
    fn layout_describes_every_size_alike() {
        for n in 2..=7 {
            let layout = CubeLayout::new(n, move_count(n));
            assert_eq!(layout.bricks, n.pow(3) - (n - 2).pow(3), "n = {n}");
            let mut stickers: Vec<i64> = layout.stickers.iter().copied().filter(|&i| i < (6 * n * n) as i64).collect();
            stickers.sort_unstable();
            assert!(stickers.into_iter().eq(0..(6 * n * n) as i64), "n = {n}: each sticker on one brick");
            let mut moves = layout.moves.clone();
            moves.sort_unstable();
            moves.dedup();
            assert_eq!(moves.len(), move_count(n), "n = {n}: each move its own turn");
            // The first brick is the corner where every axis is at its low end.
            assert_eq!(layout.brick_position[..POSITION_FEATURES], CubeLayout::new(2, 6).brick_position[..POSITION_FEATURES]);
        }
        // A 5x5x5 turned by its outer layers is a 3x3x3 to the network: every brick of the 3x3x3
        // sits at a position the 5x5x5 has too.
        let positions = |n| CubeLayout::new(n, move_count(n)).brick_position.chunks(POSITION_FEATURES).map(<[f32]>::to_vec).collect::<Vec<_>>();
        let five = positions(5);
        assert!(positions(3).iter().all(|brick| five.contains(brick)));
        // `U` and `D` clockwise turn opposite ways about their common axis.
        let moves = CubeLayout::new(3, 12).moves;
        assert_eq!((moves[0] % 2, moves[2] % 2), (0, 1));
    }
}
