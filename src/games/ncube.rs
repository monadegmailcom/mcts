//! The n×n×n cube for any `n` from 2 to 15, and [`StickerCube`]: what the round game, the beam
//! search and the cube trainer need of a cube, implemented by this one and by the 3×3×3
//! [`RubiksCube`](super::rubiks_cube::RubiksCube).
//!
//! ### Stickers
//! `6 n²` stickers, face by face in the order `U D L R F B`, each face row by row as the 3×3×3 lays
//! them out (`face × n² + row × n + col`); colour `f` is face `f`'s colour, so the solved cube has
//! sticker `i` coloured `i / n²`. The network sees them one-hot (`6 n² × 6` inputs).
//!
//! ### Moves
//! A move turns one layer by a quarter turn, clockwise as seen from the face it is counted from
//! (`2R` is the second layer from `R`, primed: counter-clockwise). One layer per axis never turns,
//! so that no sequence of moves turns the whole cube and the solved cube is one sticker array: the
//! middle layer for odd `n`, the `D`, `L` or `B` face for even `n`. Turning that layer amounts to
//! turning all others on its axis the other way. A cube has that as one move, so that every layer
//! turns in one (`6 n` moves), or leaves it out (`6 (n - 1)` moves, see [`move_sets`]):
//! - for `n >= 4` it usually is a move ([`Cube4`], [`Cube5`]); [`FreeCube4`] leaves it out;
//! - the 3×3×3 leaves its middle layers out, as is customary: the 12 face turns, in the order of
//!   the [`RubiksCube`](super::rubiks_cube::RubiksCube). [`SliceCube3`] turns them too, 18 moves;
//! - on the 2×2×2 it would be the opposite face's move: `U`, `R` and `F` turn, 6 moves.
//!
//! Moves are numbered face by face (`U D L R F B`), outer layer first (a middle layer is counted
//! from `U`, `R` or `F`), each clockwise then counter-clockwise: move `m`'s inverse is `m ^ 1`.
//!
//! ### Sequences as moves
//! A cube can have sequences of turns as moves of their own, beside its `6 n` turns
//! ([`SequenceCube3`] and the like): the sequences given to its size before its first use
//! ([`set_sequences`]), each with its images under turning and mirroring the whole cube
//! ([`images`]). Such a cube has room for [`SLOTTED_MOVES`] moves, of which the turns and the
//! sequences it was given are moves ([`StickerCube::moves`]); a network has outputs for all of
//! them and reads a sequence turn by turn, so that the same weights serve whatever sequences a
//! cube has. They come in pairs like the turns, so move `m`'s inverse is `m ^ 1` there too. A
//! sequence counts as its turns wherever turns are counted ([`StickerCube::cost`]): in a
//! scramble's depth, a game's budget and a solution's length.
//!
//! ### Tidiness
//! How much of a cube looks in order, without knowing how cubes are solved: two bricks side by
//! side fit when the stickers they show on each face they share have one colour, and a cube's
//! tidiness is the share of its pairs of neighbours that fit ([`CubeTables::tidiness`]; 12, 48,
//! 108 pairs on the 2-, 3- and 4-cube). Only the solved cube has all of them, but tidiness is no
//! distance: two corners twisted in place leave 42 of the 3×3×3's 48 pairs, 14 turns from solved,
//! and every turn from there loses some. A tidy-up game ([`StickerCube::tidy_game`]) therefore
//! scores it below any way to the solved cube: a cube left unsolved is worth its tidiness minus
//! 1, in the lower band of [`Distance::Bands`](crate::mcts::Distance::Bands).

use std::cmp::Ordering;
use std::fmt;
use std::sync::OnceLock;

use rand::prelude::{Rng, RngExt, SmallRng};

use super::cube_sequences::{Sequence, images};
use crate::alphazero::AlphaZeroGame;
use crate::game::{Game, GameRules, GameStatus, PlayerIndex};
use crate::hyperparams::AlphaZeroHyperparams;
use crate::mcts::Distance;
use crate::nn::AlphaZeroNetConfig;
use crate::training::{BatchSource, HotBatch};

/// Face letters in sticker order.
pub const FACE_LETTERS: [char; 6] = ['U', 'D', 'L', 'R', 'F', 'B'];

/// Outward normals of the faces (`x` right, `y` up, `z` front).
pub(super) const FACE_NORMALS: [[i8; 3]; 6] = [[0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, -1]];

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
pub(super) fn sticker_index(n: usize, pos: [i8; 3], normal: [i8; 3]) -> usize {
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
pub(super) fn rotate_cw(v: [i8; 3], axis: [i8; 3]) -> [i8; 3] {
    let along = v[0] * axis[0] + v[1] * axis[1] + v[2] * axis[2];
    [
        along * axis[0] + (v[1] * axis[2] - v[2] * axis[1]),
        along * axis[1] + (v[2] * axis[0] - v[0] * axis[2]),
        along * axis[2] + (v[0] * axis[1] - v[1] * axis[0]),
    ]
}

/// The `n`-cube's pairs of bricks side by side: for each, the stickers the two show on every face
/// they share.
fn neighbours(n: usize) -> Vec<Vec<(u16, u16)>> {
    let mut pairs = std::collections::BTreeMap::<([i8; 3], [i8; 3]), Vec<(u16, u16)>>::new();
    for index in 0..6 * n * n {
        let (pos, normal) = sticker_geometry(n, index);
        for axis in (0..3).filter(|&a| normal[a] == 0 && pos[a] < n as i8 - 1) {
            let mut next = pos;
            next[axis] += 2;
            pairs.entry((pos, next)).or_default().push((index as u16, sticker_index(n, next, normal) as u16));
        }
    }
    pairs.into_values().collect()
}

/// An `n`-cube's moves: each turn's face, depth (0: the face's own layer) and gather permutation
/// (`next[i] = current[perm[i]]`), after the turns the sequences that are moves; and its bricks
/// side by side.
pub struct CubeTables {
    pub n: usize,
    /// The layers that turn, two moves each: clockwise and counter-clockwise.
    pub layers: Vec<(usize, usize)>,
    /// The moves after the turns: sequences of turns done as one move.
    pub sequences: Vec<Sequence>,
    /// The moves of the layers that turn in every move set: all but those of the layers that
    /// never turn otherwise.
    pub free: Vec<u8>,
    /// The quarter turns of every move.
    costs: Vec<u8>,
    perms: Vec<Vec<u16>>,
    /// For every two bricks side by side, their stickers on each face both show, paired.
    neighbours: Vec<Vec<(u16, u16)>>,
}

impl CubeTables {
    fn new(n: usize, moves: usize) -> Self {
        if moves == SLOTTED_MOVES {
            return Self::with_sequences(n);
        }
        // The layer of each axis that never turns: turning it is all others turning the other way.
        let fixed = |face: usize, depth: usize| if n % 2 == 1 { 2 * depth == n - 1 } else { depth == 0 && matches!(face, 1 | 2 | 5) };
        let layers: Vec<(usize, usize)> = (0..6)
            .flat_map(|face| (0..n / 2 + usize::from(n % 2 == 1 && matches!(face, 0 | 3 | 4))).map(move |depth| (face, depth)))
            .filter(|&(face, depth)| moves == 6 * n || !fixed(face, depth))
            .collect();
        let stickers = 6 * n * n;
        let mut perms = Vec::with_capacity(2 * layers.len());
        for &(face, depth) in &layers {
            let axis = FACE_NORMALS[face];
            let level = n as i8 - 1 - 2 * depth as i8;
            let fixed = fixed(face, depth);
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
        let free = (0..layers.len()).filter(|&l| !fixed(layers[l].0, layers[l].1)).flat_map(|l| [2 * l as u8, 2 * l as u8 + 1]).collect();
        let costs = vec![1; perms.len()];
        Self { n, layers, sequences: Vec::new(), free, costs, perms, neighbours: neighbours(n) }
    }

    /// The `n`-cube with every layer turning and, after its turns, the sequences its size was
    /// given as moves ([`set_sequences`]), each with its [`images`].
    fn with_sequences(n: usize) -> Self {
        let base = Self::with_moves(n, all_turns(n));
        let sequences = sequences_of(base, sequences(n)).expect("sequences that were checked when given");
        let done = |sequence: &Sequence| {
            let start: Vec<u16> = (0..6 * n as u16 * n as u16).collect();
            let turned = |perm: Vec<u16>, &mv: &u8| base.perms[mv as usize].iter().map(|&i| perm[i as usize]).collect();
            sequence.moves.iter().fold(start, turned)
        };
        let perms: Vec<Vec<u16>> = base.perms.iter().cloned().chain(sequences.iter().map(done)).collect();
        let costs = base.costs.iter().copied().chain(sequences.iter().map(|sequence| sequence.moves.len() as u8)).collect();
        let (layers, free) = (base.layers.clone(), base.free.clone());
        Self { n, layers, sequences, free, costs, perms, neighbours: neighbours(n) }
    }

    /// The tables of the `n`-cube with [`move_count`]`(n)` moves, built on first use.
    pub fn get(n: usize) -> &'static Self {
        Self::with_moves(n, move_count(n))
    }

    /// The tables of the `n`-cube with one of its [`move_sets`], built on first use.
    pub fn with_moves(n: usize, moves: usize) -> &'static Self {
        type Sets = [OnceLock<CubeTables>; 3];
        static TABLES: [Sets; MAX_SIZE + 1] = [const { [const { OnceLock::new() }; 3] }; MAX_SIZE + 1];
        assert!((2..=MAX_SIZE).contains(&n), "cube size {n} not in 2..={MAX_SIZE}");
        let set = move_sets(n).iter().position(|&m| m == moves).unwrap_or_else(|| panic!("no {moves} moves on the {n}-cube"));
        TABLES[n][set].get_or_init(|| Self::new(n, moves))
    }

    /// The cube's moves: its turns and the sequences it has, however much room it has for more.
    pub fn moves(&self) -> usize {
        self.perms.len()
    }

    /// The moves that are single quarter turns: the first ones.
    pub fn turns(&self) -> usize {
        2 * self.layers.len()
    }

    /// The quarter turns of move `mv`: one, or those of its sequence.
    pub fn cost(&self, mv: impl Into<usize>) -> usize {
        usize::from(self.costs[mv.into()])
    }

    /// `moves` turn by turn: a sequence as its turns.
    pub fn expand<M: Copy + Into<usize>>(&self, moves: &[M]) -> Vec<u8> {
        let mut turns = Vec::with_capacity(moves.len());
        for &mv in moves {
            match mv.into().checked_sub(self.turns()) {
                Some(sequence) => turns.extend(&self.sequences[sequence].moves),
                None => turns.push(mv.into() as u8),
            }
        }
        turns
    }

    /// The pairs of neighbouring bricks of `stickers` that fit, of [`Self::pairs`] (see the
    /// module's notes on tidiness).
    pub fn fitting_pairs<const S: usize>(&self, stickers: &[u8; S]) -> usize {
        let fits = |pair: &&Vec<(u16, u16)>| pair.iter().all(|&(a, b)| stickers[a as usize] == stickers[b as usize]);
        self.neighbours.iter().filter(fits).count()
    }

    /// The pairs of neighbouring bricks.
    pub fn pairs(&self) -> usize {
        self.neighbours.len()
    }

    /// The share of the pairs of neighbouring bricks of `stickers` that fit: `1` when solved.
    pub fn tidiness<const S: usize>(&self, stickers: &[u8; S]) -> f32 {
        self.fitting_pairs(stickers) as f32 / self.pairs() as f32
    }

    /// `stickers` after move `mv`.
    pub fn turn<const S: usize>(&self, stickers: &[u8; S], mv: impl Into<usize>) -> [u8; S] {
        let perm = &self.perms[mv.into()];
        std::array::from_fn(|i| stickers[perm[i] as usize])
    }

    /// Move `mv` as a permutation of the stickers: sticker `i` of the turned cube is sticker
    /// `permutation[i]` of the cube before.
    pub fn permutation(&self, mv: impl Into<usize>) -> &[u16] {
        &self.perms[mv.into()]
    }

    /// Move `mv` in notation: the layer's depth from its face (when not the face itself), the
    /// face, and `'` for counter-clockwise (`U`, `2R'`); a sequence as its turns in brackets
    /// (`(2U 2L 2U' 2L')`, read as the layers that turn).
    pub fn move_name(&self, mv: impl Into<usize>) -> String {
        let mv: usize = mv.into();
        if let Some(sequence) = mv.checked_sub(self.turns()) {
            let turns: Vec<String> = self.sequences[sequence].turns.iter().map(|&turn| self.move_name(turn)).collect();
            return format!("({})", turns.join(" "));
        }
        let (face, depth) = self.layers[mv / 2];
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

/// Depths that [`POSITION_FEATURES`] tells apart at each end of an axis.
const END_DEPTHS: usize = MAX_SIZE.div_ceil(2);

/// Position features per brick or layer, one-hot per axis: the layer's depth from the low end if
/// that is nearer, from the high end if that is, or "the middle layer". So the outer layers and the
/// middle one have the same features at every `n`.
pub const POSITION_FEATURES: usize = 3 * (2 * END_DEPTHS + 1);

/// The geometry [`AlphaZeroNetConfig::BrickNet`] needs of the `n`-cube, as flat row-major arrays.
/// A brick is any small cube one can see, the centres included.
pub struct CubeLayout {
    pub bricks: usize,
    /// `[bricks, 6]`: the sticker of each brick on each face, `6 n²` where it has none.
    pub stickers: Vec<i64>,
    /// `[bricks, POSITION_FEATURES]`.
    pub brick_position: Vec<f32>,
    /// `[3 n, POSITION_FEATURES]`.
    pub layer_position: Vec<f32>,
    /// `[turns]`: `2 × layer + (0: clockwise, 1: counter-clockwise as seen from the axis' high end)`.
    pub moves: Vec<i64>,
    /// `[sequences, SEQUENCE_FEATURES]`: for each turn of a sequence, as the layers that turn,
    /// the layer's position features and which way it turns, as in `moves`; nothing for the
    /// turns a shorter sequence lacks of [`SEQUENCE_TURNS`].
    pub sequence_position: Vec<f32>,
}

/// The most turns of a sequence that is a move.
pub const SEQUENCE_TURNS: usize = 10;

/// Features of a sequence that is a move: see [`CubeLayout::sequence_position`].
pub const SEQUENCE_FEATURES: usize = SEQUENCE_TURNS * (POSITION_FEATURES + 2);

impl CubeLayout {
    /// The `n`-cube with one of its [`move_sets`]: `moves` moves, or room for so many.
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
        let tables = CubeTables::with_moves(n, moves);
        let moves: Vec<i64> = (tables.layers.iter())
            .flat_map(|&(face, depth)| {
                let axis = FACE_NORMALS[face].iter().position(|&c| c != 0).expect("a unit vector");
                let high = FACE_NORMALS[face][axis] > 0;
                let layer = axis * n + if high { n - 1 - depth } else { depth };
                [!high, high].map(|counter| (2 * layer + usize::from(counter)) as i64)
            })
            .collect();
        let mut sequence_position = vec![0.0; tables.sequences.len() * SEQUENCE_FEATURES];
        for (features, sequence) in sequence_position.chunks_mut(SEQUENCE_FEATURES).zip(&tables.sequences) {
            for (features, &turn) in features.chunks_mut(POSITION_FEATURES + 2).zip(&sequence.turns) {
                let (layer, counter) = (moves[turn as usize] as usize / 2, moves[turn as usize] as usize % 2);
                let position = &layer_position[layer * POSITION_FEATURES..][..POSITION_FEATURES];
                features[..POSITION_FEATURES].copy_from_slice(position);
                features[POSITION_FEATURES + counter] = 1.0;
            }
        }
        Self {
            bricks: levels.len(),
            stickers: at.into_values().flatten().collect(),
            brick_position,
            layer_position,
            moves,
            sequence_position,
        }
    }
}

/// The next quarter turn of a scramble out of `moves`, after the turns `before` and then `last`:
/// never the one that undoes `last`, nor a third turn of the same layer the same way (both lead
/// to a cube that is nearer another way).
pub fn scramble_turn<M>(moves: &[M], last: Option<M>, before: Option<M>, rng: &mut impl Rng) -> M
where
    M: Copy + PartialEq + std::ops::BitXor<Output = M> + From<u8>,
{
    loop {
        let mv = moves[rng.random_range(0..moves.len() as u16) as usize];
        if last != Some(mv ^ M::from(1)) && !(last == Some(mv) && before == Some(mv)) {
            return mv;
        }
    }
}

/// A cube on its way from solved: its stickers, its turns so far and the latest two moves.
#[derive(Clone, Copy)]
struct Walk<const S: usize> {
    stickers: [u8; S],
    turns: usize,
    last: Option<CubeMove>,
    before: Option<CubeMove>,
}

/// Training positions from scrambles alone, without any search: cubes that walk away from
/// solved, one random quarter turn per batch ([`StickerCube::scramble_with`]'s turns), each
/// from solved again after `depth` turns. A cube after `k` turns is solved by undoing them, so
/// its policy target is the move that undoes its last turn and its value target that of `k`
/// moves to go (`k` is an upper bound of the distance: a random walk may reach its cube a
/// shorter way). The labels cost a turn per position and exist at every depth `1..=depth`
/// equally often, also far beyond what a search with the network solves.
///
/// With `sequences`, a share of the steps is one of those moves in place of a turn: the label
/// is then the sequence that undoes it, and the walk is its turns deeper
/// ([`StickerCube::cost`]).
pub struct ScrambleWalks<C, const S: usize, const I: usize, const P: usize> {
    moves: Vec<CubeMove>,
    /// Per sequence the cube has: the moves that are it or one of its images, and the share of
    /// the steps that are one of them.
    sequences: Vec<(Vec<CubeMove>, f64)>,
    depth: usize,
    distance: Distance,
    walks: Vec<Walk<S>>,
    cube: std::marker::PhantomData<fn() -> C>,
}

impl<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize> ScrambleWalks<C, S, I, P> {
    /// `cubes` walks of quarter turns out of `moves`, up to `depth` of them, valued by `distance`;
    /// begun at depths that `rng` spreads evenly, so that the first batches hold every depth too.
    pub fn new(cubes: usize, moves: Vec<CubeMove>, depth: usize, distance: Distance, rng: &mut impl Rng) -> Self {
        let depth = depth.max(1);
        let walks = Vec::with_capacity(cubes);
        let mut walks = Self { moves, sequences: Vec::new(), depth, distance, walks, cube: std::marker::PhantomData };
        for _ in 0..cubes {
            let mut walk = Walk { stickers: C::solved(), turns: 0, last: None, before: None };
            for _ in 0..rng.random_range(0..depth) {
                walks.turn(&mut walk, rng);
            }
            walks.walks.push(walk);
        }
        walks
    }

    /// These walks with a share of their steps a sequence in place of a turn: per sequence of
    /// `sequences` its moves (the sequence and its images, see [`sequence_moves`]) and the share of
    /// the steps that are one of them.
    pub fn with_sequences(mut self, sequences: Vec<(Vec<CubeMove>, f64)>) -> Self {
        self.sequences = sequences.into_iter().filter(|(moves, share)| !moves.is_empty() && *share > 0.0).collect();
        self
    }

    /// One more move of `walk`, from solved again after `depth` turns; returns the move.
    fn turn(&self, walk: &mut Walk<S>, rng: &mut impl Rng) -> CubeMove {
        if walk.turns >= self.depth {
            *walk = Walk { stickers: C::solved(), turns: 0, last: None, before: None };
        }
        // A sequence by its share of the steps, a turn for the rest of them.
        let mut left = if self.sequences.is_empty() { 0.0 } else { rng.random::<f64>() };
        let sequence = self.sequences.iter().find(|(_, share)| {
            left -= share;
            left < 0.0
        });
        let mv = scramble_turn(sequence.map_or(&self.moves, |(moves, _)| moves), walk.last, walk.before, rng);
        walk.stickers = C::turn(&walk.stickers, mv);
        (walk.before, walk.last, walk.turns) = (walk.last, Some(mv), walk.turns + C::cost(mv));
        mv
    }
}

impl<C, const S: usize, const I: usize, const P: usize> BatchSource for ScrambleWalks<C, S, I, P>
where
    C: StickerCube<S, I, P>,
{
    /// Every cube one turn on; the batch holds a position of each: its stickers, which are the
    /// network's input in short ([`StickerCube::encode_stickers`]: a colour of six per sticker).
    fn fill(&mut self, batch: &mut HotBatch, rng: &mut SmallRng) {
        let mut walks = std::mem::take(&mut self.walks);
        batch.classes = 6;
        batch.inputs.clear();
        batch.moves.clear();
        batch.values.clear();
        for walk in &mut walks {
            let last = self.turn(walk, rng);
            batch.inputs.extend_from_slice(&walk.stickers);
            batch.moves.push(i64::from(last ^ 1));
            batch.values.push(self.distance.value(walk.turns as u32));
        }
        self.walks = walks;
    }
}

/// A cube that the round game ([`super::rubiks_cube::RoundGame`]), the beam search
/// ([`super::rubiks_beam`]) and `train_rubiks` work with: `S` stickers coloured `0..6`, `P`
/// moves (move `m`'s inverse is `m ^ 1`), quarter turns first and after them the sequences of
/// turns the cube has as moves, if any; and a one-hot input of `I` floats.
pub trait StickerCube<const S: usize, const I: usize, const P: usize>:
    AlphaZeroGame<I, P, 1, Move = CubeMove> + Copy + Send + Sync + 'static
{
    /// Edge length: the cube is `SIZE`×`SIZE`×`SIZE`.
    const SIZE: usize;

    /// The solved cube's stickers.
    fn solved() -> [u8; S];

    /// `stickers` after move `mv`.
    fn turn(stickers: &[u8; S], mv: CubeMove) -> [u8; S];

    /// Move `mv` in notation.
    fn move_name(mv: CubeMove) -> String;

    /// Moves in notation, separated by spaces.
    fn parse_moves(text: &str) -> Result<Vec<CubeMove>, String>;

    /// The cube of `game`.
    fn stickers(game: &Game<Self, 1>) -> [u8; S];

    /// A game on the cube `stickers` with `budget` moves left and every move allowed next.
    fn game(stickers: [u8; S], budget: usize) -> Game<Self, 1>;

    /// [`Self::game`] as a tidy-up game: a cube short of solved is worth its tidiness minus 1
    /// instead of nothing, at every move and when the moves run out
    /// ([`GameRules::standing`](crate::game::GameRules::standing)).
    fn tidy_game(stickers: [u8; S], budget: usize) -> Game<Self, 1>;

    /// The share of the cube's pairs of neighbouring bricks that fit ([`CubeTables::tidiness`]).
    fn tidiness(stickers: &[u8; S]) -> f32 {
        CubeTables::get(Self::SIZE).tidiness(stickers)
    }

    /// The network input of the cube `stickers`: one-hot colours, sticker by sticker (`I = 6 S`),
    /// unless the cube has another.
    fn encode_stickers(stickers: &[u8; S], out: &mut [f32; I]) {
        out.fill(0.0);
        for (i, &color) in stickers.iter().enumerate() {
            out[i * 6 + color as usize] = 1.0;
        }
    }

    /// The cube a network input of [`Self::encode_stickers`] shows.
    fn decode_stickers(input: &[f32; I]) -> [u8; S] {
        std::array::from_fn(|i| (0..6).find(|&color| input[i * 6 + color] > 0.5).expect("one colour per sticker") as u8)
    }

    /// How many moves the cube has: all `P`, unless it has room for more sequences than it was
    /// given ([`SLOTTED_MOVES`]). Its moves are the first ones.
    fn moves() -> usize {
        P
    }

    /// How many of the moves are single quarter turns: the first ones. The others are sequences
    /// of turns.
    fn turns() -> usize {
        P
    }

    /// The quarter turns of move `mv`: one, or those of its sequence.
    fn cost(_mv: CubeMove) -> usize {
        1
    }

    /// `moves` turn by turn: a sequence as its turns.
    fn expand(moves: &[CubeMove]) -> Vec<CubeMove> {
        moves.to_vec()
    }

    /// The solved cube after `depth` random quarter turns, never undoing the last one nor turning
    /// one layer three times in a row (both shorter another way).
    fn scramble(depth: usize, rng: &mut impl Rng) -> [u8; S] {
        Self::scramble_with(&(0..Self::turns() as CubeMove).collect::<Vec<_>>(), depth, rng)
    }

    /// The moves of the layers that turn in every move set of the cube: all moves, unless the
    /// cube also turns the layers that otherwise never turn (see [`move_sets`]).
    fn free_moves() -> Vec<CubeMove> {
        (0..P as CubeMove).collect()
    }

    /// As [`Self::scramble`], with quarter turns out of `moves`.
    fn scramble_with(moves: &[CubeMove], depth: usize, rng: &mut impl Rng) -> [u8; S] {
        let (mut stickers, mut last, mut before) = (Self::solved(), None, None);
        for _ in 0..depth {
            let mv = scramble_turn(moves, last, before, rng);
            stickers = Self::turn(&stickers, mv);
            (before, last) = (last, Some(mv));
        }
        stickers
    }

    /// `moves` in notation, separated by spaces.
    fn format_moves(moves: &[CubeMove]) -> String {
        moves.iter().map(|&mv| Self::move_name(mv)).collect::<Vec<_>>().join(" ")
    }
}

/// The 24 views of a cube: the whole cube turned, its colours renamed so that the solved cube stays
/// the solved cube, and turned once more to where the moves hold it (one layer of every axis never
/// turns). A turn of a cube is one turn of its view, so a view is as far from solved as the cube,
/// while a network reads other stickers: a search that fails on a cube solves a view of it nearly
/// as often as it solves any cube. Not for a cube without a move for the layers that never turn
/// ([`FreeCube4`]): a view may turn one of them.
pub struct CubeViews<const S: usize> {
    /// Where every sticker goes in each of the 24 whole-cube turns, the cube as it is first.
    turns: Vec<[usize; S]>,
    /// The stickers no move moves.
    held: Vec<usize>,
    solved: [u8; S],
}

impl<const S: usize> CubeViews<S> {
    /// The views of a cube.
    pub const COUNT: usize = 24;

    pub fn new<C: StickerCube<S, I, P>, const I: usize, const P: usize>() -> Self {
        let quarter = |turn: fn([i8; 3]) -> [i8; 3]| -> [usize; S] {
            std::array::from_fn(|i| {
                let (pos, normal) = sticker_geometry(C::SIZE, i);
                sticker_index(C::SIZE, turn(pos), turn(normal))
            })
        };
        let quarters = [quarter(|v| [v[2], v[1], -v[0]]), quarter(|v| [v[0], -v[2], v[1]])];
        let mut turns = vec![std::array::from_fn(|i| i)];
        let mut next = 0;
        while next < turns.len() {
            for quarter in &quarters {
                let then = turns[next].map(|to| quarter[to]);
                if !turns.contains(&then) {
                    turns.push(then);
                }
            }
            next += 1;
        }
        assert_eq!(turns.len(), Self::COUNT, "a cube turns 24 ways");
        // The two bytes of a sticker's number as colours: a sticker that stays keeps both.
        let ids = [0, 8].map(|shift| std::array::from_fn::<u8, S, _>(|i| (i >> shift) as u8));
        let stays = |i: usize| ids.iter().all(|ids| (0..C::moves() as CubeMove).all(|mv| C::turn(ids, mv)[i] == ids[i]));
        let held = (0..S).filter(|&i| stays(i)).collect();
        Self { turns, held, solved: C::solved() }
    }

    /// View `view` of the cube `stickers`; view 0 is the cube itself.
    pub fn apply(&self, view: usize, stickers: &[u8; S]) -> [u8; S] {
        let turned = |cube: &[u8; S], to: &[usize; S]| {
            let mut after = [0; S];
            (0..S).for_each(|i| after[to[i]] = cube[i]);
            after
        };
        let to = &self.turns[view];
        let mut colors = [0; 6];
        (0..S).for_each(|i| colors[self.solved[i] as usize] = self.solved[to[i]]);
        let seen = turned(&stickers.map(|color| colors[color as usize]), to);
        let home = |cube: &[u8; S]| self.held.iter().all(|&i| cube[i] == self.solved[i]);
        self.turns.iter().map(|back| turned(&seen, back)).find(home).expect("a cube turns to where the moves hold it")
    }

    /// The moves that solve the cube `stickers`, from `solution`, which solves its view `view`:
    /// move by move the turn of the cube that the view shows as the solution's.
    pub fn solution<C: StickerCube<S, I, P>, const I: usize, const P: usize>(
        &self,
        view: usize,
        stickers: &[u8; S],
        solution: &[CubeMove],
    ) -> Vec<CubeMove> {
        let (mut cube, mut seen) = (*stickers, self.apply(view, stickers));
        let mut moves = Vec::with_capacity(solution.len());
        for &mv in solution {
            seen = C::turn(&seen, mv);
            let shown = |own: &CubeMove| self.apply(view, &C::turn(&cube, *own)) == seen;
            let own = (0..C::moves() as CubeMove).find(shown).expect("a turn of a view is a turn of the cube");
            cube = C::turn(&cube, own);
            moves.push(own);
        }
        moves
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
pub const NO_MOVE: CubeMove = CubeMove::MAX;

/// A cube's move: a quarter turn of a layer or a sequence of them, by its number (see
/// [`StickerCube`]). Two bytes, so that a cube can have more sequences as moves than one byte
/// counts.
pub type CubeMove = u16;

/// A position of the `N`-cube: its stickers, the moves left, the last move (not undone next), and
/// whether the game is a tidy-up game ([`StickerCube::tidy_game`]).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct NCubeState<const S: usize> {
    pub stickers: [u8; S],
    pub remaining_steps: u16,
    pub last_move: CubeMove,
    pub tidy: bool,
}

/// The moves a cube with sequences as moves has room for, at every size: its turns and up to
/// `SLOTTED_MOVES - 6 n` sequences, their images counted (up to 96 a sequence). A network's
/// weights do not depend on it, so it may grow when a cube needs more; every position's policy
/// has so many numbers.
pub const SLOTTED_MOVES: usize = 512;

/// The turns of the `n`-cube whose every layer turns: `6 n`, on the 2×2×2 the six it has.
pub const fn all_turns(n: usize) -> usize {
    if n == 2 { 6 } else { 6 * n }
}

/// The numbers of moves the `n`-cube can have, the usual one first: `6 n` with every layer
/// turning, `6 (n - 1)` without the layers that never turn (see the module's notes on moves),
/// and every layer turning with room for sequences as moves ([`SLOTTED_MOVES`]).
pub const fn move_sets(n: usize) -> [usize; 3] {
    let (free, all) = (6 * (n - 1), 6 * n);
    match n {
        2 => [free, free, free],
        3 => [free, all, SLOTTED_MOVES],
        _ => [all, free, SLOTTED_MOVES],
    }
}

/// The sequences each cube size has as moves where it has room for them, as given.
static SEQUENCES: [OnceLock<Vec<String>>; MAX_SIZE + 1] = [const { OnceLock::new() }; MAX_SIZE + 1];

/// `words` (sequences in notation, as the layers that turn) with their [`images`], as moves of
/// the cube of `base` after its turns; an error if one is no sequence of its turns, has more
/// turns than a network sees ([`SEQUENCE_TURNS`]) or they do not fit the cube's room.
fn sequences_of(base: &CubeTables, words: &[String]) -> Result<Vec<Sequence>, String> {
    let mut sequences = Vec::new();
    for word in words {
        let turns = base.parse(word)?.len();
        if turns > SEQUENCE_TURNS {
            return Err(format!("{word}: {turns} turns, a sequence that is a move has at most {SEQUENCE_TURNS}"));
        }
        if base.n == 2 {
            return Err(format!("{word}: the {n}x{n}x{n} has no sequences as moves", n = base.n));
        }
        sequences.extend(images(base, word));
    }
    let room = SLOTTED_MOVES - base.moves();
    if sequences.len() > room {
        return Err(format!("{} sequences with their images, the {n}x{n}x{n} has room for {room}", sequences.len(), n = base.n));
    }
    Ok(sequences)
}

/// Gives the `n`-cube with room for sequences ([`SLOTTED_MOVES`]) its sequences: `words` in
/// notation, as the layers that turn, each a move together with its [`images`], in this order
/// after the turns. Once per process and before the cube's first use, since everything made
/// for a cube counts on its moves; giving the same again changes nothing.
pub fn set_sequences(n: usize, words: Vec<String>) -> Result<(), String> {
    assert!((2..=MAX_SIZE).contains(&n), "cube size {n} not in 2..={MAX_SIZE}");
    sequences_of(CubeTables::with_moves(n, all_turns(n)), &words)?;
    let given = SEQUENCES[n].get_or_init(|| words.clone());
    if *given == words { Ok(()) } else { Err(format!("the {n}x{n}x{n} already has other sequences: {given:?}")) }
}

/// For tests: the cubes with room for sequences have the ones chosen by hand
/// ([`chosen_words`](super::cube_sequences::chosen_words)), in every test of the process.
#[cfg(test)]
pub(crate) fn with_chosen_sequences() {
    for n in [3, 4] {
        set_sequences(n, super::cube_sequences::chosen_words(n)).expect("sequences of the cube");
    }
}

/// The sequences the `n`-cube with room for them has as moves: those it was given
/// ([`set_sequences`]), none otherwise.
pub fn sequences(n: usize) -> &'static [String] {
    SEQUENCES[n].get_or_init(Vec::new)
}

/// Per sequence of the `n`-cube with room for them ([`sequences`]), in their order: the moves
/// that are the sequence or one of its [`images`].
pub fn sequence_moves(n: usize) -> &'static [std::ops::Range<usize>] {
    static MOVES: [OnceLock<Vec<std::ops::Range<usize>>>; MAX_SIZE + 1] = [const { OnceLock::new() }; MAX_SIZE + 1];
    MOVES[n].get_or_init(|| {
        let base = CubeTables::with_moves(n, all_turns(n));
        let mut next = base.moves();
        let moves = |word: &String| {
            let first = next;
            next += images(base, word).len();
            first..next
        };
        sequences(n).iter().map(moves).collect()
    })
}

/// The usual number of moves of the `n`-cube.
pub const fn move_count(n: usize) -> usize {
    move_sets(n)[0]
}

/// The `N`×`N`×`N` cube with `S = 6 N²` stickers, `P` moves (one of its [`move_sets`]) and `I` inputs: `6 S`
/// (Rust cannot compute these from `N` in a type, so the aliases below spell them out).
#[derive(Clone, Copy, Debug)]
pub struct NCube<const N: usize, const S: usize, const I: usize, const P: usize>;

pub type Cube2 = NCube<2, 24, 144, 6>;
/// The 3×3×3 whose middle layers turn in one move too.
pub type SliceCube3 = NCube<3, 54, 324, 18>;
pub type Cube4 = NCube<4, 96, 576, 24>;
/// The 4×4×4 without the turns of its `D`, `L` and `B` faces.
pub type FreeCube4 = NCube<4, 96, 576, 18>;
pub type Cube5 = NCube<5, 150, 900, 30>;
/// The 3×3×3 of [`SliceCube3`] with room for sequences as moves ([`set_sequences`]).
pub type SequenceCube3 = NCube<3, 54, 324, SLOTTED_MOVES>;
/// The 4×4×4 with room for sequences as moves.
pub type SequenceCube4 = NCube<4, 96, 576, SLOTTED_MOVES>;
/// The 5×5×5 with room for sequences as moves.
pub type SequenceCube5 = NCube<5, 150, 900, SLOTTED_MOVES>;

impl<const N: usize, const S: usize, const I: usize, const P: usize> NCube<N, S, I, P> {
    const SIZES_MATCH: () = {
        assert!(S == 6 * N * N && I == 6 * S);
        let sets = move_sets(N);
        assert!((P == sets[0] || P == sets[1] || P == sets[2]) && P < NO_MOVE as usize);
    };

    fn tables() -> &'static CubeTables {
        let () = Self::SIZES_MATCH;
        CubeTables::with_moves(N, P)
    }
}

/// Legal moves: all but the inverse of the last one and those that take more turns than are
/// left, none once solved or out of moves.
pub struct NCubeMoves {
    next: CubeMove,
    end: CubeMove,
    skip: CubeMove,
    /// The turns left, and what each move takes.
    left: u16,
    costs: &'static [u8],
}

impl Iterator for NCubeMoves {
    type Item = CubeMove;

    fn next(&mut self) -> Option<CubeMove> {
        while self.next < self.end {
            let mv = self.next;
            self.next += 1;
            if mv != self.skip && u16::from(self.costs[mv as usize]) <= self.left {
                return Some(mv);
            }
        }
        None
    }
}

impl<const N: usize, const S: usize, const I: usize, const P: usize> GameRules<1> for NCube<N, S, I, P> {
    type Move = CubeMove;
    type State = NCubeState<S>;
    type MoveIter<'a> = NCubeMoves;

    fn valid_moves(state: &Self::State, _player: PlayerIndex<1>) -> NCubeMoves {
        let over = state.remaining_steps == 0 || state.stickers == Self::solved();
        let skip = if state.last_move == NO_MOVE { NO_MOVE } else { state.last_move ^ 1 };
        let tables = Self::tables();
        let end = if over { 0 } else { tables.moves() };
        NCubeMoves { next: 0, end: end as CubeMove, skip, left: state.remaining_steps, costs: &tables.costs }
    }

    fn apply(state: &Self::State, _player: PlayerIndex<1>, mv: CubeMove) -> Self::State {
        let turns = Self::cost(mv) as u16;
        assert!(state.remaining_steps >= turns, "not enough moves left");
        NCubeState {
            stickers: Self::turn(&state.stickers, mv),
            remaining_steps: state.remaining_steps - turns,
            last_move: mv,
            tidy: state.tidy,
        }
    }

    fn status(state: &Self::State, _current_player: PlayerIndex<1>) -> GameStatus<1> {
        if state.stickers == Self::solved() {
            GameStatus::Terminal([1.0])
        } else if state.remaining_steps == 0 {
            GameStatus::Terminal([Self::standing(state).unwrap_or(0.0)])
        } else {
            GameStatus::Ongoing
        }
    }

    fn standing(state: &Self::State) -> Option<f32> {
        state.tidy.then(|| Self::tables().tidiness(&state.stickers) - 1.0)
    }
}

impl<const N: usize, const S: usize, const I: usize, const P: usize> AlphaZeroGame<I, P, 1> for NCube<N, S, I, P> {
    const SENTINEL_MOVE: CubeMove = NO_MOVE;

    fn move_to_policy_index(mv: CubeMove) -> usize {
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

impl<const N: usize, const S: usize, const I: usize, const P: usize> StickerCube<S, I, P> for NCube<N, S, I, P> {
    const SIZE: usize = N;

    fn solved() -> [u8; S] {
        let () = Self::SIZES_MATCH;
        std::array::from_fn(|i| (i / (N * N)) as u8)
    }

    fn turn(stickers: &[u8; S], mv: CubeMove) -> [u8; S] {
        Self::tables().turn(stickers, mv)
    }

    fn encode_stickers(stickers: &[u8; S], out: &mut [f32; I]) {
        out.fill(0.0);
        for (i, &color) in stickers.iter().enumerate() {
            out[i * 6 + color as usize] = 1.0;
        }
    }

    fn moves() -> usize {
        Self::tables().moves()
    }

    fn turns() -> usize {
        Self::tables().turns()
    }

    fn cost(mv: CubeMove) -> usize {
        Self::tables().cost(mv)
    }

    fn expand(moves: &[CubeMove]) -> Vec<CubeMove> {
        Self::tables().expand(moves).into_iter().map(CubeMove::from).collect()
    }

    fn move_name(mv: CubeMove) -> String {
        Self::tables().move_name(mv)
    }

    fn parse_moves(text: &str) -> Result<Vec<CubeMove>, String> {
        Ok(Self::tables().parse(text)?.into_iter().map(CubeMove::from).collect())
    }

    fn free_moves() -> Vec<CubeMove> {
        Self::tables().free.iter().map(|&mv| CubeMove::from(mv)).collect()
    }

    fn stickers(game: &Game<Self, 1>) -> [u8; S] {
        game.state().stickers
    }

    fn game(stickers: [u8; S], budget: usize) -> Game<Self, 1> {
        let remaining_steps = budget.min(u16::MAX as usize) as u16;
        Game::new(PlayerIndex::P0, NCubeState { stickers, remaining_steps, last_move: NO_MOVE, tidy: false })
    }

    fn tidy_game(stickers: [u8; S], budget: usize) -> Game<Self, 1> {
        let classic = Self::game(stickers, budget);
        Game::new(PlayerIndex::P0, NCubeState { tidy: true, ..*classic.state() })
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
        for mv in 0..12 as CubeMove {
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

    #[test]
    fn only_the_solved_cube_has_every_pair_of_neighbours_fitting() {
        assert_eq!([2, 3, 4, 5].map(|n| CubeTables::get(n).pairs()), [12, 48, 108, 192]);
        assert_eq!(Cube2::tidiness(&Cube2::solved()), 1.0);
        assert_eq!(Cube4::tidiness(&Cube4::solved()), 1.0);
        let fitting = |moves: &str| {
            let moves = SliceCube3::parse_moves(moves).unwrap();
            let turned = moves.iter().fold(SliceCube3::solved(), |s, &mv| SliceCube3::turn(&s, mv));
            (CubeTables::get(3).fitting_pairs(&turned), turned)
        };
        assert_eq!(fitting("").0, 48);
        assert_eq!(fitting("R").0, 40);
        assert_eq!(fitting("2R").0, 32);
        // Two corners twisted in place, 14 turns from solved: tidier than one face turn away,
        // and every turn makes it less tidy.
        let (twisted, cube) = fitting("R U R' U' R U R' U' D U R U' R' U R U' R' D'");
        assert_eq!(twisted, 42);
        assert!((0..18).all(|mv| CubeTables::get(3).fitting_pairs(&SliceCube3::turn(&cube, mv)) < 42));
    }

    #[test]
    fn a_tidy_up_game_is_worth_its_tidiness_short_of_solved() {
        let [u, back, d] = ["U", "U'", "D"].map(|name| SliceCube3::parse_moves(name).unwrap()[0]);
        let turned = SliceCube3::turn(&SliceCube3::solved(), u);
        let (classic, tidy) = (SliceCube3::game(turned, 1), SliceCube3::tidy_game(turned, 1));
        assert_eq!(SliceCube3::standing(classic.state()), None);
        assert_eq!(SliceCube3::standing(tidy.state()), Some(40.0 / 48.0 - 1.0));
        let payoff = |game: Game<SliceCube3, 1>| game.status().payoffs();
        // Out of moves: nothing, or the tidiness minus 1; solved: 1 either way.
        assert_eq!((payoff(classic.apply(d)), payoff(tidy.apply(d))), (Some([0.0]), Some([32.0 / 48.0 - 1.0])));
        assert_eq!((payoff(classic.apply(back)), payoff(tidy.apply(back))), (Some([1.0]), Some([1.0])));
    }

    /// The 2×2×2's size and longest optimal solution are known: 3,674,160 positions, 14 quarter turns.
    #[test]
    #[ignore = "a few seconds in release mode: cargo test --release -- --ignored"]
    fn two_by_two_has_known_size_and_diameter() {
        let depth = cube2_distances();
        assert_eq!(depth.len(), 3_674_160);
        assert_eq!(depth.values().max(), Some(&14));
    }

    /// A cube has 24 views, itself the first; the solved cube looks solved in each; and a solution
    /// of a view, turned back move by move, solves the cube.
    fn views_solve_the_cube<C: StickerCube<S, I, P>, const S: usize, const I: usize, const P: usize>() {
        let views = CubeViews::<S>::new::<C, I, P>();
        let mut rng = SmallRng::seed_from_u64(5);
        let scramble: Vec<CubeMove> = (0..30).map(|_| rng.random_range(0..P as CubeMove)).collect();
        let cube = scramble.iter().fold(C::solved(), |cube, &mv| C::turn(&cube, mv));
        let seen: Vec<[u8; S]> = (0..CubeViews::<S>::COUNT).map(|view| views.apply(view, &cube)).collect();
        assert_eq!(seen[0], cube);
        assert!(seen.iter().enumerate().all(|(i, a)| seen[..i].iter().all(|b| a != b)), "24 different views");
        for (view, seen) in seen.iter().enumerate() {
            assert_eq!(views.apply(view, &C::solved()), C::solved());
            // The scramble undone in the view: the view's move for each of the cube's.
            let (mut own, mut shown, mut solution) = (cube, *seen, Vec::new());
            for &mv in scramble.iter().rev() {
                own = C::turn(&own, mv ^ 1);
                let next = views.apply(view, &own);
                solution.push((0..P as CubeMove).find(|&m| C::turn(&shown, m) == next).expect("one turn of the view"));
                shown = next;
            }
            assert_eq!(shown, C::solved());
            let back = views.solution::<C, I, P>(view, &cube, &solution);
            assert_eq!(back.iter().fold(cube, |cube, &mv| C::turn(&cube, mv)), C::solved(), "view {view}");
        }
    }

    #[test]
    fn a_solution_of_any_view_solves_the_cube() {
        views_solve_the_cube::<Cube2, 24, 144, 6>();
        views_solve_the_cube::<SliceCube3, 54, 324, 18>();
        views_solve_the_cube::<Cube4, 96, 576, 24>();
        views_solve_the_cube::<Cube5, 150, 900, 30>();
        views_solve_the_cube::<crate::games::rubiks_cube::RubiksCube, 54, 324, 12>();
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
        for mv in 0..12u8 {
            let same = slices.parse(&faces.move_name(mv)).unwrap()[0];
            assert_eq!(slices.perms[same as usize], faces.perms[mv as usize]);
        }
        let after = |text: &str| slices.parse(text).unwrap().iter().fold(solved, |cube, &mv| SliceCube3::turn(&cube, mv.into()));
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

    /// Without the layers that never turn, a cube keeps its other moves, in the same order.
    #[test]
    fn leaving_out_the_fixed_layers_keeps_the_other_moves() {
        for n in 2..=7 {
            let (all, free) = (CubeTables::new(n, 6 * n), CubeTables::with_moves(n, 6 * (n - 1)));
            assert_eq!(free.moves(), 6 * (n - 1));
            let kept: Vec<_> = (0..all.moves() as u8).filter(|&mv| free.parse(&all.move_name(mv)).is_ok()).collect();
            let perms = |tables: &CubeTables, moves: &[u8]| -> Vec<Vec<u16>> { moves.iter().map(|&mv| tables.perms[mv as usize].clone()).collect() };
            assert_eq!(perms(&all, &kept), free.perms, "n = {n}");
            assert_eq!((&kept, free.free.len()), (&all.free, free.moves()), "n = {n}");
        }
        assert!(FreeCube4::parse_moves("U 2D' 2L R F 2B").is_ok() && FreeCube4::parse_moves("D").is_err());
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

    #[test]
    fn scramble_walks_label_every_cube_with_the_way_back_and_its_depth() {
        const DEPTH: usize = 5;
        let distance = Distance::Discount(0.9);
        let mut rng = SmallRng::seed_from_u64(4);
        let moves = Cube4::free_moves();
        let mut walks = ScrambleWalks::<Cube4, 96, 576, 24>::new(64, moves.clone(), DEPTH, distance, &mut rng);
        // The batch spelled out is the network's input of its cubes, and a policy with one move.
        let cubes = |batch: &HotBatch| -> Vec<[u8; 96]> {
            let (states, policies) = batch.flat(24);
            assert_eq!((states.len(), policies.len(), batch.values.len()), (64 * 576, 64 * 24, 64));
            assert!(policies.chunks_exact(24).zip(&batch.moves).all(|(policy, &mv)| {
                policy[mv as usize] == 1.0 && policy.iter().sum::<f32>() == 1.0
            }));
            let cubes: Vec<[u8; 96]> = states.as_chunks::<576>().0.iter().map(Cube4::decode_stickers).collect();
            let mut encoded = [0.0; 576];
            for (cube, state) in cubes.iter().zip(states.as_chunks::<576>().0) {
                Cube4::encode_stickers(cube, &mut encoded);
                assert_eq!(&encoded, state);
            }
            cubes
        };
        let mut batch = HotBatch::default();
        walks.fill(&mut batch, &mut rng);
        let (mut before, mut depths) = (cubes(&batch), vec![[0usize; DEPTH + 1]; 64]);
        for _ in 0..3 * DEPTH {
            walks.fill(&mut batch, &mut rng);
            let now = cubes(&batch);
            for (i, (cube, &back)) in now.iter().zip(&batch.moves).enumerate() {
                let back = [back as usize];
                assert!(moves.contains(&(back[0] as CubeMove ^ 1)), "the last turn was one of the scramble's");
                let depth = distance.moves(batch.values[i]).round() as usize;
                assert!((1..=DEPTH).contains(&depth), "depth {depth}");
                depths[i][depth] += 1;
                // The target leads to the cube of the turn before: the solved one after a new start.
                let from = if depth == 1 { Cube4::solved() } else { before[i] };
                assert_eq!(Cube4::turn(cube, back[0] as CubeMove), from, "cube {i} at depth {depth}");
            }
            before = now;
        }
        assert!(depths.iter().all(|seen| seen[1..] == [3; DEPTH]), "every cube was at every depth each round");
    }
    #[test]
    fn sequences_are_moves_that_undo_in_pairs_and_cost_their_turns() {
        /// `lengths`: the turns of the sequences from each first one on, the last such first.
        fn check<C, const S: usize, const I: usize, const P: usize>(sequences: usize, lengths: &[(usize, usize)])
        where
            C: StickerCube<S, I, P>,
        {
            let mut rng = SmallRng::seed_from_u64(5);
            let (turns, all) = (C::turns(), C::moves());
            assert_eq!((turns, all - turns), (6 * C::SIZE, sequences));
            let cube = C::scramble(20, &mut rng);
            for mv in 0..all as CubeMove {
                assert_eq!(C::turn(&C::turn(&cube, mv), mv ^ 1), cube, "move {mv} and its undoing");
                let turned = C::expand(&[mv]).iter().fold(cube, |cube, &turn| C::turn(&cube, turn));
                assert_eq!((turned, C::expand(&[mv]).len()), (C::turn(&cube, mv), C::cost(mv)));
                let length = lengths.iter().find(|(first, _)| usize::from(mv) >= turns + first).map_or(1, |l| l.1);
                assert_eq!(C::cost(mv), length);
            }
            // Every view of the cube has the same moves.
            let views = CubeViews::<S>::new::<C, I, P>();
            let moves: Vec<CubeMove> = (0..all as CubeMove).collect();
            for view in 0..CubeViews::<S>::COUNT {
                assert_eq!(views.solution::<C, I, P>(view, &cube, &moves).len(), all);
            }
        }
        with_chosen_sequences();
        check::<SequenceCube3, 54, 324, SLOTTED_MOVES>(120, &[(24, 8), (0, 10)]);
        check::<SequenceCube4, 96, 576, SLOTTED_MOVES>(144, &[(96, 10), (0, 4)]);
        // The 2x2x2 takes none, and no size takes more than a network sees or the cube has room for.
        assert!(set_sequences(2, vec!["U R U' R'".into()]).is_err());
        assert!(set_sequences(5, vec!["U R U' R' U R U' R' U R U' R'".into()]).is_err());
        assert!(set_sequences(4, vec!["U".into()]).is_err(), "the 4x4x4 has its sequences");
        // Scrambled with turns only: the same cubes as without the sequences.
        let rng = || SmallRng::seed_from_u64(1);
        assert_eq!(SequenceCube3::scramble(100, &mut rng()), SliceCube3::scramble(100, &mut rng()));
        assert_eq!(SequenceCube4::scramble(100, &mut rng()), Cube4::scramble(100, &mut rng()));
        assert_eq!(SequenceCube4::move_name(24), "(2U 2L 2U' 2L')");
        assert_eq!(SequenceCube4::move_name(24 + 96), "(U F L F' 2L' F L' F' 2L U')");
        // A game spends a sequence's turns, and offers none it has no turns left for: with five
        // left the turns and the sequences of four, not those of ten.
        let stickers = SequenceCube4::scramble(20, &mut SmallRng::seed_from_u64(5));
        let state = NCubeState { stickers, remaining_steps: 5, last_move: NO_MOVE, tidy: false };
        assert_eq!(SequenceCube4::valid_moves(&state, PlayerIndex::P0).count(), 120);
        let after = SequenceCube4::apply(&state, PlayerIndex::P0, 24);
        assert_eq!((after.remaining_steps, SequenceCube4::valid_moves(&after, PlayerIndex::P0).count()), (1, 24));
    }

    #[test]
    fn scramble_walks_with_sequences_label_the_undoing_move_and_count_turns() {
        const DEPTH: usize = 12;
        with_chosen_sequences();
        let (distance, mut rng) = (Distance::Discount(0.9), SmallRng::seed_from_u64(9));
        let turns = SequenceCube4::turns() as CubeMove;
        let moves = (0..turns).collect();
        let walks = ScrambleWalks::<SequenceCube4, 96, 576, SLOTTED_MOVES>::new(64, moves, DEPTH, distance, &mut rng);
        // The first two of the cube's three sequences, one twice as often as the other.
        let moves = |word: usize| sequence_moves(4)[word].clone().map(|mv| mv as CubeMove).collect::<Vec<_>>();
        let mut walks = walks.with_sequences(vec![(moves(0), 0.2), (moves(1), 0.1)]);
        let mut batch = HotBatch::default();
        let (mut sequences, mut first, mut positions, mut before) = (0, 0, 0, Vec::new());
        for _ in 0..200 {
            walks.fill(&mut batch, &mut rng);
            let now: Vec<[u8; 96]> = batch.inputs.as_chunks::<96>().0.to_vec();
            for (i, (cube, &back)) in now.iter().zip(&batch.moves).enumerate() {
                let back = [back as usize];
                // The value is that of the walk's quarter turns: a sequence counts as its four.
                let depth = distance.moves(batch.values[i]).round() as usize;
                let cost = SequenceCube4::cost(back[0] as CubeMove);
                assert!((cost..DEPTH + 4).contains(&depth), "depth {depth}");
                // The target leads to the cube of the move before: the solved one after a new start.
                if let Some(before) = before.get(i) {
                    let from = if depth == cost { SequenceCube4::solved() } else { *before };
                    assert_eq!(SequenceCube4::turn(cube, back[0] as CubeMove), from, "cube {i} at depth {depth}");
                }
                sequences += usize::from(cost > 1);
                first += usize::from(sequence_moves(4)[0].contains(&back[0]));
                assert!(back[0] < sequence_moves(4)[1].end, "the third sequence has no share");
                positions += 1;
            }
            before = now;
        }
        let (share, first) = (sequences as f64 / positions as f64, first as f64 / positions as f64);
        assert!((0.27..0.33).contains(&share) && (0.18..0.22).contains(&first), "sequences {share}, the first {first}");
    }

}
