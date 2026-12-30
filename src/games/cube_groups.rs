//! The piece groups of an n-cube and what its moves keep of them, computed from the cube's bricks
//! and moves alone: nothing here knows how a cube is solved.
//!
//! ### Groups
//! A brick is any small cube one can see; a move takes a brick to a place where a brick of the
//! same shape sat. Two bricks are in one group when moves and turns of the whole cube can take one
//! to the other's place ([`PieceGroups`]). No move ever mixes two groups, so a cube is in order
//! exactly when every group is. The whole cube's turns are counted in because a cube here holds
//! one layer of every axis still (see [`super::ncube`]): without them the corner that never moves
//! on an even cube would be a group of its own.
//!
//! ### What the moves keep, per group ([`PieceGroup`])
//! - **Ways to sit**: in how many ways a brick can sit in one place (a corner 3, an edge of the
//!   3×3×3 2, every other brick 1: its place fixes how it sits).
//! - **The sum of the twists**: where bricks sit in several ways, whether every move leaves the
//!   sum of all their twists unchanged; then the last brick's twist follows from the others'.
//! - **Look-alikes**: how many places of the solved cube a brick fits into unnoticed (4 for the
//!   centres of a big cube, 1 otherwise). A cube with two look-alikes swapped is the same cube.
//! - **Parity**: whether a move swaps the group's bricks an odd number of times. Groups whose
//!   parities always change together cannot be odd alone ([`PieceGroups::parity_links`]); a group
//!   with look-alikes hides its parity, since swapping two of them changes it unseen.
//!
//! ### Types
//! A group's type ([`PieceType`]) is where its bricks sit: on how many faces, and whether the
//! other layers are the middle one, one layer twice or two layers. Bigger cubes have more groups
//! but no type beyond these seven; the 7×7×7 is the smallest with all of them.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write;

use super::ncube::{CubeTables, FACE_NORMALS, rotate_cw, sticker_geometry, sticker_index};

/// One of the 48 ways to turn or mirror the whole cube: the axes swapped and reversed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Symmetry {
    axes: [usize; 3],
    signs: [i8; 3],
}

impl Symmetry {
    /// All of them: the cube as it is, its 23 other turns, then the 24 mirror images.
    pub fn all() -> Vec<Self> {
        const AXES: [[usize; 3]; 6] = [[0, 1, 2], [1, 2, 0], [2, 0, 1], [0, 2, 1], [2, 1, 0], [1, 0, 2]];
        let signs = |bits: usize| std::array::from_fn(|i| if bits >> i & 1 == 0 { 1 } else { -1 });
        let mut all: Vec<Self> =
            AXES.iter().flat_map(|&axes| (0..8).map(move |bits| Self { axes, signs: signs(bits) })).collect();
        all.sort_by_key(|symmetry| !symmetry.is_turn());
        all
    }

    /// A turn of the whole cube, not a mirror image.
    pub fn is_turn(&self) -> bool {
        let cyclic = self.axes[1] == (self.axes[0] + 1) % 3;
        (self.signs.iter().product::<i8>() > 0) == cyclic
    }

    fn apply(&self, v: [i8; 3]) -> [i8; 3] {
        std::array::from_fn(|i| self.signs[i] * v[self.axes[i]])
    }

    /// The symmetry that takes every vector where `map` takes it.
    fn of(map: impl Fn([i8; 3]) -> [i8; 3]) -> Self {
        let images = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(map);
        let from = |i: usize| images.iter().position(|image| image[i] != 0).expect("an axis goes to an axis");
        let axes = std::array::from_fn(from);
        Self { axes, signs: std::array::from_fn(|i| images[axes[i]][i]) }
    }

    /// The whole cube turned a quarter turn like move `mv`'s layer.
    pub fn like(tables: &CubeTables, mv: u8) -> Self {
        let axis = FACE_NORMALS[tables.layers[mv as usize / 2].0];
        Self::of(|v| rotate_cw(v, if mv.is_multiple_of(2) { axis } else { axis.map(|a| -a) }))
    }

    /// This symmetry after `first`.
    pub fn after(&self, first: &Self) -> Self {
        Self::of(|v| self.apply(first.apply(v)))
    }

    pub fn inverse(&self) -> Self {
        let mut inverse = *self;
        (0..3).for_each(|i| (inverse.axes[self.axes[i]], inverse.signs[self.axes[i]]) = (i, self.signs[i]));
        inverse
    }

    /// Where every sticker of the `n`-cube goes.
    pub fn stickers(&self, n: usize) -> Vec<u16> {
        let to = |i| {
            let (pos, normal) = sticker_geometry(n, i);
            sticker_index(n, self.apply(pos), self.apply(normal)) as u16
        };
        (0..6 * n * n).map(to).collect()
    }

    /// The move each move becomes: the turn of the layer its layer goes to, the other way round
    /// in a mirror image. `None` where the cube has no move for one of those layers. Moves are
    /// read as turns of their own layer; the move of a layer the cube holds still turns the others
    /// instead, which leaves the whole cube turned (see [`super::cube_paths::Words`]).
    pub fn moves(&self, tables: &CubeTables) -> Option<Vec<u8>> {
        let layer = |face: usize, depth: usize| tables.layers.iter().position(|&l| l == (face, depth));
        (0..tables.moves())
            .map(|mv| {
                let (face, depth) = tables.layers[mv / 2];
                let normal = self.apply(FACE_NORMALS[face]);
                let face = FACE_NORMALS.iter().position(|&f| f == normal).expect("a face normal");
                // A middle layer is counted from one of its two faces only.
                let middle = 2 * depth + 1 == tables.n;
                let (layer, flipped) = match layer(face, depth) {
                    Some(layer) => (layer, false),
                    None => (layer(face ^ 1, depth).filter(|_| middle)?, true),
                };
                let counter = (mv % 2 == 1) ^ !self.is_turn() ^ flipped;
                Some((2 * layer + usize::from(counter)) as u8)
            })
            .collect()
    }
}

/// Where the bricks of a group sit.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PieceType {
    /// On three faces.
    Corner,
    /// On two faces, off the middle.
    Edge,
    /// On two faces, in the middle layer.
    MiddleEdge,
    /// On one face, in the same layer both ways (on the face's diagonals).
    DiagonalCentre,
    /// On one face, in two different layers off the middle: two groups, mirror images.
    ObliqueCentre,
    /// On one face, in the middle layer one way.
    CrossCentre,
    /// On one face, in the middle layer both ways.
    MiddleCentre,
}

impl PieceType {
    pub fn name(self) -> &'static str {
        match self {
            Self::Corner => "corner",
            Self::Edge => "edge",
            Self::MiddleEdge => "middle edge",
            Self::DiagonalCentre => "diagonal centre",
            Self::ObliqueCentre => "oblique centre",
            Self::CrossCentre => "cross centre",
            Self::MiddleCentre => "middle centre",
        }
    }
}

/// The bricks that moves and turns of the whole cube take to one another's places.
pub struct PieceGroup {
    /// `corners`, `edges <layer>` or `centres <layer>,<layer>`, layers counted from the nearer face.
    pub name: String,
    pub kind: PieceType,
    /// Each brick's stickers; a corner's clockwise as seen from outside.
    pub bricks: Vec<Vec<u16>>,
    /// In how many ways a brick can sit in one place.
    pub ways: usize,
    /// Whether every move keeps the sum of the bricks' twists (only where `ways > 1`).
    pub sum_kept: bool,
    /// In how many places of the solved cube a brick fits unnoticed, its own included.
    pub alike: usize,
    /// The layers (1: a face) whose turn swaps the bricks an odd number of times.
    pub odd_layers: Vec<usize>,
    /// Every way a brick of the group can lie in the cube: the places of its stickers, in the
    /// order of the first brick's.
    placements: Vec<Vec<u16>>,
}

/// The piece groups of a cube with one of its move sets.
pub struct PieceGroups {
    pub n: usize,
    pub groups: Vec<PieceGroup>,
    /// The solved cube as it is and turned as a whole the 23 other ways.
    turned: Vec<Vec<u8>>,
    /// Per move, the groups whose bricks it swaps an odd number of times, as bits.
    odd: Vec<u64>,
}

impl PieceGroups {
    pub fn new(tables: &CubeTables) -> Self {
        let n = tables.n;
        let mut at = BTreeMap::<[i8; 3], Vec<u16>>::new();
        (0..6 * n * n).for_each(|i| at.entry(sticker_geometry(n, i).0).or_default().push(i as u16));
        let places: Vec<[i8; 3]> = at.keys().copied().collect();
        let mut bricks: Vec<Vec<u16>> = at.into_values().collect();
        bricks.iter_mut().filter(|brick| brick.len() == 3).for_each(|brick| clockwise(n, brick));
        let mut brick_of = vec![(0, 0); 6 * n * n];
        for (b, brick) in bricks.iter().enumerate() {
            brick.iter().enumerate().for_each(|(slot, &s)| brick_of[s as usize] = (b, slot));
        }

        // Where every sticker goes: in each move, and in each turn of the whole cube.
        let moved = |mv: usize| {
            let mut to = vec![0; 6 * n * n];
            tables.permutation(mv as u8).iter().enumerate().for_each(|(i, &from)| to[from as usize] = i as u16);
            to
        };
        let moves: Vec<Vec<u16>> = (0..tables.moves()).map(moved).collect();
        let turns: Vec<Vec<u16>> = Symmetry::all().iter().filter(|s| s.is_turn()).map(|s| s.stickers(n)).collect();
        let all: Vec<&Vec<u16>> = moves.iter().chain(&turns).collect();
        let reach = |from: Vec<u16>| {
            let (mut seen, mut queue) = (HashSet::from([from.clone()]), vec![from]);
            while let Some(placed) = queue.pop() {
                for to in &all {
                    let next: Vec<u16> = placed.iter().map(|&s| to[s as usize]).collect();
                    if seen.insert(next.clone()) {
                        queue.push(next);
                    }
                }
            }
            seen
        };

        let mut group_of = vec![usize::MAX; bricks.len()];
        let mut members: Vec<Vec<usize>> = Vec::new();
        for first in 0..bricks.len() {
            if group_of[first] == usize::MAX {
                let placed = reach(vec![bricks[first][0]]);
                let group: BTreeSet<usize> = placed.iter().map(|sticker| brick_of[sticker[0] as usize].0).collect();
                group.iter().for_each(|&b| group_of[b] = members.len());
                members.push(group.into_iter().collect());
            }
        }
        // Corners, edges, centres, each from the outer layers inwards.
        let key = |group: &Vec<usize>| (4 - bricks[group[0]].len(), layers(n, places[group[0]]), group[0]);
        members.sort_by_key(key);
        assert!(members.len() <= 64, "the groups' parities are kept as 64 bits");
        members.iter().enumerate().for_each(|(g, group)| group.iter().for_each(|&b| group_of[b] = g));

        let color = |s: u16| s as usize / (n * n);
        let mut names = BTreeMap::<String, usize>::new();
        let mut odd = vec![0u64; moves.len()];
        let mut groups = Vec::with_capacity(members.len());
        for (g, group) in members.iter().enumerate() {
            let first = &bricks[group[0]];
            let ways = reach(vec![first[0]]).len() / group.len();
            let fits = |placed: &&Vec<u16>| placed.iter().zip(first).all(|(&to, &own)| color(to) == color(own));
            let placements = reach(first.clone());
            let alike = placements.iter().filter(fits).count();
            // A brick's twist changes by the slot its first sticker goes to; the changes of all
            // bricks in one move add up to the same whatever sticker counts as a brick's first.
            let slot = |to: &Vec<u16>, b: usize| brick_of[to[bricks[b][0] as usize] as usize].1;
            let twists = |to: &Vec<u16>| group.iter().map(|&b| slot(to, b)).sum::<usize>();
            let sum_kept = ways > 1 && moves.iter().all(|to| twists(to) % ways == 0);
            for (mv, to) in moves.iter().enumerate() {
                let next = |b: usize| brick_of[to[bricks[b][0] as usize] as usize].0;
                odd[mv] |= u64::from((group.len() - count_cycles(group, next)) % 2 == 1) << g;
            }
            let odd_layers: BTreeSet<usize> = tables
                .free
                .iter()
                .filter(|&&mv| odd[mv as usize] >> g & 1 == 1)
                .map(|&mv| tables.layers[mv as usize / 2].1 + 1)
                .collect();
            let (kind, name) = describe(n, places[group[0]]);
            // Oblique centres come as two groups in the same layers, mirror images of each other.
            let twin = names.entry(name.clone()).or_default();
            let oblique = kind == PieceType::ObliqueCentre;
            let name = if oblique { format!("{name} {}", ["a", "b"][*twin % 2]) } else { name };
            *twin += 1;
            groups.push(PieceGroup {
                name,
                kind,
                bricks: group.iter().map(|&b| bricks[b].clone()).collect(),
                ways,
                sum_kept,
                alike,
                odd_layers: odd_layers.into_iter().collect(),
                placements: placements.into_iter().collect(),
            });
        }
        let turned = turns
            .iter()
            .map(|to| {
                let mut colors = vec![0; 6 * n * n];
                (0..6 * n * n).for_each(|i| colors[to[i] as usize] = color(i as u16) as u8);
                colors
            })
            .collect();
        Self { n, groups, turned, odd }
    }

    /// The groups whose bricks move `mv` swaps an odd number of times, as bits.
    pub fn odd(&self, mv: u8) -> u64 {
        self.odd[mv as usize]
    }

    /// Per move, the groups without look-alikes whose bricks it swaps an odd number of times, as
    /// bits: the parities one can see, which a move changes or keeps whatever the cube.
    pub fn seen_odd(&self) -> Vec<u64> {
        let told_apart = self.groups.iter().enumerate().filter(|(_, group)| group.alike == 1);
        let seen = told_apart.fold(0, |bits, (g, _)| bits | 1 << g);
        self.odd.iter().map(|odd| odd & seen).collect()
    }

    /// The groups without look-alikes whose bricks the cube `stickers` has rearranged oddly from
    /// the cube `solved`, as bits: what [`Self::seen_odd`] adds up to over any moves between them.
    pub fn parities(&self, stickers: &[u8], solved: &[u8]) -> u64 {
        let colors = |placed: &[u16], cube: &[u8]| placed.iter().map(|&s| cube[s as usize]).collect::<Vec<u8>>();
        let mut odd = 0;
        for (g, group) in self.groups.iter().enumerate().filter(|(_, group)| group.alike == 1) {
            let place = |placed: &[u16]| group.bricks.iter().position(|brick| brick.contains(&placed[0]));
            let place = |placed: &[u16]| place(placed).expect("a placement lies on a brick's place");
            // A brick shows its colours in the order of some placement on its own place.
            let home = |placed: &Vec<u16>| (colors(placed, solved), place(placed));
            let home: HashMap<Vec<u8>, usize> = group.placements.iter().map(home).collect();
            let mut from = vec![0; group.bricks.len()];
            for placed in &group.placements {
                from[place(placed)] = *home.get(&colors(placed, stickers)).expect("a cube the moves reach");
            }
            let places: Vec<usize> = (0..from.len()).collect();
            odd |= u64::from((from.len() - count_cycles(&places, |b| from[b])) % 2 == 1) << g;
        }
        odd
    }

    /// Per group, the most of its bricks that sit right in one way of holding the whole cube.
    pub fn in_place(&self, stickers: &[u8], counts: &mut [usize]) {
        for (group, count) in self.groups.iter().zip(counts) {
            let right = |held: &Vec<u8>| group.bricks.iter().filter(|brick| sits(brick, stickers, held)).count();
            *count = self.turned.iter().map(right).max().unwrap_or(0);
        }
    }

    /// The fewest bricks out of place in any way of holding the whole cube, and their groups as bits.
    pub fn out_of_place(&self, stickers: &[u8]) -> (usize, u64) {
        let out = |held: &Vec<u8>| {
            let (mut bricks, mut groups) = (0, 0u64);
            for (g, group) in self.groups.iter().enumerate() {
                let wrong = group.bricks.iter().filter(|brick| !sits(brick, stickers, held)).count();
                bricks += wrong;
                groups |= u64::from(wrong > 0) << g;
            }
            (bricks, groups)
        };
        self.turned.iter().map(out).min().expect("a cube turns 24 ways")
    }

    /// Per group, the bricks that do not sit as in the cube `solved`: those that show their own
    /// colours another way round (turned in place, or a look-alike of theirs turned), and the
    /// others, which show another brick's colours.
    pub fn amiss(&self, stickers: &[u8], solved: &[u8]) -> Vec<(usize, usize)> {
        let colors = |brick: &[u16], cube: &[u8]| {
            let mut colors: Vec<u8> = brick.iter().map(|&s| cube[s as usize]).collect();
            colors.sort_unstable();
            colors
        };
        let count = |group: &PieceGroup| {
            let amiss = group.bricks.iter().filter(|brick| !sits(brick, stickers, solved));
            let turned = amiss.clone().filter(|brick| colors(brick, stickers) == colors(brick, solved)).count();
            (turned, amiss.count() - turned)
        };
        self.groups.iter().map(count).collect()
    }

    /// The smallest sets of groups without look-alikes whose parities every move changes
    /// together: an even number of them is odd at any time, so none of a set is odd alone.
    pub fn parity_links(&self) -> Vec<Vec<usize>> {
        let moved = self.odd.iter().fold(0, |any, odd| any | odd);
        let told_apart = |&g: &usize| self.groups[g].alike == 1 && moved >> g & 1 == 1;
        let seen: Vec<usize> = (0..self.groups.len()).filter(told_apart).collect();
        let members = |set: usize| seen.iter().enumerate().filter(move |&(i, _)| set >> i & 1 == 1).map(|(_, &g)| g);
        let bits = |set: usize| members(set).fold(0u64, |bits, g| bits | 1 << g);
        let kept = |set: usize| self.odd.iter().all(|&odd| (odd & bits(set)).count_ones() % 2 == 0);
        let mut links: Vec<usize> = Vec::new();
        for set in (1..1usize << seen.len()).filter(|&set| kept(set)) {
            // In order of the sets as numbers, a set's subsets come before it.
            if links.iter().all(|&smaller| smaller & set != smaller) {
                links.push(set);
            }
        }
        links.iter().map(|&set| members(set).collect()).collect()
    }

    /// The types of the groups.
    pub fn types(&self) -> BTreeSet<PieceType> {
        self.groups.iter().map(|group| group.kind).collect()
    }

    /// The groups as a table, and the parities that go together.
    pub fn table(&self) -> String {
        let mut text = format!(
            "{:<15}{:<17}{:>7}{:>13}{:>12}   {}\n",
            "group", "type", "bricks", "ways to sit", "look alike", "odd under a turn of layer"
        );
        for group in &self.groups {
            let ways = match (group.ways, group.sum_kept) {
                (1, _) => "1".to_string(),
                (ways, true) => format!("{ways}, sum kept"),
                (ways, false) => format!("{ways}, sum free"),
            };
            let odd: Vec<String> = group.odd_layers.iter().map(usize::to_string).collect();
            let odd = if odd.is_empty() { "none".to_string() } else { odd.join(", ") };
            let _ = writeln!(
                text,
                "{:<15}{:<17}{:>7}{:>13}{:>12}   {odd}",
                group.name,
                group.kind.name(),
                group.bricks.len(),
                ways,
                group.alike
            );
        }
        let links: Vec<String> = self
            .parity_links()
            .iter()
            .map(|set| set.iter().map(|&g| self.groups[g].name.as_str()).collect::<Vec<_>>().join(" + "))
            .collect();
        let links = if links.is_empty() { "none".to_string() } else { links.join("; ") };
        let _ = writeln!(text, "odd only together: {links}");
        text
    }
}

/// Whether the brick shows the colours it has in the solved cube `held`.
fn sits(brick: &[u16], stickers: &[u8], held: &[u8]) -> bool {
    brick.iter().all(|&s| stickers[s as usize] == held[s as usize])
}

/// The cycles of `next` on `group`.
fn count_cycles(group: &[usize], next: impl Fn(usize) -> usize) -> usize {
    let (mut seen, mut cycles) = (HashSet::new(), 0);
    for &start in group {
        if seen.insert(start) {
            cycles += 1;
            let mut b = next(start);
            while seen.insert(b) {
                b = next(b);
            }
        }
    }
    cycles
}

/// Orders a corner's three stickers clockwise as seen from outside.
fn clockwise(n: usize, brick: &mut [u16]) {
    let [a, b, c] = [0, 1, 2].map(|i| sticker_geometry(n, brick[i] as usize).1.map(i32::from));
    let cross = [b[1] * c[2] - b[2] * c[1], b[2] * c[0] - b[0] * c[2], b[0] * c[1] - b[1] * c[0]];
    if a[0] * cross[0] + a[1] * cross[1] + a[2] * cross[2] > 0 {
        brick.swap(1, 2);
    }
}

/// The layers of the brick at `pos` that are not a face: each one's number from the nearer face
/// (1: the face) and whether it is the middle layer, the lower number first.
fn layers(n: usize, pos: [i8; 3]) -> Vec<(usize, bool)> {
    let layer = |c: i8| {
        let level = (c + n as i8 - 1) as usize / 2;
        (level.min(n - 1 - level) + 1, 2 * level + 1 == n)
    };
    let mut inner: Vec<(usize, bool)> = pos.iter().map(|&c| layer(c)).filter(|&(number, _)| number > 1).collect();
    inner.sort();
    inner
}

/// The type and the name of the group of the brick at `pos`.
fn describe(n: usize, pos: [i8; 3]) -> (PieceType, String) {
    match layers(n, pos)[..] {
        [] => (PieceType::Corner, "corners".to_string()),
        [(layer, middle)] => (if middle { PieceType::MiddleEdge } else { PieceType::Edge }, format!("edges {layer}")),
        [(a, _), (b, middle)] => {
            let kind = match (a == b, middle) {
                (true, true) => PieceType::MiddleCentre,
                (true, false) => PieceType::DiagonalCentre,
                (false, true) => PieceType::CrossCentre,
                (false, false) => PieceType::ObliqueCentre,
            };
            (kind, format!("centres {a},{b}"))
        }
        _ => unreachable!("a brick one can see sits on a face"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::ncube::move_count;

    fn groups(n: usize, moves: usize) -> PieceGroups {
        PieceGroups::new(CubeTables::with_moves(n, moves))
    }

    fn turned(tables: &CubeTables, stickers: &[u8], mv: u8) -> Vec<u8> {
        tables.permutation(mv).iter().map(|&from| stickers[from as usize]).collect()
    }

    #[test]
    fn a_cube_shows_the_parities_its_moves_added_up_and_what_is_amiss() {
        for (n, moves) in [(3, 18), (4, 24), (5, 30)] {
            let (tables, groups) = (CubeTables::with_moves(n, moves), groups(n, moves));
            let solved: Vec<u8> = (0..6 * n * n).map(|i| (i / (n * n)) as u8).collect();
            let seen_odd = groups.seen_odd();
            assert!(seen_odd.iter().any(|&odd| odd != 0), "{n}: some move is odd");
            let (mut cube, mut odd) = (solved.clone(), 0);
            for step in 0..60 {
                let mv = (step * 7 + step / 5) % moves;
                (cube, odd) = (turned(tables, &cube, mv as u8), odd ^ seen_odd[mv]);
                assert_eq!(groups.parities(&cube, &solved), odd, "{n}: after {} moves", step + 1);
            }
            // One turn of a face: its four corners and the edges beside them show other colours,
            // none its own another way round, and what sits right is not amiss.
            let amiss = groups.amiss(&turned(tables, &solved, 0), &solved);
            assert_eq!(amiss[0], (0, 4), "{n}");
            assert!(amiss.iter().all(|&(own, _)| own == 0), "{n}");
            assert!(groups.amiss(&solved, &solved).iter().all(|&count| count == (0, 0)), "{n}");
        }
        // Two edges flipped in place on the 3x3x3 show their own colours.
        let groups = groups(3, 18);
        let solved: Vec<u8> = (0..54).map(|i| (i / 9) as u8).collect();
        let edges = groups.groups.iter().position(|g| g.bricks[0].len() == 2).unwrap();
        let mut flipped = solved.clone();
        for brick in &groups.groups[edges].bricks[..2] {
            flipped.swap(brick[0] as usize, brick[1] as usize);
        }
        assert_eq!(groups.amiss(&flipped, &solved)[edges], (2, 0));
        assert_eq!(groups.parities(&flipped, &solved), 0);
    }

    #[test]
    fn the_groups_hold_every_brick_once_and_no_move_mixes_them() {
        for (n, moves) in [(2, 6), (3, 12), (3, 18), (4, 18), (4, 24), (5, 30), (6, 36), (7, 42)] {
            let (tables, groups) = (CubeTables::with_moves(n, moves), groups(n, moves));
            let mut group_of = vec![usize::MAX; 6 * n * n];
            for (g, group) in groups.groups.iter().enumerate() {
                for &sticker in group.bricks.iter().flatten() {
                    let before = std::mem::replace(&mut group_of[sticker as usize], g);
                    assert_eq!(before, usize::MAX, "{n}: a sticker in two groups");
                }
            }
            assert!(group_of.iter().all(|&g| g != usize::MAX), "{n}: every sticker is in a group");
            for mv in 0..tables.moves() as u8 {
                let stays = |(i, &from): (usize, &u16)| group_of[i] == group_of[from as usize];
                assert!(tables.permutation(mv).iter().enumerate().all(stays), "{n}: move {mv} mixes groups");
            }
        }
    }

    #[test]
    fn the_small_cubes_have_the_groups_one_knows() {
        let shape = |n, moves| -> Vec<(String, usize, usize, bool, usize)> {
            let of = |g: &PieceGroup| (g.name.clone(), g.bricks.len(), g.ways, g.sum_kept, g.alike);
            groups(n, moves).groups.iter().map(of).collect()
        };
        let group = |name: &str, bricks, ways, sum_kept, alike| (name.to_string(), bricks, ways, sum_kept, alike);
        assert_eq!(shape(2, 6), [group("corners", 8, 3, true, 1)]);
        let corners = || group("corners", 8, 3, true, 1);
        let three = [corners(), group("edges 2", 12, 2, true, 1), group("centres 2,2", 6, 1, false, 1)];
        assert_eq!(shape(3, 12), three);
        assert_eq!(shape(3, 18), three);
        let four = [corners(), group("edges 2", 24, 1, false, 1), group("centres 2,2", 24, 1, false, 4)];
        assert_eq!(shape(4, 24), four);
        assert_eq!(shape(4, 18), four);
    }

    #[test]
    fn parities_go_together_as_on_the_cubes_one_knows() {
        let links = |n| -> Vec<Vec<String>> {
            let groups = groups(n, move_count(n));
            let names = |set: &Vec<usize>| set.iter().map(|&g| groups.groups[g].name.clone()).collect();
            groups.parity_links().iter().map(names).collect()
        };
        // On the 3x3x3 two corners cannot be swapped without two edges; the 4x4x4 has no such tie.
        assert_eq!(links(3), [["corners", "edges 2"]]);
        assert!(links(4).is_empty());
        assert_eq!(links(5), [["corners", "edges 3"]]);
        assert_eq!(groups(4, 24).groups[1].odd_layers, [2]);
    }

    #[test]
    fn no_type_of_group_is_new_beyond_the_seven_cube() {
        let types = |n| groups(n, move_count(n)).types();
        assert_eq!(types(7).len(), 7);
        assert_eq!(types(6).len(), 4);
        for n in 8..=crate::games::ncube::MAX_SIZE {
            assert_eq!(types(n), types(if n % 2 == 0 { 6 } else { 7 }), "{n}");
        }
        // One type, one shape: what the moves keep of a group is the same at every size.
        let mut shapes = BTreeMap::new();
        for n in 2..=11 {
            for group in &groups(n, move_count(n)).groups {
                let shape = (group.bricks.len(), group.ways, group.sum_kept, group.alike);
                assert_eq!(*shapes.entry(group.kind).or_insert(shape), shape, "{n}: {}", group.name);
            }
        }
    }

    #[test]
    fn bricks_are_counted_however_the_cube_is_held() {
        let (tables, groups) = (CubeTables::get(4), groups(4, 24));
        let solved: Vec<u8> = (0..96).map(|i| (i / 16) as u8).collect();
        assert_eq!(groups.out_of_place(&solved), (0, 0));
        // `D` is a layer the 4x4x4 holds still: its move turns the three others, yet takes no
        // more bricks out of place than `U`.
        let [u, d] = ["U", "D"].map(|mv| groups.out_of_place(&turned(tables, &solved, tables.parse(mv).unwrap()[0])));
        assert_eq!(u, (12, 0b011));
        assert_eq!(d, u);
        let mut counts = [0; 3];
        groups.in_place(&turned(tables, &solved, tables.parse("2R").unwrap()[0]), &mut counts);
        assert_eq!(counts, [8, 20, 16]);
    }

    #[test]
    fn a_symmetry_keeps_what_a_sequence_of_moves_does() {
        // Letter by letter this holds where the layers held still go to layers held still: the
        // middle layers of an odd cube.
        for n in [3, 5] {
            let (tables, groups) = (CubeTables::get(n), groups(n, move_count(n)));
            let solved: Vec<u8> = (0..6 * n * n).map(|i| (i / (n * n)) as u8).collect();
            let cube = |moves: &[u8]| moves.iter().fold(solved.clone(), |cube, &mv| turned(tables, &cube, mv));
            let after = |moves: &[u8]| groups.out_of_place(&cube(moves)).0;
            let word: Vec<u8> = (0..9).map(|i| ((i * 7 + 3) * (i + 2) % tables.moves()) as u8).collect();
            let maps: Vec<Vec<u8>> = Symmetry::all().iter().filter_map(|s| s.moves(tables)).collect();
            assert_eq!(maps.len(), 48, "{n}: every layer has a move");
            for map in &maps {
                let mapped: Vec<u8> = word.iter().map(|&mv| map[mv as usize]).collect();
                assert_eq!(after(&mapped), after(&word), "{n}");
            }
        }
        // Without moves for the layers held still, only the symmetries that keep those layers remain.
        let free = Symmetry::all().iter().filter_map(|s| s.moves(CubeTables::with_moves(4, 18))).count();
        assert_eq!(free, 6);
        for symmetry in Symmetry::all() {
            assert_eq!(symmetry.after(&symmetry.inverse()), Symmetry::all()[0]);
        }
    }
}
