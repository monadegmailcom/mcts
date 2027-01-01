//! Short sequences of moves that change few bricks: which exist on a cube, and which a search
//! finds.
//!
//! A sequence is known here by its *effect*, the colours the solved cube shows after it, and two
//! sequences with one effect are one: where bricks look alike (the centres of a colour from the
//! 4×4×4 on), which of them sits where does not count. Effects that are images of one another
//! (the cube turned or mirrored as a whole, and where no bricks look alike the sequence undone)
//! are one *kind*. A sequence has two numbers: `k`, its moves,
//! and `D`, the bricks it takes out of place however the cube is held after it.
//!
//! [`Sequences`] answers three questions, none with knowledge of the cube beyond its moves:
//!
//! - **What can exist** ([`Sequences::possible`]): every arrangement of up to `limit` bricks out
//!   of place is tried, and kept if the moves can reach it. That is decided by a stabilizer chain
//!   of the group the moves generate (Schreier–Sims), which works for any puzzle of moves; where
//!   bricks look alike, of the moves together with the swaps of two such bricks, which nobody
//!   sees.
//! - **What every short sequence does** ([`Sequences::all`]): all sequences up to a length, so
//!   the effects with a shortest sequence up to there are complete.
//! - **What commutators reach** ([`Sequences::commutators`], [`Sequences::with_setups`]):
//!   `A B A' B'` for short `A` and `B`, between a setup and its undoing. Where `A` and `B` share
//!   few bricks, the rest of the cube returns, and a setup changes which bricks, not how many.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};
use std::fmt::Write;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::cube_groups::{PieceGroup, PieceGroups, PieceType, Symmetry};
use super::cube_paths::Words;
use super::ncube::{CubeTables, FACE_NORMALS};

/// What a sequence does to the stickers: sticker `i` of the cube after it is sticker `effect[i]`
/// of the cube before.
pub type Effect = Vec<u16>;

/// The colours a cube shows, sticker by sticker: what a sequence does as far as one sees.
pub type Colors = Vec<u8>;

/// The effect of `first`, then `second`.
fn then(first: &[u16], second: &[u16]) -> Effect {
    second.iter().map(|&i| first[i as usize]).collect()
}

fn undone(effect: &[u16]) -> Effect {
    let mut back = vec![0; effect.len()];
    effect.iter().enumerate().for_each(|(i, &from)| back[from as usize] = i as u16);
    back
}

fn changes_nothing(effect: &[u16]) -> bool {
    effect.iter().enumerate().all(|(i, &from)| i == from as usize)
}

/// `word` undone: its moves the other way round, each the other way.
pub fn undo(word: &[u8]) -> Vec<u8> {
    word.iter().rev().map(|&mv| mv ^ 1).collect()
}

/// `word` without a move next to its undoing, and with one move the other way for three alike.
pub fn shortened(word: &[u8]) -> Vec<u8> {
    let mut short: Vec<u8> = Vec::with_capacity(word.len());
    for &mv in word {
        short.push(mv);
        loop {
            let n = short.len();
            if n >= 2 && short[n - 1] == short[n - 2] ^ 1 {
                short.truncate(n - 2);
            } else if n >= 3 && short[n - 1] == short[n - 2] && short[n - 2] == short[n - 3] {
                short.truncate(n - 3);
                short.push(mv ^ 1);
            } else {
                break;
            }
        }
    }
    short
}

/// One point of a stabilizer chain: the effects of this level keep the points of the levels
/// before it, and `reach[q]` is one of them that takes `point` to `q`.
struct Level {
    point: usize,
    orbit: Vec<usize>,
    reach: Vec<Option<(Effect, Effect)>>,
    generators: Vec<Effect>,
}

/// A stabilizer chain of the group that some effects generate (Schreier–Sims): it tells whether
/// an effect is one the generators can make.
struct Chain {
    levels: Vec<Level>,
}

impl Chain {
    fn new(generators: &[Effect]) -> Self {
        let mut chain = Self { levels: Vec::new() };
        let mut waiting: Vec<Effect> = generators.to_vec();
        while let Some(effect) = waiting.pop() {
            let (rest, level) = chain.sift(effect, 0);
            if !changes_nothing(&rest) {
                chain.add(rest, level, &mut waiting);
            }
        }
        chain
    }

    /// What is left of `effect` once the levels from `from` on have taken their part of it, and
    /// the level that could not take its part (the number of levels: all could).
    fn sift(&self, mut effect: Effect, from: usize) -> (Effect, usize) {
        for (index, level) in self.levels.iter().enumerate().skip(from) {
            match &level.reach[effect[level.point] as usize] {
                Some((_, back)) => effect = then(back, &effect),
                None => return (effect, index),
            }
        }
        (effect, self.levels.len())
    }

    /// Adds `generator`, which keeps the points of the levels before `level` and changes
    /// something, to the levels up to that one. What the later levels must then be able to make
    /// is added to `waiting`.
    fn add(&mut self, generator: Effect, level: usize, waiting: &mut Vec<Effect>) {
        let size = generator.len();
        if level == self.levels.len() {
            let point = (0..size).find(|&i| generator[i] as usize != i).expect("an effect that changes something");
            let mut reach = vec![None; size];
            let same: Effect = (0..size as u16).collect();
            reach[point] = Some((same.clone(), same));
            self.levels.push(Level { point, orbit: vec![point], reach, generators: Vec::new() });
        }
        for this in &mut self.levels[..=level] {
            let (known, last) = (this.orbit.len(), this.generators.len());
            this.generators.push(generator.clone());
            let mut next = 0;
            while next < this.orbit.len() {
                let from = this.orbit[next];
                for generator in &this.generators {
                    let to = generator[from] as usize;
                    if this.reach[to].is_none() {
                        let there = then(generator, &this.reach[from].as_ref().expect("a point of the orbit").0);
                        let back = undone(&there);
                        this.reach[to] = Some((there, back));
                        this.orbit.push(to);
                    }
                }
                next += 1;
            }
            // Every way round from the point back to it must be made by the later levels: the
            // ways that are new go through the new generator or through a new point.
            for (at, &from) in this.orbit.iter().enumerate() {
                for generator in &this.generators[if at < known { last } else { 0 }..] {
                    let there = &this.reach[from].as_ref().expect("a point of the orbit").0;
                    let back = &this.reach[generator[from] as usize].as_ref().expect("the orbit is closed").1;
                    waiting.push(then(back, &then(generator, there)));
                }
            }
        }
    }

    fn contains(&self, effect: &[u16]) -> bool {
        changes_nothing(&self.sift(effect.to_vec(), 0).0)
    }

    /// The number of effects the generators can make is the product of these numbers.
    fn orbits(&self) -> Vec<usize> {
        self.levels.iter().map(|level| level.orbit.len()).collect()
    }

    /// The number of effects the generators can make, rounded.
    fn order(&self) -> f64 {
        self.orbits().iter().map(|&orbit| orbit as f64).product()
    }
}

/// A sequence of turns that a cube has as one move ([`CubeTables::sequences`]).
#[derive(Clone, Debug, PartialEq)]
pub struct Sequence {
    /// Its turns, as the layers that turn (see [`Words`]).
    pub turns: Vec<u8>,
    /// The cube's own moves that do it, one after the other.
    pub moves: Vec<u8>,
}

/// The sequence `text` (in notation, as the layers that turn) with its images: the cube turned
/// and mirrored as a whole every way, one sequence per effect on the stickers, each followed by
/// its undoing.
pub fn images(tables: &CubeTables, text: &str) -> Vec<Sequence> {
    let survey = Sequences::new(tables, Some(usize::MAX));
    let word = tables.parse(text).expect("a sequence in notation");
    let made = |turns: Vec<u8>| {
        let moves = survey.words.moves(&turns);
        let effect = survey.effect(&moves);
        (Sequence { turns, moves }, effect)
    };
    let (mut seen, mut sequences) = (std::collections::HashSet::new(), Vec::new());
    for symmetry in Symmetry::all() {
        let to = symmetry.moves(tables).expect("a cube whose every layer turns");
        let image: Vec<u8> = word.iter().map(|&mv| to[mv as usize]).collect();
        let ((sequence, effect), (back, undoing)) = (made(image.clone()), made(undo(&image)));
        if seen.contains(&effect) {
            continue;
        }
        assert!(undoing == undone(&effect) && undoing != effect, "a sequence's undoing is that of its turns undone");
        seen.extend([effect, undoing]);
        sequences.extend([sequence, back]);
    }
    sequences
}

/// The sequences chosen by hand as moves, before a run chose its own
/// (`docs/playbooks/cube-ladder-plan.md`, section 22), in notation; each is a move with its
/// [`images`]:
///
/// - the 3×3×3 with its middle layers: three edges of one middle layer in a cycle, two of them
///   flipped (10 turns, 24 images), and the commonest cycle of three edges that leaves a middle
///   layer (8 turns, 96 images): where searches ended that had single turns alone;
/// - the 4×4×4: the two commutators of two inner layers, two cycles of three centres each (4
///   turns, 48 images each), and the first of the 3×3×3's on its outer edges (10 turns, 48
///   images).
pub fn chosen_words(n: usize) -> Vec<String> {
    let words: &[&str] = match n {
        3 => &["U L F L' 2F' L F' L' 2F U'", "L' U L 2U L' U' L 2U'"],
        4 => &["2U 2L 2U' 2L'", "2U 2L' 2U' 2L", "U F L F' 2L' F L' F' 2L U'"],
        _ => &[],
    };
    words.iter().map(|word| word.to_string()).collect()
}

/// Sequences for a cube of any size from two templates with layer numbers, one per piece group
/// (see [`PieceGroups`]) that has inner layers, in notation; each to be a move with its
/// [`images`]. For the 4×4×4 they are the ones chosen by hand ([`chosen_words`]).
///
/// - Centres where layers `i ≤ j` cross: `jU iL jU' iL'`, two cycles of three of them, and its
///   mirror form `jU iL' jU' iL` where that is another kind (not with the middle layer of an odd
///   cube, and two middle layers cross at the centres that never move).
/// - Edges of layer `i`: `U F L F' iL' F L' F' iL U'`, a cycle of three.
///
/// Corners have none: turns alone place them. An odd cube names its middle layer from the
/// other side, turned the other way.
pub fn family_words(n: usize) -> Vec<String> {
    let middle = |i: usize| n % 2 == 1 && i == n.div_ceil(2);
    let back = |back: bool| if back { "'" } else { "" };
    let left = |i: usize, b: bool| if middle(i) { format!("{i}R{}", back(!b)) } else { format!("{i}L{}", back(b)) };
    let mut words = Vec::new();
    for j in 2..=n.div_ceil(2) {
        for i in (2..=j).filter(|&i| !middle(i)) {
            words.push(format!("{j}U {} {j}U' {}", left(i, false), left(i, true)));
            if !middle(j) {
                words.push(format!("{j}U {} {j}U' {}", left(i, true), left(i, false)));
            }
        }
    }
    words.extend((2..=n.div_ceil(2)).map(|i| format!("U F L F' {} F L' F' {} U'", left(i, true), left(i, false))));
    words
}

/// The sequences a search found, by effect: the shortest sequence of each, of several the first
/// in order.
pub type Found = HashMap<Colors, Vec<u8>>;

/// Sequences by what they do to the stickers: the shortest of each, of several the first in
/// order. Where bricks look alike, several of them show the same.
pub type Made = HashMap<Effect, Vec<u8>>;

fn shorter(word: &[u8], known: Option<&Vec<u8>>) -> bool {
    known.is_none_or(|known| (word.len(), word) < (known.len(), known.as_slice()))
}

fn keep_shorter(found: &mut Found, colors: &[u8], word: &[u8]) {
    if shorter(word, found.get(colors)) {
        found.insert(colors.to_vec(), word.to_vec());
    }
}

/// Runs `work` for every index below `count` on all cores, each thread with a result of its own.
fn on_all_cores<R: Send + Default>(count: usize, work: impl Fn(usize, &mut R) + Sync) -> Vec<R> {
    let (next, results) = (AtomicUsize::new(0), Mutex::new(Vec::new()));
    std::thread::scope(|scope| {
        for _ in 0..std::thread::available_parallelism().map_or(1, |n| n.get()) {
            scope.spawn(|| {
                let mut result = R::default();
                loop {
                    let index = next.fetch_add(1, Ordering::Relaxed);
                    if index >= count {
                        break;
                    }
                    work(index, &mut result);
                }
                results.lock().unwrap_or_else(|e| e.into_inner()).push(result);
            });
        }
    });
    results.into_inner().unwrap_or_else(|e| e.into_inner())
}

/// Every choice of `count` of the numbers below `n`, each in rising order.
fn subsets(n: usize, count: usize) -> Vec<Vec<usize>> {
    if count == 0 {
        return vec![Vec::new()];
    }
    let with = |last: usize| subsets(last, count - 1).into_iter().map(move |mut chosen| (chosen.push(last), chosen).1);
    (count - 1..n).flat_map(with).collect()
}

/// Every order of the numbers below `count`.
fn orders(count: usize) -> Vec<Vec<usize>> {
    if count == 0 {
        return vec![Vec::new()];
    }
    let with = |order: Vec<usize>| {
        (0..count).map(move |at| {
            let mut longer = order.clone();
            longer.insert(at, count - 1);
            longer
        })
    };
    orders(count - 1).into_iter().flat_map(with).collect()
}

/// One kind of effect: what it changes, how many effects are of the kind, and the shortest
/// sequences found for it.
#[derive(Clone, Debug, Default)]
pub struct Kind {
    /// The bricks out of place.
    pub bricks: usize,
    /// What changes, per piece group: cycles of bricks and bricks twisted in place.
    pub what: String,
    /// The effects of this kind that can exist.
    pub effects: usize,
    /// Per search of [`SEARCHES`] its shortest sequence of this kind, if it has one.
    pub shortest: [Option<Vec<u8>>; 3],
}

/// The searches a survey compares: every sequence up to a length, the commutators between a setup
/// and its undoing, and two of those in a row.
pub const SEARCHES: [&str; 3] = ["every sequence tried", "commutators with setups", "two of them in a row"];

/// The survey of a cube's sequences that change at most `limit` bricks.
pub struct Sequences<'a> {
    tables: &'a CubeTables,
    pub groups: PieceGroups,
    pub words: Words<'a>,
    /// The effect of every move.
    moves: Vec<Effect>,
    /// Where each of the 48 symmetries takes every sticker, the 24 turns of the whole cube first.
    symmetries: Vec<Vec<u16>>,
    /// The solved cube's colours in each of its 24 turns.
    held: Vec<Vec<u8>>,
    /// Per way of holding the cube, where each sticker of the solved cube is.
    back: Vec<Effect>,
    /// Every brick: its group and its stickers.
    bricks: Vec<(usize, Vec<u16>)>,
    /// Per sticker its brick.
    brick_of: Vec<usize>,
    /// Whether some bricks look alike.
    alike: bool,
    /// The bricks one turn takes out of place, and the most that count as few.
    pub turn: usize,
    pub limit: usize,
}

impl<'a> Sequences<'a> {
    /// The survey of sequences that change at most `limit` bricks (`None`: half of what one turn
    /// changes).
    pub fn new(tables: &'a CubeTables, limit: Option<usize>) -> Self {
        let n = tables.n;
        let groups = PieceGroups::new(tables);
        let moves: Vec<Effect> = (0..tables.moves() as u8).map(|mv| tables.permutation(mv).to_vec()).collect();
        let symmetries: Vec<Vec<u16>> = Symmetry::all().iter().map(|symmetry| symmetry.stickers(n)).collect();
        let back: Vec<Effect> = symmetries[..24].iter().map(|to| undone(to)).collect();
        let held = back.iter().map(|back| back.iter().map(|&from| (from as usize / (n * n)) as u8).collect()).collect();
        let of = |(g, group): (usize, &PieceGroup)| group.bricks.clone().into_iter().map(move |brick| (g, brick));
        let bricks: Vec<(usize, Vec<u16>)> = groups.groups.iter().enumerate().flat_map(of).collect();
        let mut brick_of = vec![0; 6 * n * n];
        for (b, (_, brick)) in bricks.iter().enumerate() {
            brick.iter().for_each(|&s| brick_of[s as usize] = b);
        }
        let (words, alike) = (Words::new(tables), groups.groups.iter().any(|group| group.alike > 1));
        let mut survey =
            Self { tables, groups, words, moves, symmetries, held, back, bricks, brick_of, alike, turn: 0, limit: 0 };
        let after = |mv: &Effect| survey.disturbance(mv, usize::MAX).expect("no limit").0;
        survey.turn = survey.moves.iter().map(after).min().expect("a cube has moves");
        survey.limit = limit.unwrap_or(survey.turn / 2);
        survey
    }

    /// The effect of `word` on the solved cube.
    pub fn effect(&self, word: &[u8]) -> Effect {
        let same: Effect = (0..self.brick_of.len() as u16).collect();
        word.iter().fold(same, |effect, &mv| then(&effect, &self.moves[mv as usize]))
    }

    /// The colours the solved cube shows after `effect`.
    pub fn colors(&self, effect: &[u16]) -> Colors {
        let colors = self.tables.n * self.tables.n;
        effect.iter().map(|&from| (from as usize / colors) as u8).collect()
    }

    /// The fewest bricks out of place in any way of holding the whole cube, and that way; `None`
    /// if more than `limit` in every way. `in_place` says whether a sticker is, held that way.
    fn fewest(&self, limit: usize, in_place: impl Fn(usize, u16) -> bool) -> Option<(usize, usize)> {
        let (mut best, mut bound) = (None, limit);
        for way in 0..self.held.len() {
            let mut out = 0;
            for (_, brick) in &self.bricks {
                out += usize::from(!brick.iter().all(|&s| in_place(way, s)));
                if out > bound {
                    break;
                }
            }
            if out <= bound {
                best = Some((out, way));
                match out.checked_sub(1) {
                    Some(less) => bound = less,
                    None => break,
                }
            }
        }
        best
    }

    /// The fewest bricks `effect` shows out of place in any way of holding the whole cube, and
    /// that way; `None` if more than `limit` in every way.
    pub fn disturbance(&self, effect: &[u16], limit: usize) -> Option<(usize, usize)> {
        let colors = self.tables.n * self.tables.n;
        self.fewest(limit, |way, s| (effect[s as usize] as usize / colors) as u8 == self.held[way][s as usize])
    }

    /// Whether `effect` moves no more than `limit` bricks, those that look like another counted
    /// too. No setup changes that number, as it may change how many of them one sees.
    fn moves_few(&self, effect: &[u16]) -> bool {
        self.fewest(self.limit, |way, s| effect[s as usize] == self.back[way][s as usize]).is_some()
    }

    /// The kind of `effect`: the first in order of what its images show, the cube turned and
    /// mirrored as a whole every way and then held every way (a cube that holds a corner still
    /// shows an effect on that corner as all the rest turned). Where no bricks look alike, the
    /// images of its undoing belong to the kind too; where some do, what the undoing shows
    /// depends on which of them sits where.
    pub fn kind(&self, effect: &[u16]) -> Colors {
        let back = undone(effect);
        let colors = self.tables.n * self.tables.n;
        let mut first: Option<Colors> = None;
        let mut image = vec![0; effect.len()];
        for effect in [effect, back.as_slice()].into_iter().take(if self.alike { 1 } else { 2 }) {
            for to in &self.symmetries {
                for held in &self.symmetries[..24] {
                    for (i, &from) in effect.iter().enumerate() {
                        image[held[to[i] as usize] as usize] = (to[from as usize] as usize / colors) as u8;
                    }
                    if first.as_ref().is_none_or(|first| image < *first) {
                        first = Some(image.clone());
                    }
                }
            }
        }
        first.expect("the cube as it is")
    }

    /// The bricks `effect` takes out of place, and what it does with them per piece group: the
    /// cycles in which bricks change places, and the bricks turned where they are.
    pub fn describe(&self, effect: &[u16]) -> (usize, String) {
        let (out, way) = self.disturbance(effect, usize::MAX).expect("no limit");
        // In this way of holding the cube, the sticker at `i` belongs at `home(i)`.
        let home = |i: u16| self.symmetries[way][effect[i as usize] as usize];
        let mut cycles = BTreeMap::<(usize, usize, bool), usize>::new();
        let mut seen = vec![false; self.bricks.len()];
        for start in 0..self.bricks.len() {
            if seen[start] {
                continue;
            }
            let first = self.bricks[start].1[0];
            let (mut sticker, mut length) = (home(first), 1);
            while self.brick_of[sticker as usize] != start {
                seen[self.brick_of[sticker as usize]] = true;
                (sticker, length) = (home(sticker), length + 1);
            }
            let turned = sticker != first;
            if length > 1 || turned {
                *cycles.entry((self.bricks[start].0, length, turned)).or_default() += 1;
            }
        }
        let mut parts = BTreeMap::<usize, Vec<String>>::new();
        for ((group, length, turned), count) in cycles {
            let (turn, turned_in_place) = match self.groups.groups[group].bricks[0].len() {
                2 => ("flip", "flipped"),
                _ => ("twist", "twisted"),
            };
            let times = if count > 1 { format!("{count} × ") } else { String::new() };
            let part = match (length, turned) {
                (1, _) => format!("{count} {turned_in_place}"),
                (2, false) => format!("{times}swap"),
                (2, true) => format!("{times}swap with a {turn}"),
                (_, false) => format!("{times}{length}-cycle"),
                (_, true) => format!("{times}{length}-cycle with a {turn}"),
            };
            parts.entry(group).or_default().push(part);
        }
        // A kind holds an effect's mirror images too, and those lie in the mirrored group: the two
        // groups of oblique centres go by one name here.
        let name = |group: usize| {
            let group = &self.groups.groups[group];
            let twin = if group.kind == PieceType::ObliqueCentre { group.name.rsplit_once(' ') } else { None };
            twin.map_or(group.name.as_str(), |(name, _)| name)
        };
        let of = |(group, parts): (usize, Vec<String>)| format!("{} {}", name(group), parts.join(", "));
        (out, parts.into_iter().map(of).collect::<Vec<_>>().join("; "))
    }

    fn axis(&self, mv: u8) -> usize {
        let normal = FACE_NORMALS[self.tables.layers[mv as usize / 2].0];
        normal.iter().position(|&part| part != 0).expect("a face has a normal")
    }

    /// Whether `mv` may come after `word` in a search of all sequences: not the undoing of the
    /// last move, a move twice only clockwise and never three times, and of turns of one axis in
    /// a row (which do the same in any order) the layers in order.
    fn follows(&self, word: &[u8], mv: u8) -> bool {
        let Some(&last) = word.last() else { return true };
        if mv / 2 == last / 2 {
            return mv == last && mv.is_multiple_of(2) && (word.len() < 2 || word[word.len() - 2] != mv);
        }
        self.axis(mv) != self.axis(last) || mv > last
    }

    /// Tries `word` and every sequence that begins with it, up to `longest` moves, and keeps
    /// those that change 1 to `limit` bricks. The sequences of exactly `longest` moves are added
    /// to `stems`, if given.
    #[allow(clippy::too_many_arguments)]
    fn search(
        &self,
        word: &mut Vec<u8>,
        effect: &[u16],
        (longest, limit): (usize, usize),
        found: &mut Found,
        tried: &mut [u64],
        stems: &mut Option<Vec<Vec<u8>>>,
    ) {
        tried[word.len()] += 1;
        if !word.is_empty() {
            match self.disturbance(effect, limit) {
                // The solved cube again: every longer sequence is one of the shorter ones.
                Some((0, _)) => return,
                Some(_) => keep_shorter(found, &self.colors(effect), word),
                None => {}
            }
        }
        if word.len() == longest {
            stems.iter_mut().for_each(|stems| stems.push(word.clone()));
            return;
        }
        for mv in 0..self.moves.len() as u8 {
            if self.follows(word, mv) {
                word.push(mv);
                self.search(word, &then(effect, &self.moves[mv as usize]), (longest, limit), found, tried, stems);
                word.pop();
            }
        }
    }

    /// Every sequence of up to `longest` moves, one per effect where [`Self::follows`] can tell:
    /// the effects that change 1 to `limit` bricks with the shortest sequence of each, and the
    /// sequences tried per length.
    pub fn all(&self, longest: usize) -> (Found, Vec<u64>) {
        let start = longest.min(2);
        let (mut found, mut tried, mut stems) = (Found::new(), vec![0; longest + 1], Some(Vec::new()));
        self.search(&mut Vec::new(), &self.effect(&[]), (start, self.limit), &mut found, &mut tried, &mut stems);
        let stems = stems.unwrap_or_default();
        let from = |index: usize, (found, tried): &mut (Found, Vec<u64>)| {
            tried.resize(longest + 1, 0);
            let mut word: Vec<u8> = stems[index].clone();
            for mv in (0..self.moves.len() as u8).filter(|&mv| self.follows(&stems[index], mv)) {
                word.push(mv);
                let effect = self.effect(&word);
                self.search(&mut word, &effect, (longest, self.limit), found, tried, &mut None);
                word.pop();
            }
        };
        for (more, counts) in on_all_cores(if longest > start { stems.len() } else { 0 }, from) {
            more.iter().for_each(|(colors, word)| keep_shorter(&mut found, colors, word));
            tried.iter_mut().zip(&counts).for_each(|(sum, count)| *sum += count);
        }
        (found, tried)
    }

    /// Adds to `parts` every sequence that begins with `word`, up to `longest` moves, by what it
    /// does to the stickers: the shortest of each.
    fn parts(&self, word: &mut Vec<u8>, effect: &[u16], longest: usize, parts: &mut Made) {
        if !word.is_empty() {
            if changes_nothing(effect) {
                return;
            }
            if shorter(word, parts.get(effect)) {
                parts.insert(effect.to_vec(), word.clone());
            }
        }
        if word.len() == longest {
            return;
        }
        for mv in 0..self.moves.len() as u8 {
            if self.follows(word, mv) {
                word.push(mv);
                self.parts(word, &then(effect, &self.moves[mv as usize]), longest, parts);
                word.pop();
            }
        }
    }

    /// The commutators `A B A' B'` of all sequences `A` and `B` of up to `part` layer turns each
    /// that show no more than `limit` bricks out of place, shortened. `A` and `B` are read as the
    /// layers that turn (see [`Words`]): only so does the undoing turn the layer that was turned.
    pub fn commutators(&self, part: usize) -> Made {
        let mut parts = Made::new();
        self.parts(&mut Vec::new(), &self.effect(&[]), part, &mut parts);
        let mut parts: Vec<Vec<u8>> = parts.into_values().map(|word| self.words.real(&word)).collect();
        parts.sort();
        let keep = |made: &mut Made, effect: &Effect, word: &Vec<u8>| {
            if shorter(word, made.get(effect)) {
                made.insert(effect.clone(), word.clone());
            }
        };
        let with = |a: usize, made: &mut Made| {
            for second in &parts {
                let turns = shortened(&[parts[a].clone(), second.clone(), undo(&parts[a]), undo(second)].concat());
                let word = self.words.moves(&turns);
                let effect = self.effect(&word);
                if !changes_nothing(&effect) && self.disturbance(&effect, self.limit).is_some() {
                    keep(made, &effect, &word);
                }
            }
        };
        let mut made = Made::new();
        for more in on_all_cores(parts.len(), with) {
            more.iter().for_each(|(effect, word)| keep(&mut made, effect, word));
        }
        made
    }

    /// `cores` and all they become between a setup and its undoing: one layer turn before and
    /// its undoing after, again and again, up to `longest` moves in all (shortened).
    ///
    /// Setups are tried for the cores that move no more than `limit` bricks, look-alikes
    /// counted: a setup keeps that number, so all that comes of them stays within the limit. A
    /// core that also moves bricks nobody sees moved stays as it is.
    pub fn with_setups(&self, cores: &Made, longest: usize) -> Made {
        let mut made = cores.clone();
        let few = cores.iter().filter(|(effect, _)| self.moves_few(effect));
        let mut queue: BinaryHeap<_> = few.map(|(_, word)| Reverse((word.len(), word.clone()))).collect();
        while let Some(Reverse((_, word))) = queue.pop() {
            if made[&self.effect(&word)] != word {
                continue;
            }
            let turns = self.words.real(&word);
            for mv in 0..self.moves.len() as u8 {
                let longer = self.words.moves(&shortened(&[&[mv], turns.as_slice(), &[mv ^ 1]].concat()));
                if longer.is_empty() || longer.len() > longest {
                    continue;
                }
                let moved = self.effect(&longer);
                if shorter(&longer, made.get(&moved)) {
                    made.insert(moved, longer.clone());
                    queue.push(Reverse((longer.len(), longer)));
                }
            }
        }
        made
    }

    /// The cubes that commutators of parts up to `part` layer turns make of the solved cube,
    /// between setups up to `longest` moves in all, where they show 1 to `limit` bricks out of
    /// place: what each shows, with the moves that solve it (the shortest sequence found, undone).
    pub fn endings(&self, part: usize, longest: usize) -> Found {
        let found = self.shown(&self.with_setups(&self.commutators(part), longest));
        found.into_iter().map(|(colors, word)| (colors, undo(&word))).collect()
    }

    /// What the sequences of `made` show, where it is 1 to `limit` bricks out of place: the
    /// shortest sequence of each.
    pub fn shown(&self, made: &Made) -> Found {
        let mut found = Found::new();
        for (effect, word) in made {
            if matches!(self.disturbance(effect, self.limit), Some((1.., _))) {
                keep_shorter(&mut found, &self.colors(effect), word);
            }
        }
        found
    }

    /// The effects that change 1 to `limit` bricks and are made by two sequences of `found` in a
    /// row, up to `longest` moves (shortened), with the shortest two for each.
    pub fn pairs(&self, found: &Found, longest: usize) -> Found {
        let mut singles: Vec<(&Vec<u8>, Effect)> = found.values().map(|word| (word, self.effect(word))).collect();
        singles.sort();
        let with = |a: usize, pairs: &mut Found| {
            let (first, first_effect) = &singles[a];
            for (second, second_effect) in singles.iter().filter(|(second, _)| first.len() + second.len() <= longest) {
                let effect = then(first_effect, second_effect);
                if !matches!(self.disturbance(&effect, self.limit), Some((1.., _))) {
                    continue;
                }
                // The cube's own moves, one sequence after the other: as layers that turn, the
                // second would have to follow the cube where the first leaves it turned.
                keep_shorter(pairs, &self.colors(&effect), &shortened(&[first.as_slice(), second.as_slice()].concat()));
            }
        };
        let mut pairs = Found::new();
        for more in on_all_cores(singles.len(), with) {
            more.iter().for_each(|(colors, word)| keep_shorter(&mut pairs, colors, word));
        }
        pairs
    }

    /// Calls `visit` with every arrangement in which 1 to `left` bricks of the groups from
    /// `group` on are out of place, added to `effect`: bricks of a group in one another's places,
    /// each turned every way.
    fn arrange(&self, group: usize, left: usize, effect: &mut Effect, visit: &mut dyn FnMut(&Effect)) {
        if group == self.groups.groups.len() {
            if !changes_nothing(effect) {
                visit(effect);
            }
            return;
        }
        self.arrange(group + 1, left, effect, visit);
        let bricks = &self.groups.groups[group].bricks;
        let ways = bricks[0].len();
        for count in 1..=left.min(bricks.len()) {
            for places in subsets(bricks.len(), count) {
                for order in orders(count) {
                    for turns in 0..ways.pow(count as u32) {
                        let turn = |j: usize| turns / ways.pow(j as u32) % ways;
                        if (0..count).any(|j| order[j] == j && turn(j) == 0) {
                            continue;
                        }
                        for j in 0..count {
                            let (at, home) = (&bricks[places[j]], &bricks[places[order[j]]]);
                            (0..ways).for_each(|s| effect[at[s] as usize] = home[(s + turn(j)) % ways]);
                        }
                        self.arrange(group + 1, left - count, effect, visit);
                    }
                }
                places.iter().flat_map(|&place| &bricks[place]).for_each(|&s| effect[s as usize] = s);
            }
        }
    }

    /// The swaps of two bricks that look alike, which nobody sees: one for every such brick and
    /// the next that looks like it.
    fn unseen_swaps(&self) -> Vec<Effect> {
        let mut alike = BTreeMap::<(usize, Vec<u8>), Vec<&Vec<u16>>>::new();
        for (group, brick) in self.bricks.iter().filter(|(group, _)| self.groups.groups[*group].alike > 1) {
            let colors = brick.iter().map(|&s| self.held[0][s as usize]).collect();
            alike.entry((*group, colors)).or_default().push(brick);
        }
        let swap = |pair: &[&Vec<u16>]| {
            let mut swap: Effect = (0..self.brick_of.len() as u16).collect();
            for (&a, &b) in pair[0].iter().zip(pair[1]) {
                (swap[a as usize], swap[b as usize]) = (b, a);
            }
            swap
        };
        alike.values().flat_map(|bricks| bricks.windows(2).map(swap)).collect()
    }

    /// Every effect the moves can make that changes 1 to `limit` bricks, each with a way to make
    /// it that moves none but those bricks, and the number of all the moves can do to the
    /// stickers.
    ///
    /// Where bricks look alike, an arrangement is kept if the moves can reach it together with
    /// swaps nobody sees. That is the same as reaching what it shows, since the swaps turn what
    /// the moves can do into what the moves can do (checked here).
    pub fn possible(&self) -> (HashMap<Colors, Effect>, f64) {
        let reached = Chain::new(&self.moves);
        let swaps = self.unseen_swaps();
        let kept = |swap: &Effect| self.moves.iter().all(|mv| reached.contains(&then(swap, &then(mv, swap))));
        assert!(swaps.iter().all(kept), "an unseen swap changes what the moves can do");
        let seen = if swaps.is_empty() { None } else { Some(Chain::new(&[self.moves.clone(), swaps].concat())) };
        let chain = seen.as_ref().unwrap_or(&reached);
        let stickers = self.brick_of.len();
        let still: Vec<usize> = (0..stickers).filter(|&i| self.moves.iter().all(|mv| mv[i] as usize == i)).collect();
        let mut possible = HashMap::new();
        let mut visit = |belongs: &Effect| {
            // Held one of the 24 ways, the sticker at `i` belongs at `belongs[i]`.
            for back in &self.back {
                let effect: Effect = belongs.iter().map(|&home| back[home as usize]).collect();
                let few = || matches!(self.disturbance(&effect, self.limit), Some((1.., _)));
                if still.iter().all(|&i| effect[i] as usize == i) && few() {
                    let colors = self.colors(&effect);
                    if !possible.contains_key(&colors) && chain.contains(&effect) {
                        possible.insert(colors, effect);
                    }
                }
            }
        };
        self.arrange(0, self.limit, &mut (0..stickers as u16).collect(), &mut visit);
        (possible, reached.order())
    }

    /// The kinds of the effects that are `possible`, with the shortest sequence that each of
    /// the searches of [`SEARCHES`] has `found` for each.
    pub fn kinds(&self, possible: &HashMap<Colors, Effect>, found: [&Found; 3]) -> BTreeMap<Colors, Kind> {
        let possible: Vec<&Effect> = possible.values().collect();
        let searches = found.into_iter().enumerate();
        let words: Vec<(usize, &Vec<u8>)> =
            searches.flat_map(|(search, found)| found.values().map(move |word| (search, word))).collect();
        // Per effect its kind and, the first time the kind comes up, what it changes.
        type Kinds = Vec<(usize, Colors)>;
        let kind = |index: usize, kinds: &mut Kinds| match index.checked_sub(possible.len()) {
            None => kinds.push((index, self.kind(possible[index]))),
            Some(word) => kinds.push((index, self.kind(&self.effect(words[word].1)))),
        };
        let mut of: Kinds = on_all_cores(possible.len() + words.len(), kind).into_iter().flatten().collect();
        of.sort();
        let mut kinds = BTreeMap::<Colors, Kind>::new();
        for (index, key) in of {
            let found = |index: usize| self.effect(words[index - possible.len()].1);
            let kind = kinds.entry(key).or_insert_with(|| {
                let effect = possible.get(index).map_or_else(|| found(index), |&effect| effect.clone());
                let (bricks, what) = self.describe(&effect);
                Kind { bricks, what, ..Kind::default() }
            });
            match index.checked_sub(possible.len()) {
                None => kind.effects += 1,
                Some(word) => {
                    let (search, word) = words[word];
                    if shorter(word, kind.shortest[search].as_ref()) {
                        kind.shortest[search] = Some(word.clone());
                    }
                }
            }
        }
        kinds
    }

    /// The bricks `effect` shows out of place, and in how many piece groups they lie.
    pub fn changed(&self, effect: &[u16]) -> (usize, usize) {
        let (bricks, way) = self.disturbance(effect, usize::MAX).expect("no limit");
        let colors = self.tables.n * self.tables.n;
        let in_place = |&s: &u16| (effect[s as usize] as usize / colors) as u8 == self.held[way][s as usize];
        let out = self.bricks.iter().filter(|(_, brick)| !brick.iter().all(in_place));
        (bricks, out.map(|(group, _)| *group).collect::<BTreeSet<_>>().len())
    }

    /// How many effects of `found` change how many bricks, in how many piece groups, with a
    /// sequence of how many moves, as a table: a row per number of bricks and of groups, a
    /// column per length.
    pub fn lengths(&self, found: &Found) -> String {
        let mut counts = BTreeMap::<((usize, usize), usize), usize>::new();
        for word in found.values() {
            *counts.entry((self.changed(&self.effect(word)), word.len())).or_default() += 1;
        }
        let lengths: BTreeSet<usize> = counts.keys().map(|&(_, k)| k).collect();
        let rows: BTreeSet<(usize, usize)> = counts.keys().map(|&(row, _)| row).collect();
        let mut table = format!("{:>2} {:>6} ", "D", "groups");
        lengths.iter().for_each(|k| write!(table, "{:>9}", format!("k={k}")).expect("a string takes it"));
        for row in rows {
            write!(table, "\n{:>2} {:>6} ", row.0, row.1).expect("a string takes it");
            for &k in &lengths {
                let count = counts.get(&(row, k)).map_or(String::new(), usize::to_string);
                write!(table, "{count:>9}").expect("a string takes it");
            }
        }
        table
    }

    /// `word` as the layers that turn in it, in notation.
    pub fn format(&self, word: &[u8]) -> String {
        self.words.format(&self.words.real(word))
    }

    /// The kinds by the bricks they change and what they do with them: how many exist, and per
    /// search of [`SEARCHES`] how many of them it has, with its shortest sequence; last, the kinds
    /// no search has.
    pub fn table(&self, kinds: &BTreeMap<Colors, Kind>) -> String {
        #[derive(Default)]
        struct Row<'k> {
            kinds: usize,
            effects: usize,
            found: [usize; 3],
            shortest: [Option<&'k Vec<u8>>; 3],
            none: usize,
        }
        let mut rows = BTreeMap::<(usize, &str), Row>::new();
        for kind in kinds.values() {
            let row = rows.entry((kind.bricks, &kind.what)).or_default();
            row.kinds += 1;
            row.effects += kind.effects;
            row.none += usize::from(kind.shortest.iter().all(Option::is_none));
            for (search, word) in kind.shortest.iter().enumerate() {
                row.found[search] += usize::from(word.is_some());
                if let Some(word) = word.as_ref().filter(|word| shorter(word, row.shortest[search])) {
                    row.shortest[search] = Some(word);
                }
            }
        }
        let width = rows.keys().map(|(_, what)| what.chars().count()).max().unwrap_or(0).max(12);
        let mut text = format!("{:>2}  {:<width$}{:>8}{:>7}", "D", "what changes", "effects", "kinds");
        SEARCHES.iter().for_each(|_| _ = write!(text, " |{:>6}{:>4}", "kinds", "k"));
        let _ = writeln!(text, " |{:>6}", "none");
        for ((bricks, what), row) in &rows {
            let _ = write!(text, "{bricks:>2}  {what:<width$}{:>8}{:>7}", row.effects, row.kinds);
            for (found, shortest) in row.found.iter().zip(row.shortest) {
                let k = shortest.map_or(String::new(), |word| word.len().to_string());
                let _ = write!(text, " |{found:>6}{k:>4}");
            }
            let _ = writeln!(text, " |{:>6}", row.none);
        }
        let searches = SEARCHES.join("; ");
        let _ = writeln!(text, "\nThe searches, in the order of the columns: {searches}. Their shortest sequences:");
        for ((bricks, what), row) in &rows {
            let words: Vec<String> = row.shortest.iter().flatten().map(|word| self.format(word)).collect();
            if !words.is_empty() {
                let _ = writeln!(text, "{bricks:>2}  {what:<width$}  {}", words.join("  |  "));
            }
        }
        text
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn the_chain_counts_the_cubes_one_knows() {
        let moves = |n: usize, moves: usize| Sequences::new(CubeTables::with_moves(n, moves), None).moves;
        let product = |orbits: Vec<usize>| orbits.iter().map(|&orbit| orbit as u128).product::<u128>();
        let order = |n: usize, count: usize| product(Chain::new(&moves(n, count)).orbits());
        assert_eq!(order(2, 6), 3_674_160);
        assert_eq!(order(3, 12), 43_252_003_274_489_856_000);
        assert_eq!(order(3, 18), 43_252_003_274_489_856_000);
        // The 4x4x4 with a corner held: 7! orders of the corners with 3^6 twists, 24! orders of the
        // edges and 24! of the centres, of which the half that goes with the corners' order.
        let survey = Sequences::new(CubeTables::get(4), None);
        let factorial = |n: usize| (2..=n).map(|i| (i as f64).ln()).sum::<f64>();
        let expected = factorial(7) + 6.0 * 3f64.ln() + 2.0 * factorial(24) - 2f64.ln();
        let chain = Chain::new(&survey.moves);
        assert!((chain.order().ln() - expected).abs() < 1e-6, "{:?}", chain.orbits());
        // With the swaps nobody sees, the centres take every order: twice as much.
        let seen = Chain::new(&[survey.moves.clone(), survey.unseen_swaps()].concat());
        assert!((seen.order().ln() - expected - 2f64.ln()).abs() < 1e-6, "{:?}", seen.orbits());
    }

    #[test]
    fn the_family_has_a_sequence_for_every_piece_group_with_inner_layers() {
        assert_eq!(family_words(2), Vec::<String>::new());
        assert_eq!(family_words(4), chosen_words(4));
        // Per size: the piece groups by name that the words change, and the moves they are with
        // their images. The 6x6x6's and the 7x7x7's do not fit a cube's room of today.
        for (n, groups, moves) in [(3, 1, 24), (4, 2, 144), (5, 4, 264), (6, 5, 480), (7, 8, 696)] {
            let tables = CubeTables::with_moves(n, crate::games::ncube::all_turns(n));
            let survey = Sequences::new(tables, Some(usize::MAX));
            let effect = |word: &str| survey.effect(&survey.words.moves(&tables.parse(word).unwrap()));
            let (mut changed, mut copies) = (HashSet::new(), 0);
            for word in family_words(n) {
                let (bricks, what) = survey.describe(&effect(&word));
                // One cycle of three edges, or two cycles of three centres: of one group, or on
                // the 6x6x6 and beyond one in each of the two groups that mirror each other.
                let group = what.split(" 3-cycle").next().unwrap().trim_end_matches(" 2 ×").to_string();
                let expected = match (group.starts_with("edges"), what.contains(';')) {
                    (true, _) => (3, format!("{group} 3-cycle")),
                    (false, false) => (6, format!("{group} 2 × 3-cycle")),
                    (false, true) => (6, format!("{group} 3-cycle; {group} 3-cycle")),
                };
                assert_eq!((bricks, what), expected);
                changed.insert(group);
                copies += images(tables, &word).len();
            }
            assert_eq!((changed.len(), copies), (groups, moves), "the {n}x{n}x{n}");
            assert_eq!(copies <= crate::games::ncube::SLOTTED_MOVES - 6 * n, n <= 5);
        }
        // The 3x3x3's is the first of those chosen by hand, in another placement.
        let survey = Sequences::new(CubeTables::with_moves(3, 18), Some(usize::MAX));
        let kind = |word: &str| survey.kind(&survey.effect(&survey.words.moves(&survey.tables.parse(word).unwrap())));
        assert_eq!(kind(&family_words(3)[0]), kind(&chosen_words(3)[0]));
    }

    #[test]
    fn words_are_shortened_and_undone() {
        let tables = CubeTables::with_moves(3, 18);
        let word = |text: &str| tables.parse(text).unwrap();
        assert_eq!(shortened(&word("R U U' R'")), word(""));
        assert_eq!(shortened(&word("R U U U R")), word("R U' R"));
        assert_eq!(shortened(&word("F R R R R' F")), word("F R' R' F"));
        assert_eq!(undo(&word("R U' F")), word("F' U R'"));
    }

    #[test]
    fn effects_are_described_by_what_they_do_with_the_bricks() {
        let tables = CubeTables::with_moves(3, 18);
        let survey = Sequences::new(tables, None);
        assert_eq!((survey.turn, survey.limit), (8, 4));
        let describe = |text: &str| survey.describe(&survey.effect(&tables.parse(text).unwrap()));
        assert_eq!(describe("R U' L' U R' U' L U"), (3, "corners 3-cycle".to_string()));
        assert_eq!(describe("F2 U L R' F2 L' R U F2"), (3, "edges 2 3-cycle".to_string()));
        assert_eq!(describe("R"), (8, "corners 4-cycle; edges 2 4-cycle".to_string()));
        // Turned, mirrored or undone, a sequence is of one kind.
        let kind = |text: &str| survey.kind(&survey.effect(&tables.parse(text).unwrap()));
        assert_eq!(kind("R U' L' U R' U' L U"), kind("U' L' U R U' L U R'"));
        assert_eq!(kind("R U' L' U R' U' L U"), kind("L' U R U' L U R' U'"));
        assert_ne!(kind("R U' L' U R' U' L U"), kind("F2 U L R' F2 L' R U F2"));
    }

    #[test]
    fn what_is_possible_on_the_2_cube_is_what_its_twists_allow() {
        // No brick alone, two corners twisted against each other, three the same way or in a cycle.
        let tables = CubeTables::get(2);
        let survey = Sequences::new(tables, Some(3));
        let (possible, order) = survey.possible();
        assert_eq!(order, 3_674_160.0);
        let kinds = survey.kinds(&possible, [&Found::new(); 3]);
        let whats: HashSet<(usize, &str)> = kinds.values().map(|kind| (kind.bricks, kind.what.as_str())).collect();
        assert!(whats.iter().all(|&(bricks, _)| bricks >= 2));
        assert!(whats.contains(&(2, "corners 2 twisted")));
        assert!(whats.contains(&(3, "corners 3 twisted")));
        assert!(whats.contains(&(3, "corners 3-cycle")));
    }

    #[test]
    fn every_short_sequence_and_every_commutator_is_possible() {
        let tables = CubeTables::with_moves(3, 18);
        let survey = Sequences::new(tables, None);
        let (possible, _) = survey.possible();
        let (all, tried) = survey.all(5);
        assert_eq!(tried[..2], [1, 18]);
        let commutators = survey.shown(&survey.with_setups(&survey.commutators(2), 12));
        for (colors, word) in all.iter().chain(&commutators) {
            assert_eq!(&survey.colors(&survey.effect(word)), colors);
            assert!(possible.contains_key(colors), "{}", survey.format(word));
        }
        // The commutator of a middle layer and a half turn cycles three edges in six moves, and
        // setups carry it to every three edges: all 1760 cycles, in each of their kinds.
        let pairs = survey.pairs(&survey.shown(&survey.commutators(2)), 12);
        pairs.iter().for_each(|(colors, word)| assert_eq!(&survey.colors(&survey.effect(word)), colors));
        let kinds = survey.kinds(&possible, [&all, &commutators, &pairs]);
        let cycles: Vec<&Kind> = kinds.values().filter(|kind| kind.what == "edges 2 3-cycle").collect();
        assert_eq!(cycles.iter().filter_map(|kind| kind.shortest[1].as_ref()).map(Vec::len).min(), Some(6));
        assert_eq!(cycles.iter().map(|kind| kind.effects).sum::<usize>(), 1760);
        assert!(cycles.iter().all(|kind| kind.shortest[1].is_some()));
    }

    #[test]
    fn an_ending_solves_the_cube_it_is_known_for() {
        let tables = CubeTables::with_moves(3, 18);
        let endings = Sequences::new(tables, Some(3)).endings(2, 8);
        let solved: [u8; 54] = std::array::from_fn(|i| (i / 9) as u8);
        for (shown, rest) in &endings {
            let cube: [u8; 54] = shown.as_slice().try_into().unwrap();
            assert_eq!(rest.iter().fold(cube, |cube, &mv| tables.turn(&cube, mv)), solved, "{rest:?}");
        }
        // Three edges in a cycle take six turns, three corners eight.
        let lengths: HashSet<usize> = endings.values().map(Vec::len).collect();
        assert_eq!((lengths.iter().min(), lengths.iter().max()), (Some(&6), Some(&8)), "{}", endings.len());
    }

    #[test]
    fn the_chosen_sequences_come_with_their_images_in_pairs_that_undo() {
        let edges = Some("edges 2 3-cycle");
        let commutator = (48, 4, None);
        let chosen = [(3, 18, vec![(24, 10, edges), (96, 8, edges)]), (4, 24, vec![commutator, commutator, (48, 10, edges)])];
        for (n, moves, kinds) in chosen {
            let tables = CubeTables::with_moves(n, moves);
            let survey = Sequences::new(tables, Some(usize::MAX));
            let effect = |sequence: &Sequence| survey.effect(&sequence.moves);
            let mut shown = HashSet::new();
            for (word, (count, turns, what)) in chosen_words(n).iter().zip(kinds) {
                let chosen = images(tables, word);
                assert_eq!(chosen.len(), count, "{word}");
                let kind = survey.kind(&effect(&chosen[0]));
                for pair in chosen.chunks(2) {
                    assert_eq!((pair[0].turns.len(), pair[0].moves.len()), (turns, turns));
                    assert_eq!(pair[1].turns, undo(&pair[0].turns));
                    assert_eq!(effect(&pair[1]), undone(&effect(&pair[0])));
                    assert_eq!(survey.kind(&effect(&pair[0])), kind);
                    if let Some(what) = what {
                        assert_eq!(survey.describe(&effect(&pair[0])), (3, what.to_string()));
                    }
                }
                shown.extend(chosen.iter().map(|sequence| survey.colors(&effect(sequence))));
            }
            let all: usize = [24 + 96, 96 + 48][n - 3];
            assert_eq!(shown.len(), all, "no two of the {n}-cube's look the same");
        }
    }

    #[test]
    fn setups_keep_a_cycle_of_look_alike_centres_within_three_bricks() {
        let tables = CubeTables::get(4);
        let survey = Sequences::new(tables, Some(3));
        let (possible, _) = survey.possible();
        // Three centres in a cycle, as the layers that turn. Two of them have one colour, so two
        // bricks are seen out of place.
        let turns = tables.parse("2R U 2L' U' 2R' U 2L U'").expect("moves of the 4x4x4");
        let core = survey.words.moves(&turns);
        assert_eq!(survey.describe(&survey.effect(&core)), (2, "centres 2,2 3-cycle".to_string()));
        let made = survey.with_setups(&Made::from([(survey.effect(&core), core)]), 14);
        assert!(made.keys().all(|effect| survey.moves_few(effect)));
        // Between setups the three come to lie on one face, where nobody sees them move, or two
        // of them on one: then two centres are seen to swap.
        let shown = survey.shown(&made);
        assert!(shown.len() < made.len());
        // Two in a row: also where the first leaves the cube turned as a whole, which a cycle
        // through the corner this cube holds still does.
        let corners = tables.parse("U L D L' U' L D' L'").expect("moves of the 4x4x4");
        let corners = survey.words.moves(&corners);
        let cycles = survey.shown(&survey.with_setups(&Made::from([(survey.effect(&corners), corners)]), 10));
        let pairs = survey.pairs(&cycles, 20);
        assert!(pairs.len() > cycles.len());
        for (colors, word) in &pairs {
            assert_eq!(&survey.colors(&survey.effect(word)), colors);
            assert!(!word.is_empty() && possible.contains_key(colors), "{}", survey.format(word));
        }
        let what = |word: &Vec<u8>| survey.describe(&possible[&survey.colors(&survey.effect(word))]).1;
        let whats: HashSet<String> = shown.values().map(what).collect();
        assert_eq!(whats, HashSet::from(["centres 2,2 3-cycle".to_string(), "centres 2,2 swap".to_string()]));
        for (colors, word) in &shown {
            assert_eq!(&survey.colors(&survey.effect(word)), colors);
            assert!(word.len() <= 14 && possible.contains_key(colors), "{}", survey.format(word));
        }
    }
}
