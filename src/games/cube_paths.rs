//! What a cube solver's solutions do on their way, measured on the solutions alone: whether the
//! piece groups ([`super::cube_groups`]) come into order one after another, and whether the
//! solutions hold stretches of moves that change only a few bricks or that recur.
//!
//! A solution is its own record: undone from the solved cube it gives the cube it solves, so no
//! network is needed ([`PathAnalysis::report`]). Every number stands beside a yardstick:
//! - the bricks in place beside random walks back to the solved cube, of the same lengths and
//!   made like the scrambles of training: every way to the solved cube ends with all bricks in
//!   place, so only the difference to such walks says something about the solver;
//! - the stretches of moves beside each solution's own moves in a shuffled order: a solver that
//!   prefers some layers repeats short patterns by chance more often than even draws would, and
//!   only what the order of the moves adds counts.
//!
//! Bricks are counted in place however the whole cube is held ([`PieceGroups::in_place`]). The
//! move of a layer the cube holds still turns the other layers of its axis instead; counted in the
//! cube's own frame, such a move would take three layers out of place.

use std::collections::HashMap;
use std::fmt::Write;

use rand::prelude::{SeedableRng, SliceRandom, SmallRng};

use super::cube_groups::{PieceGroup, PieceGroups, PieceType, Symmetry};
use super::ncube::{CubeTables, scramble_turn};

/// Sequences of moves read as turns of the layers themselves, where the cube's own moves hold one
/// layer of every axis still.
pub struct Words<'a> {
    tables: &'a CubeTables,
    symmetries: Vec<Symmetry>,
    /// Per symmetry the move each move becomes, where the cube has moves for all layers.
    maps: Vec<Option<Vec<u8>>>,
    /// Per move of a layer held still: the turn of the whole cube that the move adds to the
    /// layer's own turn.
    spins: Vec<Option<Symmetry>>,
}

impl<'a> Words<'a> {
    pub fn new(tables: &'a CubeTables) -> Self {
        let symmetries = Symmetry::all();
        let maps = symmetries.iter().map(|symmetry| symmetry.moves(tables)).collect();
        let held = |mv: u8| !tables.free.contains(&mv);
        let spin = |mv: u8| held(mv).then(|| Symmetry::like(tables, mv).inverse());
        let spins = (0..tables.moves() as u8).map(spin).collect();
        Self { tables, symmetries, maps, spins }
    }

    fn map(&self, symmetry: &Symmetry) -> &[u8] {
        let index = self.symmetries.iter().position(|s| s == symmetry).expect("one of the 48");
        self.maps[index].as_deref().expect("a cube that turns as a whole has a move for every layer")
    }

    /// The layers that turn in `word`, as moves: the move of a layer held still turns that layer
    /// and leaves the whole cube turned, so the moves after it turn other layers than they name.
    pub fn real(&self, word: &[u8]) -> Vec<u8> {
        let mut frame = self.symmetries[0];
        let turned = |&mv: &u8| {
            let real = self.map(&frame.inverse())[mv as usize];
            if let Some(spin) = &self.spins[mv as usize] {
                frame = spin.after(&frame);
            }
            real
        };
        word.iter().map(turned).collect()
    }

    /// The cube's moves that turn the layers of `real`, the inverse of [`Self::real`].
    pub fn moves(&self, real: &[u8]) -> Vec<u8> {
        let mut frame = self.symmetries[0];
        let named = |&layer: &u8| {
            let mv = self.map(&frame)[layer as usize];
            if let Some(spin) = &self.spins[mv as usize] {
                frame = spin.after(&frame);
            }
            mv
        };
        real.iter().map(named).collect()
    }

    /// The kind of `word`: the first in order of the layer turns of the word and of its undoing,
    /// turned and mirrored every way. Two words of one kind do the same to a cube held another way.
    pub fn kind(&self, word: &[u8]) -> Vec<u8> {
        let real = self.real(word);
        let undone: Vec<u8> = real.iter().rev().map(|&mv| mv ^ 1).collect();
        let image = |(map, word): (&Vec<u8>, &Vec<u8>)| word.iter().map(|&mv| map[mv as usize]).collect::<Vec<u8>>();
        let both = |map| [(map, &real), (map, &undone)];
        self.maps.iter().flatten().flat_map(both).map(image).min().expect("the cube as it is")
    }

    /// Layer turns in notation.
    pub fn format(&self, real: &[u8]) -> String {
        real.iter().map(|&mv| self.tables.move_name(mv)).collect::<Vec<_>>().join(" ")
    }
}

/// Moves before the end at which the bricks in place are reported.
const BEFORE_END: [usize; 13] = [1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64, 96];
/// The longest stretches counted by kind, to find the ones that recur.
const RECURRING: usize = 6;

/// A stretch length's counts.
#[derive(Clone, Default)]
struct Stretches {
    count: usize,
    /// Stretches that leave the cube as it was, and that take 1 to `few` bricks out of place.
    nothing: usize,
    few: usize,
    /// The fewest bricks a stretch takes out of place, above none.
    least: Option<usize>,
}

/// What a set of paths to the solved cube shows.
#[derive(Default)]
struct Measured {
    paths: usize,
    moves: usize,
    lengths: (usize, usize),
    /// Per group, summed over the paths: the moves before the end from which it stays in order,
    /// and those as a share of the path.
    finished: Vec<(f64, f64)>,
    /// How often the groups came into order for good in this order.
    orders: HashMap<String, usize>,
    /// Per entry of [`BEFORE_END`], then for the start: the paths that long, and per group the
    /// share of its bricks in place, summed.
    in_place: Vec<(usize, Vec<f64>)>,
    /// By stretch length.
    stretches: Vec<Stretches>,
    /// The stretches that change few bricks, by kind: how often, the bricks and their groups.
    few: HashMap<Vec<u8>, (usize, usize, u64)>,
    /// The paths with such a stretch, over all such stretches the moves that follow them, and
    /// the moves that lie in one.
    with_few: usize,
    after_few: usize,
    in_few: usize,
    /// The stretches of 3 to [`RECURRING`] moves, by kind.
    recurring: HashMap<Vec<u8>, usize>,
}

impl Measured {
    /// The kinds of recurring stretches of this many moves, and how often each came.
    fn recurring_of(&self, moves: usize) -> impl Iterator<Item = (&Vec<u8>, &usize)> {
        self.recurring.iter().filter(move |(kind, _)| kind.len() == moves)
    }
}

/// The analysis of solutions of one cube.
pub struct PathAnalysis<'a> {
    tables: &'a CubeTables,
    pub groups: PieceGroups,
    pub words: Words<'a>,
    solved: Vec<u8>,
    /// The groups that can be out of order. The six middle centres of an odd cube never are:
    /// they are how the cube is held.
    shown: Vec<usize>,
    /// The bricks one turn takes out of place, and the most that count as few: half of them.
    turn: usize,
    few: usize,
}

impl<'a> PathAnalysis<'a> {
    pub fn new(tables: &'a CubeTables) -> Self {
        let n = tables.n;
        let solved: Vec<u8> = (0..6 * n * n).map(|i| (i / (n * n)) as u8).collect();
        let groups = PieceGroups::new(tables);
        let after = |mv: u8| groups.out_of_place(&turned(tables, &solved, mv)).0;
        let turn = (0..tables.moves() as u8).map(after).min().expect("a cube has moves");
        let shown = (0..groups.groups.len()).filter(|&g| groups.groups[g].kind != PieceType::MiddleCentre).collect();
        Self { tables, groups, words: Words::new(tables), solved, shown, turn, few: turn / 2 }
    }

    /// The cube after `word`, from the solved one.
    pub fn after(&self, word: &[u8]) -> Vec<u8> {
        word.iter().fold(self.solved.clone(), |cube, &mv| turned(self.tables, &cube, mv))
    }

    /// The bricks `word` takes out of place on the solved cube, however the cube is held after
    /// it, and their groups as bits.
    pub fn changed(&self, word: &[u8]) -> (usize, u64) {
        self.groups.out_of_place(&self.after(word))
    }

    /// The most bricks out of place that count as few: half of what one turn takes out of place.
    pub fn few(&self) -> usize {
        self.few
    }

    /// The stretches of `run` of up to `longest` moves that change few bricks and hold no shorter
    /// stretch that does, each as its start and its moves: a commutator without the setup turns
    /// around it, which change as many bricks as it does. A stretch that holds one that changes
    /// nothing is none.
    pub fn cores(&self, run: &[u8], longest: usize) -> Vec<(usize, usize)> {
        // Per start the end of its shortest stretch that changes at most few bricks, and whether
        // it changes any.
        let shortest = |start: usize| {
            let mut cube = self.solved.clone();
            (1..=longest.min(run.len() - start)).find_map(|moves| {
                cube = turned(self.tables, &cube, run[start + moves - 1]);
                let bricks = self.groups.out_of_place(&cube).0;
                (bricks <= self.few).then_some((start + moves, bricks > 0))
            })
        };
        let (mut cores, mut within) = (Vec::new(), usize::MAX);
        for start in (0..run.len()).rev() {
            if let Some((end, changes)) = shortest(start) {
                if changes && end < within {
                    cores.push((start, end - start));
                }
                within = within.min(end);
            }
        }
        cores.reverse();
        cores
    }

    /// Per move of `path`: whether it lies in a stretch of up to `longest` moves that changes few
    /// bricks, and whether it begins one.
    pub fn in_few(&self, path: &[u8], longest: usize) -> Vec<(bool, bool)> {
        let mut marks = vec![(false, false); path.len()];
        for start in 0..path.len() {
            let mut cube = self.solved.clone();
            for moves in 1..=longest.min(path.len() - start) {
                cube = turned(self.tables, &cube, path[start + moves - 1]);
                if moves >= 2 && (1..=self.few).contains(&self.groups.out_of_place(&cube).0) {
                    marks[start..start + moves].iter_mut().for_each(|mark| mark.0 = true);
                    marks[start].1 = true;
                }
            }
        }
        marks
    }

    fn measure(&self, paths: &[Vec<u8>], longest: usize) -> Measured {
        let groups: Vec<&PieceGroup> = self.shown.iter().map(|&g| &self.groups.groups[g]).collect();
        let mut m = Measured {
            finished: vec![(0.0, 0.0); groups.len()],
            in_place: vec![(0, vec![0.0; groups.len()]); BEFORE_END.len() + 1],
            stretches: vec![Stretches::default(); longest + 1],
            lengths: (usize::MAX, 0),
            ..Measured::default()
        };
        let mut counts = vec![0; self.groups.groups.len()];
        for path in paths.iter().filter(|path| !path.is_empty()) {
            let len = path.len();
            m.paths += 1;
            m.moves += len;
            m.lengths = (m.lengths.0.min(len), m.lengths.1.max(len));

            // The cubes on the way, from the one the path solves, and each group's bricks in place.
            let undone: Vec<u8> = path.iter().rev().map(|&mv| mv ^ 1).collect();
            let mut cube = self.after(&undone);
            let mut on_the_way = Vec::with_capacity(len + 1);
            for mv in path.iter().map(Some).chain([None]) {
                self.groups.in_place(&cube, &mut counts);
                on_the_way.push(self.shown.iter().map(|&g| counts[g]).collect::<Vec<usize>>());
                if let Some(&mv) = mv {
                    cube = turned(self.tables, &cube, mv);
                }
            }
            let in_order = |step: usize, g: usize| on_the_way[step][g] == groups[g].bricks.len();
            let finished: Vec<usize> =
                (0..groups.len()).map(|g| (0..len).rev().take_while(|&step| in_order(step, g)).count()).collect();
            for (g, &before) in finished.iter().enumerate() {
                m.finished[g].0 += before as f64;
                m.finished[g].1 += before as f64 / len as f64;
            }
            let mut order: Vec<usize> = (0..groups.len()).collect();
            order.sort_by_key(|&g| std::cmp::Reverse(finished[g]));
            let mut text = groups[order[0]].name.clone();
            for pair in order.windows(2) {
                let earlier = finished[pair[0]] > finished[pair[1]];
                let _ = write!(text, " {} {}", if earlier { ">" } else { "=" }, groups[pair[1]].name);
            }
            *m.orders.entry(text).or_default() += 1;
            let steps = BEFORE_END.iter().map(|&before| len.checked_sub(before)).chain([Some(0)]);
            for ((paths, shares), step) in m.in_place.iter_mut().zip(steps) {
                if let Some(step) = step {
                    *paths += 1;
                    let share = |g: usize| on_the_way[step][g] as f64 / groups[g].bricks.len() as f64;
                    (0..groups.len()).for_each(|g| shares[g] += share(g));
                }
            }

            // Every stretch of the path, as if played on the solved cube.
            let mut in_few = vec![false; len];
            for start in 0..len {
                let mut cube = self.solved.clone();
                for moves in 1..=longest.min(len - start) {
                    cube = turned(self.tables, &cube, path[start + moves - 1]);
                    if moves < 2 {
                        continue;
                    }
                    let (bricks, changed) = self.groups.out_of_place(&cube);
                    let stretch = &path[start..start + moves];
                    let stats = &mut m.stretches[moves];
                    stats.count += 1;
                    if bricks == 0 {
                        stats.nothing += 1;
                    } else {
                        stats.least = Some(stats.least.map_or(bricks, |least| least.min(bricks)));
                    }
                    let few = (1..=self.few).contains(&bricks);
                    let recurring = (3..=RECURRING).contains(&moves);
                    if few || recurring {
                        let kind = self.words.kind(stretch);
                        if few {
                            stats.few += 1;
                            m.after_few += len - start - moves;
                            in_few[start..start + moves].fill(true);
                            m.few.entry(kind.clone()).or_insert((0, bricks, changed)).0 += 1;
                        }
                        if recurring {
                            *m.recurring.entry(kind).or_default() += 1;
                        }
                    }
                }
            }
            m.with_few += usize::from(in_few.contains(&true));
            m.in_few += in_few.iter().filter(|&&within| within).count();
        }
        m
    }

    /// `walks` random walks back to the solved cube per path, each of its path's length: a
    /// scramble as training makes them, undone.
    fn random_walks(&self, paths: &[Vec<u8>], walks: usize, seed: u64) -> Vec<Vec<u8>> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let moves: Vec<u8> = (0..self.tables.moves() as u8).collect();
        let mut walk = |len: usize| {
            let mut word: Vec<u8> = Vec::with_capacity(len);
            for i in 0..len {
                let (last, before) = (i.checked_sub(1).map(|j| word[j]), i.checked_sub(2).map(|j| word[j]));
                word.push(scramble_turn(&moves, last, before, &mut rng));
            }
            word.iter().rev().map(|&mv| mv ^ 1).collect()
        };
        paths.iter().flat_map(|path| std::iter::repeat_n(path.len(), walks)).map(&mut walk).collect()
    }

    /// Each path's moves in `orders` shuffled orders.
    fn shuffled(&self, paths: &[Vec<u8>], orders: usize, seed: u64) -> Vec<Vec<u8>> {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut shuffle = |path: &Vec<u8>| {
            let mut path = path.clone();
            path.shuffle(&mut rng);
            path
        };
        paths.iter().flat_map(|path| std::iter::repeat_n(path, orders)).map(&mut shuffle).collect()
    }

    /// The report on `paths`, each the moves of a solution: beside every number the same of
    /// `walks` random walks, or shuffled orders, per solution. Stretches up to `longest` moves
    /// are looked at, and the `listed` most frequent kinds that change few bricks are listed.
    pub fn report(&self, paths: &[Vec<u8>], longest: usize, walks: usize, listed: usize, seed: u64) -> String {
        let groups: Vec<&PieceGroup> = self.shown.iter().map(|&g| &self.groups.groups[g]).collect();
        let (walks, longest) = (walks.max(1), longest.max(2));
        let found = self.measure(paths, longest);
        if found.paths == 0 {
            return "no solutions\n".to_string();
        }
        let random = self.measure(&self.random_walks(paths, walks, seed), longest);
        let shuffled = self.measure(&self.shuffled(paths, walks, seed), longest);
        let per_walk = 1.0 / walks as f64;
        let percent = |part: f64, whole: f64| if whole > 0.0 { 100.0 * part / whole } else { 0.0 };
        let mut text = String::new();
        let _ = writeln!(
            text,
            "{} solutions, {} moves, {:.1} a solution ({} to {})\nrandom: {walks} walks back to the solved cube per \
             solution, of its length · shuffled: its own moves in {walks} other orders",
            found.paths,
            found.moves,
            found.moves as f64 / found.paths as f64,
            found.lengths.0,
            found.lengths.1
        );

        let _ = writeln!(text, "\nIn order for good: moves before the end, and that as a share of the solution");
        let _ = writeln!(text, "{:<16}{:>20}{:>20}", "group", "solutions", "random");
        for (g, group) in groups.iter().enumerate() {
            let cell = |m: &Measured| {
                format!("{:.1} ({:.1}%)", m.finished[g].0 / m.paths as f64, percent(m.finished[g].1, m.paths as f64))
            };
            let _ = writeln!(text, "{:<16}{:>20}{:>20}", group.name, cell(&found), cell(&random));
        }
        let mut orders: Vec<(&String, &usize)> = found.orders.iter().collect();
        orders.sort_by_key(|&(order, &times)| (std::cmp::Reverse(times), order.clone()));
        let _ = writeln!(text, "\nThe order in which the groups come into order for good");
        let _ = writeln!(text, "(`>`: earlier, `=`: with the same move)");
        let _ = writeln!(text, "{:>10}{:>9}   order", "solutions", "random");
        for &(order, &times) in orders.iter().take(8) {
            let by_chance = random.orders.get(order).copied().unwrap_or(0);
            let _ = writeln!(
                text,
                "{:>9.1}%{:>8.1}%   {order}",
                percent(times as f64, found.paths as f64),
                percent(by_chance as f64, random.paths as f64)
            );
        }

        let _ = writeln!(text, "\nBricks in place, in %: solutions | random");
        let _ = write!(text, "{:<16}{:>7}", "before the end", "paths");
        groups.iter().for_each(|group| _ = write!(text, "{:>16}", group.name));
        let _ = writeln!(text);
        let rows = BEFORE_END.iter().map(|before| format!("{before} moves")).chain(["at the start".to_string()]);
        let rows: Vec<(String, usize)> = rows.zip(0..).collect();
        for (name, row) in rows.iter().rev().filter(|&&(_, row)| found.in_place[row].0 > 0) {
            let _ = write!(text, "{name:<16}{:>7}", found.in_place[*row].0);
            for g in 0..groups.len() {
                let share = |m: &Measured| percent(m.in_place[*row].1[g], m.in_place[*row].0 as f64);
                let _ = write!(text, "{:>16}", format!("{:.0} | {:.0}", share(&found), share(&random)));
            }
            let _ = writeln!(text);
        }

        let _ = writeln!(
            text,
            "\nStretches of moves by the bricks they take out of place (one turn: {}; few: 1 to {})",
            self.turn, self.few
        );
        let _ = writeln!(
            text,
            "{:>5}{:>11}{:>22}{:>22}{:>18}",
            "moves", "stretches", "none: sol. | shuffled", "few: sol. | shuffled", "fewest: sol. | s."
        );
        for moves in 2..=longest {
            let (s, r) = (&found.stretches[moves], &shuffled.stretches[moves]);
            if s.count == 0 {
                break;
            }
            let share = |part: usize, of: &Stretches| percent(part as f64, of.count as f64);
            let pair = |a: usize, b: usize| format!("{:.2}% | {:.2}%", share(a, s), share(b, r));
            let least = |least: Option<usize>| least.map_or("-".to_string(), |least| least.to_string());
            let fewest = format!("{} | {}", least(s.least), least(r.least));
            let (none, few) = (pair(s.nothing, r.nothing), pair(s.few, r.few));
            let _ = writeln!(text, "{moves:>5}{:>11}{none:>22}{few:>22}{fewest:>18}", s.count);
        }

        let named = |changed: u64| {
            let all = &self.groups.groups;
            let names = (0..all.len()).filter(|&g| changed >> g & 1 == 1).map(|g| all[g].name.as_str());
            names.collect::<Vec<&str>>().join(" + ")
        };
        let with_few = |m: &Measured| {
            let stretches: usize = m.stretches.iter().map(|stats| stats.few).sum();
            let after = if stretches > 0 { m.after_few as f64 / stretches as f64 } else { 0.0 };
            let paths = percent(m.with_few as f64, m.paths as f64);
            let moves = percent(m.in_few as f64, m.moves as f64);
            format!("{paths:.1}% of the paths have one, {moves:.1}% of the moves lie in one, {after:.1} follow one")
        };
        let mut few: Vec<_> = found.few.iter().collect();
        few.sort_by_key(|&(kind, &(times, bricks, _))| (std::cmp::Reverse(times), bricks, kind.len(), kind.clone()));
        let _ = writeln!(text, "\nThe stretches that change few bricks");
        let _ = writeln!(text, "  solutions: {}\n  shuffled:  {}", with_few(&found), with_few(&shuffled));
        let _ = writeln!(text, "by kind ({} in the solutions; turned, mirrored or undone is the same kind)", few.len());
        let _ = writeln!(text, "{:>5}{:>9}{:>8}   {:<28}moves", "times", "shuffled", "bricks", "groups");
        for &(kind, &(times, bricks, changed)) in few.iter().take(listed) {
            let by_chance = shuffled.few.get(kind).map_or(0.0, |&(times, _, _)| times as f64 * per_walk);
            let (groups, moves) = (named(changed), self.words.format(kind));
            let _ = writeln!(text, "{times:>5}{by_chance:>9.1}{bricks:>8}   {groups:<28}{moves}");
        }

        let _ = writeln!(text, "\nStretches of 3 to {RECURRING} moves that recur, by kind");
        let _ = writeln!(
            text,
            "{:>5}{:>26}   the most frequent: times (shuffled), bricks, moves",
            "moves", "ten kinds are: sol. | s."
        );
        for moves in 3..=RECURRING.min(longest) {
            let mut kinds: Vec<(&Vec<u8>, &usize)> = found.recurring_of(moves).collect();
            if kinds.is_empty() {
                break;
            }
            kinds.sort_by_key(|&(kind, &times)| (std::cmp::Reverse(times), kind.clone()));
            let top: Vec<String> = kinds
                .iter()
                .take(3)
                .map(|&(kind, &times)| {
                    let by_chance = shuffled.recurring.get(kind).copied().unwrap_or(0) as f64 * per_walk;
                    let bricks = self.changed(&self.words.moves(kind)).0;
                    format!("{times} ({by_chance:.1}), {bricks}, {}", self.words.format(kind))
                })
                .collect();
            // The share of all stretches that the ten most frequent kinds make up.
            let mut by_chance: Vec<usize> = shuffled.recurring_of(moves).map(|(_, &times)| times).collect();
            by_chance.sort_by_key(|&times| std::cmp::Reverse(times));
            let ten = |times: &mut dyn Iterator<Item = usize>, m: &Measured| {
                percent(times.take(10).sum::<usize>() as f64, m.stretches[moves].count as f64)
            };
            let counts = format!(
                "{:.1}% | {:.1}%",
                ten(&mut kinds.iter().map(|&(_, &times)| times), &found),
                ten(&mut by_chance.into_iter(), &shuffled)
            );
            let _ = writeln!(text, "{moves:>5}{counts:>26}   {}", top.join(" · "));
        }
        text
    }
}

/// `cube` after move `mv`.
fn turned(tables: &CubeTables, cube: &[u8], mv: u8) -> Vec<u8> {
    tables.permutation(mv).iter().map(|&from| cube[from as usize]).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_turns_and_moves_are_two_readings_of_one_word() {
        for (n, moves) in [(2, 6), (3, 12), (3, 18), (4, 18), (4, 24), (5, 30)] {
            let tables = CubeTables::with_moves(n, moves);
            let (words, analysis) = (Words::new(tables), PathAnalysis::new(tables));
            let word: Vec<u8> = (0..14).map(|i| ((i * 7 + 3) * (i + 2) % moves) as u8).collect();
            let real = words.real(&word);
            assert_eq!(words.moves(&real), word, "{n}");
            // Turned, mirrored or undone, the layer turns change as many bricks.
            let undone: Vec<u8> = real.iter().rev().map(|&mv| mv ^ 1).collect();
            let mut kinds = 0;
            for map in words.maps.iter().flatten() {
                for image in [&real, &undone] {
                    let image: Vec<u8> = image.iter().map(|&mv| map[mv as usize]).collect();
                    let moves = words.moves(&image);
                    assert_eq!(analysis.changed(&moves).0, analysis.changed(&word).0, "{n}");
                    assert_eq!(words.kind(&moves), words.kind(&word), "{n}");
                    kinds += 1;
                }
            }
            assert_eq!(kinds, if moves == 6 * n || n == 3 { 96 } else { 12 }, "{n}");
        }
    }

    #[test]
    fn a_held_layers_move_turns_that_layer() {
        // On the 4x4x4 `D` turns the three layers above it the other way and so leaves the cube
        // turned: the `R` after it turns the layer that was at the front or the back before.
        let tables = CubeTables::get(4);
        let words = Words::new(tables);
        let real = words.real(&tables.parse("D R").unwrap());
        assert_eq!(real[0], tables.parse("D").unwrap()[0]);
        let layer = |name: &str| tables.parse(name).unwrap()[0] / 2;
        assert!(["F", "B"].iter().any(|side| real[1] / 2 == layer(side)), "{}", words.format(&real));
    }

    #[test]
    fn stretches_are_known_by_the_bricks_they_change() {
        let tables = CubeTables::with_moves(3, 12);
        let analysis = PathAnalysis::new(tables);
        assert_eq!((analysis.turn, analysis.few), (8, 4));
        let changed = |moves: &str| analysis.changed(&tables.parse(moves).unwrap());
        assert_eq!(changed("R U R' U'"), (7, 0b011));
        // Three corners change places, nothing else does.
        assert_eq!(changed("R U' L' U R' U' L U"), (3, 0b001));
        assert_eq!(changed("R U U' R'"), (0, 0));
    }

    #[test]
    fn a_tutorial_sequence_is_a_commutator_between_a_setup_and_its_undoing() {
        // "F2 U L R' F2 L' R U F2" of the tutorials moves three edges of the 3x3x3 and nothing else.
        let tables = CubeTables::with_moves(3, 18);
        let (words, analysis) = (Words::new(tables), PathAnalysis::new(tables));
        let tutorial = tables.parse("F2 U L R' F2 L' R U F2").unwrap();
        assert_eq!(analysis.changed(&tutorial), (3, 0b010));
        // As layer turns it is: set up with `F F U`, turn the middle layer, `U U`, undo the two,
        // undo the setup. The cube it leaves is the tutorial's.
        let found = [("2R", "2R'"), ("2R'", "2R")].iter().any(|(middle, undo)| {
            let real = tables.parse(&format!("F2 U {middle} U2 {undo} U2 U' F2")).unwrap();
            let back = words.moves(&real).into_iter().rev().map(|mv| mv ^ 1);
            let both: Vec<u8> = tutorial.iter().copied().chain(back).collect();
            analysis.changed(&both) == (0, 0)
        });
        assert!(found);
    }

    #[test]
    fn groups_that_come_into_order_early_are_found() {
        // A 4x4x4 whose last move turns an inner layer: the corners are in order one move earlier.
        let tables = CubeTables::get(4);
        let analysis = PathAnalysis::new(tables);
        let path = tables.parse("U 2R").unwrap();
        let found = analysis.measure(std::slice::from_ref(&path), 4);
        assert_eq!((found.paths, found.moves), (1, 2));
        assert_eq!(found.finished, [(1.0, 0.5), (0.0, 0.0), (0.0, 0.0)]);
        assert_eq!(found.orders.keys().collect::<Vec<_>>(), ["corners > edges 2 = centres 2,2"]);
        assert_eq!(found.stretches[2].count, 1);
        let report = analysis.report(&[path], 4, 3, 12, 1);
        assert!(report.contains("1 solutions, 2 moves"), "{report}");
        assert!(report.contains("corners"), "{report}");
    }

    #[test]
    fn a_commutator_in_a_solution_is_reported_as_a_stretch_that_changes_few_bricks() {
        let tables = CubeTables::with_moves(3, 12);
        let analysis = PathAnalysis::new(tables);
        let path = tables.parse("F R U' L' U R' U' L U").unwrap();
        let found = analysis.measure(std::slice::from_ref(&path), 8);
        let three_corners = analysis.words.kind(&path[1..]);
        assert_eq!(found.few.get(&three_corners), Some(&(1, 3, 0b001)));
        assert_eq!(found.stretches[8].few, 1);
        assert_eq!((found.with_few, found.in_few, found.after_few), (1, 8, 0));
        let marks = analysis.in_few(&path, 8);
        assert_eq!(marks[0], (false, false));
        assert_eq!(marks[1], (true, true));
        assert!(marks[2..].iter().all(|&mark| mark == (true, false)));
        // The yardsticks: walks as long as the solution, and the solution's own moves in other orders.
        let walks = analysis.random_walks(std::slice::from_ref(&path), 5, 7);
        assert_eq!(walks.len(), 5);
        assert!(walks.iter().all(|walk| walk.len() == 9));
        let sorted = |path: &Vec<u8>| path.iter().copied().collect::<std::collections::BTreeSet<u8>>();
        let shuffled = analysis.shuffled(std::slice::from_ref(&path), 5, 7);
        assert!(shuffled.len() == 5 && shuffled.iter().all(|other| sorted(other) == sorted(&path) && other.len() == 9));
    }

    #[test]
    fn a_commutator_is_found_without_the_setup_turns_around_it() {
        let tables = CubeTables::with_moves(4, 24);
        let analysis = PathAnalysis::new(tables);
        assert_eq!(analysis.few(), 6);
        // A path is the cube's moves: where a layer is held still, not the layers that turn.
        let moves = |word: &str| analysis.words.moves(&tables.parse(word).unwrap());
        // Two cycles of three centres, and around them a turn and its undoing: six centres too.
        let run = moves("F U 2U 2L 2U' 2L' U' F");
        assert_eq!(analysis.changed(&run[1..7]).0, 6);
        assert_eq!(analysis.cores(&run, 10), [(2, 4)]);
        // A cycle of three edges between its setup turns, then the centres again.
        let run = moves("U L F L' 2F' L F' L' 2F U' D 2U 2L 2U' 2L'");
        assert_eq!(analysis.cores(&run, 10), [(1, 8), (11, 4)]);
        assert_eq!(analysis.cores(&run, 7), [(11, 4)]);
        // Four turns of one layer change nothing, and nothing that holds them counts.
        let run = moves("2U 2L 2U' U U U U 2L'");
        assert!(analysis.cores(&run, 10).is_empty());
    }
}
