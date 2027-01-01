//! Sequences of turns that a cube gets as moves while a network learns to solve it, chosen from
//! what its beam searches do.
//!
//! A network trained on scrambles of single turns finds some sequences by itself, turn by turn,
//! where each turn but the last makes the cube look worse: commutators, which change a few
//! bricks and leave the others. The shortest it finds often; the longer ones, of eight to ten
//! turns, it misses, and its searches end a few bricks from solved. As one move
//! ([`set_sequences`]) a search finds either at once, and the network learns when to take it.
//!
//! Which sequences a cube needs is not given: a run finds out, and nothing in it knows how a cube
//! is solved. It solves fresh cubes with the beam search as it is ([`probe`]), which ends where
//! it keeps a cube that one commutator solves ([`Growth::endings`], a table made forwards from
//! the solved cube; so a search shows a sequence the network cannot find yet). In the paths of
//! those searches, turn by turn, it counts the stretches that change few bricks and hold no
//! shorter one that does ([`PathAnalysis::cores`]), by kind, beside how often the same turns in
//! other orders hold them. A [`Rule`] decides whether the commonest that is no move yet becomes
//! one. A search that fails has a path too, the one it would have gone on with: a cube no search
//! solves yet shows what its network does as well.
//!
//! How often the walks of training take a sequence follows how often the searches do
//! ([`followed`]): what a search takes in one move of a hundred need not be every tenth step of
//! a scramble.
//!
//! The rule is hard to pass on purpose: every sequence that is a move makes a search wider and
//! slower. A size whose searches rarely fail gets none.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::OnceLock;

use rand::prelude::{SeedableRng, SliceRandom, SmallRng};
use serde::{Deserialize, Serialize};

use super::cube_paths::PathAnalysis;
use super::cube_sequences::{Sequences, images};
use super::ncube::{
    CubeTables, MAX_SIZE, SEQUENCE_TURNS, SLOTTED_MOVES, StickerCube, all_turns, sequence_moves, sequences,
    set_sequences,
};
use super::rubiks_beam::{BeamSearch, BeamStop, BeamTask, Endings, beam_search_many};
use crate::checkpoints::CubeSequences;
use crate::inference::BatchEvaluator;

/// The table's commutators `A B A' B'` have parts `A` and `B` of up to so many turns.
const PARTS: usize = 3;
/// With the setups around a commutator, an ending has up to so many turns.
const LONGEST: usize = 14;
/// An ending changes up to so many bricks.
const BRICKS: usize = 3;
/// The other orders each path's turns are counted in, for what chance alone shows.
const ORDERS: usize = 8;
/// The share of the steps of scramble walks that a sequence is which a run has just made a move,
pub const START: f64 = 0.05;
/// and the least any sequence is, however rarely the searches take it: what a network never sees
/// it forgets, and then no search takes it.
pub const FLOOR: f64 = 0.01;

/// Per cube size, the share of the steps of scramble walks that each of its sequences is.
pub type SequenceShares = BTreeMap<usize, Vec<f64>>;

/// What a run knows of a cube size to choose its sequences: the cubes that one commutator
/// between setups makes of the solved cube, where it changes up to three bricks, each with the
/// turns that solve it; and how to read the paths of its searches.
pub struct Growth {
    survey: Sequences<'static>,
    paths: PathAnalysis<'static>,
    /// What each such cube shows, with the single turns that solve it.
    pub endings: Endings,
}

/// Paths that hold a kind of stretch, and how many of them would with their turns in another
/// order.
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Held {
    pub paths: usize,
    pub chance: f64,
}

impl Held {
    /// The paths that hold the stretch beyond what the order of their turns explains.
    pub fn beyond_chance(&self) -> f64 {
        self.paths as f64 - self.chance
    }
}

/// A kind of stretch that changes few bricks, as the paths of searches hold it in single turns:
/// turned, mirrored or undone it is the same kind, the one a sequence is a move with ([`images`]).
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// The searches whose path holds it,
    pub searches: Held,
    /// and of them those that found a solution.
    pub solutions: Held,
    /// The sequence in notation.
    pub word: String,
    pub turns: usize,
    /// What it does to the cube's bricks.
    pub what: String,
    /// Whether the cube has it as a move already.
    pub is_move: bool,
}

impl Growth {
    /// What a run knows of the `n`-cube, made on first use (the endings take two seconds for the
    /// 3×3×3, a minute and a half for the 5×5×5) and kept in `dir`, if given, for the next
    /// process.
    pub fn get(n: usize, dir: Option<&Path>) -> &'static Self {
        static MADE: [OnceLock<Growth>; MAX_SIZE + 1] = [const { OnceLock::new() }; MAX_SIZE + 1];
        MADE[n].get_or_init(|| {
            let tables = CubeTables::with_moves(n, all_turns(n));
            let survey = Sequences::new(tables, Some(BRICKS));
            let file = dir.map(|dir| dir.join(format!("endings{n}.bin")));
            let kept = file.as_ref().and_then(|file| read(file, n).ok());
            let endings = kept.unwrap_or_else(|| {
                let endings = survey.endings(PARTS, LONGEST);
                if let Some(file) = &file {
                    write(file, n, &endings).unwrap_or_else(|e| eprintln!("{}: {e}", file.display()));
                }
                endings
            });
            Self { survey, paths: PathAnalysis::new(tables), endings }
        })
    }

    /// Per kind of stretch, how many of `paths` hold it, and how many of those that are
    /// solutions: a path is its runs of single turns, and its stretches are those that change few
    /// bricks and hold no shorter one that does, of up to as many turns as a move may have. A
    /// path counts once, however often it holds a kind: a network that has lost its way repeats
    /// itself.
    fn count(&self, paths: &[Way]) -> HashMap<Vec<u8>, [usize; 2]> {
        let threads = std::thread::available_parallelism().map_or(1, |n| n.get());
        let held = |path: &Way| {
            let kinds = |run: &Vec<u8>| {
                let kind = |(start, turns): (usize, usize)| self.paths.words.kind(&run[start..start + turns]);
                self.paths.cores(run, SEQUENCE_TURNS).into_iter().map(kind).collect::<Vec<_>>()
            };
            let kinds: std::collections::BTreeSet<Vec<u8>> = path.runs.iter().flat_map(kinds).collect();
            let solves = path.solves;
            kinds.into_iter().map(move |kind| (kind, solves))
        };
        let part = |paths: &[Way]| {
            let mut times = HashMap::<Vec<u8>, [usize; 2]>::new();
            for (kind, solves) in paths.iter().flat_map(held) {
                let [all, solutions] = times.entry(kind).or_default();
                (*all, *solutions) = (*all + 1, *solutions + usize::from(solves));
            }
            times
        };
        let parts: Vec<HashMap<Vec<u8>, [usize; 2]>> = std::thread::scope(|scope| {
            let each = paths.len().div_ceil(threads).max(1);
            let workers: Vec<_> = paths.chunks(each).map(|paths| scope.spawn(move || part(paths))).collect();
            workers.into_iter().map(|worker| worker.join().expect("a thread that counts stretches")).collect()
        });
        let mut times = HashMap::<Vec<u8>, [usize; 2]>::new();
        for (kind, [all, solutions]) in parts.into_iter().flatten() {
            let held = times.entry(kind).or_default();
            *held = [held[0] + all, held[1] + solutions];
        }
        times
    }

    /// The kinds of stretches that `paths` hold (see [`Self::count`]): those that the most
    /// solutions hold beyond chance first, then the most searches, of equal ones the shorter.
    /// `seed` makes the other orders of the turns.
    pub fn candidates(&self, paths: &[Way], seed: u64) -> Vec<Candidate> {
        let n = self.survey.groups.n;
        let tables = CubeTables::with_moves(n, all_turns(n));
        // A sequence is written as the layers that turn, a kind too; a path is the cube's moves.
        let words = &self.paths.words;
        // A sequence the cube has as a move stands for what its turns hold: with setup turns
        // around a shorter stretch that changes few bricks it is a move for that stretch.
        let kinds_of = |word: &String| {
            let word = words.moves(&tables.parse(word).expect("a sequence of the cube"));
            let inner = self.paths.cores(&word, SEQUENCE_TURNS);
            let kind = |(start, turns): (usize, usize)| words.kind(&word[start..start + turns]);
            let kinds: Vec<Vec<u8>> = inner.into_iter().map(kind).collect();
            if kinds.is_empty() { vec![words.kind(&word)] } else { kinds }
        };
        let moves: Vec<Vec<u8>> = sequences(n).iter().flat_map(kinds_of).collect();
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut other = |path: &Way| {
            let mut path = path.clone();
            path.runs.iter_mut().for_each(|run| run.shuffle(&mut rng));
            path
        };
        let copies = paths.iter().flat_map(|path| std::iter::repeat_n(path, ORDERS));
        let shuffled: Vec<Way> = copies.map(&mut other).collect();
        let by_chance = self.count(&shuffled);
        let mut candidates: Vec<Candidate> = self
            .count(paths)
            .into_iter()
            .map(|(kind, held)| {
                let chance = by_chance.get(&kind).copied().unwrap_or_default();
                let held = |of: usize| Held { paths: held[of], chance: chance[of] as f64 / ORDERS as f64 };
                Candidate {
                    searches: held(0),
                    solutions: held(1),
                    word: words.format(&kind),
                    turns: kind.len(),
                    what: self.survey.describe(&self.survey.effect(&words.moves(&kind))).1,
                    is_move: moves.contains(&kind),
                }
            })
            .collect();
        let beyond = |c: &Candidate| [c.solutions.beyond_chance(), c.searches.beyond_chance()];
        let further = |a: &Candidate, b: &Candidate| {
            let (a, b) = (beyond(a), beyond(b));
            b[0].total_cmp(&a[0]).then(b[1].total_cmp(&a[1]))
        };
        candidates.sort_by(|a, b| further(a, b).then_with(|| (a.turns, &a.word).cmp(&(b.turns, &b.word))));
        candidates
    }
}

/// The path of a search as its runs of single turns, between its moves that are sequences, and
/// whether it is a solution.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Way {
    pub runs: Vec<Vec<u8>>,
    pub solves: bool,
}

/// Reads the endings of the `n`-cube kept in `file`.
fn read(file: &Path, n: usize) -> io::Result<Endings> {
    let invalid = || io::Error::new(io::ErrorKind::InvalidData, "not this table");
    let mut bytes = Vec::new();
    std::fs::File::open(file)?.read_to_end(&mut bytes)?;
    let mut rest = bytes.strip_prefix(header(n).as_bytes()).ok_or_else(invalid)?;
    let (stickers, mut endings) = (6 * n * n, Endings::new());
    while !rest.is_empty() {
        let (shown, after) = rest.split_at_checked(stickers).ok_or_else(invalid)?;
        let (&turns, after) = after.split_first().ok_or_else(invalid)?;
        let (word, after) = after.split_at_checked(usize::from(turns)).ok_or_else(invalid)?;
        endings.insert(shown.to_vec(), word.to_vec());
        rest = after;
    }
    Ok(endings)
}

/// Keeps `endings` of the `n`-cube in `file`, written whole.
fn write(file: &Path, n: usize, endings: &Endings) -> io::Result<()> {
    let mut bytes = header(n).into_bytes();
    for (shown, word) in endings {
        bytes.extend(shown);
        bytes.push(word.len() as u8);
        bytes.extend(word);
    }
    let part = file.with_extension("part");
    std::fs::File::create(&part)?.write_all(&bytes)?;
    std::fs::rename(part, file)
}

/// What a kept table starts with: what it was made for.
fn header(n: usize) -> String {
    format!("endings of the {n}-cube: parts {PARTS}, longest {LONGEST}, bricks {BRICKS}\n")
}

/// What searches on fresh cubes tell about a cube's moves.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Probe {
    pub cubes: usize,
    /// Searches that ended without a solution,
    pub failed: usize,
    /// and those that a known ending finished.
    pub ended: usize,
    /// The moves of the searches' paths: of a solution, or of the way a failed search would have
    /// gone on with;
    pub moves: usize,
    /// of them those of solutions,
    pub solution_moves: usize,
    /// and of these, per sequence the cube has as a move, those that were it or one of its
    /// images.
    pub taken: Vec<usize>,
    /// The kinds of stretches that change few bricks in the single turns of the paths, the
    /// commonest first.
    pub candidates: Vec<Candidate>,
    pub evaluations: u64,
}

impl Probe {
    /// Per sequence the cube has as a move, its share of the solutions' moves.
    pub fn used(&self) -> Vec<f64> {
        self.taken.iter().map(|&taken| taken as f64 / self.solution_moves.max(1) as f64).collect()
    }
}

/// Solves `tasks` as `search` says and reads the searches' paths for the stretches `growth`
/// knows as kinds. A run's probe ends where it keeps a cube that an ending of `growth` solves
/// (`search.endings`); without them the paths are the network's own to the last turn. `seed`
/// makes the other orders of their turns.
pub fn probe<C, E, const S: usize, const I: usize, const P: usize>(
    evaluator: &E,
    tasks: &[BeamTask<S>],
    search: BeamSearch,
    (group, threads): (usize, usize),
    growth: &'static Growth,
    seed: u64,
) -> Probe
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    let (ends, evaluations) = beam_search_many::<C, E, S, I, P>(evaluator, tasks, search, group, threads, None);
    let words = sequence_moves(C::SIZE);
    // Per path its runs of single turns between its moves that are sequences: the rest of the
    // way of a search that an ending finished is single turns too.
    let (mut paths, mut taken, mut moves, mut solution_moves) = (Vec::new(), vec![0; words.len()], 0, 0);
    for (_, end) in &ends {
        let Some(path) = end.solution.as_ref().or(end.way.as_ref()) else { continue };
        let solves = end.solution.is_some();
        moves += path.len();
        solution_moves += if solves { path.len() } else { 0 };
        let mut runs = vec![Vec::new()];
        for &mv in path {
            match words.iter().position(|word| word.contains(&usize::from(mv))) {
                Some(word) => {
                    taken[word] += usize::from(solves);
                    runs.push(Vec::new());
                }
                None => runs.last_mut().expect("a run at least").push(mv as u8),
            }
        }
        paths.push(Way { runs, solves });
    }
    Probe {
        cubes: tasks.len(),
        failed: ends.iter().filter(|(_, end)| end.solution.is_none()).count(),
        ended: ends.iter().filter(|(_, end)| matches!(end.stop, BeamStop::Ending(_))).count(),
        moves,
        solution_moves,
        taken,
        candidates: growth.candidates(&paths, seed),
        evaluations,
    }
}

/// When a cube gets one more sequence as a move: its searches fail too often, and the paths of
/// enough of them hold a kind of stretch that is no move yet, beyond what the order of their
/// turns explains. Enough is one of two:
/// - of the searches that found a solution, a number that stands out among the kinds that are
///   no moves: a solution shows what helps to arrive, a sequence the network cannot find yet
///   by the ending that finished the search;
/// - or most of all searches, solved or not: what a network does nearly every time it does on
///   purpose. Less tells nothing: the paths of searches that fail hold many kinds, each in a
///   few of them, what a network does that has lost its way.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rule {
    /// The share of searches that may fail: up to it the cube's moves are good enough.
    pub fail: f64,
    /// The solutions that must hold the stretch beyond chance, at least,
    pub hits: usize,
    /// and that as a share of the same for all kinds that are no moves;
    pub share: f64,
    /// or this share of all searches.
    pub most: f64,
}

impl Default for Rule {
    fn default() -> Self {
        Self { fail: 0.05, hits: 10, share: 0.2, most: 0.5 }
    }
}

/// What a [`Rule`] makes of a [`Probe`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Verdict {
    /// Few enough searches fail.
    GoodEnough,
    /// The paths hold no stretch often enough that is no move yet.
    NoneClear,
    /// The cube has no room for the commonest with its images.
    NoRoom(String),
    /// The cube gets this sequence as a move.
    Add(String),
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::GoodEnough => write!(f, "good enough, nothing added"),
            Self::NoneClear => write!(f, "no sequence stands out, nothing added"),
            Self::NoRoom(word) => write!(f, "no room left for {word}, nothing added"),
            Self::Add(word) => write!(f, "{word} becomes a move"),
        }
    }
}

impl Rule {
    /// Whether the `n`-cube gets a sequence as a move after `probe`, and which.
    pub fn verdict(&self, n: usize, probe: &Probe) -> Verdict {
        if probe.failed as f64 <= self.fail * probe.cubes as f64 {
            return Verdict::GoodEnough;
        }
        // The candidates are in order of their solutions, then of their searches.
        let new = || probe.candidates.iter().filter(|candidate| !candidate.is_move);
        let all: f64 = new().map(|candidate| candidate.solutions.beyond_chance().max(0.0)).sum();
        let enough = (self.hits.max(1) as f64).max(self.share * all);
        let stands_out = |top: &&Candidate| top.solutions.beyond_chance() >= enough;
        let in_most = |top: &&Candidate| top.searches.beyond_chance() >= self.most * probe.cubes as f64;
        let widest = || new().max_by(|a, b| a.searches.beyond_chance().total_cmp(&b.searches.beyond_chance()));
        let Some(top) = new().next().filter(stands_out).or_else(|| widest().filter(in_most)) else {
            return Verdict::NoneClear;
        };
        let base = CubeTables::with_moves(n, all_turns(n));
        let room = SLOTTED_MOVES - CubeTables::with_moves(n, SLOTTED_MOVES).moves();
        let word = top.word.clone();
        if images(base, &word).len() > room { Verdict::NoRoom(word) } else { Verdict::Add(word) }
    }
}

/// The shares the `n`-cube's sequences have of the steps of scramble walks when all of them
/// together have `total` and every move that is a sequence is as likely as another: a sequence
/// with more images has more.
pub fn even_shares(n: usize, total: f64) -> Vec<f64> {
    let words = sequence_moves(n);
    let all = words.iter().map(|word| word.len()).sum::<usize>().max(1) as f64;
    words.iter().map(|word| total * word.len() as f64 / all).collect()
}

impl Rule {
    /// The shares of a cube's sequences after `probe`: each half-way from what it was to the
    /// sequence's share of the moves of the solutions, and at least [`FLOOR`]. Half-way, since a
    /// network takes a sequence the more the more it has seen it: the shares move slowly enough
    /// to watch. Solutions only: what a search does that fails is no measure of use, and with
    /// fewer solutions than a sequence needs to become a move the shares stay.
    pub fn followed(&self, shares: &[f64], probe: &Probe) -> Vec<f64> {
        if probe.cubes - probe.failed < self.hits.max(1) || probe.solution_moves == 0 {
            return shares.to_vec();
        }
        let used = probe.used();
        let half = |share: f64, used: f64| ((share + used) / 2.0).max(FLOOR);
        let toward = |(word, &share): (usize, &f64)| half(share, used.get(word).copied().unwrap_or(0.0));
        shares.iter().enumerate().map(toward).collect()
    }
}

/// The sequences the cubes of a process have as moves: those the checkpoint `from` records, or,
/// for one from before checkpoints recorded them, the ones chosen by hand if `chosen`
/// ([`chosen_words`](super::cube_sequences::chosen_words)); and after them those of `more`
/// (`<n>:<turns separated by dots>`, several separated by `/`, e.g. `4:2U.2L.2U'.2L'/3:U.L.F`).
pub fn given(from: Option<&Path>, chosen: bool, more: &str) -> Result<CubeSequences, String> {
    let by_hand = || (3..=4).map(|n| (n, super::cube_sequences::chosen_words(n))).collect();
    let recorded = from.and_then(crate::checkpoints::read_sequences);
    let mut given: CubeSequences = recorded.unwrap_or_else(|| if chosen { by_hand() } else { CubeSequences::new() });
    for entry in more.split('/').filter(|entry| !entry.is_empty()) {
        let (n, word) = entry.split_once(':').ok_or_else(|| format!("{entry}: expected <cube size>:<turns>"))?;
        let n: usize = n.parse().map_err(|e| format!("{entry}: {e}"))?;
        let (words, word) = (given.entry(n).or_default(), word.replace('.', " "));
        // A run that goes on names them again: its checkpoint has them already.
        if !words.contains(&word) {
            words.push(word);
        }
    }
    Ok(given)
}

/// Gives every cube size its sequences of `given` ([`set_sequences`]), none to the others, so
/// that nothing changes them later in the process.
pub fn set(given: &CubeSequences, sizes: impl IntoIterator<Item = usize>) -> Result<(), String> {
    sizes.into_iter().try_for_each(|n| set_sequences(n, given.get(&n).cloned().unwrap_or_default()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::games::ncube::{SequenceCube3, with_chosen_sequences};
    use crate::games::rubiks_beam::BeamRanking;
    use crate::inference::FnBatchEvaluator;

    /// A kind that `solutions` solutions hold and `searches` searches in all, `chance` of each by
    /// the order of their turns.
    fn candidate(solutions: usize, searches: usize, chance: f64, word: &str, is_move: bool) -> Candidate {
        let (searches, solutions) = (Held { paths: searches, chance }, Held { paths: solutions, chance });
        let (turns, what) = (word.split(' ').count(), String::new());
        Candidate { searches, solutions, word: word.to_string(), turns, what, is_move }
    }

    fn probed(failed: usize, candidates: Vec<Candidate>) -> Probe {
        let (moves, solution_moves, taken) = (1200, 1000, vec![30, 0, 100]);
        Probe { cubes: 300, failed, ended: 0, moves, solution_moves, taken, candidates, evaluations: 0 }
    }

    #[test]
    fn a_sequence_becomes_a_move_if_solutions_hold_it_or_most_searches_do() {
        with_chosen_sequences();
        let (rule, cycle) = (Rule::default(), "2U F 2R' 2F' 2R F' 2R' 2F 2R 2U'");
        let verdict = |failed, candidates| rule.verdict(4, &probed(failed, candidates));
        let add = Verdict::Add(cycle.to_string());
        // Few searches fail: whatever their paths hold.
        assert_eq!(verdict(15, vec![candidate(15, 15, 0.0, cycle, false)]), Verdict::GoodEnough);
        assert_eq!(verdict(16, vec![candidate(15, 15, 0.0, cycle, false)]), add);
        // Many fail, and their solutions hold nothing often, or what their turns hold in any
        // order, or many kinds each as often as another.
        assert_eq!(verdict(300, vec![]), Verdict::NoneClear);
        assert_eq!(verdict(300, vec![candidate(9, 9, 0.0, cycle, false)]), Verdict::NoneClear);
        assert_eq!(verdict(300, vec![candidate(40, 40, 30.5, cycle, false)]), Verdict::NoneClear);
        let flat = (0..6).map(|_| candidate(40, 40, 0.0, cycle, false)).collect();
        assert_eq!(verdict(300, flat), Verdict::NoneClear);
        // Searches that fail count only where most of all searches hold the stretch.
        assert_eq!(verdict(300, vec![candidate(0, 149, 0.0, cycle, false)]), Verdict::NoneClear);
        assert_eq!(verdict(300, vec![candidate(0, 150, 0.0, cycle, false)]), add);
        let lost = (0..3).map(|_| candidate(2, 60, 0.0, "U L U' 2L'", false));
        let lost = lost.chain([candidate(0, 180, 0.0, cycle, false)]);
        assert_eq!(verdict(300, lost.collect()), add);
        // What is a move already is passed over for the commonest that is none.
        let (taken, next) = (candidate(40, 290, 0.0, "2U 2L 2U' 2L'", true), candidate(12, 12, 1.0, cycle, false));
        assert_eq!(verdict(60, vec![taken.clone(), next]), add);
        assert_eq!(verdict(60, vec![taken]), Verdict::NoneClear);
    }

    #[test]
    fn a_sequences_share_of_the_walks_follows_how_often_searches_take_it() {
        with_chosen_sequences();
        // As likely as another, each move that is a sequence: the 4x4x4's three have 48 images each.
        let close = |(a, b): (&f64, &f64)| (a - b).abs() < 1e-12;
        let near = |shares: &[f64], to: &[f64]| shares.len() == to.len() && shares.iter().zip(to).all(close);
        assert!(near(&even_shares(4, 0.15), &[0.05; 3]));
        assert!(near(&even_shares(3, 0.15), &[0.03, 0.12]), "24 and 96 images");
        // Half-way to 3%, to none and to 10% of the solutions' moves, and never below the floor.
        let rule = Rule::default();
        let after = rule.followed(&[0.05, 0.015, 0.05], &probed(0, Vec::new()));
        assert!(near(&after, &[0.04, FLOOR, 0.075]), "{after:?}");
        // Fewer solutions than a sequence needs to become a move tell nothing.
        assert_eq!(rule.followed(&[0.05, 0.02], &probed(291, Vec::new())), [0.05, 0.02]);
        assert_ne!(rule.followed(&[0.05, 0.02], &probed(290, Vec::new())), [0.05, 0.02]);
    }

    #[test]
    fn sequences_come_from_the_checkpoint_or_by_hand_and_the_command_line_adds_some() {
        let given = given(None, true, "4:2U.F.2R'/5:U.R.U'.R'/4:2U.2L.2U'.2L'").unwrap();
        assert_eq!(given[&3].len(), 2);
        assert_eq!(given[&4], ["2U 2L 2U' 2L'", "2U 2L' 2U' 2L", "U F L F' 2L' F L' F' 2L U'", "2U F 2R'"]);
        assert_eq!(given[&5], ["U R U' R'"]);
        assert!(super::given(None, false, "").unwrap().is_empty());
        assert!(super::given(None, false, "U.R").is_err());
    }

    #[test]
    fn kept_endings_are_read_as_written_and_only_for_their_cube() {
        let endings = Endings::from([(vec![1; 24], vec![0, 3, 1]), (vec![2; 24], vec![5])]);
        let file = std::env::temp_dir().join(format!("endings_test_{}.bin", std::process::id()));
        write(&file, 2, &endings).unwrap();
        assert_eq!(read(&file, 2).unwrap(), endings);
        assert!(read(&file, 3).is_err());
        std::fs::remove_file(&file).unwrap();
    }

    /// A network that knows nothing but likes move `liked` best.
    fn liking(liked: usize) -> impl BatchEvaluator<324, SLOTTED_MOVES, 1> {
        FnBatchEvaluator(move |_: &[[f32; 324]], p: &mut [[f32; SLOTTED_MOVES]], v: &mut [[f32; 1]]| {
            p.iter_mut().for_each(|p| {
                p.fill(0.0);
                p[liked] = 5.0;
            });
            v.iter_mut().for_each(|v| v[0] = 0.5);
        })
    }

    #[test]
    fn the_paths_of_searches_name_the_sequences_they_hold_and_the_moves_they_take() {
        with_chosen_sequences();
        let growth = Growth::get(3, None);
        let tables = CubeTables::with_moves(3, 18);
        let turned = |cube, &turn: &u8| SequenceCube3::turn(&cube, turn.into());
        let after = |word: &str| tables.parse(word).unwrap().iter().fold(SequenceCube3::solved(), turned);
        let search = BeamSearch { endings: Some(&growth.endings), ..BeamSearch::new(1, BeamRanking::Policy, 64) };
        let probe = |tasks: &[BeamTask<54>], liked| {
            probe::<SequenceCube3, _, 54, 324, SLOTTED_MOVES>(&liking(liked), tasks, search, (1, 1), growth, 7)
        };
        // Three corners in a cycle: eight turns, and no move of the cube. The cube is a known
        // ending, so the search has its way at once, and the way holds the cycle.
        let found = probe(&[BeamTask { stickers: after("U L D L' U' L D' L'"), budget: 8 }], 0);
        assert_eq!((found.cubes, found.failed, found.ended, found.moves), (1, 0, 1, 8));
        let [top] = &found.candidates[..] else { panic!("one kind of stretch: {:?}", found.candidates) };
        assert_eq!((top.searches.paths, top.solutions.paths, top.turns, top.is_move), (1, 1, 8, false));
        assert_eq!(top.what, "corners 3-cycle");
        // The 3x3x3's own cycle of three edges is a move already.
        let in_moves = |word: &str| growth.paths.words.moves(&tables.parse(word).unwrap());
        let way = |runs: Vec<Vec<u8>>| [Way { runs, solves: false }];
        let edges = growth.candidates(&way(vec![in_moves("L' U L 2U L' U' L 2U'")]), 7);
        let [known] = &edges[..] else { panic!("one kind: {edges:?}") };
        assert!(known.is_move && known.what == "edges 2 3-cycle");
        assert_eq!((known.searches.paths, known.solutions.paths), (1, 0));
        // A path counts once for a kind, and a kind is the same turned as a whole and undone.
        let twice = way(vec![in_moves("U L D L' U' L D' L' F"), in_moves("B F U F' D F U' F' D'")]);
        let [corners] = &growth.candidates(&twice, 7)[..] else { panic!("one kind") };
        assert_eq!((corners.searches.paths, corners.turns), (1, 8));
        // A search that fails has the way it went: here two moves, both the first image of the
        // cube's first sequence, which takes ten of the twenty turns each. They are no use of it:
        // that is counted in solutions.
        let far = BeamTask { stickers: after("U L' F D 2U B' R F' D' L U' B 2F D"), budget: 20 };
        let found = probe(&[far], 18);
        assert_eq!((found.failed, found.ended, found.moves, found.solution_moves), (1, 0, 2, 0));
        assert_eq!(found.taken, [0, 0]);
        assert!(found.candidates.is_empty());
    }

    /// Of all the cubes with up to three bricks out of place, the endings hold the cycles of
    /// three: every one of edges and of centres, and all but 16 of the corners' (those take
    /// more turns than an ending may have). They hold no cube with bricks turned in place or
    /// with two bricks swapped, which no commutator between setups makes.
    #[test]
    #[ignore = "slow"]
    fn the_endings_are_the_cycles_of_three_bricks() {
        with_chosen_sequences();
        let held = |n: usize| -> Vec<(String, usize, usize)> {
            let growth = Growth::get(n, None);
            let (possible, _) = growth.survey.possible();
            assert!(growth.endings.keys().all(|cube| possible.contains_key(cube)));
            let mut by = std::collections::BTreeMap::<String, [usize; 2]>::new();
            for (cube, effect) in &possible {
                let [all, held] = by.entry(growth.survey.describe(effect).1).or_default();
                (*all, *held) = (*all + 1, *held + usize::from(growth.endings.contains_key(cube)));
            }
            by.into_iter().map(|(what, [all, held])| (what, held, all)).collect()
        };
        let row = |what: &str, held: usize, all: usize| (what.to_string(), held, all);
        let twisted = [row("corners 2 twisted", 0, 56), row("corners 3 twisted", 0, 112)];
        let corners = [&twisted[..], &[row("corners 3-cycle", 992, 1008)]].concat();
        let edges3 = [row("edges 2 2 flipped", 0, 66), row("edges 2 3-cycle", 1760, 1760)];
        assert_eq!(held(3), [&corners[..], &edges3].concat());
        let centres = [row("centres 2,2 3-cycle", 2560, 2560), row("centres 2,2 swap", 240, 240)];
        let swaps = [row("corners 1 twisted, swap with a twist", 0, 1008), row("corners swap", 0, 84)];
        let edges4 = [row("edges 2 3-cycle", 4048, 4048), row("edges 2 swap", 0, 276)];
        let mut all4 = [&centres[..], &swaps, &corners, &edges4].concat();
        all4.sort();
        assert_eq!(held(4), all4);
    }

    /// A minute and a half for the 5×5×5's table.
    #[test]
    #[ignore = "slow"]
    fn the_endings_reach_every_kind_of_brick_of_a_cube() {
        with_chosen_sequences();
        let reached = |n: usize| -> Vec<String> {
            // Per kind of ending the shortest: bricks that look alike let longer ones do more.
            let growth = Growth::get(n, None);
            let mut shortest = HashMap::new();
            for rest in growth.endings.values() {
                let kind = growth.survey.kind(&growth.survey.effect(rest));
                if shortest.get(&kind).is_none_or(|known: &&Vec<u8>| (rest.len(), rest) < (known.len(), *known)) {
                    shortest.insert(kind, rest);
                }
            }
            let all = shortest.values().map(|rest| growth.survey.describe(&growth.survey.effect(rest)).1);
            all.collect::<std::collections::BTreeSet<_>>().into_iter().collect()
        };
        assert_eq!(reached(4), ["centres 2,2 3-cycle", "corners 3-cycle", "edges 2 3-cycle"]);
        let both = "edges 3 3-cycle; centres 2,3 2 × swap";
        let (centres, edges) = (["centres 2,2 3-cycle", "centres 2,3 3-cycle"], ["edges 2 3-cycle", "edges 3 3-cycle"]);
        assert_eq!(reached(5), [&centres[..], &["corners 3-cycle"], &edges, &[both]].concat());
        // The paths of the 4×4×4's searches hold the cycle of three edges chosen by hand without
        // its setup turns, eight turns: the cube has it as a move, with them. The two commutators
        // of four turns, moves too, change six centres: the paths hold them, the endings do not.
        let (growth, tables) = (Growth::get(4, None), CubeTables::with_moves(4, 24));
        let run = tables.parse("D U F L F' 2L' F L' F' 2L U' B 2U 2L 2U' 2L' R").unwrap();
        let found = growth.candidates(&[Way { runs: vec![growth.paths.words.moves(&run)], solves: true }], 7);
        let [centres, edges] = &found[..] else { panic!("two kinds, the shorter first: {found:?}") };
        assert_eq!((edges.turns, edges.is_move, edges.what.as_str()), (8, true, "edges 2 3-cycle"));
        assert_eq!((centres.turns, centres.is_move, centres.what.as_str()), (4, true, "centres 2,2 2 × 3-cycle"));
        let moved = |rest: &Vec<u8>| growth.paths.changed(rest).0;
        assert!(growth.endings.values().all(|rest| moved(rest) <= BRICKS));
    }
}
