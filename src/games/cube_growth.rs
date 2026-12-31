//! Sequences of turns that a cube gets as moves while a network learns to solve it, chosen from
//! where its beam searches fail.
//!
//! A network trained on scrambles brings a cube to a few bricks from solved and often no
//! further: the rest of the way is a commutator of eight to twelve turns, and each of them but
//! the last makes the cube look worse. As one move ([`set_sequences`]) the search finds it, and
//! the network learns when to take it. Which sequences a cube needs is not given: a run finds
//! out. It solves fresh cubes with the beam search as it is ([`probe`]), and for every search
//! that fails it asks whether one of the cubes the beam kept was one commutator from solved
//! ([`Growth`], a table made forwards from the solved cube). The commutators that would have
//! finished failed searches are counted by kind, and a [`Rule`] decides whether the commonest
//! becomes a move. The same for every cube size; nothing in it knows how a cube is solved.
//!
//! The rule is hard to pass on purpose: every sequence that is a move makes a search wider and
//! slower, and solutions longer. A size whose searches rarely fail gets none.

use std::collections::HashMap;
use std::fmt;
use std::io::{self, Read, Write};
use std::path::Path;
use std::sync::OnceLock;

use serde::{Deserialize, Serialize};

use super::cube_sequences::{Colors, Sequences, images, undo};
use super::ncube::{
    CubeTables, MAX_SIZE, SEQUENCE_TURNS, SLOTTED_MOVES, StickerCube, all_turns, sequences, set_sequences,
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

/// A cube size's known endings: the cubes that one commutator between setups makes of the solved
/// cube, where it changes up to three bricks, each with the turns that solve it; and the kinds
/// of those commutators.
pub struct Growth {
    survey: Sequences<'static>,
    /// What each such cube shows, with the single turns that solve it.
    pub endings: Endings,
    /// Per kind of ending the shortest one.
    shortest: HashMap<Colors, Vec<u8>>,
}

/// A kind of ending that would have finished failed searches.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// The failed searches it would have finished.
    pub hits: usize,
    /// The shortest sequence of the kind, in notation.
    pub word: String,
    pub turns: usize,
    /// What it does to the cube's bricks.
    pub what: String,
    /// Whether the cube has it as a move already.
    pub is_move: bool,
}

impl Growth {
    /// The endings of the `n`-cube, made on first use (two seconds for the 3×3×3, a minute and
    /// a half for the 5×5×5) and kept in `dir`, if given, for the next process.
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
            let mut shortest = HashMap::<Colors, Vec<u8>>::new();
            for rest in endings.values() {
                let kind = survey.kind(&survey.effect(rest));
                if shortest.get(&kind).is_none_or(|known| (rest.len(), rest) < (known.len(), known)) {
                    shortest.insert(kind, rest.clone());
                }
            }
            Self { survey, endings, shortest }
        })
    }

    /// The kind of the sequence `word`, in the cube's single turns.
    fn kind(&self, word: &[u8]) -> Colors {
        self.survey.kind(&self.survey.effect(word))
    }

    /// The kinds of the endings `rests`, the commonest first: of equally common ones the shorter.
    pub fn candidates(&self, rests: &[Vec<u8>]) -> Vec<Candidate> {
        let tables = CubeTables::with_moves(self.survey.groups.n, all_turns(self.survey.groups.n));
        // A sequence is a move with its undoing, which on a cube with bricks that look alike is
        // a kind of its own.
        let moves: Vec<Colors> = sequences(tables.n)
            .iter()
            .map(|word| tables.parse(word).expect("a sequence of the cube"))
            .flat_map(|turns| [undo(&turns), turns])
            .map(|turns| self.kind(&self.survey.words.moves(&turns)))
            .collect();
        let mut hits = HashMap::<Colors, usize>::new();
        rests.iter().for_each(|rest| *hits.entry(self.kind(rest)).or_default() += 1);
        let mut candidates: Vec<Candidate> = hits
            .into_iter()
            .map(|(kind, hits)| {
                let word = &self.shortest[&kind];
                Candidate {
                    hits,
                    word: self.survey.format(word),
                    turns: word.len(),
                    what: self.survey.describe(&self.survey.effect(word)).1,
                    is_move: moves.contains(&kind),
                }
            })
            .collect();
        candidates.sort_by(|a, b| (b.hits, a.turns, &a.word).cmp(&(a.hits, b.turns, &b.word)));
        candidates
    }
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
    /// Searches that ended without a solution.
    pub failed: usize,
    /// Of those, the ones that kept a cube one known ending from solved.
    pub explained: usize,
    /// The kinds of those endings, the commonest first.
    pub candidates: Vec<Candidate>,
    pub evaluations: u64,
}

/// Solves `tasks` as `search` says, and searches those that fail once more with the endings of
/// `growth` as a measure: the search ends where it keeps a cube that one of them solves. The
/// searches that count are those the unchanged search fails.
pub fn probe<C, E, const S: usize, const I: usize, const P: usize>(
    evaluator: &E,
    tasks: &[BeamTask<S>],
    search: BeamSearch,
    group: usize,
    threads: usize,
    growth: &'static Growth,
) -> Probe
where
    C: StickerCube<S, I, P>,
    E: BatchEvaluator<I, P, 1>,
{
    let (ends, evaluations) = beam_search_many::<C, E, S, I, P>(evaluator, tasks, search, group, threads, None);
    let unsolved = ends.iter().filter(|(_, end)| end.solution.is_none());
    let failed: Vec<BeamTask<S>> = unsolved.map(|&(i, _)| tasks[i]).collect();
    let measured = BeamSearch { endings: Some(&growth.endings), ..search };
    let (ends, more) = beam_search_many::<C, E, S, I, P>(evaluator, &failed, measured, group, threads, None);
    // The rest of the way of a search that an ending finished: single turns.
    let mut rests: Vec<Vec<u8>> = Vec::new();
    for (_, end) in &ends {
        if let (BeamStop::Ending(turns), Some(solution)) = (end.stop, &end.solution) {
            rests.push(solution[solution.len() - turns..].iter().map(|&turn| turn as u8).collect());
        }
    }
    Probe {
        cubes: tasks.len(),
        failed: failed.len(),
        explained: rests.len(),
        candidates: growth.candidates(&rests),
        evaluations: evaluations + more,
    }
}

/// When a cube gets one more sequence as a move: its searches fail too often, and one sequence
/// alone would have finished enough of the failed ones, standing out among those that would
/// have finished any. A search that fails far from solved asks for no sequence: there the
/// network is too weak for the beam's width, and more moves do not help it.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Rule {
    /// The share of searches that may fail: up to it the cube's moves are good enough.
    pub fail: f64,
    /// The failed searches one kind of ending must have finished, at least,
    pub hits: usize,
    /// and their share of the failed searches that any known ending would have finished.
    pub share: f64,
}

impl Default for Rule {
    fn default() -> Self {
        Self { fail: 0.05, hits: 10, share: 0.25 }
    }
}

/// What a [`Rule`] makes of a [`Probe`].
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub enum Verdict {
    /// Few enough searches fail.
    GoodEnough,
    /// No kind of ending would have finished enough of the failed searches.
    NoneClear,
    /// The commonest is a move already: the network has yet to learn to take it.
    Learning(String),
    /// The commonest has more turns than a network sees of a sequence.
    TooLong(String),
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
            Self::Learning(word) => write!(f, "{word} is a move already and not yet taken, nothing added"),
            Self::TooLong(word) => write!(f, "{word} has more than {SEQUENCE_TURNS} turns, nothing added"),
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
        let Some(top) = probe.candidates.first().filter(|top| top.hits >= self.hits.max(1)) else {
            return Verdict::NoneClear;
        };
        let word = top.word.clone();
        let base = CubeTables::with_moves(n, all_turns(n));
        let room = SLOTTED_MOVES - CubeTables::with_moves(n, SLOTTED_MOVES).moves();
        match () {
            () if (top.hits as f64) < self.share * probe.explained as f64 => Verdict::NoneClear,
            () if top.is_move => Verdict::Learning(word),
            () if top.turns > SEQUENCE_TURNS => Verdict::TooLong(word),
            () if images(base, &word).len() > room => Verdict::NoRoom(word),
            () => Verdict::Add(word),
        }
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

    fn candidate(hits: usize, word: &str, is_move: bool) -> Candidate {
        Candidate { hits, word: word.to_string(), turns: word.split(' ').count(), what: String::new(), is_move }
    }

    fn probed(failed: usize, candidates: Vec<Candidate>) -> Probe {
        let explained = candidates.iter().map(|c| c.hits).sum();
        Probe { cubes: 300, failed, explained, candidates, evaluations: 0 }
    }

    #[test]
    fn a_sequence_becomes_a_move_only_if_it_alone_would_finish_enough_failed_searches() {
        with_chosen_sequences();
        let (rule, cycle) = (Rule::default(), "2U F 2R' 2F' 2R F' 2R' 2F 2R 2U'");
        let verdict = |failed, candidates| rule.verdict(4, &probed(failed, candidates));
        // Few searches fail: whatever they ask for.
        assert_eq!(verdict(15, vec![candidate(15, cycle, false)]), Verdict::GoodEnough);
        assert_eq!(verdict(16, vec![candidate(15, cycle, false)]), Verdict::Add(cycle.to_string()));
        // Many fail and few of them near solved, or for many different sequences: none is added.
        assert_eq!(verdict(300, vec![]), Verdict::NoneClear);
        assert_eq!(verdict(300, vec![candidate(9, cycle, false)]), Verdict::NoneClear);
        let flat = (0..5).map(|_| candidate(10, cycle, false)).collect();
        assert_eq!(verdict(300, flat), Verdict::NoneClear);
        // One the cube has already is to be learned, and one too long for a network is none.
        assert_eq!(verdict(60, vec![candidate(40, cycle, true)]), Verdict::Learning(cycle.to_string()));
        let long = "U U 2L F 2R F' 2L' F 2R' F' U' U'";
        assert_eq!(verdict(60, vec![candidate(40, long, false)]), Verdict::TooLong(long.to_string()));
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

    #[test]
    fn a_failed_search_one_commutator_from_solved_names_it() {
        with_chosen_sequences();
        let growth = Growth::get(3, None);
        let tables = CubeTables::with_moves(3, 18);
        // Three corners in a cycle: eight turns, and no move of the cube. A beam of one cube
        // that knows nothing finds no way back; the cube itself is a known ending.
        let turns = tables.parse("U L D L' U' L D' L'").unwrap();
        let turned = |cube, &turn: &u8| SequenceCube3::turn(&cube, turn.into());
        let stickers = turns.iter().fold(SequenceCube3::solved(), turned);
        let flat = FnBatchEvaluator(|_: &[[f32; 324]], p: &mut [[f32; SLOTTED_MOVES]], v: &mut [[f32; 1]]| {
            p.iter_mut().for_each(|p| p.fill(0.0));
            v.iter_mut().for_each(|v| v[0] = 0.5);
        });
        let (tasks, search) = ([BeamTask { stickers, budget: 8 }], BeamSearch::new(1, BeamRanking::Policy, 64));
        let found = probe::<SequenceCube3, _, 54, 324, SLOTTED_MOVES>(&flat, &tasks, search, 1, 1, growth);
        assert_eq!((found.cubes, found.failed, found.explained), (1, 1, 1));
        let [top] = &found.candidates[..] else { panic!("one kind of ending: {:?}", found.candidates) };
        assert_eq!((top.hits, top.turns, top.what.as_str(), top.is_move), (1, 8, "corners 3-cycle", false));
        // The 3x3x3's own cycle of three edges is a move already.
        let edges = growth.survey.words.moves(&tables.parse("L' U L 2U L' U' L 2U'").unwrap());
        let [known] = &growth.candidates(&[edges])[..] else { panic!("one kind") };
        assert!(known.is_move && known.what == "edges 2 3-cycle");
    }

    /// A minute and a half for the 5×5×5's table.
    #[test]
    #[ignore = "slow"]
    fn the_endings_reach_every_kind_of_brick_of_a_cube() {
        with_chosen_sequences();
        let reached = |n: usize| -> Vec<String> {
            let growth = Growth::get(n, None);
            let all = growth.shortest.values().map(|word| growth.survey.describe(&growth.survey.effect(word)).1);
            all.collect::<std::collections::BTreeSet<_>>().into_iter().collect()
        };
        assert_eq!(reached(4), ["centres 2,2 3-cycle", "corners 3-cycle", "edges 2 3-cycle"]);
        let both = "edges 3 3-cycle; centres 2,3 2 × swap";
        let (centres, edges) = (["centres 2,2 3-cycle", "centres 2,3 3-cycle"], ["edges 2 3-cycle", "edges 3 3-cycle"]);
        assert_eq!(reached(5), [&centres[..], &["corners 3-cycle"], &edges, &[both]].concat());
        // What searches of the 4×4×4 with single turns end one sequence from is the cycle of
        // three edges chosen by hand, a move here: found in another of its images.
        let (growth, tables) = (Growth::get(4, None), CubeTables::with_moves(4, 24));
        let found = growth.survey.words.moves(&tables.parse("U L F L' 2F' L F' L' 2F U'").unwrap());
        let [edges] = &growth.candidates(&[found])[..] else { panic!("one kind") };
        assert!(edges.is_move && edges.turns == 10);
        // The two commutators of four turns move six centres: none of the endings.
        let short = growth.kind(&growth.survey.words.moves(&tables.parse("2U 2L 2U' 2L'").unwrap()));
        assert!(!growth.shortest.contains_key(&short));
    }
}
