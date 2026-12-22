//! The Rubik's cube in the Browser Lab's Play tab.
//!
//! Stateless like [`crate::play`]: the browser keeps the moves made from the solved cube (scramble
//! and turns) and sends them with every request; the server returns the stickers to draw, the
//! cube's geometry, and optionally an AlphaZero analysis of the position: per move the network's
//! prior, the search's visits and value, and the move it plays. With `beam`, the network guides a
//! beam search instead ([`crate::games::rubiks_beam`]), which returns a whole solution: it solves
//! cubes far beyond what the MCTS solves.

use std::sync::Arc;
use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::alphazero::{AlphaZeroGame, NnEvaluator};
use crate::backend::NetEvaluator;
use crate::game::PlayerIndex;
use crate::games::rubiks_beam::{BeamRanking, BeamSearch, BeamTask, beam_solve};
use crate::games::rubiks_cube::{
    INPUT_SIZE, MOVE_NAMES, NO_MOVE, NUM_MOVES, NUM_STICKERS, POLICY_SIZE, RubiksCube, RubiksGame, RubiksMove, RubiksState,
    move_axis, sticker_geometry,
};
use crate::inference::{BatchEvaluator, InferenceService};
use crate::mcts::{Distance, MctsSearch, Puct};
use crate::tree::NodeId;
use crate::opponents::OpponentSpec;

/// Inference service over the cube's network.
pub type CubeService = InferenceService<NetEvaluator<INPUT_SIZE, POLICY_SIZE, 1>, INPUT_SIZE, POLICY_SIZE, 1>;

/// `POST /api/play` body for `"game": "rubiks"`.
#[derive(Debug, Deserialize)]
pub struct CubePlayRequest {
    /// Moves made from the solved cube, scramble included (`0..12`, see [`MOVE_NAMES`]).
    #[serde(default)]
    pub moves: Vec<RubiksMove>,
    /// Moves the engine may still use to solve the cube.
    #[serde(default = "default_moves_left")]
    pub moves_left: u8,
    /// Engine to analyse the cube with (AlphaZero only; `None`: cube only).
    #[serde(default)]
    pub engine: Option<OpponentSpec>,
    #[serde(default)]
    pub seed: u64,
    /// Solve by beam search with the engine's network instead of analysing the next move.
    #[serde(default)]
    pub beam: Option<BeamRequest>,
}

/// The beam search of a [`CubePlayRequest`].
#[derive(Debug, Deserialize)]
pub struct BeamRequest {
    /// Cubes kept per step.
    pub width: usize,
    /// How the cubes are ranked: `value`, `policy`, `top<k>` or `mix<weight>` (see [`BeamRanking`]).
    pub ranking: String,
    /// Prior mass expanded per cube (`1`: every move, see [`BeamSearch`]).
    #[serde(default = "full_mass")]
    pub mass: f32,
    /// Keep only cubes within this of the step's best score, in log units (`None`: no margin).
    #[serde(default)]
    pub margin: Option<f32>,
}

const fn full_mass() -> f32 {
    1.0
}

/// Largest beam width a request may ask for: about 700k network evaluations per step.
const MAX_BEAM_WIDTH: usize = 65_536;

const fn default_moves_left() -> u8 {
    100
}

#[derive(Debug, Serialize)]
pub struct CubeResponse {
    /// Colour of every sticker (`0..6`: U white, D yellow, L orange, R red, F green, B blue).
    pub stickers: Vec<u8>,
    pub solved: bool,
    pub geometry: Geometry,
    pub analysis: Option<CubeAnalysis>,
    pub beam: Option<CubeBeam>,
}

/// A beam search's answer.
#[derive(Debug, Serialize)]
pub struct CubeBeam {
    pub engine: String,
    /// The moves to the solved cube (`None`: none found within the moves left).
    pub solution: Option<Vec<RubiksMove>>,
    pub evaluations: u64,
    pub millis: f64,
}

/// Everything needed to draw the cube and animate its moves.
#[derive(Debug, Serialize)]
pub struct Geometry {
    /// Per sticker: the position of its cubie (`x` right, `y` up, `z` front, each `-1..=1`) and
    /// the outward normal of its face.
    pub stickers: Vec<([i8; 3], [i8; 3])>,
    /// Per move: its name and the face it turns (outward normal); even moves turn clockwise as
    /// seen from outside, odd (primed) moves counter-clockwise.
    pub moves: Vec<(&'static str, [i8; 3])>,
}

impl Geometry {
    fn new() -> Self {
        Self {
            stickers: (0..NUM_STICKERS).map(sticker_geometry).collect(),
            moves: (0..NUM_MOVES).map(|mv| (MOVE_NAMES[mv as usize], move_axis(mv))).collect(),
        }
    }
}

#[derive(Debug, Serialize)]
pub struct CubeAnalysis {
    pub engine: String,
    /// The move the engine plays.
    pub chosen: RubiksMove,
    /// Per move, most visited first.
    pub moves: Vec<CubeMoveStat>,
    /// Search value of the cube along the chosen move: `γ^(moves to solved)` as the search
    /// estimates it (`0`: no solve in sight). Averaging over the search's detours makes it a
    /// cautious estimate.
    pub value: f32,
    /// Moves to solved along the chosen move (`None`: no solve in sight).
    pub distance: Option<f32>,
    pub simulations: u64,
    pub millis: f64,
}

#[derive(Debug, Serialize)]
pub struct CubeMoveStat {
    #[serde(rename = "move")]
    pub mv: RubiksMove,
    pub prior: f32,
    pub visits: u64,
    /// Value of the cube after the move (`γ^(moves to solved)`; `0` if unvisited).
    pub q: f32,
    /// Moves to solved through this move, as implied by `q` (`None` when it is `0`).
    pub distance: Option<f32>,
}

/// Answers a Play-tab request. `distance` is how the cube's training values measure the moves to
/// solved (e.g. `γ^(moves to solved)`); `network` provides the network of a checkpoint (`"live"`: the live one).
pub fn respond(
    req: &CubePlayRequest,
    distance: Distance,
    network: impl FnOnce(&str) -> Result<Arc<CubeService>, String>,
) -> Result<CubeResponse, String> {
    if let Some(&bad) = req.moves.iter().find(|&&mv| mv >= NUM_MOVES) {
        return Err(format!("invalid move {bad}"));
    }
    let state = RubiksState::after_moves(&req.moves, req.moves_left);
    let (mut analysis, mut beam) = (None, None);
    match &req.engine {
        Some(OpponentSpec::AlphaZero { checkpoint, sims }) if !state.is_solved() && state.remaining_steps > 0 => match &req.beam {
            Some(b) => {
                let ranking: BeamRanking = b.ranking.parse()?;
                let search = BeamSearch {
                    mass: b.mass.clamp(f32::MIN_POSITIVE, 1.0),
                    margin: b.margin.map_or(f32::INFINITY, |m| m.max(0.0)),
                    distance,
                    ..BeamSearch::new(b.width.clamp(1, MAX_BEAM_WIDTH), ranking, 8192)
                };
                beam = Some(solve(state, network(checkpoint)?.evaluator(), search, checkpoint));
            }
            None => analysis = Some(analyse(state, network(checkpoint)?.as_ref(), *sims, distance, req.seed, checkpoint)),
        },
        Some(OpponentSpec::AlphaZero { .. }) | None => {}
        Some(other) => return Err(format!("{} cannot solve the cube; use an AlphaZero network", other.label())),
    }
    Ok(CubeResponse { stickers: state.stickers.to_vec(), solved: state.is_solved(), geometry: Geometry::new(), analysis, beam })
}

/// Solves `state` within its remaining moves by beam search.
fn solve<E: BatchEvaluator<INPUT_SIZE, POLICY_SIZE, 1>>(state: RubiksState, evaluator: &E, search: BeamSearch, checkpoint: &str) -> CubeBeam {
    let start = Instant::now();
    let task = BeamTask { stickers: state.stickers, budget: state.remaining_steps as usize };
    let (mut solutions, evaluations) = beam_solve::<RubiksCube, _, _, _, _>(evaluator, 0, &[task], search);
    CubeBeam {
        engine: format!(
            "Beam {} × {}{}{} · {}",
            search.width,
            search.ranking,
            if search.mass < 1.0 { format!(" · mass {}", search.mass) } else { String::new() },
            if search.margin.is_finite() { format!(" · margin {}", search.margin) } else { String::new() },
            if checkpoint.is_empty() { "live" } else { checkpoint }
        ),
        solution: solutions.pop().flatten(),
        evaluations,
        millis: start.elapsed().as_secs_f64() * 1000.0,
    }
}

fn analyse<E>(
    state: RubiksState,
    service: &InferenceService<E, INPUT_SIZE, POLICY_SIZE, 1>,
    sims: usize,
    distance: Distance,
    seed: u64,
    checkpoint: &str,
) -> CubeAnalysis
where
    E: BatchEvaluator<INPUT_SIZE, POLICY_SIZE, 1> + 'static,
{
    let start = Instant::now();
    let hp = RubiksCube::hyperparams();
    let puct = Puct::new(hp.c_base, hp.c_init).with_fpu(hp.fpu);
    let sims = sims.clamp(1, 100_000);
    let mut search = MctsSearch::new(RubiksGame::new(PlayerIndex::P0, state), NO_MOVE, puct, (sims * 16).max(256), seed)
        .with_distance(distance);
    let mut evaluator = NnEvaluator::new(service, seed).with_dirichlet(0.3, 0.0);
    search.run_simulations(sims, &mut evaluator);

    let mut moves: Vec<CubeMoveStat> = search
        .tree()
        .active()
        .children(NodeId::ROOT)
        .iter()
        .map(|c| {
            let q = c.payload.q_value();
            // `q` measures the moves after the move, so the move itself adds one.
            let moves = (q > 0.0 && distance.measures_moves()).then(|| distance.moves(q) + 1.0);
            CubeMoveStat { mv: c.mv, prior: c.payload.prior, visits: c.payload.visits as u64, q, distance: moves }
        })
        .collect();
    moves.sort_by(|a, b| b.visits.cmp(&a.visits).then(b.q.total_cmp(&a.q)));
    let chosen = search.best_root_child().1;
    let best = moves.iter().find(|m| m.mv == chosen);
    // The cube is worth one move more than what it is worth after its best move.
    let value = best.map_or(0.0, |m| distance.back(m.q, 1).max(0.0));
    let distance = best.and_then(|m| m.distance);
    CubeAnalysis {
        engine: format!("AlphaZero {} @{sims}", if checkpoint.is_empty() { "live" } else { checkpoint }),
        chosen,
        moves,
        value,
        distance,
        simulations: sims as u64,
        millis: start.elapsed().as_secs_f64() * 1000.0,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::inference::FnBatchEvaluator;

    #[test]
    fn cube_play_returns_stickers_geometry_and_a_solving_move() {
        // `R U`: solved by `U' R'`. A blind network (uniform priors, value 0): search alone finds it.
        let blind = FnBatchEvaluator(|_: &[[f32; 324]], policies: &mut [[f32; 12]], values: &mut [[f32; 1]]| {
            policies.fill([0.0; 12]);
            values.fill([0.0]);
        });
        let service = InferenceService::new(blind, 16, 1);
        let req = CubePlayRequest {
            moves: vec![6, 0],
            moves_left: 2,
            engine: Some(OpponentSpec::AlphaZero { checkpoint: "live".into(), sims: 400 }),
            seed: 1,
            beam: None,
        };
        let state = RubiksState::after_moves(&req.moves, req.moves_left);
        assert!(!state.is_solved());
        let analysis = analyse(state, &service, 400, Distance::Discount(0.9), req.seed, "live");
        assert_eq!(analysis.chosen, 1, "U' undoes the last turn");
        // Solved two moves later: `γ² = 0.81`, a little less after averaging over the detours.
        assert!(analysis.value > 0.6 && analysis.value <= 0.81, "value {}", analysis.value);
        assert!((2.0..5.0).contains(&analysis.distance.unwrap()));
        assert_eq!(analysis.moves[0].mv, 1);

        let geometry = Geometry::new();
        assert_eq!(geometry.stickers.len(), 54);
        assert_eq!(geometry.moves[0], ("U", [0, 1, 0]));
        let solved = respond(&CubePlayRequest { moves: vec![6, 7], moves_left: 5, engine: None, seed: 0, beam: None }, Distance::Discount(0.9), |_| unreachable!()).unwrap();
        assert!(solved.solved && solved.analysis.is_none());
        assert!(respond(&CubePlayRequest { moves: vec![12], moves_left: 5, engine: None, seed: 0, beam: None }, Distance::Discount(0.9), |_| unreachable!()).is_err());

        // The beam returns the whole solution, `U' R'`; even blind, a wide beam keeps every cube.
        let search = BeamSearch::new(64, BeamRanking::Mix(0.4), 256);
        let beam = solve(RubiksState::after_moves(&[6, 0], 2), service.evaluator(), search, "live");
        assert_eq!(beam.solution, Some(vec![1, 7]));
        assert!(beam.evaluations > 0);
        let engine = Some(OpponentSpec::AlphaZero { checkpoint: "live".into(), sims: 1 });
        let req = CubePlayRequest { moves: vec![6, 0], moves_left: 2, engine, seed: 0, beam: Some(BeamRequest { width: 64, ranking: "best".into(), mass: 1.0, margin: None }) };
        assert!(respond(&req, Distance::Discount(0.9), |_| unreachable!()).is_err());
    }
}
