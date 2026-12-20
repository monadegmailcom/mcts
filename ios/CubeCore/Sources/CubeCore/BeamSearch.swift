import Foundation

/// The network's view of cubes: per cube a value (`γ^moves to solved`, about) and the
/// log-probabilities of its next moves (12 on the 3×3×3, 6 on the 2×2×2).
public protocol CubeEvaluator {
    /// Appends per cube its value to `values` and its move logits (in [`Move`] order) to `logPriors`.
    func evaluate(_ cubes: ArraySlice<Cube>, values: inout [Float], logPriors: inout [Float]) throws
}

/// How the beam searches, as the lab's `mix` ranking (`src/games/rubiks_beam.rs`): each step
/// expands every kept cube by its most likely moves, until they hold `mass` of the probability,
/// ranks the new cubes by `ln value + mix · ln P(path)`, and keeps the best `width` of them that
/// rank within `margin` of the best one.
public struct BeamSettings: Hashable, Sendable {
    public var width: Int
    public var mix: Float
    public var mass: Float
    public var margin: Float
    /// Quarter turns the search may take.
    public var maxMoves = 100

    public init(width: Int, mix: Float, mass: Float = 1, margin: Float = .infinity, maxMoves: Int = 100) {
        self.width = width
        self.mix = mix
        self.mass = mass
        self.margin = margin
        self.maxMoves = maxMoves
    }

    /// The settings for a cube size's network: the lab's "thorough" preset for the 3×3×3, and for
    /// the 2×2×2's (`cube2_pilot`) the shortest solutions `tune_beam` found for their cost: 99%
    /// optimal, 4.6k evaluations per cube.
    public static func recommended(size: Int) -> BeamSettings {
        size == 2 ? BeamSettings(width: 155, mix: 0.053, mass: 0.998, margin: 4.77, maxMoves: 50) : BeamPreset.thorough.settings
    }
}

/// The lab's 3×3×3 presets, tuned for the network `rubiks_best_t2` (solved out of 300 random cubes and
/// network evaluations per cube, measured there).
public struct BeamPreset: Hashable, Identifiable, Sendable {
    public let name: String
    public let summary: String
    public let settings: BeamSettings
    public var id: String { name }

    public static let all = [
        BeamPreset(name: "fast", summary: "~40% solved · 2.5k evaluations", settings: .init(width: 11, mix: 0.10, mass: 0.68, margin: 1.62)),
        BeamPreset(name: "medium", summary: "~91% solved · 8k evaluations", settings: .init(width: 36, mix: 0.04, mass: 0.75, margin: 5.07)),
        BeamPreset(name: "reliable", summary: "~100% solved · 12k evaluations", settings: .init(width: 72, mix: 0.07, mass: 0.70, margin: 6.61)),
        BeamPreset(name: "thorough", summary: "100% solved, shortest · 14k evaluations", settings: .init(width: 117, mix: 0.01, mass: 0.58, margin: 17.29)),
    ]
    public static let thorough = all[3]
}

public struct BeamResult: Sendable {
    /// The quarter turns to the solved cube (`nil`: none found).
    public let solution: [Move]?
    public let evaluations: Int
    public let seconds: Double
}

public struct CancellationError: Error {}

/// Solves `start` by beam search. `isCancelled` is asked once per step.
public func beamSolve(
    _ start: Cube,
    settings: BeamSettings,
    evaluator: some CubeEvaluator,
    isCancelled: () -> Bool = { false }
) throws -> BeamResult {
    let clock = ContinuousClock.now
    var search = Beam(settings: settings)
    let solution = try search.run(start, evaluator: evaluator, isCancelled: isCancelled)
    let elapsed = ContinuousClock.now - clock
    let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
    return BeamResult(solution: solution, evaluations: search.evaluations, seconds: seconds)
}

private struct Beam {
    /// A kept cube: the move that led to it (`noMove` at the start), the log-probability of its
    /// path, and the log-probabilities of its next moves (up to 16).
    struct Node {
        var cube: Cube
        var last: UInt8
        var logP: Float
        var priors: SIMD16<Float>
    }

    /// A new cube of a step: the move from its parent, the parent's index in the frontier.
    struct Child {
        var cube: Cube
        var move: UInt8
        var parent: Int32
        var logP: Float
    }

    static let noMove = UInt8.max

    let settings: BeamSettings
    var evaluations = 0
    /// Per step, per kept cube: its parent's index in the step before, and the move from there.
    var levels: [[(parent: Int32, move: UInt8)]] = []
    var values: [Float] = []
    var logPriors: [Float] = []

    init(settings: BeamSettings) {
        self.settings = settings
    }

    /// The moves from the start to node `index` of the last level, then `last`.
    func path(to index: Int, then last: UInt8, size: Int) -> [Move] {
        var moves = [Move(last, size: size)]
        var index = index
        for level in levels.dropFirst().reversed() {
            moves.append(Move(level[index].move, size: size))
            index = Int(level[index].parent)
        }
        return moves.reversed()
    }

    mutating func evaluate(_ cubes: ArraySlice<Cube>, evaluator: some CubeEvaluator) throws {
        values.removeAll(keepingCapacity: true)
        logPriors.removeAll(keepingCapacity: true)
        try evaluator.evaluate(cubes, values: &values, logPriors: &logPriors)
        evaluations += cubes.count
    }

    /// The log-softmax of cube `i`'s move logits.
    func priors(_ i: Int, moves: Int) -> SIMD16<Float> {
        var p = SIMD16<Float>(repeating: -.infinity)
        let logits = logPriors[i * moves..<(i + 1) * moves]
        let max = logits.max()!
        let logSum = log(logits.reduce(0) { $0 + exp($1 - max) }) + max
        for (k, l) in logits.enumerated() { p[k] = l - logSum }
        return p
    }

    mutating func run(_ start: Cube, evaluator: some CubeEvaluator, isCancelled: () -> Bool) throws -> [Move]? {
        if start.isSolved { return [] }
        let (size, moveCount) = (start.size, start.geometry.moveCount)
        precondition(moveCount <= 16, "more moves than the beam keeps priors for")
        let turns = start.geometry.moves
        try evaluate([start], evaluator: evaluator)
        var frontier = [Node(cube: start, last: Beam.noMove, logP: 0, priors: priors(0, moves: moveCount))]
        levels = [[(-1, Beam.noMove)]]
        var seen: Set<Cube> = [start]
        var children: [Child] = []
        var moves: [UInt8] = []

        for _ in 0..<settings.maxMoves {
            if isCancelled() { throw CancellationError() }
            children.removeAll(keepingCapacity: true)
            for (parent, node) in frontier.enumerated() {
                moves = (0..<UInt8(moveCount)).filter { node.last == Beam.noMove || $0 != node.last ^ 1 }
                if settings.mass < 1 {
                    moves.sort { node.priors[Int($0)] > node.priors[Int($1)] }
                    let p = moves.map { exp(node.priors[Int($0)]) }
                    let total = p.reduce(0, +)
                    var sum: Float = 0
                    if let last = p.firstIndex(where: { sum += $0; return sum >= settings.mass * total }) {
                        moves.removeSubrange((last + 1)...)
                    }
                }
                for move in moves {
                    let cube = node.cube.applying(turns[Int(move)])
                    if cube.isSolved { return path(to: parent, then: move, size: size) }
                    if seen.insert(cube).inserted {
                        children.append(Child(cube: cube, move: move, parent: Int32(parent), logP: node.logP + node.priors[Int(move)]))
                    }
                }
            }
            if children.isEmpty { return nil }

            try evaluate(children.map(\.cube)[...], evaluator: evaluator)
            let scores = children.indices.map { log(max(values[$0], 1e-6)) + settings.mix * children[$0].logP }
            var kept = children.indices.sorted { scores[$0] > scores[$1] }.prefix(settings.width)
            if settings.margin.isFinite, let best = kept.first {
                kept = kept.prefix { scores[$0] >= scores[best] - settings.margin }
            }
            frontier = kept.map { Node(cube: children[$0].cube, last: children[$0].move, logP: children[$0].logP, priors: priors($0, moves: moveCount)) }
            levels.append(kept.map { (children[$0].parent, children[$0].move) })
        }
        return nil
    }
}
