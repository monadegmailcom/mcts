import Foundation

/// The network's view of cubes: per cube a value (`γ^moves to solved`, about) and the logits of
/// its next moves.
public protocol CubeEvaluator {
    /// Appends the values of `count` cubes to `values` and their move logits to `logits`.
    /// `stickers` holds the cubes one after the other, as [`NetCube`] has them.
    func evaluate(stickers: UnsafeBufferPointer<UInt8>, count: Int, values: inout [Float], logits: inout [Float]) throws
}

/// How the beam ranks the new cubes of a step, as in the lab (`BeamRanking` in
/// `src/games/rubiks_beam.rs`). Both rank a cube by what the network said of its parent, so only
/// the cubes the beam keeps are evaluated.
public enum BeamRanking: Hashable, Sendable {
    /// By the probability of the path to the cube under the network's policy, `Σ ln p(move)`.
    case policy
    /// By `ln value(parent) + weight × Σ ln p(move)`: the policy, and how near to solved the path
    /// had come one move earlier.
    case parent(weight: Float)
}

/// How the solver searches, as the lab's beam search (`src/games/rubiks_beam.rs`): each step
/// expands every kept cube by its most likely moves, until they hold `mass` of the probability,
/// ranks the new cubes by `ranking` and keeps the best `width` of them. A search ends where a
/// move solves a cube, or where it keeps a cube that is an ending of the [`MoveSet`]. A cube
/// unsolved within `maxMoves` quarter turns is searched again in its next view
/// ([`NetCube.seen`]), up to `tries` views.
public struct BeamSettings: Hashable, Sendable {
    public var width: Int
    public var ranking: BeamRanking
    public var mass: Float
    /// Quarter turns a solution may take: a move that is a sequence takes several.
    public var maxMoves: Int
    public var tries: Int

    public init(width: Int, ranking: BeamRanking = .policy, mass: Float = 1, maxMoves: Int = 100, tries: Int = 24) {
        self.width = width
        self.ranking = ranking
        self.mass = mass
        self.maxMoves = maxMoves
        self.tries = tries
    }

    /// The settings for a cube size with the network `chosen234`, whose cubes from the 3×3×3 on
    /// have sequences of turns as moves: by policy over all moves, with the turn limits and the
    /// widths measured in the lab (`docs/playbooks/cube-ladder-plan.md`, section 23: the table
    /// in the search). The value in the ranking does not help this network.
    public static func recommended(size: Int) -> BeamSettings {
        switch size {
        case 2: BeamSettings(width: 16, maxMoves: 30)
        case 3: BeamSettings(width: 64, maxMoves: 40)
        default: BeamSettings(width: 128, maxMoves: 200)
        }
    }
}

/// How a cube was solved: the network's moves, turn by turn, and how the cube lay to them.
public struct Solution: Hashable, Sendable {
    public let size: Int
    let moves: [UInt8]
    let rotation: Int

    /// The solution as quarter turns of the cube in the hand. With `middleTurns`, an odd cube's
    /// middle layers turn (`M`, `E`, `S`), and the solved cube may lie turned; without, the two
    /// faces beside one turn in its place.
    public func turns(middleTurns: Bool = true) -> [Turn] {
        NetCube.of(size).turns(moves, rotation: rotation, middleTurns: middleTurns)
    }
}

public struct SolveResult: Sendable {
    /// `nil`: none found.
    public let solution: Solution?
    /// The views searched.
    public let tries: Int
    public let evaluations: Int
    public let seconds: Double
}

public struct CancellationError: Error {}

/// A network that answers for another number of moves than the solver has: a network and a
/// `CubeMoves` file of different makes.
public struct WrongMoves: Error, CustomStringConvertible {
    public let network: Int
    public let solver: Int
    public var description: String { "the network has \(network) moves and the solver \(solver): make both again with ios/tools/make_model.sh" }
}

/// Solves `cube` by beam search with the moves of `moves` (by default the cube's turns alone),
/// which must be those of the evaluator's network: as the cube lies, then, while it stays
/// unsolved, in its next view. `onTry` hears the number of each try as it starts; `isCancelled`
/// is asked once per step.
public func solve(
    _ cube: Cube,
    settings: BeamSettings,
    moves: MoveSet? = nil,
    evaluator: some CubeEvaluator,
    onTry: (Int) -> Void = { _ in },
    isCancelled: () -> Bool = { false }
) throws -> SolveResult {
    let clock = ContinuousClock.now
    let net = NetCube.of(cube.size)
    let moves = moves ?? MoveSet(cube: net)
    precondition(moves.cube === net, "the moves of another cube")
    var evaluations = 0
    var solution: Solution?
    var tries = 0
    while solution == nil, tries < min(max(settings.tries, 1), net.viewCount) {
        onTry(tries + 1)
        let (stickers, rotation) = net.seen(cube, view: tries)
        var beam = Beam(moves: moves, settings: settings)
        defer { evaluations += beam.evaluations }
        solution = try beam.run(stickers, evaluator: evaluator, isCancelled: isCancelled).map {
            Solution(size: cube.size, moves: $0, rotation: rotation)
        }
        tries += 1
    }
    let elapsed = ContinuousClock.now - clock
    let seconds = Double(elapsed.components.seconds) + Double(elapsed.components.attoseconds) * 1e-18
    return SolveResult(solution: solution, tries: tries, evaluations: evaluations, seconds: seconds)
}

/// One search of one view of a cube. Its cubes lie in flat arrays, one after the other.
private struct Beam {
    static let noMove = UInt8.max

    let moveSet: MoveSet
    var cube: NetCube { moveSet.cube }
    let settings: BeamSettings
    var evaluations = 0
    // The kept cubes of the current step: their stickers and hashes, the move that led to each,
    // the quarter turns and the log-probability of its path, its value and the
    // log-probabilities of its next moves.
    var stickers: [UInt8] = []
    var hashes: [UInt64] = []
    var last: [UInt8] = []
    var spent: [Int] = []
    var logP: [Float] = []
    var values: [Float] = []
    var priors: [Float] = []
    /// Per step, per kept cube: its parent's index in the step before, and the move from there.
    var levels: [(parents: [Int32], moves: [UInt8])] = []
    /// The kept cubes of every step, as hashes of their stickers: a cube that was ranked out can
    /// be reached and ranked again, one that was kept is not searched twice.
    var seen: Set<UInt64> = []

    init(moves: MoveSet, settings: BeamSettings) {
        moveSet = moves
        self.settings = settings
    }

    /// The moves from the start to cube `index` of the last step.
    func path(to index: Int) -> [UInt8] {
        var moves: [UInt8] = []
        var index = index
        for level in levels.dropFirst().reversed() {
            moves.append(level.moves[index])
            index = Int(level.parents[index])
        }
        return moves.reversed()
    }

    /// The kept cube with a known rest of the way that takes the fewest quarter turns in all
    /// within `limit`, of several the first: the turns from the start to solved.
    func ended(within limit: Int) -> [UInt8]? {
        guard moveSet.endingCount > 0 else { return nil }
        let size = cube.stickerCount
        var best: (turns: Int, index: Int, rest: [UInt8])?
        stickers.withUnsafeBufferPointer { stickers in
            for index in last.indices {
                let kept = UnsafeBufferPointer(rebasing: stickers[index * size..<(index + 1) * size])
                guard let rest = moveSet.ending(kept, hash: hashes[index]) else { continue }
                let turns = spent[index] + rest.count
                if turns <= limit, turns < best?.turns ?? .max { best = (turns, index, rest) }
            }
        }
        return best.map { moveSet.expanded(path(to: $0.index)) + $0.rest }
    }

    /// Evaluates the kept cubes: their values, and the log-softmax of their move logits.
    mutating func evaluate(_ evaluator: some CubeEvaluator) throws {
        let (count, moves) = (last.count, moveSet.count)
        values.removeAll(keepingCapacity: true)
        priors.removeAll(keepingCapacity: true)
        try stickers.withUnsafeBufferPointer { try evaluator.evaluate(stickers: $0, count: count, values: &values, logits: &priors) }
        guard priors.count == count * moves else { throw WrongMoves(network: priors.count / max(count, 1), solver: moves) }
        evaluations += count
        priors.withUnsafeMutableBufferPointer { priors in
            for start in stride(from: 0, to: count * moves, by: moves) {
                let logits = UnsafeMutableBufferPointer(rebasing: priors[start..<start + moves])
                let max = logits.max()!
                let logSum = log(logits.reduce(0) { $0 + exp($1 - max) }) + max
                for k in 0..<moves { logits[k] -= logSum }
            }
        }
    }

    mutating func run(_ start: [UInt8], evaluator: some CubeEvaluator, isCancelled: () -> Bool) throws -> [UInt8]? {
        if start == cube.solved { return [] }
        let (size, moveCount, width) = (cube.stickerCount, moveSet.count, max(settings.width, 1))
        let costs = moveSet.turns.map(\.count)
        (stickers, hashes, last, spent, logP) = (start, [start.withUnsafeBytes(cubeHash)], [Beam.noMove], [0], [0])
        try evaluate(evaluator)
        levels = [([-1], [Beam.noMove])]
        seen = [hashes[0]]

        // The new cubes of a step.
        var children: [UInt8] = []
        var childMoves: [UInt8] = []
        var childParents: [Int32] = []
        var childSpent: [Int] = []
        var childLogP: [Float] = []
        var childHashes: [UInt64] = []
        var scores: [Float] = []
        var inStep: Set<UInt64> = []
        var moves: [Int] = []
        var child = [UInt8](repeating: 0, count: size)

        // A step adds a quarter turn at least to every path.
        for _ in 0..<settings.maxMoves {
            if isCancelled() { throw CancellationError() }
            if let turns = ended(within: settings.maxMoves) { return turns }
            children.removeAll(keepingCapacity: true)
            childMoves.removeAll(keepingCapacity: true)
            childParents.removeAll(keepingCapacity: true)
            childSpent.removeAll(keepingCapacity: true)
            childLogP.removeAll(keepingCapacity: true)
            childHashes.removeAll(keepingCapacity: true)
            scores.removeAll(keepingCapacity: true)
            inStep.removeAll(keepingCapacity: true)
            for parent in last.indices {
                let prior = priors[parent * moveCount..<(parent + 1) * moveCount]
                let undo = last[parent] == Beam.noMove ? -1 : Int(last[parent] ^ 1)
                moves.removeAll(keepingCapacity: true)
                moves += (0..<moveCount).filter { $0 != undo && spent[parent] + costs[$0] <= settings.maxMoves }
                if settings.mass < 1 {
                    moves.sort { prior[prior.startIndex + $0] > prior[prior.startIndex + $1] }
                    let total = moves.reduce(Float(0)) { $0 + exp(prior[prior.startIndex + $1]) }
                    var sum: Float = 0
                    if let end = moves.firstIndex(where: { sum += exp(prior[prior.startIndex + $0]); return sum >= settings.mass * total }) {
                        moves.removeSubrange((end + 1)...)
                    }
                }
                // A new cube's score: what its parent's value adds, and the weight of its path.
                let (ofParent, weight): (Float, Float) = switch settings.ranking {
                case .policy: (0, 1)
                case .parent(let weight): (log(max(values[parent], 1e-6)), weight)
                }
                for move in moves {
                    let perm = moveSet.perms[move]
                    stickers.withUnsafeBufferPointer { from in
                        for i in 0..<size { child[i] = from[parent * size + Int(perm[i])] }
                    }
                    if child == cube.solved { return moveSet.expanded(path(to: parent) + [UInt8(move)]) }
                    let hash = child.withUnsafeBytes(cubeHash)
                    guard !seen.contains(hash), inStep.insert(hash).inserted else { continue }
                    let logP = logP[parent] + prior[prior.startIndex + move]
                    children += child
                    childMoves.append(UInt8(move))
                    childParents.append(Int32(parent))
                    childSpent.append(spent[parent] + costs[move])
                    childLogP.append(logP)
                    childHashes.append(hash)
                    scores.append(ofParent + weight * logP)
                }
            }
            if scores.isEmpty { return nil }

            let kept = scores.indices.sorted { scores[$0] > scores[$1] }.prefix(width)
            stickers.removeAll(keepingCapacity: true)
            for index in kept { stickers += children[index * size..<(index + 1) * size] }
            hashes = kept.map { childHashes[$0] }
            last = kept.map { childMoves[$0] }
            spent = kept.map { childSpent[$0] }
            logP = kept.map { childLogP[$0] }
            levels.append((kept.map { childParents[$0] }, last))
            for index in kept { seen.insert(childHashes[index]) }
            try evaluate(evaluator)
        }
        return nil
    }
}
