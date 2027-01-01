import CoreML
import CubeCore
import Foundation
import Observation

/// Runs the searches off the main thread, on the network for the cube size in use, loaded for the
/// GPU when first needed. Another size's network takes its place, so a phone holds one at a time.
actor SolverEngine {
    /// The network and the moves it answers for: from the 3×3×3 on the cube's turns and
    /// sequences of them, which come in a file beside the network, with the cube's endings.
    private var loaded: (evaluator: CoreMLEvaluator, moves: MoveSet)?

    private func network(_ size: Int) throws -> (evaluator: CoreMLEvaluator, moves: MoveSet) {
        if let loaded, loaded.evaluator.size == size { return loaded }
        guard let url = Bundle.main.url(forResource: "CubeNet\(size)", withExtension: "mlmodelc") else {
            throw SolverError.noModel(size)
        }
        let file = Bundle.main.url(forResource: "CubeMoves\(size)", withExtension: "json")
        let moves = try file.map { try MoveSet(size: size, file: $0) } ?? MoveSet(cube: .of(size))
        let loaded = (CoreMLEvaluator(compiledModel: url, size: size, computeUnits: .cpuAndGPU), moves)
        self.loaded = loaded
        return loaded
    }

    /// Loads the network for `size` and prepares it for beams of up to `width` cubes.
    func prepare(_ size: Int, width: Int) throws {
        let (evaluator, moves) = try network(size)
        try evaluator.prepare(cubes: width, moves: moves.count)
    }

    func solve(_ cube: Cube, settings: BeamSettings, onTry: @Sendable (Int) -> Void) throws -> SolveResult {
        let (evaluator, moves) = try network(cube.size)
        return try CubeCore.solve(cube, settings: settings, moves: moves, evaluator: evaluator, onTry: onTry) { Task.isCancelled }
    }
}

enum SolverError: Error, CustomStringConvertible {
    case noModel(Int)

    var description: String {
        switch self {
        case .noModel(let size): "CubeNet\(size).mlmodelc is missing: run ios/tools/make_model.sh \(size) and rebuild"
        }
    }
}

/// The app's state: the cube size, the cube, the turns that scrambled it, and the solver's answer.
@MainActor
@Observable
final class Solver {
    /// Per cube size with a network, the beam widths its slider offers; the default is the solver's
    /// (`BeamSettings.recommended`). The narrowest still solved all of 100 cubes within the tries
    /// on a Mac; a wider beam finds shorter solutions and takes longer (`ios/README.md`).
    static let widths: [Int: ClosedRange<Int>] = [2: 1...256, 3: 8...1024, 4: 16...2048]
    static let sizes = widths.keys.sorted()

    let scene = CubeScene(size: 3)
    private(set) var size = 3
    private(set) var cube = Cube.solved(3)
    /// The quarter turns that led to `cube`, from a solved cube.
    private(set) var scramble: [Turn] = []
    /// The beam width as a power of two, so the slider is finer for narrow beams.
    var widthExponent = Solver.exponent(BeamSettings.recommended(size: 3).width)
    /// Whether a solution turns an odd cube's middle layers (`M`, `E`, `S`), or the two faces
    /// beside one in its place.
    var middleTurns = true {
        didSet { if middleTurns != oldValue { stopPlaying() } }
    }
    private(set) var status = "Loading the network…"
    private(set) var solved: Solution?
    /// The cube the solution solves.
    private(set) var solutionStart: Cube?
    private(set) var solutionStats = ""
    /// Turns of the solution drawn so far while it plays (`nil`: not playing).
    private(set) var played: Int?
    private(set) var isSolving = false
    /// The try the solver is on, and how many it has.
    private(set) var attempt: (number: Int, of: Int)?

    private let engine = SolverEngine()
    @ObservationIgnored private var task: Task<Void, Never>?

    init() {
        scene.onTurnShown = { [weak self] _ in
            guard let self, let played = self.played, let solution = self.solution else { return }
            self.played = played + 1 < solution.count ? played + 1 : nil
        }
        Task { await prepare() }
    }

    private func prepare() async {
        let size = size
        status = "Loading the network for the \(Self.name(size))…"
        do {
            let clock = ContinuousClock.now
            try await engine.prepare(size, width: widthRange.upperBound)
            if size == self.size, status.hasPrefix("Loading") {
                status = "Network ready (\(Self.format(ContinuousClock.now - clock)))"
            }
        } catch {
            status = "⚠ \(error)"
        }
    }

    static func name(_ size: Int) -> String { "\(size)×\(size)×\(size)" }

    /// Switches to the solved `size`-cube, with its beam width.
    func select(size: Int) {
        guard size != self.size else { return }
        stop()
        self.size = size
        scene.rebuild(size: size)
        show([])
        widthExponent = Self.exponent(BeamSettings.recommended(size: size).width)
        Task { await prepare() }
    }

    /// The cube's layers axis by axis, each with its two turns, for its buttons.
    var turns: [[Turn]] {
        let all = CubeGeometry.of(size).turns
        return stride(from: 0, to: all.count, by: 2 * size).map { Array(all[$0..<$0 + 2 * size]) }
    }

    /// Whether the cube has middle layers.
    var hasMiddleLayers: Bool { size % 2 == 1 }

    var widthRange: ClosedRange<Int> { Self.widths[size]! }
    var widthExponents: ClosedRange<Double> { Self.exponent(widthRange.lowerBound)...Self.exponent(widthRange.upperBound) }
    var width: Int { Self.width(widthExponent) }

    static func width(_ exponent: Double) -> Int { Int(pow(2, exponent).rounded()) }
    static func exponent(_ width: Int) -> Double { log2(Double(width)) }

    // MARK: Turning the cube

    /// Turns a layer; the inverse of the last turn takes that turn back.
    func turn(_ turn: Turn) {
        stop()
        if scramble.last == turn.inverse {
            scramble.removeLast()
        } else {
            scramble.append(turn)
        }
        cube = cube.applying(turn)
        scene.turn(turn)
        solved = nil
    }

    func reset() {
        show([])
    }

    /// Scrambles the solved cube, turn by turn on screen.
    func randomScramble() {
        var rng = SystemRandomNumberGenerator()
        let turns = try! Notation.parse(Notation.randomScramble(size: size, using: &rng), size: size)
        show([])
        scramble = turns
        cube = Cube.solved(size).applying(turns)
        for turn in turns { scene.turn(turn, seconds: turns.count > 60 ? 0.05 : 0.08) }
    }

    private func show(_ scramble: [Turn]) {
        stop()
        self.scramble = scramble
        cube = Cube.solved(size).applying(scramble)
        scene.show(cube)
        solved = nil
        status = ""
    }

    // MARK: Solving

    var canSolve: Bool { !cube.isSolved }

    /// The solution as turns of the cube, with middle turns or without.
    var solution: [Turn]? {
        solved?.turns(middleTurns: middleTurns)
    }

    /// The solution's length and what it cost to find.
    var solutionSummary: String {
        let turns = solution ?? []
        return "\(Notation.tokens(turns).count) moves (\(turns.count) quarter turns) · \(solutionStats)"
    }

    func solve() {
        stop()
        var settings = BeamSettings.recommended(size: size)
        settings.width = width
        let cube = cube
        solved = nil
        isSolving = true
        attempt = (1, settings.tries)
        status = "Solving with beam width \(width.formatted())…"
        task = Task {
            defer {
                isSolving = false
                attempt = nil
            }
            do {
                let result = try await engine.solve(cube, settings: settings) { number in
                    Task { @MainActor in
                        if self.isSolving, cube == self.cube { self.attempt = (number, settings.tries) }
                    }
                }
                guard cube == self.cube else { return }
                solved = result.solution
                solutionStart = cube
                let cost = "\(result.evaluations.formatted()) evaluations · \(String(format: "%.2f", result.seconds)) s"
                if result.solution != nil {
                    solutionStats = cost
                    status = "Solved with beam width \(settings.width.formatted())" + (result.tries > 1 ? " at try \(result.tries)" : "")
                } else {
                    status = "No solution in \(result.tries) tries (\(cost)): try a wider beam"
                }
            } catch is CubeCore.CancellationError {
                status = "Stopped"
            } catch {
                status = "⚠ \(error)"
            }
        }
    }

    func cancel() {
        task?.cancel()
    }

    var canPlay: Bool {
        played == nil && cube == solutionStart && !(solution ?? []).isEmpty
    }

    /// Turns the cube along the solution, to solved.
    func play() {
        guard canPlay, let solution else { return }
        played = 0
        cube = cube.applying(solution)
        scramble = []
        for turn in solution { scene.turn(turn, seconds: solution.count > 60 ? 0.12 : 0.18) }
    }

    private func stop() {
        task?.cancel()
        task = nil
        stopPlaying()
    }

    private func stopPlaying() {
        if played != nil {
            played = nil
            scene.show(cube)
        }
    }

    private static func format(_ duration: Duration) -> String {
        duration.formatted(.units(allowed: [.seconds, .milliseconds], width: .narrow))
    }
}
