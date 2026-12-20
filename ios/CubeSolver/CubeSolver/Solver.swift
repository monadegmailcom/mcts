import CoreML
import CubeCore
import Foundation
import Observation

/// Runs the searches off the main thread, on the network loaded once for the GPU.
actor SolverEngine {
    private var evaluator: CoreMLEvaluator?

    private func loaded() throws -> CoreMLEvaluator {
        if let evaluator { return evaluator }
        guard let url = Bundle.main.url(forResource: "CubeNet", withExtension: "mlmodelc") else {
            throw SolverError.noModel
        }
        let evaluator = CoreMLEvaluator(compiledModel: url, computeUnits: .cpuAndGPU)
        try evaluator.prepare()
        self.evaluator = evaluator
        return evaluator
    }

    func prepare() throws {
        _ = try loaded()
    }

    func solve(_ cube: Cube, settings: BeamSettings) throws -> BeamResult {
        try beamSolve(cube, settings: settings, evaluator: loaded()) { Task.isCancelled }
    }
}

enum SolverError: Error, CustomStringConvertible {
    case noModel

    var description: String { "CubeNet.mlmodelc is missing: run ios/tools/make_model.sh and rebuild" }
}

/// The app's state: the cube, the moves that scrambled it, and the solver's answer.
@MainActor
@Observable
final class Solver {
    let scene = CubeScene()
    private(set) var cube = Cube.solved
    /// The quarter turns from the solved cube to `cube`.
    private(set) var scramble: [Move] = []
    /// The beam width as a power of two, so the slider is finer for narrow beams.
    var widthExponent = log2(Double(BeamPreset.thorough.settings.width))
    /// The slider's right end; letting go there raises it by one doubling, up to `maxWidthLimit`.
    private(set) var maxWidthExponent = 10.0
    static let minWidthExponent = 3.0
    static let maxWidthLimit = 16.0
    private(set) var status = "Loading the network…"
    private(set) var solution: [Move]?
    /// The cube the solution solves.
    private(set) var solutionStart: Cube?
    private(set) var solutionStats = ""
    /// Turns of the solution drawn so far while it plays (`nil`: not playing).
    private(set) var played: Int?
    private(set) var isSolving = false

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
        do {
            let clock = ContinuousClock.now
            try await engine.prepare()
            status = "Network ready (\(Self.format(ContinuousClock.now - clock)))"
        } catch {
            status = "⚠ \(error)"
        }
    }

    var width: Int { Int(pow(2, widthExponent).rounded()) }
    var maxWidth: Int { Int(pow(2, maxWidthExponent)) }

    /// Called when the slider is let go: at its right end, the range grows by one doubling.
    func widthSliderReleased() {
        if widthExponent >= maxWidthExponent - 0.01, maxWidthExponent < Self.maxWidthLimit {
            maxWidthExponent += 1
        }
    }

    // MARK: Turning the cube

    /// Turns a layer; the inverse of the last move takes that move back.
    func turn(_ move: Move) {
        stop()
        if scramble.last == move.inverse {
            scramble.removeLast()
        } else {
            scramble.append(move)
        }
        cube = cube.applying(move)
        scene.turn(move)
        solution = nil
    }

    func reset() {
        show([])
    }

    /// Scrambles the solved cube, turn by turn on screen.
    func randomScramble() {
        var rng = SystemRandomNumberGenerator()
        let moves = try! Notation.parse(Notation.randomScramble(using: &rng))
        show([])
        scramble = moves
        cube = Cube.solved.applying(moves)
        for move in moves { scene.turn(move, seconds: 0.08) }
    }

    private func show(_ scramble: [Move]) {
        stop()
        self.scramble = scramble
        cube = Cube.solved.applying(scramble)
        scene.show(cube)
        solution = nil
        status = ""
    }

    // MARK: Solving

    var canSolve: Bool { !Notation.tokens(scramble).isEmpty }

    func solve() {
        stop()
        var settings = BeamPreset.thorough.settings
        settings.width = width
        let cube = cube
        isSolving = true
        status = "Solving with beam width \(width)…"
        task = Task {
            defer { isSolving = false }
            do {
                let result = try await engine.solve(cube, settings: settings)
                guard cube == self.cube else { return }
                solution = result.solution
                solutionStart = cube
                if let moves = result.solution {
                    solutionStats = "\(Notation.tokens(moves).count) moves (\(moves.count) quarter turns) · "
                        + "\(result.evaluations.formatted()) evaluations · \(String(format: "%.2f", result.seconds)) s"
                    status = "Solved with beam width \(settings.width)"
                } else {
                    status = "No solution within \(settings.maxMoves) quarter turns "
                        + "(\(result.evaluations.formatted()) evaluations): try a wider beam"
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

    /// Turns the cube along the solution, back to solved.
    func play() {
        guard canPlay, let solution else { return }
        played = 0
        cube = cube.applying(solution)
        scramble = []
        for move in solution { scene.turn(move, seconds: 0.18) }
    }

    private func stop() {
        task?.cancel()
        task = nil
        if played != nil {
            played = nil
            scene.show(cube)
        }
    }

    private static func format(_ duration: Duration) -> String {
        duration.formatted(.units(allowed: [.seconds, .milliseconds], width: .narrow))
    }
}
