import CoreML
import XCTest

@testable import CubeCore

/// Checks the Swift cube, network and beam search against the Rust solver's reference data
/// (`ios/generated/fixtures.json` and the Core ML model, both made by `ios/tools/make_model.sh`).
final class CubeCoreTests: XCTestCase {
    struct Fixtures: Decodable {
        struct NetCase: Decodable { let stickers: [UInt8], logits: [Float], value: Float }
        struct Search: Decodable { let width: Int, mass: Float, margin: Float, budget: Int }
        struct Solve: Decodable { let stickers: [UInt8], solution: [UInt8]?, evaluations: Int }
        let perms: [[UInt8]]
        let net: [NetCase]
        let search: Search
        let solves: [Solve]
    }

    static let ios = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(path: "../../..").standardized
    static let modelPackage = ios.appending(path: "CubeSolver/CubeSolver/CubeNet.mlpackage")

    func fixtures() throws -> Fixtures {
        let url = Self.ios.appending(path: "generated/fixtures.json")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: url.path), "run ios/tools/make_model.sh first")
        return try JSONDecoder().decode(Fixtures.self, from: Data(contentsOf: url))
    }

    /// The compute units `CUBE_COMPUTE_UNITS` names: `all` (the default), `gpu`, `ane` or `cpu`.
    static let units: (name: String, units: MLComputeUnits?) = {
        let name = ProcessInfo.processInfo.environment["CUBE_COMPUTE_UNITS"] ?? "all"
        let units: [String: MLComputeUnits] = ["all": .all, "gpu": .cpuAndGPU, "ane": .cpuAndNeuralEngine, "cpu": .cpuOnly]
        return (name, units[name])
    }()

    func evaluator(_ units: MLComputeUnits? = nil) async throws -> CoreMLEvaluator {
        let units = try units ?? XCTUnwrap(Self.units.units, "unknown compute units \(Self.units.name)")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: Self.modelPackage.path), "run ios/tools/make_model.sh first")
        let net = CoreMLEvaluator(compiledModel: try await MLModel.compileModel(at: Self.modelPackage), computeUnits: units)
        try net.prepare()
        return net
    }

    func testMovesMatchRust() throws {
        XCTAssertEqual(CubeGeometry.perms, try fixtures().perms)
    }

    func testMovesUndo() {
        let cube = Cube.solved.applying(try! Notation.parse("R U2 F' L D' B2"))
        for move in Move.all {
            XCTAssertEqual(cube.applying([move, move.inverse]), cube)
            XCTAssertEqual(cube.applying([move, move, move, move]), cube)
            XCTAssertNotEqual(cube.applying(move), cube)
        }
    }

    func testNotation() throws {
        XCTAssertEqual(try Notation.parse("R U2 F'").map(\.name), ["R", "U", "U", "F'"])
        XCTAssertEqual(Notation.format(try Notation.parse("R U U F' F' F' L L'")), "R U2 F")
        XCTAssertThrowsError(try Notation.parse("R X"))
        var rng = SystemRandomNumberGenerator()
        let scramble = Notation.randomScramble(using: &rng)
        XCTAssertEqual(scramble.split(separator: " ").count, 25)
        XCTAssertEqual(Notation.format(try Notation.parse(scramble)), scramble)
    }

    func testNetworkMatchesRust() async throws {
        let cases = try fixtures().net
        for units in [MLComputeUnits.cpuOnly, .all] {
            let net = try await evaluator(units)
            var values: [Float] = [], logits: [Float] = []
            try net.evaluate(cases.map { Cube(colors: $0.stickers) }[...], values: &values, logPriors: &logits)
            for (i, c) in cases.enumerated() {
                let mine = Array(logits[i * 12..<(i + 1) * 12])
                XCTAssertEqual(values[i], c.value, accuracy: 0.002)
                XCTAssertEqual(mine.indices.max { mine[$0] < mine[$1] }, c.logits.indices.max { c.logits[$0] < c.logits[$1] })
                for (a, b) in zip(mine, c.logits) { XCTAssertEqual(a, b, accuracy: 0.3) }
            }
        }
    }

    /// Short scrambles, solved within a step or two, where paths are shortest.
    func testShortScrambles() async throws {
        let net = try await evaluator()
        for scramble in ["R", "R U", "R U2 F' L", "F2 B2"] {
            let cube = Cube.solved.applying(try Notation.parse(scramble))
            let solution = try XCTUnwrap(try beamSolve(cube, settings: BeamPreset.thorough.settings, evaluator: net).solution, scramble)
            XCTAssertTrue(solution.allSatisfy { $0.index < 12 }, "\(scramble): \(solution.map(\.index))")
            XCTAssertTrue(cube.applying(solution).isSolved, scramble)
            print(scramble, "→", Notation.format(solution))
        }
    }

    /// The beam solves the Rust solver's cubes about as well, and times it.
    func testBeamMatchesRust() async throws {
        let fixtures = try fixtures()
        let net = try await evaluator()
        var settings = BeamPreset.thorough.settings
        XCTAssertEqual(settings.width, fixtures.search.width)
        settings.maxMoves = fixtures.search.budget
        let timed = TimedEvaluator(net)

        var results: [BeamResult] = []
        for solve in fixtures.solves {
            let result = try beamSolve(Cube(colors: solve.stickers), settings: settings, evaluator: timed)
            if let solution = result.solution {
                XCTAssertTrue(Cube(colors: solve.stickers).applying(solution).isSolved)
            }
            results.append(result)
        }
        let solved = results.compactMap(\.solution)
        let rustSolved = fixtures.solves.compactMap(\.solution)
        let mean = { (xs: [Double]) in xs.reduce(0, +) / Double(xs.count) }
        let std = { (xs: [Double]) in (xs.map { ($0 - mean(xs)) * ($0 - mean(xs)) }.reduce(0, +) / Double(xs.count - 1)).squareRoot() }
        let seconds = results.map(\.seconds)
        let evaluations = mean(results.map { Double($0.evaluations) })
        let rustEvaluations = mean(fixtures.solves.map { Double($0.evaluations) })
        print(String(format: "Swift (\(Self.units.name)): solved %d/%d · %.1fk evaluations · %.1f moves · %.3f ± %.3f s per cube (%.0f%% in the network)",
                     solved.count, results.count, evaluations / 1000, mean(solved.map { Double($0.count) }), mean(seconds), std(seconds),
                     100 * timed.seconds / seconds.reduce(0, +)))
        print(String(format: "Rust:  solved %d/%d · %.1fk evaluations · %.1f moves",
                     rustSolved.count, fixtures.solves.count, rustEvaluations / 1000, mean(rustSolved.map { Double($0.count) })))
        XCTAssertGreaterThanOrEqual(solved.count, rustSolved.count - 2)
        XCTAssertEqual(evaluations, rustEvaluations, accuracy: rustEvaluations * 0.1)
    }
}

/// An evaluator that adds up the time spent in another one.
final class TimedEvaluator<E: CubeEvaluator>: CubeEvaluator {
    let inner: E
    var seconds = 0.0

    init(_ inner: E) {
        self.inner = inner
    }

    func evaluate(_ cubes: ArraySlice<Cube>, values: inout [Float], logPriors: inout [Float]) throws {
        let start = Date()
        try inner.evaluate(cubes, values: &values, logPriors: &logPriors)
        seconds += Date().timeIntervalSince(start)
    }
}
