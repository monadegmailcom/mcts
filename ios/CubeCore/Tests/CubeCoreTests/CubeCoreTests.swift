import CoreML
import XCTest

@testable import CubeCore

/// Checks the Swift cubes, networks and beam search against the Rust solver's reference data
/// (`ios/generated/fixtures.json` for the 3×3×3, `fixtures2.json` for the 2×2×2, and the Core ML
/// models, all made by `ios/tools/make_model.sh`).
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

    static func modelPackage(_ size: Int) -> URL {
        ios.appending(path: "CubeSolver/CubeSolver/CubeNet\(size).mlpackage")
    }

    func fixtures(_ size: Int) throws -> Fixtures {
        let url = Self.ios.appending(path: size == 3 ? "generated/fixtures.json" : "generated/fixtures\(size).json")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: url.path), "run ios/tools/make_model.sh first")
        return try JSONDecoder().decode(Fixtures.self, from: Data(contentsOf: url))
    }

    /// The compute units `CUBE_COMPUTE_UNITS` names: `all` (the default), `gpu`, `ane` or `cpu`.
    static let units: (name: String, units: MLComputeUnits?) = {
        let name = ProcessInfo.processInfo.environment["CUBE_COMPUTE_UNITS"] ?? "all"
        let units: [String: MLComputeUnits] = ["all": .all, "gpu": .cpuAndGPU, "ane": .cpuAndNeuralEngine, "cpu": .cpuOnly]
        return (name, units[name])
    }()

    func evaluator(_ size: Int, _ units: MLComputeUnits? = nil) async throws -> CoreMLEvaluator {
        let units = try units ?? XCTUnwrap(Self.units.units, "unknown compute units \(Self.units.name)")
        let package = Self.modelPackage(size)
        try XCTSkipUnless(FileManager.default.fileExists(atPath: package.path), "run ios/tools/make_model.sh \(size) first")
        let net = CoreMLEvaluator(compiledModel: try await MLModel.compileModel(at: package), size: size, computeUnits: units)
        try net.prepare()
        return net
    }

    func testMovesMatchRust() throws {
        for size in CubeGeometry.sizes {
            XCTAssertEqual(CubeGeometry.of(size).perms, try fixtures(size).perms, "size \(size)")
        }
    }

    func testMovesUndo() throws {
        for (size, scramble) in [(3, "R U2 F' L D' B2"), (2, "R U2 F' R2 U")] {
            let cube = Cube.solved(size).applying(try Notation.parse(scramble, size: size))
            for move in CubeGeometry.of(size).moves {
                XCTAssertEqual(cube.applying([move, move.inverse]), cube)
                XCTAssertEqual(cube.applying([move, move, move, move]), cube)
                XCTAssertNotEqual(cube.applying(move), cube)
            }
        }
    }

    func testNotation() throws {
        XCTAssertEqual(try Notation.parse("R U2 F'", size: 3).map(\.name), ["R", "U", "U", "F'"])
        XCTAssertEqual(Notation.format(try Notation.parse("R U U F' F' F' L L'", size: 3)), "R U2 F")
        XCTAssertThrowsError(try Notation.parse("R X", size: 3))
        XCTAssertEqual(try Notation.parse("U U' R R' F F'", size: 2).map(\.index), [0, 1, 2, 3, 4, 5])
        XCTAssertThrowsError(try Notation.parse("D", size: 2))
        XCTAssertThrowsError(try Notation.parse("2R", size: 3))
        for size in CubeGeometry.sizes {
            var rng = SystemRandomNumberGenerator()
            let scramble = Notation.randomScramble(size: size, using: &rng)
            XCTAssertEqual(scramble.split(separator: " ").count, Notation.scrambleLength(size: size))
            XCTAssertEqual(Notation.format(try Notation.parse(scramble, size: size)), scramble)
        }
    }

    func testNetworkMatchesRust() async throws {
        for size in CubeGeometry.sizes {
            try await networkMatchesRust(size)
        }
    }

    func networkMatchesRust(_ size: Int) async throws {
        let cases = try fixtures(size).net
        let moves = CubeGeometry.of(size).moveCount
        for units in [MLComputeUnits.cpuOnly, .all] {
            let net = try await evaluator(size, units)
            var values: [Float] = [], logits: [Float] = []
            try net.evaluate(cases.map { Cube(size: size, colors: $0.stickers) }[...], values: &values, logPriors: &logits)
            for (i, c) in cases.enumerated() {
                let mine = Array(logits[i * moves..<(i + 1) * moves])
                XCTAssertEqual(values[i], c.value, accuracy: 0.002)
                XCTAssertEqual(mine.indices.max { mine[$0] < mine[$1] }, c.logits.indices.max { c.logits[$0] < c.logits[$1] })
                for (a, b) in zip(mine, c.logits) { XCTAssertEqual(a, b, accuracy: 0.3) }
            }
        }
    }

    /// Short scrambles, solved within a step or two, where paths are shortest.
    func testShortScrambles() async throws {
        for (size, scrambles) in [(3, ["R", "R U", "R U2 F' L", "F2 B2"]), (2, ["R", "R U", "R U2 F' R", "F2 U2"])] {
            let net = try await evaluator(size)
            for scramble in scrambles {
                let cube = Cube.solved(size).applying(try Notation.parse(scramble, size: size))
                let solution = try XCTUnwrap(try beamSolve(cube, settings: .recommended(size: size), evaluator: net).solution, scramble)
                XCTAssertTrue(cube.applying(solution).isSolved, scramble)
                print("\(size)×\(size)×\(size):", scramble, "→", Notation.format(solution))
            }
        }
    }

    /// The beam solves the Rust solver's cubes about as well, and times it.
    func testBeamMatchesRust() async throws {
        for size in CubeGeometry.sizes {
            try await beamMatchesRust(size)
        }
    }

    func beamMatchesRust(_ size: Int) async throws {
        let fixtures = try fixtures(size)
        let net = try await evaluator(size)
        let settings = BeamSettings.recommended(size: size)
        XCTAssertEqual(settings.width, fixtures.search.width)
        XCTAssertEqual(settings.mass, fixtures.search.mass)
        XCTAssertEqual(settings.margin, fixtures.search.margin)
        XCTAssertEqual(settings.maxMoves, fixtures.search.budget)
        let timed = TimedEvaluator(net)

        var results: [BeamResult] = []
        for solve in fixtures.solves {
            let cube = Cube(size: size, colors: solve.stickers)
            let result = try beamSolve(cube, settings: settings, evaluator: timed)
            if let solution = result.solution {
                XCTAssertTrue(cube.applying(solution).isSolved)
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
        print(String(format: "\(size)×\(size)×\(size) Swift (\(Self.units.name)): solved %d/%d · %.1fk evaluations · %.1f moves · %.3f ± %.3f s per cube (%.0f%% in the network)",
                     solved.count, results.count, evaluations / 1000, mean(solved.map { Double($0.count) }), mean(seconds), std(seconds),
                     100 * timed.seconds / seconds.reduce(0, +)))
        print(String(format: "\(size)×\(size)×\(size) Rust:  solved %d/%d · %.1fk evaluations · %.1f moves",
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
