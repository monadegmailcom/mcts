import CoreML
import XCTest

@testable import CubeCore

/// Checks the Swift cubes, networks and beam search against the Rust solver's reference data
/// (`ios/generated/fixtures<size>.json` and the Core ML models, made by `ios/tools/make_model.sh`).
final class CubeCoreTests: XCTestCase {
    struct Fixtures: Decodable {
        struct NetCase: Decodable { let stickers: [UInt8], logits: [Float], value: Float }
        struct Search: Decodable { let width: Int, ranking: String, mass: Float, budget: Int, tries: Int }
        struct Solve: Decodable { let stickers: [UInt8], solution: [UInt8]?, tries: Int }
        struct Ending: Decodable { let stickers: [UInt8], rest: [UInt8] }
        let moves: [String]
        let perms: [[UInt16]]
        /// The first moves, quarter turns; the others are sequences of them.
        let turns: Int
        let endings: [Ending]
        let views: [[UInt8]]
        let net: [NetCase]
        let search: Search
        let solves: [Solve]
        let evaluations: Int

        var settings: BeamSettings {
            let weight = search.ranking.hasPrefix("parent") ? Float(search.ranking.dropFirst("parent".count)) : nil
            let ranking = weight.map { BeamRanking.parent(weight: $0) } ?? .policy
            return BeamSettings(width: search.width, ranking: ranking, mass: search.mass, maxMoves: search.budget, tries: search.tries)
        }
    }

    /// The cube sizes with a network.
    static let sizes = [2, 3, 4]
    static let ios = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appending(path: "../../..").standardized

    static func modelPackage(_ size: Int) -> URL {
        ios.appending(path: "CubeSolver/CubeSolver/CubeNet\(size).mlpackage")
    }

    /// The moves of the network for `size`, as the app loads them: from the 3×3×3 on with the
    /// sequences and endings of `CubeMoves<size>.json`.
    func moves(_ size: Int) throws -> MoveSet {
        let url = Self.ios.appending(path: "CubeSolver/CubeSolver/CubeMoves\(size).json")
        guard size > 2 else { return MoveSet(cube: .of(size)) }
        try XCTSkipUnless(FileManager.default.fileExists(atPath: url.path), "run ios/tools/make_model.sh \(size) first")
        return try MoveSet(size: size, file: url)
    }

    func fixtures(_ size: Int) throws -> Fixtures {
        let url = Self.ios.appending(path: "generated/fixtures\(size).json")
        try XCTSkipUnless(FileManager.default.fileExists(atPath: url.path), "run ios/tools/make_model.sh first")
        return try JSONDecoder().decode(Fixtures.self, from: Data(contentsOf: url))
    }

    /// The compute units `CUBE_COMPUTE_UNITS` names: `gpu` (the default, as the app), `cpu`, `all`
    /// or `ane`. With the Neural Engine in play (`all`, `ane`) Core ML on an M-series Mac answers
    /// wrongly or not at all at some batch sizes, which `testNetworkMatchesRust` shows.
    static let units: (name: String, units: MLComputeUnits?) = {
        let name = ProcessInfo.processInfo.environment["CUBE_COMPUTE_UNITS"] ?? "gpu"
        let units: [String: MLComputeUnits] = ["all": .all, "gpu": .cpuAndGPU, "ane": .cpuAndNeuralEngine, "cpu": .cpuOnly]
        return (name, units[name])
    }()

    func evaluator(_ size: Int, _ units: MLComputeUnits? = nil, cubes: Int = 4096) async throws -> CoreMLEvaluator {
        let units = try units ?? XCTUnwrap(Self.units.units, "unknown compute units \(Self.units.name)")
        let package = Self.modelPackage(size)
        try XCTSkipUnless(FileManager.default.fileExists(atPath: package.path), "run ios/tools/make_model.sh \(size) first")
        let net = CoreMLEvaluator(compiledModel: try await MLModel.compileModel(at: package), size: size, computeUnits: units)
        try net.prepare(cubes: cubes)
        return net
    }

    func testMovesMatchRust() throws {
        for size in Self.sizes {
            let (net, moves, fixtures) = (NetCube.of(size), try moves(size), try fixtures(size))
            XCTAssertEqual(net.moveCount, fixtures.turns, "size \(size)")
            XCTAssertEqual(moves.perms, fixtures.perms, "size \(size)")
            XCTAssertEqual((0..<net.moveCount).map { net.moveName(UInt8($0)) }, Array(fixtures.moves[..<fixtures.turns]), "size \(size)")
            // Every move's neighbour undoes it, and a sequence does what its turns do.
            var rng = SystemRandomNumberGenerator()
            let cube = (0..<30).reduce(net.solved) { cube, _ in net.applying(UInt8.random(in: 0..<UInt8(net.moveCount), using: &rng), to: cube) }
            for move in 0..<UInt8(moves.count) {
                XCTAssertEqual(moves.applying(move ^ 1, to: moves.applying(move, to: cube)), cube, "size \(size), move \(move)")
                XCTAssertEqual(moves.turns[Int(move)].reduce(cube) { net.applying($1, to: $0) }, moves.applying(move, to: cube))
            }
        }
    }

    /// The cubes with a known rest of the way are the Rust solver's, and each rest solves its cube.
    func testEndingsMatchRust() throws {
        for size in Self.sizes where size > 2 {
            let (net, moves, fixtures) = (NetCube.of(size), try moves(size), try fixtures(size))
            XCTAssertFalse(fixtures.endings.isEmpty)
            XCTAssertGreaterThan(moves.endingCount, 1000, "size \(size)")
            for ending in fixtures.endings {
                XCTAssertEqual(moves.ending(ending.stickers), ending.rest, "size \(size)")
                XCTAssertEqual(ending.rest.reduce(ending.stickers) { net.applying($1, to: $0) }, net.solved)
            }
            XCTAssertNil(moves.ending(net.solved))
            XCTAssertNil(moves.ending(net.applying(0, to: net.solved)))
        }
    }

    func testTurnsUndo() throws {
        for size in 2...5 {
            let geometry = CubeGeometry.of(size)
            XCTAssertEqual(geometry.turns.count, 6 * size)
            var rng = SystemRandomNumberGenerator()
            let cube = Cube.solved(size).applying(try Notation.parse(Notation.randomScramble(size: size, using: &rng), size: size))
            for turn in geometry.turns {
                XCTAssertEqual(cube.applying([turn, turn.inverse]), cube)
                XCTAssertEqual(cube.applying([turn, turn, turn, turn]), cube)
                XCTAssertNotEqual(cube.applying(turn), cube)
            }
            // A layer counted from the face opposite is the same layer, turning the other way.
            for face in 0..<6 {
                for depth in 0..<size {
                    let other = Turn(face: face ^ 1, depth: size - 1 - depth, prime: true, size: size)
                    XCTAssertEqual(Turn(face: face, depth: depth, size: size), other)
                }
            }
        }
    }

    func testNotation() throws {
        XCTAssertEqual(try Notation.parse("R U2 F'", size: 3).map(\.name), ["R", "U", "U", "F'"])
        XCTAssertEqual(Notation.format(try Notation.parse("R U U F' F' F' L L'", size: 3)), "R U2 F")
        XCTAssertEqual(Notation.format(try Notation.parse("M E' S2 2R 2U 2F", size: 3)), "M E' S2 M' E' S")
        XCTAssertEqual(Notation.format(try Notation.parse("U D 2R 3R 2B' 4F", size: 4)), "U D 2R 2L' 2B' B'")
        XCTAssertEqual(Notation.format(try Notation.parse("U D L R F B", size: 2)), "U D L R F B")
        for (text, size) in [("R X", 3), ("M", 4), ("2M", 3), ("3R", 2), ("0R", 3), ("R3", 3)] {
            XCTAssertThrowsError(try Notation.parse(text, size: size), "\(text) on \(size)")
        }
        // M, E and S turn as L, D and F: a middle turn and the faces beside it turn the whole cube.
        for (middle, faces) in [("M", "L R'"), ("E", "D U'"), ("S", "F B'")] {
            let cube = Cube.solved(3).applying(try Notation.parse("\(middle) \(faces)", size: 3))
            XCTAssertTrue(cube.isSolved && cube != .solved(3), middle)
        }
        for size in 2...5 {
            var rng = SystemRandomNumberGenerator()
            let scramble = Notation.randomScramble(size: size, using: &rng)
            XCTAssertEqual(scramble.split(separator: " ").count, Notation.scrambleLength(size: size))
            XCTAssertEqual(Notation.format(try Notation.parse(scramble, size: size)), scramble)
        }
    }

    /// The 24 views of a cube are the Rust solver's, and the cube itself is the first.
    func testViewsMatchRust() throws {
        for size in Self.sizes {
            let (net, fixtures) = (NetCube.of(size), try fixtures(size))
            let cube = Cube(size: size, colors: fixtures.solves[0].stickers)
            let views = (0..<net.viewCount).map { net.seen(cube, view: $0).stickers }
            XCTAssertEqual(views[0], cube.colors)
            XCTAssertEqual(Set(views), Set(fixtures.views), "size \(size)")
            XCTAssertEqual(Set(views).count, 24)
        }
    }

    /// Whichever way a cube lies in the hand and whichever view the network solves it in, the
    /// solution's turns solve the cube in the hand, with middle turns and without.
    func testSolutionsOfAnyViewTurnTheCubeInTheHand() throws {
        var rng = SystemRandomNumberGenerator()
        for size in Self.sizes {
            let net = NetCube.of(size)
            let geometry = CubeGeometry.of(size)
            let scramble = (0..<30).map { _ in UInt8.random(in: 0..<UInt8(net.moveCount), using: &rng) }
            // The cubes of the network on the way back to solved, and the moves between them.
            let solution = scramble.reversed().map { $0 ^ 1 }
            let way = solution.reduce(into: [scramble.reduce(net.solved) { net.applying($1, to: $0) }]) { $0.append(net.applying($1, to: $0.last!)) }
            XCTAssertEqual(way.last, net.solved)
            for rotation in geometry.rotations.indices {
                let cube = Cube(size: size, colors: Cube(size: size, colors: way[0]).turned(geometry.rotations[rotation]))
                XCTAssertEqual(net.seen(cube).stickers, way[0])
                for view in 0..<net.viewCount {
                    // The network's moves in this view: move by move the one that shows the next cube.
                    let seen = way.map { net.seen(Cube(size: size, colors: $0), view: view).stickers }
                    let moves = try zip(seen, seen.dropFirst()).map { from, to in
                        try XCTUnwrap((0..<UInt8(net.moveCount)).first { net.applying($0, to: from) == to }, "a turn is one move of a view")
                    }
                    let (stickers, lies) = net.seen(cube, view: view)
                    XCTAssertEqual(stickers, seen[0])
                    for middleTurns in [true, false] {
                        let turns = net.turns(moves, rotation: lies, middleTurns: middleTurns)
                        XCTAssertTrue(cube.applying(turns).isSolved, "size \(size) rotation \(rotation) view \(view)")
                        XCTAssertTrue(middleTurns || size % 2 == 0 || !turns.contains(where: \.isMiddle))
                    }
                }
            }
        }
    }

    /// The network answers as the Rust one, at every batch size the solver uses: on the CPU, and
    /// on the compute units under test.
    func testNetworkMatchesRust() async throws {
        for size in Self.sizes {
            let cases = try fixtures(size).net
            let moves = try moves(size).count
            for units in [MLComputeUnits.cpuOnly, try XCTUnwrap(Self.units.units)] {
                let net = try await evaluator(size, units)
                for batch in CoreMLEvaluator.batchSizes {
                    var values: [Float] = [], logits: [Float] = []
                    let stickers = (0..<batch).flatMap { cases[$0 % cases.count].stickers }
                    try stickers.withUnsafeBufferPointer {
                        try net.evaluate(stickers: $0, count: batch, values: &values, logits: &logits)
                    }
                    var (sameBest, far) = (0, 0)
                    for i in 0..<batch {
                        let c = cases[i % cases.count]
                        let mine = Array(logits[i * moves..<(i + 1) * moves])
                        sameBest += mine.indices.max { mine[$0] < mine[$1] } == c.logits.indices.max { c.logits[$0] < c.logits[$1] } ? 1 : 0
                        far += abs(values[i] - c.value) > 0.02 || zip(mine, c.logits).contains { abs($0 - $1) > 0.5 } ? 1 : 0
                    }
                    let at = "size \(size), batch \(batch), \(units == .cpuOnly ? "cpu" : Self.units.name)"
                    XCTAssertEqual(far, 0, "cubes with other outputs: \(at)")
                    XCTAssertGreaterThanOrEqual(sameBest, batch * 9 / 10, "cubes with the same best move: \(at)")
                }
            }
        }
    }

    /// Short scrambles, of every kind of layer, solved in a few moves.
    func testShortScrambles() async throws {
        let scrambles = [
            2: ["R", "D", "R U", "L B'", "R U2 F' R", "F2 U2"],
            3: ["R", "M", "R U", "E S'", "R U2 F' L", "F2 B2", "M2 U"],
            4: ["R", "D", "2R", "2L' 2U", "R U2 F' L", "B 2D"],
        ]
        for size in Self.sizes {
            let net = try await evaluator(size)
            for scramble in scrambles[size]! {
                let scrambled = try Notation.parse(scramble, size: size)
                let cube = Cube.solved(size).applying(scrambled)
                let result = try solve(cube, settings: .recommended(size: size), moves: try moves(size), evaluator: net)
                let solution = try XCTUnwrap(result.solution, scramble)
                for middleTurns in [true, false] {
                    let turns = solution.turns(middleTurns: middleTurns)
                    XCTAssertTrue(cube.applying(turns).isSolved, scramble)
                    XCTAssertLessThanOrEqual(turns.count, 2 * scrambled.count + 2, scramble)
                }
                print("\(size)×\(size)×\(size):", scramble, "→", Notation.format(solution.turns()))
            }
        }
    }

    /// Solves `cubes` one after the other, as the app does, and checks each solution in both
    /// ways of writing it. Returns the cubes solved, and tries, evaluations, turns and seconds in all.
    func solveAll(_ cubes: [Cube], settings: BeamSettings, moves: MoveSet, evaluator: CoreMLEvaluator) throws -> (solved: Int, tries: Int, evaluations: Int, turns: Int, seconds: Double) {
        var sum = (solved: 0, tries: 0, evaluations: 0, turns: 0, seconds: 0.0)
        for cube in cubes {
            let result = try solve(cube, settings: settings, moves: moves, evaluator: evaluator)
            XCTAssertLessThanOrEqual(result.solution?.turns().count ?? 0, settings.maxMoves)
            sum.tries += result.tries
            sum.evaluations += result.evaluations
            sum.seconds += result.seconds
            if let solution = result.solution {
                XCTAssertTrue(cube.applying(solution.turns()).isSolved)
                XCTAssertTrue(cube.applying(solution.turns(middleTurns: false)).isSolved)
                sum.solved += 1
                sum.turns += solution.turns().count
            }
        }
        return sum
    }

    /// The solver solves the Rust solver's cubes about as well, with as many tries, and times it.
    func testSolvesAsRust() async throws {
        for size in Self.sizes {
            let fixtures = try fixtures(size)
            let net = try await evaluator(size)
            let cubes = fixtures.solves.count
            let swift = try solveAll(fixtures.solves.map { Cube(size: size, colors: $0.stickers) }, settings: fixtures.settings, moves: try moves(size), evaluator: net)
            let rust = (
                solved: fixtures.solves.filter { $0.solution != nil }.count,
                tries: fixtures.solves.map(\.tries).reduce(0, +),
                turns: fixtures.solves.compactMap(\.solution?.count).reduce(0, +)
            )
            let perCube = { (n: Int) in String(format: "%.1f", Double(n) / Double(cubes)) }
            print(
                "\(size)×\(size)×\(size) (\(Self.units.name)): solved \(swift.solved)/\(cubes) (Rust \(rust.solved)) ·",
                "\(perCube(swift.tries)) tries (Rust \(perCube(rust.tries))) · \(perCube(swift.turns)) turns (Rust \(perCube(rust.turns))) ·",
                "\(swift.evaluations / cubes) evaluations per cube (Rust \(fixtures.evaluations / cubes)) ·",
                String(format: "%.2f s per cube · %.0fk evaluations/s", swift.seconds / Double(cubes), Double(swift.evaluations) / swift.seconds / 1000)
            )
            XCTAssertGreaterThanOrEqual(swift.solved, rust.solved - max(1, cubes / 20))
            XCTAssertLessThanOrEqual(Double(swift.evaluations), 1.5 * Double(fixtures.evaluations) + 1000)
        }
    }

    /// What a beam width costs on this machine: with `CUBE_WIDTHS` set, as in `3:16,32,64 2:1,8`,
    /// solves each size's cubes at each width and prints tries, turns, evaluations and seconds per
    /// cube. A narrow beam pays per call of the network, so its cost is read in seconds.
    func testWidths() async throws {
        guard let plan = ProcessInfo.processInfo.environment["CUBE_WIDTHS"] else { throw XCTSkip("set CUBE_WIDTHS to measure") }
        for entry in plan.split(separator: " ") {
            let parts = entry.split(separator: ":")
            let size = try XCTUnwrap(Int(parts[0]))
            let fixtures = try fixtures(size)
            let cubes = fixtures.solves.map { Cube(size: size, colors: $0.stickers) }
            let net = try await evaluator(size)
            for width in parts[1].split(separator: ",").compactMap({ Int($0) }) {
                var settings = fixtures.settings
                settings.width = width
                let sum = try solveAll(cubes, settings: settings, moves: try moves(size), evaluator: net)
                let perCube = { (n: Double, digits: Int) in String(format: "%.\(digits)f", n / Double(cubes.count)) }
                print(
                    "\(size)×\(size)×\(size) (\(Self.units.name)) width \(width): solved \(sum.solved)/\(cubes.count) ·",
                    "\(perCube(Double(sum.tries), 2)) tries · \(String(format: "%.1f", Double(sum.turns) / Double(max(sum.solved, 1)))) turns ·",
                    "\(perCube(Double(sum.evaluations), 0)) evaluations · \(perCube(sum.seconds * 1000, 0)) ms per cube"
                )
            }
        }
    }
}
