import Foundation

/// The moves a network solves a cube with (`src/games/ncube.rs`, the cubes with room for
/// sequences): the quarter turns of the [`NetCube`] and, after them, sequences of turns that are
/// one move each, in the order of the network's outputs. A sequence comes with its images, the
/// cube turned and mirrored as a whole, each followed by its undoing, so `m ^ 1` undoes `m` for
/// every move.
///
/// With them come the cube's endings: cubes that one known commutator solves, each with the
/// turns that do it (`src/games/cube_growth.rs`). A search ends where it keeps one.
///
/// Both are made by the lab (`ios/tools/make_model.sh` writes `CubeMoves<size>.json` beside the
/// network), since the network's outputs follow the lab's order of a sequence's images.
public final class MoveSet: Sendable {
    public let cube: NetCube
    /// Per move: `next[i] = current[perm[i]]`.
    let perms: [[UInt16]]
    /// Per move its quarter turns, as moves of the cube: a turn is itself.
    let turns: [[UInt8]]
    /// The sequences the cube has as moves, in notation: one word for all its images.
    public let words: [String]
    /// Per ending the turns that solve its cube, by the hash of that cube.
    private let endings: [UInt64: [UInt8]]

    public var count: Int { perms.count }
    public var endingCount: Int { endings.count }

    /// The cube's turns alone, or with `sequences` (each as the turns that do it) and `endings`
    /// (each as the turns that solve its cube).
    public init(cube: NetCube, sequences: [[UInt8]] = [], words: [String] = [], endings: [[UInt8]] = []) {
        self.cube = cube
        self.words = words
        let composed = sequences.map { sequence in
            // The stickers' own numbers, turned: where each sticker of the cube after comes from.
            sequence.reduce(Array(0..<UInt16(cube.stickerCount))) { at, turn in cube.perms[Int(turn)].map { at[Int($0)] } }
        }
        perms = cube.perms + composed
        turns = (0..<UInt8(cube.moveCount)).map { [$0] } + sequences
        precondition(perms.count < Int(UInt8.max), "a move is a byte, and the last one stands for none")
        var known: [UInt64: [UInt8]] = [:]
        for rest in endings {
            // The cube that `rest` solves: the solved one with the rest undone.
            let stickers = rest.reversed().reduce(cube.solved) { cube.applying($1 ^ 1, to: $0) }
            known[stickers.withUnsafeBytes(cubeHash)] = rest
        }
        self.endings = known
    }

    private struct File: Decodable {
        let words: [String]
        let sequences: [[UInt8]]
        let endings: [[UInt8]]
    }

    /// The moves in `file` (`CubeMoves<size>.json`) for the cube of `size`.
    public convenience init(size: Int, file: URL) throws {
        let file = try JSONDecoder().decode(File.self, from: Data(contentsOf: file))
        self.init(cube: .of(size), sequences: file.sequences, words: file.words, endings: file.endings)
    }

    public func applying(_ move: UInt8, to stickers: [UInt8]) -> [UInt8] {
        perms[Int(move)].map { stickers[Int($0)] }
    }

    /// `moves` turn by turn: a sequence as its turns.
    func expanded(_ moves: [UInt8]) -> [UInt8] {
        moves.flatMap { turns[Int($0)] }
    }

    /// The turns that solve the cube `stickers`, whose hash is `hash`, if it is an ending.
    func ending(_ stickers: UnsafeBufferPointer<UInt8>, hash: UInt64) -> [UInt8]? {
        guard let rest = endings[hash] else { return nil }
        // Two cubes can share a hash: the rest must solve this one.
        let after = rest.reduce(Array(stickers)) { cube.applying($1, to: $0) }
        return after == cube.solved ? rest : nil
    }

    /// The turns that solve the cube `stickers`, if it is an ending.
    public func ending(_ stickers: [UInt8]) -> [UInt8]? {
        stickers.withUnsafeBufferPointer { ending($0, hash: cubeHash(UnsafeRawBufferPointer($0))) }
    }
}

/// A hash of a cube's stickers that every sticker reaches every bit of, as the Rust solver's.
func cubeHash(_ stickers: UnsafeRawBufferPointer) -> UInt64 {
    var hash: UInt64 = 0
    var at = 0
    while at < stickers.count {
        var word: UInt64 = 0
        withUnsafeMutableBytes(of: &word) { $0.copyMemory(from: UnsafeRawBufferPointer(rebasing: stickers[at..<min(at + 8, stickers.count)])) }
        let product = ((hash << 5 | hash >> 59) ^ word ^ 0x9e37_79b9_7f4a_7c15).multipliedFullWidth(by: 0x517c_c1b7_2722_0a95)
        hash = product.high ^ product.low
        at += 8
    }
    return (hash ^ hash >> 31) &* 0x9e37_79b9_7f4a_7c15
}
