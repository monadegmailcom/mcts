/// A quarter turn of one face: `U U' D D' L L' R R' F F' B B'` are `0..<12`, as in the Rust solver
/// (`src/games/rubiks_cube.rs`). Even moves turn clockwise as seen from outside, odd (primed) ones
/// counter-clockwise.
public struct Move: Hashable, Sendable {
    public let index: UInt8

    public init(_ index: UInt8) {
        precondition(index < 12, "invalid move \(index)")
        self.index = index
    }

    public init(face: Int, prime: Bool) {
        self.init(UInt8(face * 2 + (prime ? 1 : 0)))
    }

    public static let all = (0..<12).map { Move(UInt8($0)) }
    public static let faceNames = ["U", "D", "L", "R", "F", "B"]

    /// The face it turns (`0..<6`: U D L R F B).
    public var face: Int { Int(index / 2) }
    public var isPrime: Bool { index % 2 == 1 }
    public var inverse: Move { Move(index ^ 1) }
    public var name: String { Move.faceNames[face] + (isPrime ? "'" : "") }
    /// The outward normal of the face it turns.
    public var axis: SIMD3<Int8> { CubeGeometry.faceNormals[face] }
}

/// Where the 54 stickers sit, and the 12 quarter turns as sticker permutations derived from it.
public enum CubeGeometry {
    /// Outward normals of the faces U D L R F B (`x` right, `y` up, `z` front).
    public static let faceNormals: [SIMD3<Int8>] = [[0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, -1]]

    /// Per sticker: the position of its cubie (each coordinate `-1...1`) and its face's outward
    /// normal. Stickers go face by face (U D L R F B), 9 per face, row by row as the face is seen
    /// from outside with U (or, for U and D, B and F) on top.
    public static let stickers: [(position: SIMD3<Int8>, normal: SIMD3<Int8>)] = (0..<54).map { i in
        let (face, row, col) = (i / 9, Int8(i % 9 / 3), Int8(i % 3))
        let position: SIMD3<Int8> = switch face {
        case 0: [-1 + col, 1, -1 + row]
        case 1: [-1 + col, -1, 1 - row]
        case 2: [-1, 1 - row, -1 + col]
        case 3: [1, 1 - row, 1 - col]
        case 4: [-1 + col, 1 - row, 1]
        default: [1 - col, 1 - row, -1]
        }
        return (position, faceNormals[face])
    }

    /// Per move: `next[i] = current[perm[i]]`.
    static let perms: [[UInt8]] = Move.all.map { move in
        var perm = [UInt8](repeating: 0, count: 54)
        for (src, sticker) in stickers.enumerated() {
            var (position, normal) = sticker
            if dot(position, move.axis) == 1 {
                for _ in 0..<(move.isPrime ? 3 : 1) {
                    position = rotateClockwise(position, around: move.axis)
                    normal = rotateClockwise(normal, around: move.axis)
                }
            }
            let dst = stickers.firstIndex { $0.position == position && $0.normal == normal }!
            perm[dst] = UInt8(src)
        }
        return perm
    }

    static func dot(_ a: SIMD3<Int8>, _ b: SIMD3<Int8>) -> Int8 { (a &* b).wrappedSum() }

    /// `v` turned by 90°, clockwise as seen from outside along the outward normal `n`.
    static func rotateClockwise(_ v: SIMD3<Int8>, around n: SIMD3<Int8>) -> SIMD3<Int8> {
        let cross: SIMD3<Int8> = [v.y * n.z - v.z * n.y, v.z * n.x - v.x * n.z, v.x * n.y - v.y * n.x]
        return dot(v, n) &* n &+ cross
    }
}

/// A cube's stickers (colours `0..<6`: U white, D yellow, L orange, R red, F green, B blue), in
/// the order of [`CubeGeometry.stickers`].
///
/// The stickers are bytes in plain integers rather than a `SIMD64<UInt8>`: optimized builds
/// corrupted memory when such a vector was held across an `await` (Xcode 26.5).
public struct Cube: Hashable, Sendable {
    /// The 54 stickers, one byte each; the last 2 bytes stay 0.
    private var words: (UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0, 0, 0, 0)

    public static let solved = Cube(colors: (0..<54).map { UInt8($0 / 9) })

    public init(colors: [UInt8]) {
        precondition(colors.count == 54)
        withUnsafeMutableBytes(of: &words) { bytes in
            for (i, color) in colors.enumerated() { bytes[i] = color }
        }
    }

    private init() {}

    public subscript(sticker: Int) -> UInt8 {
        precondition(sticker < 54)
        return withUnsafeBytes(of: words) { $0[sticker] }
    }

    public var isSolved: Bool { self == .solved }

    public func applying(_ move: Move) -> Cube {
        var next = Cube()
        withUnsafeBytes(of: words) { current in
            withUnsafeMutableBytes(of: &next.words) { next in
                CubeGeometry.perms[Int(move.index)].withUnsafeBufferPointer { perm in
                    for i in 0..<54 { next[i] = current[Int(perm[i])] }
                }
            }
        }
        return next
    }

    public static func == (a: Cube, b: Cube) -> Bool {
        a.words.0 == b.words.0 && a.words.1 == b.words.1 && a.words.2 == b.words.2 && a.words.3 == b.words.3
            && a.words.4 == b.words.4 && a.words.5 == b.words.5 && a.words.6 == b.words.6
    }

    public func hash(into hasher: inout Hasher) {
        withUnsafeBytes(of: words) { hasher.combine(bytes: $0) }
    }

    public func applying(_ moves: some Sequence<Move>) -> Cube {
        moves.reduce(self) { $0.applying($1) }
    }
}
