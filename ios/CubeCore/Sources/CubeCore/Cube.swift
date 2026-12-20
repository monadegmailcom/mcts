/// A quarter turn of one layer of an `n`-cube, numbered as the Rust solver numbers them
/// (`src/games/ncube.rs`): layer by layer (see [`CubeGeometry.layers`]), each clockwise as seen
/// from its face, then counter-clockwise. On the 3×3×3 that is `U U' D D' L L' R R' F F' B B'`, on
/// the 2×2×2 `U U' R R' F F'` (its `D`, `L` and `B` faces stay put).
public struct Move: Hashable, Sendable {
    public let index: UInt8
    /// The cube size it belongs to.
    public let size: UInt8

    public init(_ index: UInt8, size: Int) {
        precondition(Int(index) < CubeGeometry.of(size).moveCount, "invalid move \(index) for size \(size)")
        self.index = index
        self.size = UInt8(size)
    }

    public var geometry: CubeGeometry { .of(Int(size)) }
    /// The index of the layer it turns in [`CubeGeometry.layers`].
    public var layer: Int { Int(index / 2) }
    /// The face it is counted from (`0..<6`: U D L R F B).
    public var face: Int { geometry.layers[layer].face }
    public var isPrime: Bool { index % 2 == 1 }
    public var inverse: Move { Move(index ^ 1, size: Int(size)) }
    public var name: String { geometry.layerName(layer) + (isPrime ? "'" : "") }
    /// The outward normal of its face.
    public var axis: SIMD3<Int8> { CubeGeometry.faceNormals[face] }
    /// Where its layer lies along `axis`, in the doubled coordinates of [`CubeGeometry.stickers`].
    public var level: Int8 { Int8(size) - 1 - 2 * Int8(geometry.layers[layer].depth) }
}

/// Where an `n`-cube's stickers sit, its layers, and their quarter turns as sticker permutations
/// derived from them, as in the Rust solver (`src/games/ncube.rs`).
public final class CubeGeometry: Sendable {
    /// The sizes a [`Cube`] can hold.
    public static let sizes = 2...3
    public static let faceNames = ["U", "D", "L", "R", "F", "B"]
    /// Outward normals of the faces U D L R F B (`x` right, `y` up, `z` front).
    public static let faceNormals: [SIMD3<Int8>] = [[0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, -1]]

    private static let all = sizes.map(CubeGeometry.init)

    public static func of(_ size: Int) -> CubeGeometry {
        all[size - sizes.lowerBound]
    }

    public let size: Int
    /// Per sticker: the position of its cubie in doubled coordinates (each in `-(n-1)...n-1` in
    /// steps of 2, integers for even `n` too) and its face's outward normal. Stickers go face by
    /// face (U D L R F B), `n²` per face, row by row as the face is seen from outside with U (or,
    /// for U and D, B and F) on top.
    public let stickers: [(position: SIMD3<Int8>, normal: SIMD3<Int8>)]
    /// The layers that turn: the face each is counted from and its depth (0: the face's own). One
    /// layer per axis stays put, so no moves turn the whole cube: for odd `n` the middle one, for
    /// even `n` the D, L and B faces.
    public let layers: [(face: Int, depth: Int)]
    /// Per move: `next[i] = current[perm[i]]`.
    let perms: [[UInt8]]
    public let solved: Cube

    public var moveCount: Int { perms.count }
    public var moves: [Move] { (0..<moveCount).map { Move(UInt8($0), size: size) } }

    private init(size n: Int) {
        size = n
        let m = Int8(n - 1)
        let stickers: [(position: SIMD3<Int8>, normal: SIMD3<Int8>)] = (0..<6 * n * n).map { i in
            let (face, row, col) = (i / (n * n), Int8(i % (n * n) / n), Int8(i % n))
            let (across, down) = (2 * col - m, m - 2 * row)
            let position: SIMD3<Int8> = switch face {
            case 0: [across, m, -down]
            case 1: [across, -m, down]
            case 2: [-m, down, across]
            case 3: [m, down, -across]
            case 4: [across, down, m]
            default: [-across, down, -m]
            }
            return (position, Self.faceNormals[face])
        }
        let layers: [(face: Int, depth: Int)] = (0..<6).flatMap { face in
            let depths = n % 2 == 1 ? (n - 1) / 2 : [0, 3, 4].contains(face) ? n - 1 : 0
            return (0..<depths).map { (face: face, depth: $0) }
        }
        self.stickers = stickers
        self.layers = layers
        perms = layers.flatMap { face, depth in
            [false, true].map { prime in
                let axis = Self.faceNormals[face]
                var perm = [UInt8](repeating: 0, count: stickers.count)
                for (src, sticker) in stickers.enumerated() {
                    var (position, normal) = sticker
                    if Self.dot(position, axis) == m - 2 * Int8(depth) {
                        for _ in 0..<(prime ? 3 : 1) {
                            position = Self.rotateClockwise(position, around: axis)
                            normal = Self.rotateClockwise(normal, around: axis)
                        }
                    }
                    let dst = stickers.firstIndex { $0.position == position && $0.normal == normal }!
                    perm[dst] = UInt8(src)
                }
                return perm
            }
        }
        solved = Cube(size: n, colors: (0..<6 * n * n).map { UInt8($0 / (n * n)) })
    }

    /// A layer's name: its face, after its depth from the face when that is not the face itself
    /// (`2R` is the second layer from R).
    public func layerName(_ layer: Int) -> String {
        let (face, depth) = layers[layer]
        return (depth > 0 ? "\(depth + 1)" : "") + Self.faceNames[face]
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
/// corrupted memory when such a vector was held across an `await` (Xcode 26.5). They hold up to
/// 56 stickers, so sizes up to 3.
public struct Cube: Hashable, Sendable {
    /// The `6 n²` stickers, one byte each; the bytes after them stay 0.
    private var words: (UInt64, UInt64, UInt64, UInt64, UInt64, UInt64, UInt64) = (0, 0, 0, 0, 0, 0, 0)
    public let size: Int

    public static func solved(_ size: Int) -> Cube { CubeGeometry.of(size).solved }

    public init(size: Int, colors: [UInt8]) {
        precondition(CubeGeometry.sizes.contains(size) && colors.count == 6 * size * size)
        self.size = size
        withUnsafeMutableBytes(of: &words) { bytes in
            for (i, color) in colors.enumerated() { bytes[i] = color }
        }
    }

    private init(size: Int) {
        self.size = size
    }

    public var geometry: CubeGeometry { .of(size) }
    public var stickerCount: Int { 6 * size * size }

    public subscript(sticker: Int) -> UInt8 {
        precondition(sticker < stickerCount)
        return withUnsafeBytes(of: words) { $0[sticker] }
    }

    public var isSolved: Bool { self == geometry.solved }

    public func applying(_ move: Move) -> Cube {
        precondition(Int(move.size) == size, "a move of another cube size")
        var next = Cube(size: size)
        let count = stickerCount
        withUnsafeBytes(of: words) { current in
            withUnsafeMutableBytes(of: &next.words) { next in
                geometry.perms[Int(move.index)].withUnsafeBufferPointer { perm in
                    for i in 0..<count { next[i] = current[Int(perm[i])] }
                }
            }
        }
        return next
    }

    public static func == (a: Cube, b: Cube) -> Bool {
        a.words.0 == b.words.0 && a.words.1 == b.words.1 && a.words.2 == b.words.2 && a.words.3 == b.words.3
            && a.words.4 == b.words.4 && a.words.5 == b.words.5 && a.words.6 == b.words.6 && a.size == b.size
    }

    public func hash(into hasher: inout Hasher) {
        withUnsafeBytes(of: words) { hasher.combine(bytes: UnsafeRawBufferPointer(rebasing: $0[..<stickerCount])) }
    }

    public func applying(_ moves: some Sequence<Move>) -> Cube {
        moves.reduce(self) { $0.applying($1) }
    }
}
