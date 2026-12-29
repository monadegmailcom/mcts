/// A quarter turn of one layer of an `n`-cube as a hand does it: the layer turns, the rest of the
/// cube stays where it is. Every layer turns, the middle one of an odd cube too.
///
/// A layer is counted from the face it is nearer to (`2R` is the second layer from R) and turns
/// clockwise as seen from that face, or counter-clockwise (`'`). The middle layer of an odd cube
/// is counted from L, D or F, as its usual names M, E and S turn.
public struct Turn: Hashable, Sendable {
    /// The face its layer is counted from (`0..<6`: U D L R F B).
    public let face: UInt8
    /// Its layer's depth from that face (0: the face's own).
    public let depth: UInt8
    public let isPrime: Bool
    /// The cube size it belongs to.
    public let size: UInt8

    /// The turn of the layer `depth` layers from `face`, clockwise as seen from `face` unless
    /// `prime`, counted from the face that names it.
    public init(face: Int, depth: Int, prime: Bool = false, size: Int) {
        precondition((0..<6).contains(face) && (0..<size).contains(depth), "no layer \(depth) from face \(face) on size \(size)")
        let far = 2 * depth > size - 1 || (2 * depth == size - 1 && [0, 3, 5].contains(face))
        self.face = UInt8(far ? face ^ 1 : face)
        self.depth = UInt8(far ? size - 1 - depth : depth)
        isPrime = far ? !prime : prime
        self.size = UInt8(size)
    }

    public var geometry: CubeGeometry { .of(Int(size)) }
    /// The index of its layer in [`CubeGeometry.layers`].
    public var layer: Int { geometry.layers.firstIndex { $0 == (Int(face), Int(depth)) }! }
    public var isMiddle: Bool { 2 * Int(depth) == Int(size) - 1 }
    public var inverse: Turn { Turn(face: Int(face), depth: Int(depth), prime: !isPrime, size: Int(size)) }
    public var name: String { geometry.layerName(layer) + (isPrime ? "'" : "") }
    /// The outward normal of its face.
    public var axis: SIMD3<Int8> { CubeGeometry.faceNormals[Int(face)] }
    /// Where its layer lies along `axis`, in the doubled coordinates of [`CubeGeometry.stickers`].
    public var level: Int8 { Int8(size) - 1 - 2 * Int8(depth) }
}

/// A way to turn the whole cube, one of 24: where every sticker goes, and which face each face
/// becomes.
public struct Rotation: Sendable {
    let to: [UInt16]
    /// Per face (U D L R F B) the face it turns onto.
    public let faces: [UInt8]
}

/// Where an `n`-cube's stickers sit, its layers and their quarter turns as sticker permutations,
/// and the 24 ways to turn the whole cube, as in the Rust solver (`src/games/ncube.rs`).
public final class CubeGeometry: Sendable {
    /// The sizes a [`Cube`] can have.
    public static let sizes = 2...7
    public static let faceNames = ["U", "D", "L", "R", "F", "B"]
    /// The middle layer's name by the face it is counted from (L, D, F).
    static let middleNames = [1: "E", 2: "M", 4: "S"]
    /// Outward normals of the faces U D L R F B (`x` right, `y` up, `z` front).
    public static let faceNormals: [SIMD3<Int8>] = [[0, 1, 0], [0, -1, 0], [-1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, -1]]

    private static let all = sizes.map(CubeGeometry.init)

    public static func of(_ size: Int) -> CubeGeometry {
        precondition(sizes.contains(size), "no cube of size \(size)")
        return all[size - sizes.lowerBound]
    }

    public let size: Int
    /// Per sticker: the position of its cubie in doubled coordinates (each in `-(n-1)...n-1` in
    /// steps of 2, integers for even `n` too) and its face's outward normal. Stickers go face by
    /// face (U D L R F B), `n²` per face, row by row as the face is seen from outside with U (or,
    /// for U and D, B and F) on top.
    public let stickers: [(position: SIMD3<Int8>, normal: SIMD3<Int8>)]
    /// The cube's `3 n` layers, each by the face it is counted from and its depth, axis by axis
    /// from one face to the one opposite: U to D, L to R, F to B.
    public let layers: [(face: Int, depth: Int)]
    /// Per turn (`2 × layer`, `+ 1` for counter-clockwise): `next[i] = current[perm[i]]`.
    let perms: [[UInt16]]
    /// The 24 ways to turn the whole cube; the first leaves it as it is.
    public let rotations: [Rotation]
    /// Per face the quarter turn of the whole cube that is clockwise as seen from it, in `rotations`.
    let quarterTurns: [Int]
    /// `then[a][b]`: the rotation that turns as `a` and then as `b`.
    let then: [[Int]]
    public let solved: Cube

    public var stickerCount: Int { stickers.count }
    /// The cube's turns, layer by layer, each clockwise then counter-clockwise.
    public var turns: [Turn] {
        layers.flatMap { layer in [false, true].map { Turn(face: layer.face, depth: layer.depth, prime: $0, size: size) } }
    }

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
        var index: [SIMD8<Int8>: UInt16] = [:]
        for (i, sticker) in stickers.enumerated() { index[Self.key(sticker.position, sticker.normal)] = UInt16(i) }
        let at = { (position: SIMD3<Int8>, normal: SIMD3<Int8>) in index[Self.key(position, normal)]! }

        // Per axis the layers nearer the first face, the middle one if there is one, then those
        // nearer the opposite face, outermost last.
        layers = [(0, 1), (2, 3), (4, 5)].flatMap { near, far in
            let middle = n % 2 == 1 ? [(face: [0: 1, 2: 2, 4: 4][near]!, depth: n / 2)] : []
            return (0..<n / 2).map { (face: near, depth: $0) } + middle + (0..<n / 2).reversed().map { (face: far, depth: $0) }
        }
        perms = layers.flatMap { face, depth in
            [false, true].map { prime in
                let axis = Self.faceNormals[face]
                var perm = [UInt16](repeating: 0, count: stickers.count)
                for (src, sticker) in stickers.enumerated() {
                    var (position, normal) = sticker
                    if Self.dot(position, axis) == m - 2 * Int8(depth) {
                        for _ in 0..<(prime ? 3 : 1) {
                            position = Self.rotateClockwise(position, around: axis)
                            normal = Self.rotateClockwise(normal, around: axis)
                        }
                    }
                    perm[Int(at(position, normal))] = UInt16(src)
                }
                return perm
            }
        }

        let quarter = { (face: Int) in
            let axis = Self.faceNormals[face]
            return stickers.map { at(Self.rotateClockwise($0.position, around: axis), Self.rotateClockwise($0.normal, around: axis)) }
        }
        var maps = [stickers.indices.map { UInt16($0) }]
        var next = 0
        while next < maps.count {
            for generator in [quarter(0), quarter(3)] {
                let then = maps[next].map { generator[Int($0)] }
                if !maps.contains(then) { maps.append(then) }
            }
            next += 1
        }
        precondition(maps.count == 24, "a cube turns 24 ways")
        // The first sticker of a face tells where the face goes.
        rotations = maps.map { to in Rotation(to: to, faces: (0..<6).map { UInt8(Int(to[$0 * n * n]) / (n * n)) }) }
        quarterTurns = (0..<6).map { maps.firstIndex(of: quarter($0))! }
        then = maps.map { a in maps.map { b in maps.firstIndex(of: a.map { b[Int($0)] })! } }
        self.stickers = stickers
        solved = Cube(size: n, colors: (0..<6 * n * n).map { UInt8($0 / (n * n)) })
    }

    /// A layer's name: its face, after its depth from the face when that is not the face itself
    /// (`2R` is the second layer from R); `M`, `E` or `S` for the middle layer of an odd cube.
    public func layerName(_ layer: Int) -> String {
        let (face, depth) = layers[layer]
        if 2 * depth == size - 1 { return Self.middleNames[face]! }
        return (depth > 0 ? "\(depth + 1)" : "") + Self.faceNames[face]
    }

    /// The rotation that undoes `rotation`.
    func inverse(_ rotation: Int) -> Int { then[rotation].firstIndex(of: 0)! }

    static func key(_ position: SIMD3<Int8>, _ normal: SIMD3<Int8>) -> SIMD8<Int8> {
        SIMD8(position.x, position.y, position.z, normal.x, normal.y, normal.z, 0, 0)
    }

    static func dot(_ a: SIMD3<Int8>, _ b: SIMD3<Int8>) -> Int8 { (a &* b).wrappedSum() }

    /// `v` turned by 90°, clockwise as seen from outside along the outward normal `n`.
    static func rotateClockwise(_ v: SIMD3<Int8>, around n: SIMD3<Int8>) -> SIMD3<Int8> {
        let cross: SIMD3<Int8> = [v.y * n.z - v.z * n.y, v.z * n.x - v.x * n.z, v.x * n.y - v.y * n.x]
        return dot(v, n) &* n &+ cross
    }
}

/// A cube's stickers (colours `0..<6`: U white, D yellow, L orange, R red, F green, B blue), in
/// the order of [`CubeGeometry.stickers`]: the cube as it lies in the hand, however it is held.
public struct Cube: Hashable, Sendable {
    public let size: Int
    public private(set) var colors: [UInt8]

    public static func solved(_ size: Int) -> Cube { CubeGeometry.of(size).solved }

    public init(size: Int, colors: [UInt8]) {
        precondition(CubeGeometry.sizes.contains(size) && colors.count == 6 * size * size)
        self.size = size
        self.colors = colors
    }

    public var geometry: CubeGeometry { .of(size) }

    public subscript(sticker: Int) -> UInt8 { colors[sticker] }

    /// Whether every face shows one colour, whichever way the cube is held.
    public var isSolved: Bool {
        let area = size * size
        return (0..<6).allSatisfy { face in colors[face * area..<(face + 1) * area].allSatisfy { $0 == colors[face * area] } }
    }

    public func applying(_ turn: Turn) -> Cube {
        precondition(Int(turn.size) == size, "a turn of another cube size")
        let perm = geometry.perms[2 * turn.layer + (turn.isPrime ? 1 : 0)]
        return Cube(size: size, colors: perm.map { colors[Int($0)] })
    }

    public func applying(_ turns: some Sequence<Turn>) -> Cube {
        turns.reduce(self) { $0.applying($1) }
    }

    /// The cube turned as a whole.
    func turned(_ rotation: Rotation) -> [UInt8] {
        var after = colors
        for (i, to) in rotation.to.enumerated() { after[Int(to)] = colors[i] }
        return after
    }
}
