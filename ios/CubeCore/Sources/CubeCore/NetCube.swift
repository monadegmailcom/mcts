/// The `n`-cube as the network knows it (`src/games/ncube.rs`): one layer of every axis is held
/// still, so that no moves turn the whole cube and the solved cube is one sticker array. That is
/// the middle layer of an odd cube and the D, L or B face of an even one. A move of such a layer
/// turns all other layers of its axis the other way, which is the same cube, lying turned.
///
/// The cube in the hand ([`Cube`]) has no such layer. [`seen`] turns it to where the network
/// holds it, and [`turns`] writes the network's moves as turns of the cube in the hand.
public final class NetCube: Sendable {
    private static let all = CubeGeometry.sizes.map(NetCube.init)

    public static func of(_ size: Int) -> NetCube {
        all[size - CubeGeometry.sizes.lowerBound]
    }

    public let size: Int
    let geometry: CubeGeometry
    /// The layers that move: move `m` turns layer `m / 2`, clockwise as seen from its face, or
    /// counter-clockwise if `m` is odd, so `m ^ 1` undoes `m`. On the 2×2×2 they are U, R and F
    /// (a turn of D is U's, the cube lying turned); from the 3×3×3 on, all `3 n`.
    let layers: [(face: Int, depth: Int)]
    /// Per move: `next[i] = current[perm[i]]`.
    let perms: [[UInt16]]
    /// The stickers no move moves.
    let held: [Int]
    public let solved: [UInt8]

    public var moveCount: Int { perms.count }
    public var stickerCount: Int { solved.count }
    /// The views of a cube: the ways to turn it as a whole.
    public var viewCount: Int { geometry.rotations.count }

    private init(size n: Int) {
        size = n
        let geometry = CubeGeometry.of(n)
        self.geometry = geometry
        let held = { (face: Int, depth: Int) in n % 2 == 1 ? 2 * depth == n - 1 : depth == 0 && [1, 2, 5].contains(face) }
        let layers = (0..<6).flatMap { face in
            (0..<n / 2 + (n % 2 == 1 && [0, 3, 4].contains(face) ? 1 : 0)).map { (face: face, depth: $0) }
        }.filter { n > 2 || !held($0.face, $0.depth) }
        let stickers = geometry.stickers
        var index: [SIMD8<Int8>: UInt16] = [:]
        for (i, sticker) in stickers.enumerated() { index[CubeGeometry.key(sticker.position, sticker.normal)] = UInt16(i) }
        let perms = layers.flatMap { face, depth in
            [false, true].map { prime in
                // A held layer stays and the others turn the other way.
                let stays = held(face, depth)
                let axis = CubeGeometry.faceNormals[face]
                let around = stays ? 0 &- axis : axis
                var perm = [UInt16](repeating: 0, count: stickers.count)
                for (from, sticker) in stickers.enumerated() {
                    var (position, normal) = sticker
                    if (CubeGeometry.dot(position, axis) == Int8(n - 1 - 2 * depth)) != stays {
                        for _ in 0..<(prime ? 3 : 1) {
                            position = CubeGeometry.rotateClockwise(position, around: around)
                            normal = CubeGeometry.rotateClockwise(normal, around: around)
                        }
                    }
                    perm[Int(index[CubeGeometry.key(position, normal)]!)] = UInt16(from)
                }
                return perm
            }
        }
        self.layers = layers
        self.perms = perms
        self.held = stickers.indices.filter { i in perms.allSatisfy { Int($0[i]) == i } }
        solved = geometry.solved.colors
    }

    /// Whether the moves hold this layer still.
    func isHeld(_ layer: (face: Int, depth: Int)) -> Bool {
        size % 2 == 1 ? 2 * layer.depth == size - 1 : layer.depth == 0 && [1, 2, 5].contains(layer.face)
    }

    /// A move in the Rust solver's notation: its layer counted from its face (`2U`, `D'`).
    public func moveName(_ move: UInt8) -> String {
        let (face, depth) = layers[Int(move) / 2]
        return (depth > 0 ? "\(depth + 1)" : "") + CubeGeometry.faceNames[face] + (move % 2 == 1 ? "'" : "")
    }

    public func applying(_ move: UInt8, to stickers: [UInt8]) -> [UInt8] {
        perms[Int(move)].map { stickers[Int($0)] }
    }

    /// The cube as the network sees it in view `view` (`0..<viewCount`; view 0 is the cube
    /// itself): its colours renamed as the whole cube turned that way would rename them, and
    /// turned to where the moves hold it. A turn of the cube is one move of any of its views, so
    /// all are as far from solved, while the network reads other stickers: where its search fails
    /// on a cube, it solves another view of it nearly as often as it solves any cube.
    ///
    /// Also returns how the cube was turned (an index into [`CubeGeometry.rotations`]), for
    /// [`turns`].
    public func seen(_ cube: Cube, view: Int = 0) -> (stickers: [UInt8], rotation: Int) {
        precondition(cube.size == size, "a cube of another size")
        let faces = geometry.rotations[view].faces
        let renamed = Cube(size: size, colors: cube.colors.map { faces[Int($0)] })
        for (index, rotation) in geometry.rotations.enumerated() {
            let turned = renamed.turned(rotation)
            if held.allSatisfy({ turned[$0] == solved[$0] }) { return (turned, index) }
        }
        preconditionFailure("no cube that turns make")
    }

    /// The turns of the cube in the hand that do `moves`, moves of the cube that [`seen`] turned
    /// by `rotation`.
    ///
    /// A move of a held layer turns that layer in the hand; the cube then lies turned for the
    /// moves after it. Without `middleTurns`, the move of an odd cube's middle layer is written
    /// as the network does it: the layers on both sides turn the other way, and the cube stays as
    /// it lies.
    public func turns(_ moves: [UInt8], rotation: Int, middleTurns: Bool) -> [Turn] {
        var rotation = rotation
        var turns: [Turn] = []
        for move in moves {
            let layer = layers[Int(move) / 2]
            let prime = move % 2 == 1
            // The face in the hand that lies where the network has the move's face.
            let face = geometry.rotations[rotation].faces.firstIndex(of: UInt8(layer.face))!
            if isHeld(layer), !middleTurns, size % 2 == 1 {
                turns += (0..<size).filter { $0 != layer.depth }.map { Turn(face: face, depth: $0, prime: !prime, size: size) }
                continue
            }
            turns.append(Turn(face: face, depth: layer.depth, prime: prime, size: size))
            if isHeld(layer) {
                // The network turned the rest of the cube back: from here on it lies a quarter turn on.
                let quarter = geometry.quarterTurns[layer.face]
                rotation = geometry.then[rotation][prime ? quarter : geometry.inverse(quarter)]
            }
        }
        return turns
    }
}
