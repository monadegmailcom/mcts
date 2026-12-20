/// Standard cube notation: `U D L R F B` turn a face clockwise, `'` counter-clockwise, `2` twice; a
/// number before the face counts the layer from it (`2R` is the second layer from R). Only the
/// layers of the cube size that turn are moves (the 2×2×2's are U, R and F, see [`CubeGeometry`]).
public enum Notation {
    public struct ParseError: Error, CustomStringConvertible {
        public let token: String
        public let size: Int
        public var description: String {
            let faces = CubeGeometry.of(size).layers.indices.map(CubeGeometry.of(size).layerName).joined(separator: " ")
            return "unknown move \(token): the \(size)×\(size)×\(size) turns \(faces), with ' or 2"
        }
    }

    /// The quarter turns of a sequence such as `R U2 F' L D' B2` on the `size`-cube.
    public static func parse(_ text: String, size: Int) throws -> [Move] {
        let geometry = CubeGeometry.of(size)
        var moves: [Move] = []
        for token in text.split(whereSeparator: \.isWhitespace) {
            let digits = token.prefix { $0.isNumber }
            let rest = token.dropFirst(digits.count)
            guard let face = CubeGeometry.faceNames.firstIndex(of: String(rest.prefix(1))),
                  let depth = digits.isEmpty ? 0 : Int(digits).map({ $0 - 1 }),
                  let layer = geometry.layers.firstIndex(where: { $0 == (face, depth) })
            else { throw ParseError(token: String(token), size: size) }
            let turn = { (prime: Bool) in Move(UInt8(2 * layer + (prime ? 1 : 0)), size: size) }
            switch rest.dropFirst() {
            case "": moves.append(turn(false))
            case "'", "’": moves.append(turn(true))
            case "2", "2'", "2’": moves += [turn(false), turn(false)]
            default: throw ParseError(token: String(token), size: size)
            }
        }
        return moves
    }

    /// Writes quarter turns compactly: consecutive turns of the same layer combine (`R R` is `R2`,
    /// `R R R` is `R'`, and turns that cancel out vanish).
    public static func format(_ moves: [Move]) -> String {
        tokens(moves).joined(separator: " ")
    }

    /// The tokens of [`format`].
    public static func tokens(_ moves: [Move]) -> [String] {
        groups(moves).compactMap(\.token)
    }

    /// Consecutive turns of the same layer, with their combined token (`nil`: they cancel out).
    public static func groups(_ moves: [Move]) -> [(range: Range<Int>, token: String?)] {
        var groups: [(range: Range<Int>, token: String?)] = []
        var start = 0
        while start < moves.count {
            let layer = moves[start].layer
            var end = start
            var quarters = 0
            while end < moves.count, moves[end].layer == layer {
                quarters += moves[end].isPrime ? 3 : 1
                end += 1
            }
            let name = moves[start].geometry.layerName(layer)
            let token: String? = switch quarters % 4 {
            case 1: name
            case 2: name + "2"
            case 3: name + "'"
            default: nil
            }
            groups.append((start..<end, token))
            start = end
        }
        return groups
    }

    /// Turns in a random scramble of the `size`-cube: 25 for the 3×3×3 as in official scrambles,
    /// 11 for the 2×2×2.
    public static func scrambleLength(size: Int) -> Int {
        size == 2 ? 11 : 25
    }

    /// A random scramble of `length` layer turns, as official scrambles are written: no layer
    /// twice in a row, and no three turns in a row on one axis (as `U D U`).
    public static func randomScramble(size: Int, length: Int? = nil, using rng: inout some RandomNumberGenerator) -> String {
        let geometry = CubeGeometry.of(size)
        let axis = { (layer: Int) in geometry.layers[layer].face / 2 }
        var layers: [Int] = []
        while layers.count < length ?? scrambleLength(size: size) {
            let layer = Int.random(in: 0..<geometry.layers.count, using: &rng)
            if let last = layers.last, last == layer { continue }
            if layers.count >= 2, axis(layers[layers.count - 1]) == axis(layer), axis(layers[layers.count - 2]) == axis(layer) { continue }
            layers.append(layer)
        }
        return layers.map { geometry.layerName($0) + ["", "'", "2"].randomElement(using: &rng)! }.joined(separator: " ")
    }
}
