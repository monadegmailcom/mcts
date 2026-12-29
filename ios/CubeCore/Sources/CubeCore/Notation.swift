/// Cube notation: `U D L R F B` turn a face clockwise, `'` counter-clockwise, `2` twice; a number
/// before the face counts the layer from it (`2R` is the second layer from R), and `M`, `E` and
/// `S` turn the middle layer of an odd cube as `L`, `D` and `F` turn.
public enum Notation {
    public struct ParseError: Error, CustomStringConvertible {
        public let token: String
        public let size: Int
        public var description: String {
            let geometry = CubeGeometry.of(size)
            let layers = geometry.layers.indices.map(geometry.layerName).joined(separator: " ")
            return "unknown move \(token): the \(size)×\(size)×\(size) turns \(layers), with ' or 2"
        }
    }

    /// The quarter turns of a sequence such as `R U2 F' L D' B2` on the `size`-cube.
    public static func parse(_ text: String, size: Int) throws -> [Turn] {
        var turns: [Turn] = []
        for token in text.split(whereSeparator: \.isWhitespace) {
            let digits = token.prefix { $0.isNumber }
            let rest = token.dropFirst(digits.count)
            let letter = String(rest.prefix(1))
            let layer: (face: Int, depth: Int)?
            if let middle = CubeGeometry.middleNames.first(where: { $0.value == letter })?.key {
                layer = digits.isEmpty && size % 2 == 1 ? (middle, size / 2) : nil
            } else {
                let depth = digits.isEmpty ? 0 : (Int(digits) ?? 0) - 1
                layer = CubeGeometry.faceNames.firstIndex(of: letter).map { ($0, depth) }
            }
            guard let (face, depth) = layer, (0..<size).contains(depth) else { throw ParseError(token: String(token), size: size) }
            let turn = { (prime: Bool) in Turn(face: face, depth: depth, prime: prime, size: size) }
            switch rest.dropFirst() {
            case "": turns.append(turn(false))
            case "'", "’": turns.append(turn(true))
            case "2", "2'", "2’": turns += [turn(false), turn(false)]
            default: throw ParseError(token: String(token), size: size)
            }
        }
        return turns
    }

    /// Writes quarter turns compactly: consecutive turns of the same layer combine (`R R` is `R2`,
    /// `R R R` is `R'`, and turns that cancel out vanish).
    public static func format(_ moves: [Turn]) -> String {
        tokens(moves).joined(separator: " ")
    }

    /// The tokens of [`format`].
    public static func tokens(_ moves: [Turn]) -> [String] {
        groups(moves).compactMap(\.token)
    }

    /// Consecutive turns of the same layer, with their combined token (`nil`: they cancel out).
    public static func groups(_ moves: [Turn]) -> [(range: Range<Int>, token: String?)] {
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

    /// The layers a random scramble turns: the 2×2×2's U, R and F and the 3×3×3's faces, as in
    /// official scrambles; every layer of a bigger cube.
    static func scrambleLayers(size: Int) -> [Int] {
        let layers = CubeGeometry.of(size).layers
        return layers.indices.filter { size > 3 || layers[$0].depth == 0 && (size == 3 || [0, 3, 4].contains(layers[$0].face)) }
    }

    /// Turns in a random scramble of the `size`-cube: 11 for the 2×2×2 and 25 for the 3×3×3, as
    /// in official scrambles; 60 for the 4×4×4, 20 more per size above.
    public static func scrambleLength(size: Int) -> Int {
        size == 2 ? 11 : size == 3 ? 25 : 20 * (size - 1)
    }

    /// A random scramble of `length` layer turns, as official scrambles are written: no layer
    /// twice in a row, and no three turns in a row on one axis (as `U D U`).
    public static func randomScramble(size: Int, length: Int? = nil, using rng: inout some RandomNumberGenerator) -> String {
        let geometry = CubeGeometry.of(size)
        let choices = scrambleLayers(size: size)
        let axis = { (layer: Int) in geometry.layers[layer].face / 2 }
        var layers: [Int] = []
        while layers.count < length ?? scrambleLength(size: size) {
            let layer = choices.randomElement(using: &rng)!
            if let last = layers.last, last == layer { continue }
            if layers.count >= 2, axis(layers[layers.count - 1]) == axis(layer), axis(layers[layers.count - 2]) == axis(layer) { continue }
            layers.append(layer)
        }
        return layers.map { geometry.layerName($0) + ["", "'", "2"].randomElement(using: &rng)! }.joined(separator: " ")
    }
}
